"""Optional request instrumentation; scheduling decisions stay outside this module."""
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import time

from .core import (KVEstimator, Observation, RequestFeatures, create_predictor,
                   save_predictor, bytes_per_token_from_gguf)
from .tokenization import LlamaTokenizer
from .features import context_class_from_task


def add_prediction_arguments(parser, *, default='off'):
    parser.add_argument('--prediction', choices=['off', 'max_tokens', 'linear', 'ema', 'offline'],
                        default=default, help='request prediction method (capacity_predicted defaults to EMA)')
    parser.add_argument('--prediction-artifact', type=Path,
                        help='JSON model produced by python -m prediction train')
    parser.add_argument('--prediction-ema-alpha', type=float, default=.3)
    parser.add_argument('--prediction-grouping', choices=['profile', 'baseline'], default='profile',
                        help='SS/SL/LS/LL-aware prediction, or the original unconditioned baseline')
    parser.add_argument('--prediction-min-group-samples', type=int, default=3,
                        help='minimum observations before using a fine prediction/calibration group')
    parser.add_argument('--prediction-kv-bytes-per-token', type=int,
                        help='KV payload bytes/token; otherwise infer only for a local server with explicit f16 K/V flags')
    parser.add_argument('--prediction-model-id', help='stable model identity shared by profiling and artifacts')


def validate_prediction_arguments(args):
    method = getattr(args, 'prediction', 'off')
    artifact = getattr(args, 'prediction_artifact', None)
    alpha = getattr(args, 'prediction_ema_alpha', .3)
    bpt = getattr(args, 'prediction_kv_bytes_per_token', None)
    minimum = getattr(args, 'prediction_min_group_samples', 3)
    if type(minimum) is not int or minimum < 1:
        raise ValueError('prediction-min-group-samples must be a positive integer')
    if not math.isfinite(alpha) or not 0 < alpha <= 1:
        raise ValueError('prediction-ema-alpha must be in (0, 1]')
    if bpt is not None and bpt <= 0:
        raise ValueError('prediction-kv-bytes-per-token must be positive')
    if method == 'off':
        if artifact is not None:
            raise ValueError('--prediction-artifact requires an enabled --prediction method')
        return
    if getattr(args, 'test', False):
        raise ValueError('prediction requires a real tokenizer and real token usage; --test is unsupported')
    # Validate artifacts before starting a server or creating a results directory.
    create_predictor(method, artifact=artifact, alpha=alpha,
                     grouping=getattr(args, 'prediction_grouping', 'profile'), min_group_samples=minimum)


def prediction_settings(args):
    artifact = getattr(args, 'prediction_artifact', None)
    return dict(method=getattr(args, 'prediction', 'off'),
                artifact=str(artifact.resolve()) if artifact is not None else None,
                artifact_sha256=hashlib.sha256(artifact.read_bytes()).hexdigest() if artifact is not None else None,
                ema_alpha=getattr(args, 'prediction_ema_alpha', .3),
                grouping=getattr(args, 'prediction_grouping', 'profile'),
                min_group_samples=getattr(args, 'prediction_min_group_samples', 3),
                kv_bytes_per_token=getattr(args, 'prediction_kv_bytes_per_token', None),
                model_id=getattr(args, 'prediction_model_id', None))


def prediction_cli_args(args):
    settings = prediction_settings(args)
    result = ['--prediction', settings['method'], '--prediction-ema-alpha', str(settings['ema_alpha']),
              '--prediction-grouping', settings['grouping'],
              '--prediction-min-group-samples', str(settings['min_group_samples'])]
    for key, flag in [('artifact', '--prediction-artifact'),
                      ('kv_bytes_per_token', '--prediction-kv-bytes-per-token'),
                      ('model_id', '--prediction-model-id')]:
        if settings[key] is not None:
            result.extend([flag, str(settings[key])])
    return result


class PredictionSession:
    """Prepare predictions, observe results, and save provenance on the runner clock.

    prepare() returns (features, prediction, kv_estimate) for the runner.
    """

    def __init__(self, args, client, url, out_dir, run, clock, model_path=None, server_cmdline=None,
                 *, mode='shadow'):
        self.predictor = create_predictor(args.prediction,
                                          artifact=args.prediction_artifact,
                                          alpha=args.prediction_ema_alpha,
                                          grouping=getattr(args, 'prediction_grouping', 'profile'),
                                          min_group_samples=getattr(args, 'prediction_min_group_samples', 3))
        self.tokenizer = LlamaTokenizer(client, url)
        self.model_id = args.prediction_model_id or (Path(model_path).name if model_path else 'local')
        bpt = args.prediction_kv_bytes_per_token
        source = 'explicit_cli' if bpt is not None else None
        command = server_cmdline or []
        def flag(*names):
            for name in names:
                if name in command and command.index(name) + 1 < len(command):
                    return command[command.index(name) + 1]
            return None
        explicit_f16 = flag('-ctk', '--cache-type-k') == 'f16' and flag('-ctv', '--cache-type-v') == 'f16'
        if bpt is None and explicit_f16 and model_path and Path(model_path).is_file():
            bpt = bytes_per_token_from_gguf(model_path)
            if bpt is not None:
                source = 'GGUF geometry with explicit server f16 K/V flags'
        self.kv_estimator = KVEstimator(bytes_per_token=bpt)
        self.run, self.clock, self.directory = run, clock, Path(out_dir)
        self._pending = {}
        self._prepared = set()
        self._closed = False
        initial = self.directory / 'predictor.initial.json'
        save_predictor(self.predictor, initial)
        self.metadata = dict(enabled=True, mode=mode, **prediction_settings(args),
                             effective_model_id=self.model_id, tokenizer=self.tokenizer.metadata,
                             effective_grouping=getattr(self.predictor, 'grouping', 'baseline'),
                             effective_min_group_samples=getattr(self.predictor, 'min_group_samples', None),
                             kv_bytes_per_token_source=source,
                             effective_kv_bytes_per_token=bpt,
                             initial_artifact=initial.name,
                             initial_artifact_sha256=hashlib.sha256(initial.read_bytes()).hexdigest(),
                             predictions_file='predictions.jsonl')
        self._file = (self.directory / 'predictions.jsonl').open('x', encoding='utf-8')

    def _write(self, event, **fields):
        self._file.write(json.dumps(dict(schema_version=1, event=event,
                                        t=round(self.clock(), 6), **fields), allow_nan=False) + '\n')
        self._file.flush()

    async def prepare(self, task, step, messages, max_tokens, previous_output_tokens=None, attempt=0,
                      *, prompt_tokens=None, tokenization_s=None):
        request_id = f'{self.run}:{task["task_id"]}:{step}:{attempt}'
        if request_id in self._prepared:
            raise ValueError(f'duplicate prediction ID (increment attempt for a retry): {request_id}')
        try:
            if prompt_tokens is None:
                start = time.perf_counter()
                prompt_tokens = await self.tokenizer.count(messages)
                tokenization_s = time.perf_counter() - start
            features = RequestFeatures(
                request_id=request_id, context_id=f'{self.run}:{task["task_id"]}',
                prompt_tokens=prompt_tokens, max_output_tokens=max_tokens, step=step,
                response_class=task.get('response_class', 'unknown'),
                previous_output_tokens=previous_output_tokens, model_id=self.model_id,
                context_class=context_class_from_task(task),
                target_words=tuple(task['target_words']) if task.get('target_words') else None)
            start = time.perf_counter()
            prediction = self.predictor.predict(features)
            estimate = self.kv_estimator.estimate(features, prediction)
            prediction_s = time.perf_counter() - start
        except Exception as exc:
            self._write('prediction_error', request_id=request_id, task_id=task['task_id'],
                        step=step, error=repr(exc)[:300])
            raise
        self._pending[request_id] = features
        self._prepared.add(request_id)
        self._write('prediction', task_id=task['task_id'], doc_id=task['doc_id'],
                    dataset_id=task.get('dataset_id'), input_tier=task.get('input_tier'),
                    profile=features.profile, test=False,
                    features=asdict(features), prediction=asdict(prediction), kv_estimate=asdict(estimate),
                    tokenization_s=tokenization_s, prediction_s=prediction_s)
        return features, prediction, estimate

    def observe(self, features, status, info=None, error=None):
        info = info or {}
        if self._pending.get(features.request_id) != features:
            raise ValueError('observation does not match a pending feature snapshot')
        output = info.get('completion_tokens') if status == 'ok' else None
        actual_prompt = info.get('prompt_tokens_requested')
        if actual_prompt is None:
            actual_prompt = info.get('prompt_tokens')
        matches = None if actual_prompt is None else actual_prompt == features.prompt_tokens
        observation = Observation(request_id=features.request_id, status=status,
                                  actual_output_tokens=output, finish_reason=info.get('finish_reason'))
        self._write('observation', **asdict(observation), actual_prompt_tokens=actual_prompt,
                    prompt_count_matches=matches, error=error)
        # A mismatched tokenizer must not silently supply learning data. Keep its
        # returned request/outcome for diagnosis, but do not adapt the predictor.
        if matches is not False:
            self.predictor.observe(features, observation)
        self._pending.pop(features.request_id)

    def close(self):
        if not self._closed:
            self._file.close()
            self._closed = True
            save_predictor(self.predictor, self.directory / 'predictor.final.json')
