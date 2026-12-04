"""Real runner request plumbing with mocked HTTP, never a fake inference label."""

import argparse
import asyncio
from functools import partial
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import agent
from prediction.runtime import (PredictionSession, add_prediction_arguments,
                                prediction_cli_args, validate_prediction_arguments)


def arguments(*flags):
    parser = argparse.ArgumentParser()
    parser.add_argument('--test', action='store_true')
    add_prediction_arguments(parser)
    return parser.parse_args(list(flags))


def task():
    return dict(task_id='task-A', doc_id='article-A', dataset_id='fixture',
                system_prompt='Use the article.', doc='The program recorded 246 loans.',
                step_instructions=['Draft.', 'Revise.', 'Finalize.'],
                tool_calls=2, tool_delay_s=0, tool_results=['Checklist 1.', 'Checklist 2.'],
                step_tokens=17, final_tokens=29, llm_seed=0,
                response_class='short', target_words=[60, 90])


def records(folder):
    return [json.loads(line) for line in (Path(folder)/'predictions.jsonl').read_text().splitlines()]


class PredictionRuntimeTests(unittest.TestCase):
    def test_three_step_real_http_requests_preserve_history_caps_and_pairing(self):
        submitted, actions, tokens = [], [], []

        def respond(request):
            payload = json.loads(request.content)
            actions.append(request.url.path)
            if request.url.path == '/apply-template':
                return httpx.Response(200, json={'prompt': json.dumps(payload['messages'])})
            if request.url.path == '/tokenize':
                n = len(payload['content'])
                tokens.append(n)
                return httpx.Response(200, json={'tokens': list(range(n))})
            self.assertEqual(request.url.path, '/v1/chat/completions')
            submitted.append(payload)
            i = len(submitted)-1
            count = [11, 12, 29][i]
            return httpx.Response(200, json={
                'choices': [{'message': {'content': f'Reply {i}.'},
                             'finish_reason': 'length' if i == 2 else 'stop'}],
                'usage': {'prompt_tokens': tokens[-1], 'completion_tokens': count},
                'timings': {'prompt_n': tokens[-1], 'cache_n': 0},
            })

        async def run(folder):
            async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
                session = PredictionSession(
                    arguments('--prediction', 'ema', '--prediction-kv-bytes-per-token', '147456'),
                    client, 'http://model', folder, 'run-A', lambda: 1., model_path=None)
                try:
                    with patch.object(agent, 'URL', 'http://model'), patch.object(
                            agent, 'log', side_effect=lambda event, **kw: actions.append(event)):
                        result = await agent.run_agent(partial(agent.chat, cache_prompt=False),
                                                       client, task(), session)
                    self.assertEqual(result, 'Reply 2.')
                    self.assertEqual(session.predictor.state_version, 3)
                    self.assertEqual(session._pending, {})
                finally:
                    session.close()

        with tempfile.TemporaryDirectory() as folder:
            asyncio.run(run(folder))
            rows = records(folder)
            predictions = [r for r in rows if r['event'] == 'prediction']
            observations = [r for r in rows if r['event'] == 'observation']
            self.assertEqual(len(predictions), 3)
            self.assertEqual(len(observations), 3)
            self.assertEqual([r['features']['request_id'] for r in predictions],
                             [r['request_id'] for r in observations])
            self.assertEqual(len({r['request_id'] for r in observations}), 3)
            self.assertEqual([r['features']['step'] for r in predictions], [0, 1, 2])
            self.assertEqual([r['features']['previous_output_tokens'] for r in predictions],
                             [None, 11, 12])
            self.assertEqual([r['features']['prompt_tokens'] for r in predictions], tokens)
            self.assertTrue(all(r['prompt_count_matches'] for r in observations))
            self.assertTrue(all(not r['test'] for r in predictions))
            first = predictions[0]
            self.assertEqual(first['kv_estimate']['estimated_kv_bytes'],
                             (tokens[0]+17)*147456)
            self.assertEqual(observations[-1]['finish_reason'], 'length')
            self.assertEqual(json.loads((Path(folder)/'predictor.final.json').read_text())['state_version'], 3)

        self.assertEqual([p['max_tokens'] for p in submitted], [17, 17, 29])
        self.assertTrue(all(p['cache_prompt'] is False for p in submitted))
        self.assertEqual([len(p['messages']) for p in submitted], [2, 5, 8])
        self.assertEqual(submitted[1]['messages'][2]['tool_calls'][0]['function']['name'], 'load_checklist')
        self.assertEqual(submitted[1]['messages'][3]['tool_call_id'], 'call_task-A_0')
        self.assertEqual(submitted[2]['messages'][6]['content'], 'Checklist 2.')
        # Tokenization is measurement overhead before llm_start, not LLM latency.
        for i, action in enumerate(actions):
            if action == 'llm_start':
                self.assertEqual(actions[i-1], '/tokenize')
                self.assertEqual(actions[i+1], '/v1/chat/completions')

    def test_timeout_records_unknown_label_and_does_not_update_ema(self):
        def respond(request):
            if request.url.path == '/apply-template':
                return httpx.Response(200, json={'prompt': 'full prompt'})
            if request.url.path == '/tokenize':
                return httpx.Response(200, json={'tokens': [1, 2, 3]})
            raise httpx.ReadTimeout('deadline', request=request)

        async def run(folder):
            async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
                session = PredictionSession(arguments('--prediction', 'ema'), client,
                                            'http://model', folder, 'run-timeout', lambda: 1.)
                try:
                    with patch.object(agent, 'URL', 'http://model'), patch.object(agent, 'log'):
                        with self.assertRaises(httpx.ReadTimeout):
                            await agent.run_agent(agent.chat, client, task(), session)
                    self.assertEqual(session.predictor.state_version, 0)
                    self.assertEqual(session._pending, {})
                finally:
                    session.close()

        with tempfile.TemporaryDirectory() as folder:
            asyncio.run(run(folder))
            rows = records(folder)
        self.assertEqual([r['event'] for r in rows], ['prediction', 'observation'])
        self.assertEqual(rows[0]['features']['request_id'], rows[1]['request_id'])
        self.assertEqual(rows[1]['status'], 'timeout')
        self.assertIsNone(rows[1]['actual_output_tokens'])
        self.assertIsNone(rows[1]['actual_prompt_tokens'])

    def test_prompt_count_mismatch_keeps_diagnostic_and_does_not_learn(self):
        def respond(request):
            return httpx.Response(200, json={'prompt': 'full prompt'}
                                  if request.url.path == '/apply-template' else {'tokens': [1, 2, 3]})

        async def run(folder):
            async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
                session = PredictionSession(arguments('--prediction', 'ema'), client,
                                            'http://model', folder, 'run-mismatch', lambda: 1.)
                try:
                    features, prediction, kv = await session.prepare(task(), 0, agent.initial_messages(task()), 17)
                    session.observe(features, 'ok', {'prompt_tokens': 4, 'completion_tokens': 8,
                                                     'finish_reason': 'stop'})
                    self.assertEqual(session.predictor.state_version, 0)
                    self.assertEqual(session.predictor.predict(features).estimated_output_tokens, 17)
                finally:
                    session.close()

        with tempfile.TemporaryDirectory() as folder:
            asyncio.run(run(folder))
            rows = records(folder)
        self.assertEqual(rows[1]['actual_output_tokens'], 8)
        self.assertFalse(rows[1]['prompt_count_matches'])

    def test_tokenizer_failure_is_explicit_and_does_not_dispatch_llm(self):
        def respond(request):
            return httpx.Response(503, text='tokenizer unavailable')

        async def run(folder):
            async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
                session = PredictionSession(arguments('--prediction', 'ema'), client,
                                            'http://model', folder, 'run-error', lambda: 1.)
                try:
                    async def llm(*args, **kwargs):
                        self.fail('LLM dispatch must not happen after failed measurement')

                    with patch.object(agent, 'log') as log:
                        with self.assertRaises(httpx.HTTPStatusError):
                            await agent.run_agent(llm, client, task(), session)
                    self.assertEqual(log.call_count, 0)
                    self.assertEqual(session.predictor.state_version, 0)
                finally:
                    session.close()

        with tempfile.TemporaryDirectory() as folder:
            asyncio.run(run(folder))
            rows = records(folder)
        self.assertEqual([r['event'] for r in rows], ['prediction_error'])

    def test_missing_requested_prompt_uses_usage_fallback_for_mismatch(self):
        def respond(request):
            return httpx.Response(200, json={'prompt': 'full prompt'}
                                  if request.url.path == '/apply-template' else {'tokens': [1, 2, 3]})

        async def run(folder):
            async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
                session = PredictionSession(arguments('--prediction', 'ema'), client,
                                            'http://model', folder, 'run-fallback', lambda: 1.)
                try:
                    features, _, _ = await session.prepare(task(), 0, agent.initial_messages(task()), 17)
                    session.observe(features, 'ok', {'prompt_tokens_requested': None,
                                                     'prompt_tokens': 4, 'completion_tokens': 8})
                    self.assertEqual(session.predictor.state_version, 0)
                finally:
                    session.close()

        with tempfile.TemporaryDirectory() as folder:
            asyncio.run(run(folder))
            observation = records(folder)[1]
        self.assertEqual(observation['actual_prompt_tokens'], 4)
        self.assertFalse(observation['prompt_count_matches'])

    def test_completed_request_id_cannot_be_prepared_again_without_new_attempt(self):
        def respond(request):
            return httpx.Response(200, json={'prompt': 'full prompt'}
                                  if request.url.path == '/apply-template' else {'tokens': [1, 2, 3]})

        async def run(folder):
            async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
                session = PredictionSession(arguments('--prediction', 'ema'), client,
                                            'http://model', folder, 'run-identity', lambda: 1.)
                try:
                    features, _, _ = await session.prepare(task(), 0, agent.initial_messages(task()), 17)
                    session.observe(features, 'ok', {'prompt_tokens': 3, 'completion_tokens': 8})
                    with self.assertRaisesRegex(ValueError, 'duplicate'):
                        await session.prepare(task(), 0, agent.initial_messages(task()), 17)
                    retry, _, _ = await session.prepare(task(), 0, agent.initial_messages(task()), 17,
                                                       attempt=1)
                    self.assertNotEqual(retry.request_id, features.request_id)
                    session.observe(retry, 'timeout')
                finally:
                    session.close()

        with tempfile.TemporaryDirectory() as folder:
            asyncio.run(run(folder))

    def test_prediction_is_default_off_and_fake_labels_are_rejected(self):
        args = arguments('--test')
        self.assertEqual(args.prediction, 'off')
        validate_prediction_arguments(args)
        for method in ('max_tokens', 'linear', 'ema', 'offline'):
            with self.subTest(method=method), self.assertRaisesRegex(ValueError, '--test'):
                validate_prediction_arguments(arguments('--test', '--prediction', method))
        with self.assertRaisesRegex(ValueError, 'requires an enabled'):
            validate_prediction_arguments(arguments('--prediction-artifact', 'unused.json'))

    def test_prediction_flags_are_forwarded_to_runner(self):
        args = arguments('--prediction', 'ema', '--prediction-ema-alpha', '0.5',
                         '--prediction-grouping', 'baseline', '--prediction-min-group-samples', '5',
                         '--prediction-model-id', 'Qwen3-fixed',
                         '--prediction-kv-bytes-per-token', '147456')
        validate_prediction_arguments(args)
        forwarded = arguments(*prediction_cli_args(args))
        self.assertEqual(forwarded.prediction, 'ema')
        self.assertEqual(forwarded.prediction_ema_alpha, .5)
        self.assertEqual(forwarded.prediction_grouping, 'baseline')
        self.assertEqual(forwarded.prediction_min_group_samples, 5)
        self.assertEqual(forwarded.prediction_model_id, 'Qwen3-fixed')
        self.assertEqual(forwarded.prediction_kv_bytes_per_token, 147456)


if __name__ == '__main__':
    unittest.main()
