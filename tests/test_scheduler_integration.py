"""Check both capacity policies through the real agent runner with mocked HTTP."""

import asyncio
from contextlib import redirect_stdout
from dataclasses import asdict
import io
import json
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import httpx

from prediction import RequestFeatures, calibrate, fit_predictor, save_predictor


ROOT = Path(__file__).resolve().parents[1]


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def read_events(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]


class SchedulerIntegrationTests(unittest.TestCase):
    def workload(self, folder):
        path = folder / 'workload.jsonl'
        tasks = [dict(schema_version=1, task_id=f'task-{i}', doc_id=f'doc-{i}',
                      doc=f'Different source article {i}.', system_prompt='Read the article.',
                      step_instructions=['Draft.', 'Finalize.'], tool_calls=1,
                      tool_delay_s=0, tool_results=['Review your facts.'], step_tokens=768,
                      final_tokens=768, llm_seed=i, response_class='long', context_class='long')
                 for i in (1, 2)]
        path.write_text(''.join(json.dumps(task) + '\n' for task in tasks), encoding='utf-8')
        return path

    def artifact(self, folder):
        def row(name):
            features = RequestFeatures(request_id=name, context_id=name, prompt_tokens=3500,
                                       max_output_tokens=768, step=0, context_class='long',
                                       response_class='long', model_id='fixture')
            return dict(features=asdict(features), actual_output_tokens=400, finish_reason='stop')

        path = folder / 'calibrated-linear.json'
        predictor = fit_predictor('linear', [row('train')])
        save_predictor(calibrate(predictor, [row('calibration')]), path)
        return path

    def run_agent(self, folder, name, policy, *, artifact=None, budget=8192):
        templates, tokenizations, completions = [], [], []

        async def respond(request):
            if request.url.path == '/props':
                return httpx.Response(200, json={'total_slots': 2, 'model_path': 'fixture',
                                                 'default_generation_settings': {'n_ctx': 8192}})
            payload = json.loads(request.content)
            if request.url.path == '/apply-template':
                messages = payload['messages']
                templates.append(messages)
                return httpx.Response(200, json={'prompt': json.dumps(messages)})
            if request.url.path == '/tokenize':
                tokenizations.append(json.loads(payload['content']))
                return httpx.Response(200, json={'tokens': [1] * 3500})
            self.assertEqual(request.url.path, '/v1/chat/completions')
            completions.append(payload)
            # Let ready requests overlap when the scheduler admits them.
            await asyncio.sleep(.01)
            return httpx.Response(200, json={
                'choices': [{'message': {'content': 'Reply.'}, 'finish_reason': 'stop'}],
                'usage': {'prompt_tokens': 3500, 'completion_tokens': 450},
            })

        argv = [str(ROOT / 'agent.py'), '--workload', str(self.workload(folder)),
                '--out-dir', str(folder), '--run-name', name, '--scheduler', policy,
                '--context-budget', str(budget), '--context-safety', '0',
                '-c', '2', '--mem-interval', '0', '--url', 'http://model']
        if artifact is not None:
            argv += ['--prediction', 'linear', '--prediction-artifact', str(artifact)]
        client_class = httpx.AsyncClient
        transport = httpx.MockTransport(respond)
        with patch.object(sys, 'argv', argv), patch.object(
            httpx, 'AsyncClient', side_effect=lambda **opts: client_class(transport=transport, **opts)
        ), patch('monitor.find_server_process', return_value=None), redirect_stdout(io.StringIO()):
            runpy.run_path(str(ROOT / 'agent.py'), run_name='__main__')
        self.assertCountEqual(templates, tokenizations)
        if budget == 8192:
            self.assertCountEqual(templates, [payload['messages'] for payload in completions])
        return folder / name, completions

    def test_cap_and_prediction_keep_same_inputs_but_admit_different_concurrency(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            cap, cap_completions = self.run_agent(folder, 'cap', 'capacity_cap')
            predicted, predicted_completions = self.run_agent(
                folder, 'predicted', 'capacity_predicted', artifact=self.artifact(folder))
            uncalibrated, _ = self.run_agent(folder, 'uncalibrated', 'capacity_predicted')
            self.assertCountEqual(cap_completions, predicted_completions)
            self.assertEqual([payload['max_tokens'] for payload in predicted_completions], [768] * 4)
            self.assertEqual(sorted(len(payload['messages']) for payload in predicted_completions),
                             [2, 2, 5, 5])
            for run, reservation, peak in ((cap, 4268, 1), (predicted, 3900, 2),
                                            (uncalibrated, 4268, 1)):
                with self.subTest(run=run.name):
                    events = read_events(run / 'events.jsonl')
                    dispatches = [event for event in events if event['event'] == 'request_dispatch']
                    self.assertEqual(len(dispatches), 4)
                    self.assertEqual({event['reservation_tokens'] for event in dispatches}, {reservation})
                    self.assertEqual(max(event['in_flight_requests'] for event in dispatches), peak)
                    self.assertEqual(read_json(run / 'metrics.json')['tasks']['ok'], 2)
                    self.assertEqual(read_json(run / 'config.json')['concurrency_unit'], 'requests')
                    self.assertEqual(sum(event['event'] == 'tool_end' for event in events), 2)
                    released = set()
                    for event in events:
                        if event['event'] == 'request_release':
                            released.add((event['task_id'], event['step']))
                        elif event['event'] == 'tool_start':
                            self.assertIn((event['task_id'], event['step']), released)
                    self.assertEqual(sum(event['event'] == 'request_underestimate' for event in events),
                                     4 if run == predicted else 0)
            self.assertFalse((cap / 'predictions.jsonl').exists())
            observations = [event for event in read_events(predicted / 'predictions.jsonl')
                            if event['event'] == 'observation']
            self.assertEqual(len(observations), 4)
            self.assertTrue(all(event['prompt_count_matches'] for event in observations))

    def test_oversized_requests_remain_failed_offered_tasks(self):
        with tempfile.TemporaryDirectory() as tmp:
            run, completions = self.run_agent(Path(tmp), 'oversized', 'capacity_cap', budget=4000)
            self.assertEqual(completions, [])
            events = read_events(run / 'events.jsonl')
            self.assertEqual(sum(event['event'] == 'request_reject' for event in events), 2)
            tasks = read_json(run / 'metrics.json')['tasks']
            self.assertEqual((tasks['n'], tasks['ok'], tasks['error'], tasks['unfinished']), (2, 0, 2, 0))

    def test_experiment_forwards_capacity_scheduler_settings_to_runner(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / 'experiment'
            result = subprocess.run([
                sys.executable, '-B', str(ROOT / 'experiment.py'), '--test', '--no-plot',
                '--workload', str(self.workload(Path(tmp))), '--out-dir', str(output), '-C', '2',
                '--scheduler', 'capacity_cap', '--ctx-size', '8192', '--context-budget', '6000',
                '--context-safety', '7', '--aging-seconds', '1.25',
            ], cwd=ROOT, capture_output=True, encoding='utf-8', errors='replace', timeout=15)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            run = output / 'c2_n2'
            manifest, config = read_json(output / 'experiment.json'), read_json(run / 'config.json')
            for settings in (manifest, config):
                self.assertEqual(settings['scheduler'], 'capacity_cap')
                self.assertEqual(settings['concurrency_unit'], 'requests')
                self.assertEqual(settings['scheduler_settings'],
                                 dict(context_budget=6000, context_safety=7, aging_seconds=1.25))
            self.assertEqual(read_json(run / 'metrics.json')['tasks']['ok'], 2)
