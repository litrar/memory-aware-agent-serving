"""Tokenizer contracts checked against HTTP responses, without model inference."""

import asyncio
from copy import deepcopy
import json
from pathlib import Path
import sys
import unittest

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from prediction.tokenization import LlamaTokenizer


class TokenizationTests(unittest.TestCase):
    def test_full_history_template_options_and_no_input_mutation(self):
        history = [
            {"role": "system", "content": "Use the supplied evidence."},
            {"role": "user", "content": "Document: An article."},
        ]
        requests = []

        def respond(request):
            payload = json.loads(request.content)
            requests.append((request.url.path, payload))
            if request.url.path == "/apply-template":
                return httpx.Response(200, json={"prompt": json.dumps(payload["messages"])})
            return httpx.Response(200, json={"tokens": list(range(len(payload["content"])))})

        async def run():
            async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
                tokenizer = LlamaTokenizer(client, "http://model/")
                before = deepcopy(history)
                first = await tokenizer.count(history)
                self.assertEqual(history, before)
                history.extend([
                    {"role": "assistant", "content": "Initial summary.", "tool_calls": [{
                        "id": "call_task_0", "type": "function", "function": {
                            "name": "load_checklist", "arguments": '{"step": 0}',
                        },
                    }]},
                    {"role": "tool", "tool_call_id": "call_task_0", "content": "Review checklist."},
                    {"role": "user", "content": "Revise."},
                ])
                before = deepcopy(history)
                self.assertGreater(await tokenizer.count(history), first)
                self.assertEqual(history, before)
                self.assertEqual(tokenizer.metadata["scope"], "full_text_chat_history")

        asyncio.run(run())
        self.assertEqual([path for path, _ in requests], ["/apply-template", "/tokenize"] * 2)
        for _, payload in requests[::2]:
            self.assertTrue(payload["add_generation_prompt"])
            self.assertEqual(payload["chat_template_kwargs"], {"enable_thinking": False})
        self.assertEqual(requests[2][1]["messages"], history)
        for _, payload in requests[1::2]:
            self.assertFalse(payload["add_special"])
            self.assertTrue(payload["parse_special"])
            self.assertFalse(payload["with_pieces"])

    def test_invalid_template_response_stops_before_tokenization(self):
        for result in ({}, {"prompt": None}, {"prompt": []}, {"prompt": ""}, []):
            with self.subTest(result=result):
                paths = []

                def respond(request):
                    paths.append(request.url.path)
                    return httpx.Response(200, json=result)

                async def run():
                    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
                        with self.assertRaisesRegex(ValueError, "/apply-template"):
                            await LlamaTokenizer(client, "http://model").count([
                                {"role": "user", "content": "Text"},
                            ])

                asyncio.run(run())
                self.assertEqual(paths, ["/apply-template"])

    def test_invalid_token_response_is_not_a_word_count_fallback(self):
        for result in ({}, {"tokens": None}, {"tokens": []}, {"tokens": [True]},
                       {"tokens": [-1]}, {"tokens": [1.5]}, {"tokens": [{"id": 1}]}, []):
            with self.subTest(result=result):
                def respond(request):
                    return httpx.Response(200, json={"prompt": "hello"}
                                          if request.url.path == "/apply-template" else result)

                async def run():
                    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
                        with self.assertRaisesRegex(ValueError, "/tokenize"):
                            await LlamaTokenizer(client, "http://model").count([
                                {"role": "user", "content": "Text"},
                            ])

                asyncio.run(run())

    def test_http_failure_is_preserved(self):
        for endpoint in ("/apply-template", "/tokenize"):
            with self.subTest(endpoint=endpoint):
                def respond(request):
                    if request.url.path == endpoint:
                        return httpx.Response(503, text="tokenizer unavailable")
                    return httpx.Response(200, json={"prompt": "hello"})

                async def run():
                    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
                        with self.assertRaises(httpx.HTTPStatusError):
                            await LlamaTokenizer(client, "http://model").count([
                                {"role": "user", "content": "Text"},
                            ])

                asyncio.run(run())

    def test_malformed_json_is_preserved(self):
        def respond(request):
            return httpx.Response(200, text="not-json")

        async def run():
            async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
                with self.assertRaises(ValueError):
                    await LlamaTokenizer(client, "http://model").count([
                        {"role": "user", "content": "Text"},
                    ])

        asyncio.run(run())

    def test_rejects_nontext_or_invalid_messages_before_http(self):
        async def run():
            def respond(request):
                self.fail("invalid input must not make an HTTP request")

            async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
                tokenizer = LlamaTokenizer(client, "http://model")
                for messages in ([], "text", [{}], [{"role": "unknown", "content": "Text"}],
                                 [{"role": "user", "content": [{"type": "image_url"}]}],
                                 [{"role": "user", "content": None}]):
                    with self.subTest(messages=messages), self.assertRaises(ValueError):
                        await tokenizer.count(messages)

        asyncio.run(run())

    def test_rejects_non_http_url(self):
        for url in ("file:///tmp/model", "model", None):
            with self.subTest(url=url), self.assertRaises(ValueError):
                LlamaTokenizer(None, url)


if __name__ == "__main__":
    unittest.main()
