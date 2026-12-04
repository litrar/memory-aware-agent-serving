"""Count complete text chat requests using the inference server's own template.

The pinned llama.cpp server routes ``/apply-template`` through the same chat
parameter parser as ``/v1/chat/completions``. This adapter deliberately has no
word-count fallback: an unavailable tokenizer is an unavailable measurement.
The runner must still compare this pre-execution count with returned usage;
special-token/model/template behavior can differ on other server versions.
"""

from copy import deepcopy
from urllib.parse import urlparse


class LlamaTokenizer:
    """Async full-prompt counter for the runner's text-only Qwen chat requests.

    ``client`` is an existing ``httpx.AsyncClient`` (or compatible async client).
    It owns timeouts and authentication; this object never closes it. No tool
    definitions are added: the current runner includes tool calls and replies
    only as conversation history. If generation starts using tools/schema or
    other template-affecting request options, add those to this adapter too.
    """

    def __init__(self, client, url):
        if not isinstance(url, str):
            raise ValueError("tokenizer URL must be an HTTP(S) server URL")
        parsed = urlparse(url)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise ValueError("tokenizer URL must be an HTTP(S) server URL")
        self.client = client
        self.url = url.rstrip("/")

    @property
    def metadata(self):
        """Options worth persisting with profiling measurements (no secrets)."""
        return {
            "source": "llama-server:/apply-template+/tokenize",
            "add_generation_prompt": True,
            "chat_template_kwargs": {"enable_thinking": False},
            "add_special": False,
            "parse_special": True,
            "with_pieces": False,
            "scope": "full_text_chat_history",
        }

    async def count(self, messages):
        """Return full prompt tokens, or propagate HTTP/schema failures.

        Only text messages are supported; silently counting image/audio request
        placeholders would underestimate their actual context requirement.
        ``tool_calls`` and ``tool_call_id`` are forwarded without modification.
        """
        if not isinstance(messages, (list, tuple)) or not messages:
            raise ValueError("messages must be a nonempty sequence of chat messages")
        for message in messages:
            if not isinstance(message, dict) or message.get("role") not in (
                "system", "user", "assistant", "tool", "developer",
            ):
                raise ValueError("each message must have a supported chat role")
            content = message.get("content")
            if content is not None and not isinstance(content, str):
                raise ValueError("prompt counting currently supports text messages only")
            if content is None and not message.get("tool_calls"):
                raise ValueError("message content must be text, or an assistant tool call")

        payload = {
            "messages": deepcopy(list(messages)),
            "add_generation_prompt": True,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        response = await self.client.post(f"{self.url}/apply-template", json=payload)
        response.raise_for_status()
        rendered = response.json()
        if not isinstance(rendered, dict) or not isinstance(rendered.get("prompt"), str) \
                or not rendered["prompt"]:
            raise ValueError("/apply-template must return a nonempty string prompt")

        response = await self.client.post(f"{self.url}/tokenize", json={
            "content": rendered["prompt"],
            "add_special": False,
            "parse_special": True,
            "with_pieces": False,
        })
        response.raise_for_status()
        tokenized = response.json()
        tokens = tokenized.get("tokens") if isinstance(tokenized, dict) else None
        if not isinstance(tokens, list) or not tokens \
                or any(type(token) is not int or token < 0 for token in tokens):
            raise ValueError("/tokenize must return a nonempty list of integer token IDs")
        return len(tokens)
