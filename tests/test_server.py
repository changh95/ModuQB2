#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Device-free end-to-end test for ModuQB2's standalone OpenAI & Anthropic HTTP/SSE server."""
from __future__ import annotations

import json
import sys
import threading
import urllib.request
from pathlib import Path
from typing import Any, Iterator, Sequence

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "engine" / "server"))

from moduqb2_server import ModuQB2HttpServer  # noqa: E402
from tokenizer import BpeDecoder  # noqa: E402


class FakeEngine:
    max_ctx = 65536

    def __init__(self, reply_ids: Sequence[int]) -> None:
        self.reply_ids = list(reply_ids)
        self.last_prompt: list[int] = []

    def generate_stream(self, prompt_ids: Sequence[int], **kwargs: Any) -> Iterator[tuple[str, Any]]:
        self.last_prompt = list(prompt_ids)
        for tid in self.reply_ids:
            yield ("tok", tid)
        yield (
            "done",
            {
                "generated": len(self.reply_ids),
                "prefill_ms": 12.5,
                "decode_tps": 148.0,
                "reused_tokens": 0,
                "finish_reason": "stop",
            },
        )


def _req(url: str, *, method: str = "GET", body: dict[str, Any] | None = None, headers: dict[str, str] | None = None) -> tuple[int, bytes]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    hdrs = {"Content-Type": "application/json"}
    if headers:
        hdrs.update(headers)
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    with urllib.request.urlopen(req, timeout=5.0) as resp:
        return resp.status, resp.read()


def main() -> int:
    vocab = [
        "<｜begin▁of▁sentence｜>",
        "<｜end▁of▁sentence｜>",
        "<｜User｜>",
        "<｜Assistant｜>",
        "</think>",
        "Hello",
        "Ġworld",
        "!",
    ]
    tok = BpeDecoder(vocab, special_ids={0, 1, 2, 3, 4}, named_special_ids={"bos": 0, "eos": 1})
    eng = FakeEngine([5, 6, 7])
    srv = ModuQB2HttpServer(("127.0.0.1", 0), engine=eng, tokenizer=tok, model_name="ModuQB2-Test", api_key="test-key")
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    base = f"http://127.0.0.1:{port}"
    try:
        # 1. /health (no auth required)
        rc, raw = _req(f"{base}/health")
        assert rc == 200 and json.loads(raw)["engine"] == "ModuQB2"

        # 2. /v1/models (Bearer auth)
        rc, raw = _req(f"{base}/v1/models", headers={"Authorization": "Bearer test-key"})
        assert rc == 200 and json.loads(raw)["data"][0]["id"] == "ModuQB2-Test"

        # 3. /v1/telemetry (live sysfs)
        rc, raw = _req(f"{base}/v1/telemetry", headers={"Authorization": "Bearer test-key"})
        assert rc == 200 and "chips" in json.loads(raw)

        # 4. OpenAI non-streaming
        rc, raw = _req(
            f"{base}/v1/chat/completions",
            method="POST",
            headers={"Authorization": "Bearer test-key"},
            body={"model": "ModuQB2-Test", "messages": [{"role": "user", "content": "Hello!"}], "max_tokens": 16},
        )
        j = json.loads(raw)
        assert rc == 200 and j["choices"][0]["message"]["content"] == "Hello world!"
        assert eng.last_prompt[0] == 0 and 2 in eng.last_prompt and 3 in eng.last_prompt and 4 in eng.last_prompt

        # 5. OpenAI streaming SSE
        rc, raw = _req(
            f"{base}/v1/chat/completions",
            method="POST",
            headers={"Authorization": "Bearer test-key"},
            body={"model": "ModuQB2-Test", "messages": [{"role": "user", "content": "Hello!"}], "stream": True},
        )
        sse = raw.decode("utf-8")
        assert rc == 200 and "data: [DONE]" in sse and '"content": "Hello"' in sse and '"content": " world"' in sse

        # 6. Anthropic non-streaming (x-api-key)
        rc, raw = _req(
            f"{base}/v1/messages",
            method="POST",
            headers={"x-api-key": "test-key"},
            body={"model": "ModuQB2-Test", "max_tokens": 16, "messages": [{"role": "user", "content": "Hello!"}]},
        )
        ja = json.loads(raw)
        assert rc == 200 and ja["type"] == "message" and ja["content"][0]["text"] == "Hello world!"

        # 7. Anthropic streaming SSE
        rc, raw = _req(
            f"{base}/v1/messages",
            method="POST",
            headers={"x-api-key": "test-key"},
            body={"model": "ModuQB2-Test", "max_tokens": 16, "messages": [{"role": "user", "content": "Hello!"}], "stream": True},
        )
        asse = raw.decode("utf-8")
        assert rc == 200 and "event: message_start" in asse and "event: content_block_delta" in asse and "event: message_stop" in asse

        print("[PASS] ModuQB2 standalone OpenAI + Anthropic HTTP/SSE server (7/7 endpoints verified)")
    finally:
        srv.shutdown()
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
