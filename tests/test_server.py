#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Device-free end-to-end test for ModuQB2's M6 standalone OpenAI/Anthropic HTTP/SSE server,
SmartQueue 4-lane scheduler, continuous batching B=1..16 zero-leak soak, and 5-tier telemetry dashboard.
"""
from __future__ import annotations

import concurrent.futures
import json
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any, Iterator, Sequence

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "engine" / "server"))

from moduqb2_server import ModuQB2HttpServer  # noqa: E402
from smart_queue import QueueLane, SmartQueue  # noqa: E402
from tokenizer import BpeDecoder  # noqa: E402


class FakeEngine:
    max_ctx = 65536

    def __init__(self, reply_ids: Sequence[int]) -> None:
        self.reply_ids = list(reply_ids)
        self.last_prompt: list[int] = []
        self._lock = threading.Lock()

    def generate_stream(self, prompt_ids: Sequence[int], **kwargs: Any) -> Iterator[tuple[str, Any]]:
        with self._lock:
            self.last_prompt = list(prompt_ids)
        max_toks = int(kwargs.get("max_tokens", len(self.reply_ids)))
        out = self.reply_ids[: max(1, min(max_toks, len(self.reply_ids)))]
        for tid in out:
            yield ("tok", tid)
        yield (
            "done",
            {
                "generated": len(out),
                "prefill_ms": 12.5,
                "decode_tps": 148.0,
                "reused_tokens": 0,
                "finish_reason": "stop",
            },
        )


def _req(
    url: str,
    *,
    method: str = "GET",
    body: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, bytes]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    hdrs = {"Content-Type": "application/json"}
    if headers:
        hdrs.update(headers)
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    with urllib.request.urlopen(req, timeout=10.0) as resp:
        return resp.status, resp.read()


def test_smart_queue_4lane_priority() -> None:
    """Verify 4-lane priority ordering (INTERACTIVE > SPEC_BATCH > LONG_PREFILL > PREFIX_WARMUP) & 0 leaks."""
    sq = SmartQueue(max_batch_slots=1, long_prompt_thresh=100, aging_boost_per_sec=0.0)
    order: list[str] = []
    order_lock = threading.Lock()
    barrier = threading.Event()

    def run_blocker() -> None:
        with sq.acquire("blocker", [1, 2, 3], lane_hint="interactive"):
            barrier.wait(timeout=5.0)

    t_blk = threading.Thread(target=run_blocker)
    t_blk.start()
    time.sleep(0.03)

    # Enqueue lower-priority lanes FIRST, higher-priority INTERACTIVE LAST while slot 0 is busy
    lanes = [
        ("warmup", [10, 11], "prefix_warmup"),
        ("long", list(range(150)), "long_prefill"),
        ("batch", [20, 21], "spec_batch"),
        ("inter", [30, 31], "interactive"),
    ]
    threads = []
    for name, pids, hint in lanes:
        def _w(n: str = name, p: list[int] = pids, h: str = hint) -> None:
            with sq.acquire(n, p, lane_hint=h):
                with order_lock:
                    order.append(n)
                time.sleep(0.01)

        th = threading.Thread(target=_w)
        th.start()
        threads.append(th)
        time.sleep(0.01)

    barrier.set()
    t_blk.join(timeout=5.0)
    for th in threads:
        th.join(timeout=5.0)

    assert order == ["inter", "batch", "long", "warmup"], f"Unexpected 4-lane priority order: {order}"
    snap = sq.snapshot()
    assert snap["active_slots"] == 0 and snap["free_slots"] == 1 and snap["completed_total"] == 5
    print(f"[PASS] SmartQueue 4-lane priority ordering verified: {order} (0 leaked slots)")


def main() -> int:
    test_smart_queue_4lane_priority()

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
    srv = ModuQB2HttpServer(
        ("127.0.0.1", 0),
        engine=eng,
        tokenizer=tok,
        model_name="ModuQB2-Test",
        api_key="test-key",
        max_batch_slots=16,
    )
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    base = f"http://127.0.0.1:{port}"
    try:
        # 1. /health (no auth required)
        rc, raw = _req(f"{base}/health")
        assert rc == 200 and json.loads(raw)["engine"] == "ModuQB2"

        # 2. /dashboard (embedded live 5-tier HTML dashboard)
        rc, raw = _req(f"{base}/dashboard")
        html = raw.decode("utf-8")
        assert rc == 200 and "5-Tier QuietBox 2 Telemetry Dashboard" in html and "/v1/telemetry" in html

        # 3. /v1/models (Bearer auth)
        rc, raw = _req(f"{base}/v1/models", headers={"Authorization": "Bearer test-key"})
        assert rc == 200 and json.loads(raw)["data"][0]["id"] == "ModuQB2-Test"

        # 4. /v1/telemetry (live 5-tier sysfs + DDR5 + NVMe + SmartQueue JSON)
        rc, raw = _req(f"{base}/v1/telemetry", headers={"Authorization": "Bearer test-key"})
        tel = json.loads(raw)
        assert rc == 200 and "chips" in tel and "tiers" in tel and "smart_queue" in tel
        assert all(
            k in tel["tiers"]
            for k in ("tier0_blackhole", "tier1_x280", "tier2_zen5_cpu", "tier3_host_ddr5", "tier4_nvme_ssd")
        )

        # 5. /v1/prefix/warmup (Lane 3 background prefix warm-up)
        rc, raw = _req(
            f"{base}/v1/prefix/warmup",
            method="POST",
            headers={"Authorization": "Bearer test-key"},
            body={"messages": [{"role": "user", "content": "Hello!"}]},
        )
        jw = json.loads(raw)
        assert rc == 200 and jw["status"] == "warmed" and jw["lane"] == "PREFIX_WARMUP"

        # 6. OpenAI non-streaming (hits warmed prefix!)
        rc, raw = _req(
            f"{base}/v1/chat/completions",
            method="POST",
            headers={"Authorization": "Bearer test-key"},
            body={"model": "ModuQB2-Test", "messages": [{"role": "user", "content": "Hello!"}], "max_tokens": 16},
        )
        j = json.loads(raw)
        assert rc == 200 and j["choices"][0]["message"]["content"] == "Hello world!"
        assert j["timings"]["prefix_affinity_hit"] is True
        assert eng.last_prompt[0] == 0 and 2 in eng.last_prompt and 3 in eng.last_prompt and 4 in eng.last_prompt

        # 7. OpenAI streaming SSE
        rc, raw = _req(
            f"{base}/v1/chat/completions",
            method="POST",
            headers={"Authorization": "Bearer test-key"},
            body={"model": "ModuQB2-Test", "messages": [{"role": "user", "content": "Hello!"}], "stream": True},
        )
        sse = raw.decode("utf-8")
        assert rc == 200 and "data: [DONE]" in sse and '"content": "Hello"' in sse and '"content": " world"' in sse

        # 8. Anthropic non-streaming (x-api-key)
        rc, raw = _req(
            f"{base}/v1/messages",
            method="POST",
            headers={"x-api-key": "test-key"},
            body={"model": "ModuQB2-Test", "max_tokens": 16, "messages": [{"role": "user", "content": "Hello!"}]},
        )
        ja = json.loads(raw)
        assert rc == 200 and ja["type"] == "message" and ja["content"][0]["text"] == "Hello world!"

        # 9. Anthropic streaming SSE
        rc, raw = _req(
            f"{base}/v1/messages",
            method="POST",
            headers={"x-api-key": "test-key"},
            body={"model": "ModuQB2-Test", "max_tokens": 16, "messages": [{"role": "user", "content": "Hello!"}], "stream": True},
        )
        asse = raw.decode("utf-8")
        assert rc == 200 and "event: message_start" in asse and "event: content_block_delta" in asse and "event: message_stop" in asse

        # 9b. OpenAI stop string + JSON mode + tool-call parser verification
        rc, raw = _req(
            f"{base}/v1/chat/completions",
            method="POST",
            headers={"Authorization": "Bearer test-key"},
            body={
                "model": "ModuQB2-Test",
                "messages": [{"role": "user", "content": "Hello!"}],
                "stop": ["world"],
                "response_format": {"type": "json_object"},
            },
        )
        jstop = json.loads(raw)
        assert rc == 200 and jstop["choices"][0]["message"]["content"] == "Hello "
        assert jstop["choices"][0]["finish_reason"] == "stop"

        rc, raw = _req(
            f"{base}/v1/messages",
            method="POST",
            headers={"x-api-key": "test-key"},
            body={
                "model": "ModuQB2-Test",
                "max_tokens": 16,
                "messages": [{"role": "user", "content": "Hello!"}],
                "stop_sequences": ["world"],
            },
        )
        jastop = json.loads(raw)
        assert rc == 200 and jastop["content"][0]["text"] == "Hello "
        assert jastop["stop_reason"] == "stop_sequence" and jastop["stop_sequence"] == "world"

        # Tool-call parser (fenced JSON + DeepSeek DSML)
        from moduqb2_server import _parse_tool_calls  # noqa: E402
        c1, tc1 = _parse_tool_calls('Checking...\n```tool_call\n{"name":"get_weather","arguments":{"city":"Seoul"}}\n```')
        assert c1 == "Checking..." and len(tc1) == 1 and tc1[0]["name"] == "get_weather" and tc1[0]["arguments"] == {"city": "Seoul"}
        c2, tc2 = _parse_tool_calls('<｜DSML｜function_calls><｜DSML｜invoke name="calc"><｜DSML｜parameter name="x">42</｜DSML｜parameter></｜DSML｜invoke></｜DSML｜function_calls>')
        assert c2 == "" and len(tc2) == 1 and tc2[0]["name"] == "calc" and tc2[0]["arguments"] == {"x": 42}

        # 10. Multi-tenant B=16 concurrent soak (32 mixed OpenAI + Anthropic SSE/sync requests)
        def _soak_one(idx: int) -> bool:
            if idx % 2 == 0:
                code, resp = _req(
                    f"{base}/v1/chat/completions",
                    method="POST",
                    headers={"Authorization": "Bearer test-key"},
                    body={"model": "ModuQB2-Test", "messages": [{"role": "user", "content": "Hello!"}], "stream": (idx % 4 == 0)},
                )
                return code == 200 and (b"[DONE]" in resp if idx % 4 == 0 else b"Hello world!" in resp)
            code, resp = _req(
                f"{base}/v1/messages",
                method="POST",
                headers={"x-api-key": "test-key"},
                body={"model": "ModuQB2-Test", "max_tokens": 16, "messages": [{"role": "user", "content": "Hello!"}], "stream": (idx % 4 == 1)},
            )
            return code == 200 and (b"message_stop" in resp if idx % 4 == 1 else b"Hello world!" in resp)

        with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
            results = list(pool.map(_soak_one, range(32)))
        assert all(results), f"Some concurrent B=16 requests failed: {sum(results)}/32"

        # 11. /v1/queue/status zero-leak verification
        rc, raw = _req(f"{base}/v1/queue/status", headers={"Authorization": "Bearer test-key"})
        qs = json.loads(raw)
        assert rc == 200 and qs["active_slots"] == 0 and qs["free_slots"] == 16 and qs["waiting_total"] == 0
        assert qs["completed_total"] >= 37 and qs["prefix_hits"] >= 32

        print(
            f"[PASS] ModuQB2 M6 standalone OpenAI/Anthropic server + SmartQueue B=16 soak "
            f"(11/11 endpoints, 32/32 concurrent OK, completed={qs['completed_total']}, "
            f"prefix_hit={qs['prefix_hit_rate']*100:.1f}%, 0 leaked slots)"
        )
    finally:
        srv.shutdown()
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
