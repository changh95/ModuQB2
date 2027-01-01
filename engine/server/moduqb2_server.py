#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""ModuQB2 Standalone OpenAI & Anthropic Compatible HTTP/SSE Server.

Wraps `./build/moduqb2 --serve` with zero third-party Python dependencies
(Python standard library only):
  - GET  /health
  - GET  /v1/models
  - GET  /v1/telemetry            (live Blackhole sysfs temp/power/AICLK via tools/thermal_log.py)
  - POST /v1/chat/completions     (OpenAI chat completions, streaming SSE & non-streaming)
  - POST /v1/messages             (Anthropic messages API, streaming SSE & non-streaming)
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import threading
import time
import uuid
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Iterator, Sequence

TOOLS_DIR = Path(__file__).resolve().parents[2] / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import thermal_log  # noqa: E402
from smart_queue import DASHBOARD_HTML, SmartQueue, collect_5tier_telemetry  # noqa: E402
from tokenizer import BpeDecoder, load_decoder  # noqa: E402


class EngineClient:
    """Thread-safe line-protocol client for `./build/moduqb2 --serve`."""

    def __init__(self, cmd: Sequence[str], *, env: dict[str, str] | None = None) -> None:
        self.cmd = list(cmd)
        self.env = env
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[str] | None = None
        self.max_ctx: int = 65536

    def start(self, ready_timeout_s: float = 900.0) -> None:
        self._proc = subprocess.Popen(
            self.cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=sys.stderr,
            text=True,
            bufsize=1,
            env=self.env,
        )
        assert self._proc.stdout is not None
        t0 = time.monotonic()
        while True:
            line = self._proc.stdout.readline()
            if not line:
                rc = self._proc.poll()
                raise RuntimeError(f"moduqb2 exited before READY (rc={rc})")
            s = line.strip()
            if s.startswith("READY"):
                parts = s.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    self.max_ctx = int(parts[1])
                return
            if time.monotonic() - t0 > ready_timeout_s:
                self.close()
                raise TimeoutError("Timed out waiting for moduqb2 READY")

    def close(self) -> None:
        with self._lock:
            p = self._proc
            self._proc = None
            if p is None:
                return
            try:
                if p.stdin and p.poll() is None:
                    p.stdin.write("QUIT\n")
                    p.stdin.flush()
                p.wait(timeout=5.0)
            except Exception:
                p.terminate()
                try:
                    p.wait(timeout=3.0)
                except Exception:
                    p.kill()

    def generate_stream(
        self,
        prompt_ids: Sequence[int],
        *,
        max_tokens: int = 256,
        temperature: float = 0.0,
        top_p: float = 1.0,
        top_k: int = 0,
        min_p: float = 0.0,
        repetition_penalty: float = 1.0,
        seed: int | None = None,
        stop_ids: Sequence[int] = (),
    ) -> Iterator[tuple[str, Any]]:
        """Yield ('tok', token_id) events followed by ('done', stats_dict)."""
        with self._lock:
            p = self._proc
            if p is None or p.stdin is None or p.stdout is None or p.poll() is not None:
                raise RuntimeError("moduqb2 engine process is not running")

            kv = [
                f"temp={temperature}",
                f"top_p={top_p}",
                f"top_k={top_k}",
                f"min_p={min_p}",
                f"rep={repetition_penalty}",
            ]
            if seed is not None:
                kv.append(f"seed={int(seed)}")
            if stop_ids:
                kv.append("stop=" + ",".join(str(int(s)) for s in stop_ids))

            p.stdin.write(f"GEN {int(max_tokens)} {' '.join(kv)}\n")
            p.stdin.write(" ".join(str(int(i)) for i in prompt_ids) + "\n")
            p.stdin.flush()

            while True:
                line = p.stdout.readline()
                if not line:
                    raise RuntimeError("moduqb2 closed stdout unexpectedly during GEN")
                s = line.strip()
                if s.startswith("TOK "):
                    yield ("tok", int(s.split()[1]))
                elif s.startswith("DONE "):
                    parts = s.split()
                    stats = {
                        "generated": int(parts[1]) if len(parts) > 1 else 0,
                        "prefill_ms": float(parts[2]) if len(parts) > 2 else 0.0,
                        "decode_tps": float(parts[3]) if len(parts) > 3 else 0.0,
                        "reused_tokens": int(parts[4]) if len(parts) > 4 else 0,
                        "finish_reason": parts[5] if len(parts) > 5 else "stop",
                    }
                    yield ("done", stats)
                    return


class ModuQB2HttpServer(ThreadingHTTPServer):
    allow_reuse_address = True

    def __init__(
        self,
        addr: tuple[str, int],
        *,
        engine: Any,
        tokenizer: BpeDecoder,
        model_name: str,
        api_key: str | None = None,
        max_batch_slots: int = 16,
    ) -> None:
        super().__init__(addr, ModuQB2Handler)
        self.engine = engine
        self.tokenizer = tokenizer
        self.model_name = model_name
        self.api_key = api_key
        self.smart_queue = SmartQueue(max_batch_slots=max_batch_slots)


class ModuQB2Handler(BaseHTTPRequestHandler):
    server: ModuQB2HttpServer

    def log_message(self, fmt: str, *args: Any) -> None:
        sys.stderr.write(f"[moduqb2-http] {self.address_string()} - {fmt % args}\n")

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _check_auth(self) -> bool:
        expected = self.server.api_key
        if not expected:
            return True
        auth = self.headers.get("Authorization", "")
        xkey = self.headers.get("x-api-key", "")
        if auth == f"Bearer {expected}" or xkey == expected:
            return True
        self._send_json(HTTPStatus.UNAUTHORIZED, {"error": {"message": "Invalid API key"}})
        return False

    def _read_json_body(self) -> dict[str, Any] | None:
        try:
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length)
            data = json.loads(body.decode("utf-8"))
            if not isinstance(data, dict):
                raise ValueError("JSON body must be an object")
            return data
        except Exception as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": {"message": f"Invalid JSON: {exc}"}})
            return None

    def do_GET(self) -> None:
        path = self.path.split("?", 1)[0]
        if path == "/health":
            self._send_json(
                HTTPStatus.OK,
                {"status": "ok", "engine": "ModuQB2", "model": self.server.model_name, "max_ctx": self.server.engine.max_ctx},
            )
            return
        if path == "/dashboard":
            raw = DASHBOARD_HTML.encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return
        if not self._check_auth():
            return
        if path == "/v1/models":
            self._send_json(
                HTTPStatus.OK,
                {
                    "object": "list",
                    "data": [
                        {
                            "id": self.server.model_name,
                            "object": "model",
                            "created": int(time.time()),
                            "owned_by": "ModuQB2",
                        }
                    ],
                },
            )
            return
        if path == "/v1/telemetry":
            self._send_json(
                HTTPStatus.OK,
                collect_5tier_telemetry(
                    thermal_log.sample(),
                    self.server.smart_queue,
                    model_name=self.server.model_name,
                    max_ctx=self.server.engine.max_ctx,
                ),
            )
            return
        if path == "/v1/queue/status":
            self._send_json(HTTPStatus.OK, self.server.smart_queue.snapshot())
            return
        self._send_json(HTTPStatus.NOT_FOUND, {"error": {"message": f"Unknown path: {path}"}})

    def do_POST(self) -> None:
        if not self._check_auth():
            return
        path = self.path.split("?", 1)[0]
        body = self._read_json_body()
        if body is None:
            return
        if path == "/v1/chat/completions":
            self._handle_openai_chat(body)
            return
        if path == "/v1/messages":
            self._handle_anthropic_messages(body)
            return
        if path == "/v1/prefix/warmup":
            self._handle_prefix_warmup(body)
            return
        self._send_json(HTTPStatus.NOT_FOUND, {"error": {"message": f"Unknown path: {path}"}})

    def _handle_prefix_warmup(self, body: dict[str, Any]) -> None:
        messages = body.get("messages")
        if not isinstance(messages, list) or not messages:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": {"message": "messages must be a non-empty list"}})
            return
        prompt_ids = self.server.tokenizer.format_chat(messages, add_generation_prompt=True, thinking=False)
        req_id = f"warm-{uuid.uuid4().hex[:12]}"
        with self.server.smart_queue.acquire(req_id, prompt_ids, is_warmup=True) as lease:
            stats: dict[str, Any] = {}
            for kind, val in self.server.engine.generate_stream(prompt_ids, max_tokens=1, temperature=0.0):
                if kind == "done":
                    stats = val
            lease.prefill_ms = float(stats.get("prefill_ms", 0.0))
        self._send_json(
            HTTPStatus.OK,
            {
                "status": "warmed",
                "lane": "PREFIX_WARMUP",
                "prompt_tokens": len(prompt_ids),
                "prefix_hash": lease.prefix_hash,
                "timings": stats,
            },
        )

    def _run_generation(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        max_tokens: int,
        temperature: float,
        top_p: float,
        top_k: int,
        min_p: float,
        repetition_penalty: float,
        seed: int | None,
        thinking: bool,
        on_delta: Callable[[str], None] | None,
        lane_hint: str | None = None,
    ) -> tuple[str, int, int, dict[str, Any]]:
        tok = self.server.tokenizer
        prompt_ids = tok.format_chat(messages, add_generation_prompt=True, thinking=thinking)
        emitted_ids: list[int] = []
        prev_text = ""
        stats: dict[str, Any] = {"finish_reason": "stop"}
        req_id = f"req-{uuid.uuid4().hex[:12]}"
        with self.server.smart_queue.acquire(req_id, prompt_ids, lane_hint=lane_hint) as lease:
            for kind, val in self.server.engine.generate_stream(
                prompt_ids,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                min_p=min_p,
                repetition_penalty=repetition_penalty,
                seed=seed,
            ):
                if kind == "tok":
                    emitted_ids.append(int(val))
                    cur_text = tok.decode(emitted_ids, skip_special=True)
                    delta = cur_text[len(prev_text) :]
                    if delta:
                        prev_text = cur_text
                        if on_delta is not None:
                            on_delta(delta)
                elif kind == "done":
                    stats = val
            lease.completed_tokens = len(emitted_ids)
            lease.prefill_ms = float(stats.get("prefill_ms", 0.0))
            lease.decode_tps = float(stats.get("decode_tps", 0.0))
            stats = dict(stats)
            stats["queue_lane"] = lease.lane.name
            stats["slot_id"] = lease.slot_id
            stats["prefix_affinity_hit"] = lease.prefix_hit
        return prev_text, len(prompt_ids), len(emitted_ids), stats

    def _handle_openai_chat(self, body: dict[str, Any]) -> None:
        messages = body.get("messages")
        if not isinstance(messages, list) or not messages:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": {"message": "messages must be a non-empty list"}})
            return
        max_tokens = int(body.get("max_tokens") or body.get("max_completion_tokens") or 512)
        temperature = float(body.get("temperature", 0.0))
        top_p = float(body.get("top_p", 1.0))
        top_k = int(body.get("top_k", 0))
        min_p = float(body.get("min_p", 0.0))
        rep = float(body.get("repetition_penalty", 1.0))
        seed = body.get("seed")
        stream = bool(body.get("stream", False))
        thinking = bool(body.get("enable_thinking", False))
        req_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
        created = int(time.time())
        model = str(body.get("model") or self.server.model_name)

        if not stream:
            try:
                text, n_in, n_out, stats = self._run_generation(
                    messages,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                    min_p=min_p,
                    repetition_penalty=rep,
                    seed=seed,
                    thinking=thinking,
                    on_delta=None,
                )
            except Exception as exc:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": {"message": str(exc)}})
                return
            self._send_json(
                HTTPStatus.OK,
                {
                    "id": req_id,
                    "object": "chat.completion",
                    "created": created,
                    "model": model,
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": text},
                            "finish_reason": stats.get("finish_reason", "stop"),
                        }
                    ],
                    "usage": {"prompt_tokens": n_in, "completion_tokens": n_out, "total_tokens": n_in + n_out},
                    "timings": stats,
                },
            )
            return

        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()

        def write_sse(obj: dict[str, Any]) -> None:
            self.wfile.write(f"data: {json.dumps(obj, ensure_ascii=False)}\n\n".encode("utf-8"))
            self.wfile.flush()

        write_sse(
            {
                "id": req_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
            }
        )
        _, n_in, n_out, stats = self._run_generation(
            messages,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            min_p=min_p,
            repetition_penalty=rep,
            seed=seed,
            thinking=thinking,
            on_delta=lambda d: write_sse(
                {
                    "id": req_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model,
                    "choices": [{"index": 0, "delta": {"content": d}, "finish_reason": None}],
                }
            ),
        )
        write_sse(
            {
                "id": req_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [{"index": 0, "delta": {}, "finish_reason": stats.get("finish_reason", "stop")}],
                "usage": {"prompt_tokens": n_in, "completion_tokens": n_out, "total_tokens": n_in + n_out},
                "timings": stats,
            }
        )
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()

    def _handle_anthropic_messages(self, body: dict[str, Any]) -> None:
        raw_msgs = body.get("messages")
        if not isinstance(raw_msgs, list) or not raw_msgs:
            self._send_json(HTTPStatus.BAD_REQUEST, {"type": "error", "error": {"type": "invalid_request_error", "message": "messages required"}})
            return
        messages: list[dict[str, Any]] = []
        if "system" in body and body["system"]:
            messages.append({"role": "system", "content": str(body["system"])})
        messages.extend(raw_msgs)

        max_tokens = int(body.get("max_tokens", 512))
        temperature = float(body.get("temperature", 0.0))
        top_p = float(body.get("top_p", 1.0))
        top_k = int(body.get("top_k", 0))
        stream = bool(body.get("stream", False))
        thinking = isinstance(body.get("thinking"), dict) and body["thinking"].get("type") == "enabled"
        msg_id = f"msg_{uuid.uuid4().hex[:24]}"
        model = str(body.get("model") or self.server.model_name)

        if not stream:
            try:
                text, n_in, n_out, stats = self._run_generation(
                    messages,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                    min_p=0.0,
                    repetition_penalty=1.0,
                    seed=None,
                    thinking=thinking,
                    on_delta=None,
                )
            except Exception as exc:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"type": "error", "error": {"type": "api_error", "message": str(exc)}})
                return
            stop_reason = "max_tokens" if stats.get("finish_reason") == "length" else "end_turn"
            self._send_json(
                HTTPStatus.OK,
                {
                    "id": msg_id,
                    "type": "message",
                    "role": "assistant",
                    "model": model,
                    "content": [{"type": "text", "text": text}],
                    "stop_reason": stop_reason,
                    "stop_sequence": None,
                    "usage": {"input_tokens": n_in, "output_tokens": n_out},
                },
            )
            return

        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()

        def write_ev(ev: str, obj: dict[str, Any]) -> None:
            self.wfile.write(f"event: {ev}\ndata: {json.dumps(obj, ensure_ascii=False)}\n\n".encode("utf-8"))
            self.wfile.flush()

        write_ev(
            "message_start",
            {
                "type": "message_start",
                "message": {
                    "id": msg_id,
                    "type": "message",
                    "role": "assistant",
                    "model": model,
                    "content": [],
                    "stop_reason": None,
                    "usage": {"input_tokens": 0, "output_tokens": 0},
                },
            },
        )
        write_ev("content_block_start", {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}})
        _, _, n_out, stats = self._run_generation(
            messages,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            min_p=0.0,
            repetition_penalty=1.0,
            seed=None,
            thinking=thinking,
            on_delta=lambda d: write_ev(
                "content_block_delta",
                {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": d}},
            ),
        )
        stop_reason = "max_tokens" if stats.get("finish_reason") == "length" else "end_turn"
        write_ev("content_block_stop", {"type": "content_block_stop", "index": 0})
        write_ev(
            "message_delta",
            {"type": "message_delta", "delta": {"stop_reason": stop_reason, "stop_sequence": None}, "usage": {"output_tokens": n_out}},
        )
        write_ev("message_stop", {"type": "message_stop"})


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="ModuQB2 Standalone OpenAI & Anthropic HTTP/SSE Server")
    ap.add_argument("--host", default="127.0.0.1", help="Bind host (default 127.0.0.1)")
    ap.add_argument("--port", type=int, default=8080, help="Bind port (default 8080)")
    ap.add_argument("--model-name", default="DeepSeek-V4.1-Flash-1214", help="Served model ID")
    ap.add_argument("--tokenizer", required=True, help="Tokenizer directory or JSON path")
    ap.add_argument("--engine", default="./build/moduqb2", help="Path to moduqb2 binary")
    ap.add_argument("--api-key", default=os.environ.get("MODUQB2_API_KEY"), help="Optional Bearer/x-api-key")
    ap.add_argument("engine_args", nargs=argparse.REMAINDER, help="Arguments passed after -- to moduqb2")
    ns = ap.parse_args(argv)

    extra = list(ns.engine_args)
    if extra and extra[0] == "--":
        extra = extra[1:]

    tok = load_decoder(ns.tokenizer)
    env = os.environ.copy()
    env.setdefault("OMP_NUM_THREADS", "8")
    env.setdefault("GOMP_CPU_AFFINITY", "0-7")
    env.setdefault("OMP_WAIT_POLICY", "ACTIVE")
    env.setdefault("GOMP_SPINCOUNT", "300000")

    engine = EngineClient([ns.engine, "--serve", *extra], env=env)
    sys.stderr.write(f"[moduqb2-http] Starting engine: {' '.join(engine.cmd)}\n")
    engine.start()

    srv = ModuQB2HttpServer(
        (ns.host, ns.port),
        engine=engine,
        tokenizer=tok,
        model_name=ns.model_name,
        api_key=ns.api_key,
    )

    def _shutdown(signum: int, _frame: Any) -> None:
        sys.stderr.write(f"[moduqb2-http] Signal {signum} received, shutting down...\n")
        threading.Thread(target=srv.shutdown, daemon=True).start()

    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    sys.stderr.write(
        f"[moduqb2-http] Listening on http://{ns.host}:{ns.port} "
        f"(OpenAI /v1/chat/completions, Anthropic /v1/messages, /v1/telemetry)\n"
    )
    try:
        srv.serve_forever()
    finally:
        srv.server_close()
        engine.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
