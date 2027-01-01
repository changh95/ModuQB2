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
import queue
import signal
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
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


@dataclass
class _CbRequest:
    prompt_ids: list[int]
    max_tokens: int
    temperature: float
    top_p: float
    top_k: int
    min_p: float
    repetition_penalty: float
    seed: int | None
    stop_ids: set[int]
    out_q: "queue.Queue[tuple[str, Any]]" = field(default_factory=queue.Queue)
    slot_id: int = -1
    prefill_pos: int = 0
    last_tok: int = -1
    generated: int = 0
    prefill_ms: float = 0.0
    decode_t0: float = 0.0


def _inject_tools_and_format(
    messages: Sequence[dict[str, Any]],
    *,
    tools: Sequence[dict[str, Any]] | None = None,
    response_format: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Inject compact OpenAI/Anthropic tool schemas and/or JSON-mode schema guidance."""
    extra_parts: list[str] = []
    if tools:
        specs: list[dict[str, Any]] = []
        for t in tools:
            if not isinstance(t, dict):
                continue
            fn = t.get("function") if isinstance(t.get("function"), dict) else t
            specs.append(
                {
                    "name": fn.get("name", ""),
                    "description": fn.get("description", ""),
                    "parameters": fn.get("parameters") or fn.get("input_schema") or {},
                }
            )
        if specs:
            extra_parts.append(
                "You have access to the following tools:\n"
                + json.dumps(specs, ensure_ascii=False, separators=(",", ":"))
                + '\nTo call a tool, respond with a fenced block:\n```tool_call\n{"name":"<tool_name>","arguments":{...}}\n```'
            )
    if isinstance(response_format, dict):
        rf_type = str(response_format.get("type", ""))
        if rf_type == "json_object":
            extra_parts.append("Respond ONLY with a valid JSON object. Do not include any prose outside the JSON.")
        elif rf_type == "json_schema":
            schema = response_format.get("json_schema") or {}
            extra_parts.append(
                "Respond ONLY with valid JSON conforming strictly to this JSON Schema:\n"
                + json.dumps(schema, ensure_ascii=False, separators=(",", ":"))
            )
    out = [dict(m) for m in messages]
    if extra_parts:
        block = "\n\n".join(extra_parts)
        if out and out[0].get("role") == "system":
            out[0]["content"] = (str(out[0].get("content", "")) + "\n\n" + block).strip()
        else:
            out.insert(0, {"role": "system", "content": block})
    return out


def _parse_tool_calls(text: str) -> tuple[str, list[dict[str, Any]]]:
    """Parse tool calls from ```tool_call``` / ```json``` blocks or DSML function_calls tags."""
    import re

    calls: list[dict[str, Any]] = []
    cleaned = text
    # 1. Fenced ```tool_call ...``` or ```json {"name":..., "arguments":...}```
    pat_fence = re.compile(r"```(?:tool_call|json)\s*(\{.*?\})\s*```", re.DOTALL)
    for m in pat_fence.finditer(text):
        try:
            obj = json.loads(m.group(1))
        except Exception:
            continue
        if isinstance(obj, dict) and isinstance(obj.get("name"), str):
            args = obj.get("arguments", obj.get("input", {}))
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except Exception:
                    args = {}
            calls.append(
                {
                    "id": f"call_{uuid.uuid4().hex[:16]}",
                    "name": obj["name"],
                    "arguments": args if isinstance(args, dict) else {},
                }
            )
    if calls:
        cleaned = pat_fence.sub("", text).strip()
        return cleaned, calls

    # 2. DeepSeek DSML style: <｜DSML｜invoke name="foo"><｜DSML｜parameter name="k">v</｜DSML｜parameter></｜DSML｜invoke>
    pat_inv = re.compile(r'<[|｜]DSML[|｜]invoke\s+name="([^"]+)"[^>]*>(.*?)</[|｜]DSML[|｜]invoke>', re.DOTALL)
    pat_prm = re.compile(r'<[|｜]DSML[|｜]parameter\s+name="([^"]+)"[^>]*>(.*?)</[|｜]DSML[|｜]parameter>', re.DOTALL)
    for im in pat_inv.finditer(text):
        args_d: dict[str, Any] = {}
        for pm in pat_prm.finditer(im.group(2)):
            raw_v = pm.group(2).strip()
            try:
                args_d[pm.group(1)] = json.loads(raw_v)
            except Exception:
                args_d[pm.group(1)] = raw_v
        calls.append({"id": f"call_{uuid.uuid4().hex[:16]}", "name": im.group(1), "arguments": args_d})
    if calls:
        cleaned = re.sub(r"<[|｜]DSML[|｜]function_calls>.*?</[|｜]DSML[|｜]function_calls>", "", text, flags=re.DOTALL).strip()
        return cleaned, calls

    return text, []


class EngineClient:
    """Thread-safe continuous-batching (B=1..16) & line-protocol client for `./build/moduqb2 --serve`."""

    def __init__(
        self,
        cmd: Sequence[str],
        *,
        env: dict[str, str] | None = None,
        continuous_batch: bool = True,
        max_batch_slots: int = 16,
        prefill_chunk: int = 512,
        eos_token_id: int = 1,
    ) -> None:
        self.cmd = list(cmd)
        self.env = env
        self.continuous_batch = continuous_batch
        self.max_batch_slots = max(1, min(16, int(max_batch_slots)))
        self.prefill_chunk = max(16, int(prefill_chunk))
        self.eos_token_id = int(eos_token_id)
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[str] | None = None
        self.max_ctx: int = 65536
        # True iteration-level continuous batching state
        self._cb_mu = threading.Lock()
        self._cb_cv = threading.Condition(self._cb_mu)
        self._pending: list[_CbRequest] = []
        self._cb_stop = False
        self._cb_thread: threading.Thread | None = None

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
                if self.continuous_batch:
                    self._cb_stop = False
                    self._cb_thread = threading.Thread(target=self._cb_worker, name="moduqb2-cb", daemon=True)
                    self._cb_thread.start()
                return
            if time.monotonic() - t0 > ready_timeout_s:
                self.close()
                raise TimeoutError("Timed out waiting for moduqb2 READY")

    def close(self) -> None:
        with self._cb_mu:
            self._cb_stop = True
            self._cb_cv.notify_all()
        if self._cb_thread is not None:
            self._cb_thread.join(timeout=5.0)
            self._cb_thread = None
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

    def _send_cmd(self, cmd: str, extra_line: str | None = None) -> str:
        p = self._proc
        if p is None or p.stdin is None or p.stdout is None or p.poll() is not None:
            raise RuntimeError("moduqb2 engine process is not running")
        p.stdin.write(cmd + "\n")
        if extra_line is not None:
            p.stdin.write(extra_line + "\n")
        p.stdin.flush()
        line = p.stdout.readline()
        if not line:
            raise RuntimeError(f"moduqb2 closed stdout during {cmd.split()[0]}")
        return line.strip()

    def _finish_cb_req(self, req: _CbRequest, free_slots: list[int], finish_reason: str) -> None:
        if req.slot_id >= 0:
            try:
                self._send_cmd(f"SLOT_FREE {req.slot_id}")
            except Exception:
                pass
            free_slots.append(req.slot_id)
            req.slot_id = -1
        dec_ms = (time.monotonic() - req.decode_t0) * 1000.0 if req.decode_t0 > 0.0 else 0.0
        dec_toks = max(0, req.generated - 1)
        dec_tps = (1000.0 * dec_toks / dec_ms) if (dec_ms > 0.0 and dec_toks > 0) else 0.0
        req.out_q.put(
            (
                "done",
                {
                    "generated": req.generated,
                    "prefill_ms": round(req.prefill_ms, 1),
                    "decode_tps": round(dec_tps, 1),
                    "reused_tokens": 0,
                    "finish_reason": finish_reason,
                },
            )
        )

    def _cb_worker(self) -> None:
        """True iteration-level continuous batching loop (B=1..16 + chunked prefill interleaving)."""
        free_slots = list(range(self.max_batch_slots))
        prefilling: list[_CbRequest] = []
        decoding: list[_CbRequest] = []
        while True:
            with self._cb_mu:
                while not self._cb_stop and not self._pending and not prefilling and not decoding:
                    self._cb_cv.wait(timeout=0.5)
                if self._cb_stop:
                    return
                while self._pending and free_slots:
                    req = self._pending.pop(0)
                    req.slot_id = free_slots.pop(0)
                    prefilling.append(req)

            # Open newly admitted slots
            for req in list(prefilling):
                if req.prefill_pos == 0:
                    try:
                        resp = self._send_cmd(f"SLOT_OPEN {req.slot_id}")
                        if not resp.startswith("OK"):
                            raise RuntimeError(f"SLOT_OPEN failed: {resp}")
                    except Exception as exc:
                        prefilling.remove(req)
                        free_slots.append(req.slot_id)
                        req.slot_id = -1
                        req.out_q.put(("err", exc))

            # 1. Chunked prefill interleaving: process 1 chunk (<= prefill_chunk) per iteration so decode stays responsive
            if prefilling:
                req = prefilling[0]
                n_tot = len(req.prompt_ids)
                ch = min(self.prefill_chunk, n_tot - req.prefill_pos)
                is_last = 1 if (req.prefill_pos + ch >= n_tot) else 0
                kv = [f"temp={req.temperature}", f"top_p={req.top_p}", f"top_k={req.top_k}", f"min_p={req.min_p}"]
                if req.seed is not None:
                    kv.append(f"seed={req.seed}")
                t0 = time.monotonic()
                try:
                    resp = self._send_cmd(
                        f"SLOT_PREFILL {req.slot_id} {req.prefill_pos} {ch} {is_last} {' '.join(kv)}",
                        " ".join(str(x) for x in req.prompt_ids),
                    )
                except Exception as exc:
                    prefilling.pop(0)
                    req.out_q.put(("err", exc))
                    continue
                req.prefill_ms += (time.monotonic() - t0) * 1000.0
                req.prefill_pos += ch
                if is_last:
                    prefilling.pop(0)
                    parts = resp.split()
                    first_tok = int(parts[2]) if len(parts) >= 3 else -1
                    req.decode_t0 = time.monotonic()
                    if first_tok < 0 or first_tok in req.stop_ids or first_tok == self.eos_token_id:
                        self._finish_cb_req(req, free_slots, "stop")
                    else:
                        req.generated = 1
                        req.last_tok = first_tok
                        req.out_q.put(("tok", first_tok))
                        if req.generated >= req.max_tokens:
                            self._finish_cb_req(req, free_slots, "length")
                        else:
                            decoding.append(req)

            # 2. Multi-sequence lock-step decode across ALL active decoding slots (B=1..32, per-slot independent sampling!)
            if decoding:
                B = len(decoding)
                tuples = " ".join(
                    f"{r.slot_id} {r.last_tok} {r.temperature} {r.top_p} {r.top_k} {r.min_p} "
                    f"{r.repetition_penalty} {int(r.seed) if r.seed is not None else 0}"
                    for r in decoding
                )
                try:
                    resp = self._send_cmd(f"BATCH_STEP_P {B} {tuples}")
                except Exception as exc:
                    for r in decoding:
                        r.out_q.put(("err", exc))
                    decoding.clear()
                    continue
                parts = resp.split()
                if not parts or parts[0] != "BTOK" or len(parts) < B + 1:
                    err = RuntimeError(f"Unexpected BATCH_STEP reply: {resp}")
                    for r in decoding:
                        r.out_q.put(("err", err))
                    decoding.clear()
                    continue
                next_decoding: list[_CbRequest] = []
                for idx, r in enumerate(decoding):
                    nt = int(parts[idx + 1])
                    if nt in r.stop_ids or nt == self.eos_token_id:
                        self._finish_cb_req(r, free_slots, "stop")
                        continue
                    r.generated += 1
                    r.last_tok = nt
                    r.out_q.put(("tok", nt))
                    if r.generated >= r.max_tokens:
                        self._finish_cb_req(r, free_slots, "length")
                    else:
                        next_decoding.append(r)
                decoding = next_decoding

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
        if self.continuous_batch and self._cb_thread is not None:
            req = _CbRequest(
                prompt_ids=[int(x) for x in prompt_ids],
                max_tokens=max(1, int(max_tokens)),
                temperature=float(temperature),
                top_p=float(top_p),
                top_k=int(top_k),
                min_p=float(min_p),
                repetition_penalty=float(repetition_penalty),
                seed=seed,
                stop_ids={int(x) for x in stop_ids},
            )
            with self._cb_mu:
                self._pending.append(req)
                self._cb_cv.notify_all()
            while True:
                kind, val = req.out_q.get()
                if kind == "err":
                    raise val
                yield (kind, val)
                if kind == "done":
                    return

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
    request_queue_size = 64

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
        stop_strings: Sequence[str] = (),
        tools: Sequence[dict[str, Any]] | None = None,
        response_format: dict[str, Any] | None = None,
    ) -> tuple[str, int, int, dict[str, Any]]:
        tok = self.server.tokenizer
        eff_messages = _inject_tools_and_format(messages, tools=tools, response_format=response_format)
        prompt_ids = tok.format_chat(eff_messages, add_generation_prompt=True, thinking=thinking)
        emitted_ids: list[int] = []
        stops = [s for s in stop_strings if isinstance(s, str) and s]
        holdback = max((len(s) - 1 for s in stops), default=0)
        flushed_len = 0
        final_text = ""
        matched_stop: str | None = None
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
                    if matched_stop is not None:
                        continue
                    emitted_ids.append(int(val))
                    cur_text = tok.decode(emitted_ids, skip_special=True)
                    hit_pos = -1
                    hit_s: str | None = None
                    for ss in stops:
                        idx = cur_text.find(ss)
                        if idx >= 0 and (hit_pos < 0 or idx < hit_pos):
                            hit_pos = idx
                            hit_s = ss
                    if hit_pos >= 0:
                        final_text = cur_text[:hit_pos]
                        matched_stop = hit_s
                        if on_delta is not None and len(final_text) > flushed_len:
                            on_delta(final_text[flushed_len:])
                            flushed_len = len(final_text)
                        break
                    final_text = cur_text
                    safe_end = max(flushed_len, len(cur_text) - holdback)
                    if on_delta is not None and safe_end > flushed_len:
                        on_delta(cur_text[flushed_len:safe_end])
                        flushed_len = safe_end
                elif kind == "done":
                    stats = val
            if matched_stop is None and on_delta is not None and len(final_text) > flushed_len:
                on_delta(final_text[flushed_len:])
                flushed_len = len(final_text)
            lease.completed_tokens = len(emitted_ids)
            lease.prefill_ms = float(stats.get("prefill_ms", 0.0))
            lease.decode_tps = float(stats.get("decode_tps", 0.0))
            stats = dict(stats)
            if matched_stop is not None:
                stats["finish_reason"] = "stop"
                stats["matched_stop"] = matched_stop
            stats["queue_lane"] = lease.lane.name
            stats["slot_id"] = lease.slot_id
            stats["prefix_affinity_hit"] = lease.prefix_hit
        return final_text, len(prompt_ids), len(emitted_ids), stats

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
        raw_stop = body.get("stop")
        stop_strings = [raw_stop] if isinstance(raw_stop, str) else (list(raw_stop) if isinstance(raw_stop, list) else [])
        tools = body.get("tools") if isinstance(body.get("tools"), list) else None
        response_format = body.get("response_format") if isinstance(body.get("response_format"), dict) else None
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
                    stop_strings=stop_strings,
                    tools=tools,
                    response_format=response_format,
                )
            except Exception as exc:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": {"message": str(exc)}})
                return
            cleaned, parsed_calls = _parse_tool_calls(text) if tools else (text, [])
            msg_obj: dict[str, Any] = {"role": "assistant", "content": cleaned if cleaned or not parsed_calls else None}
            finish_reason = stats.get("finish_reason", "stop")
            if parsed_calls:
                msg_obj["tool_calls"] = [
                    {
                        "id": tc["id"],
                        "type": "function",
                        "function": {"name": tc["name"], "arguments": json.dumps(tc["arguments"], ensure_ascii=False)},
                    }
                    for tc in parsed_calls
                ]
                finish_reason = "tool_calls"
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
                            "message": msg_obj,
                            "finish_reason": finish_reason,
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
        full_text, n_in, n_out, stats = self._run_generation(
            messages,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            min_p=min_p,
            repetition_penalty=rep,
            seed=seed,
            thinking=thinking,
            stop_strings=stop_strings,
            tools=tools,
            response_format=response_format,
            on_delta=None if tools else (
                lambda d: write_sse(
                    {
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model,
                        "choices": [{"index": 0, "delta": {"content": d}, "finish_reason": None}],
                    }
                )
            ),
        )
        finish_reason = stats.get("finish_reason", "stop")
        if tools:
            cleaned, parsed_calls = _parse_tool_calls(full_text)
            if cleaned:
                write_sse(
                    {
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model,
                        "choices": [{"index": 0, "delta": {"content": cleaned}, "finish_reason": None}],
                    }
                )
            if parsed_calls:
                finish_reason = "tool_calls"
                for idx, tc in enumerate(parsed_calls):
                    write_sse(
                        {
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model,
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {
                                        "tool_calls": [
                                            {
                                                "index": idx,
                                                "id": tc["id"],
                                                "type": "function",
                                                "function": {
                                                    "name": tc["name"],
                                                    "arguments": json.dumps(tc["arguments"], ensure_ascii=False),
                                                },
                                            }
                                        ]
                                    },
                                    "finish_reason": None,
                                }
                            ],
                        }
                    )
        write_sse(
            {
                "id": req_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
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
        stop_strings = list(body.get("stop_sequences")) if isinstance(body.get("stop_sequences"), list) else []
        tools = body.get("tools") if isinstance(body.get("tools"), list) else None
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
                    stop_strings=stop_strings,
                    tools=tools,
                )
            except Exception as exc:
                self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"type": "error", "error": {"type": "api_error", "message": str(exc)}})
                return
            cleaned, parsed_calls = _parse_tool_calls(text) if tools else (text, [])
            content_blocks: list[dict[str, Any]] = []
            if cleaned or not parsed_calls:
                content_blocks.append({"type": "text", "text": cleaned})
            for tc in parsed_calls:
                content_blocks.append({"type": "tool_use", "id": tc["id"], "name": tc["name"], "input": tc["arguments"]})
            matched_stop = stats.get("matched_stop")
            if parsed_calls:
                stop_reason = "tool_use"
            elif matched_stop is not None:
                stop_reason = "stop_sequence"
            elif stats.get("finish_reason") == "length":
                stop_reason = "max_tokens"
            else:
                stop_reason = "end_turn"
            self._send_json(
                HTTPStatus.OK,
                {
                    "id": msg_id,
                    "type": "message",
                    "role": "assistant",
                    "model": model,
                    "content": content_blocks,
                    "stop_reason": stop_reason,
                    "stop_sequence": matched_stop,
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
        if not tools:
            write_ev("content_block_start", {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}})
        full_text, _, n_out, stats = self._run_generation(
            messages,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            min_p=0.0,
            repetition_penalty=1.0,
            seed=None,
            thinking=thinking,
            stop_strings=stop_strings,
            tools=tools,
            on_delta=None if tools else (
                lambda d: write_ev(
                    "content_block_delta",
                    {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": d}},
                )
            ),
        )
        matched_stop = stats.get("matched_stop")
        parsed_calls: list[dict[str, Any]] = []
        if tools:
            cleaned, parsed_calls = _parse_tool_calls(full_text)
            blk_idx = 0
            if cleaned or not parsed_calls:
                write_ev("content_block_start", {"type": "content_block_start", "index": blk_idx, "content_block": {"type": "text", "text": ""}})
                if cleaned:
                    write_ev("content_block_delta", {"type": "content_block_delta", "index": blk_idx, "delta": {"type": "text_delta", "text": cleaned}})
                write_ev("content_block_stop", {"type": "content_block_stop", "index": blk_idx})
                blk_idx += 1
            for tc in parsed_calls:
                write_ev(
                    "content_block_start",
                    {"type": "content_block_start", "index": blk_idx, "content_block": {"type": "tool_use", "id": tc["id"], "name": tc["name"], "input": {}}},
                )
                write_ev(
                    "content_block_delta",
                    {
                        "type": "content_block_delta",
                        "index": blk_idx,
                        "delta": {"type": "input_json_delta", "partial_json": json.dumps(tc["arguments"], ensure_ascii=False)},
                    },
                )
                write_ev("content_block_stop", {"type": "content_block_stop", "index": blk_idx})
                blk_idx += 1
        else:
            write_ev("content_block_stop", {"type": "content_block_stop", "index": 0})
        if parsed_calls:
            stop_reason = "tool_use"
        elif matched_stop is not None:
            stop_reason = "stop_sequence"
        elif stats.get("finish_reason") == "length":
            stop_reason = "max_tokens"
        else:
            stop_reason = "end_turn"
        write_ev(
            "message_delta",
            {"type": "message_delta", "delta": {"stop_reason": stop_reason, "stop_sequence": matched_stop}, "usage": {"output_tokens": n_out}},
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
