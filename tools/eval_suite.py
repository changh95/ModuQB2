#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""ModuQB2 evaluation suite: deterministic prompt generators and graders.

Zero third-party dependencies (Python standard library + `tools/tokenizer.py`).

Subcommands:
  gen-niah        Generate deterministic Needle-in-a-Haystack JSONL prompts
                  (4K/16K/32K/64K/128K+ tokens) with DS4.1 / Inkling2 /
                  NemoChonk / Hy4.1 chat templates.
  gen-humaneval10 Generate 10 self-contained Python coding tasks with embedded
                  hidden unit tests for automated sandbox pass@1 grading.
  grade-gsm8k     Upgraded GSM8K grader reporting both strict `####` accuracy
                  and semantic numeric accuracy + avg/peak decode tok/s.
  grade-niah      Verify exact needle retrieval + prefill/decode tok/s.
  grade-humaneval Extract Python code and execute against unit tests in an
                  isolated subprocess sandbox (5s timeout) + avg/peak tok/s.
"""
from __future__ import annotations

import argparse
import ast
import base64
import json
import os
import random
import re
import subprocess
import sys
import tempfile
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tokenizer import BpeDecoder, load_decoder  # noqa: E402

SUPPORTED_ARCHS = ("ds41", "inkling2", "nemochonk", "hy41")

# All template-level special tokens recognized across supported architectures.
ARCH_SPECIAL_TOKENS: tuple[str, ...] = (
    "<｜begin▁of▁sentence｜>",
    "<｜end▁of▁sentence｜>",
    "<｜System｜>",
    "<｜User｜>",
    "<｜Assistant｜>",
    "<think>",
    "</think>",
    "<|begin_of_text|>",
    "<|endoftext|>",
    "<|message_system|>",
    "<|message_user|>",
    "<|message_model|>",
    "<|content_text|>",
    "<|content_thinking|>",
    "<|end_message|>",
    "<|content_model_end_sampling|>",
    "<s>",
    "</s>",
    "[INST]",
    "[/INST]",
    "[SYSTEM_PROMPT]",
    "[/SYSTEM_PROMPT]",
    "[THINK]",
    "[/THINK]",
    "<｜hy_start:opensource｜>",
    "<｜hy_middle:opensource｜>",
    "<｜hy_end:opensource｜>",
    "<｜reasoning_mode:opensource｜>",
    "<think:opensource>",
    "</think:opensource>",
)


# ---------------------------------------------------------------------------
# Tokenizer wrapper (BpeDecoder + Mistral Tekken JSON fallback)
# ---------------------------------------------------------------------------


class TekkenTokenizer:
    """Zero-dependency Mistral Tekken (tiktoken-style) tokenizer loader."""

    def __init__(self, data: Mapping[str, Any]) -> None:
        cfg = data.get("config") or {}
        self.num_special: int = int(cfg.get("default_num_special_tokens", 1000))
        self.special_id_to_str: dict[int, str] = {}
        self.token_to_id: dict[str, int] = {}
        self.special_ids: set[int] = set()

        for sp in data.get("special_tokens") or []:
            rank = int(sp["rank"])
            tstr = str(sp["token_str"])
            self.special_id_to_str[rank] = tstr
            self.token_to_id[tstr] = rank
            self.special_ids.add(rank)

        raw_vocab = data.get("vocab") or []
        self.vocab_bytes: list[bytes] = [b""] * len(raw_vocab)
        self.bytes_to_rank: dict[bytes, int] = {}
        for entry in raw_vocab:
            rank = int(entry["rank"])
            raw_b = base64.b64decode(entry["token_bytes"])
            if rank < len(self.vocab_bytes):
                self.vocab_bytes[rank] = raw_b
            self.bytes_to_rank[raw_b] = rank
            tstr = entry.get("token_str")
            if isinstance(tstr, str) and tstr not in self.token_to_id:
                self.token_to_id[tstr] = self.num_special + rank

        self._bpe_cache: dict[bytes, list[int]] = {}
        self._special_tokens_sorted: list[str] = sorted(
            self.special_id_to_str.values(), key=len, reverse=True
        )

    @property
    def vocab_size(self) -> int:
        return self.num_special + len(self.vocab_bytes)

    def _bpe_bytes(self, chunk: bytes) -> list[int]:
        cached = self._bpe_cache.get(chunk)
        if cached is not None:
            return cached
        if not chunk:
            return []
        b2r = self.bytes_to_rank
        ns = self.num_special
        if chunk in b2r:
            res = [ns + b2r[chunk]]
            if len(self._bpe_cache) < 65536:
                self._bpe_cache[chunk] = res
            return res
        parts = [bytes([b]) for b in chunk]
        while len(parts) > 1:
            best_rank = 1 << 60
            best_idx = -1
            for i in range(len(parts) - 1):
                r = b2r.get(parts[i] + parts[i + 1])
                if r is not None and r < best_rank:
                    best_rank = r
                    best_idx = i
            if best_idx < 0:
                break
            merged = parts[best_idx] + parts[best_idx + 1]
            parts[best_idx : best_idx + 2] = [merged]
        res = [ns + b2r[p] for p in parts if p in b2r]
        if len(self._bpe_cache) < 65536:
            self._bpe_cache[chunk] = res
        return res

    def _encode_plain(self, text: str) -> list[int]:
        if not text:
            return []
        ids: list[int] = []
        # Lightweight whitespace/word/digit pre-tokenizer matching GPT-2/Tekken splits.
        for tok in re.findall(r" ?[A-Za-z]+| ?\d{1,3}|[\r\n]+|[ \t]+|[^A-Za-z0-9\s]|.", text, re.DOTALL):
            ids.extend(self._bpe_bytes(tok.encode("utf-8")))
        return ids

    def encode(self, text: str, *, add_bos: bool = False) -> list[int]:
        out: list[int] = []
        if add_bos and "<s>" in self.token_to_id:
            out.append(self.token_to_id["<s>"])
        if not text:
            return out
        return out + encode_with_specials(self, text)

    def decode(self, ids: Iterable[int], skip_special: bool = False) -> str:
        out: list[str] = []
        buf = bytearray()

        def flush() -> None:
            if buf:
                out.append(buf.decode("utf-8", errors="replace"))
                buf.clear()

        ns = self.num_special
        n_v = len(self.vocab_bytes)
        for raw_id in ids:
            tid = int(raw_id)
            if tid < 0:
                continue
            if tid < ns:
                flush()
                if not skip_special and tid in self.special_id_to_str:
                    out.append(self.special_id_to_str[tid])
            else:
                vidx = tid - ns
                if vidx < n_v:
                    buf.extend(self.vocab_bytes[vidx])
        flush()
        return "".join(out)


TokenizerLike = BpeDecoder | TekkenTokenizer


def load_tokenizer(path: str | Path) -> TokenizerLike:
    """Load a tokenizer from a BPE directory/JSON or Mistral `tekken.json`."""
    p = Path(path)
    if p.is_file() and p.name == "tekken.json":
        return TekkenTokenizer(json.loads(p.read_text(encoding="utf-8")))
    if p.is_dir():
        tekken_path = p / "tekken.json"
        has_bpe = (p / "vocab.json").is_file() or (p / "tokenizer.json").is_file()
        if tekken_path.is_file() and not has_bpe:
            return TekkenTokenizer(json.loads(tekken_path.read_text(encoding="utf-8")))
    return load_decoder(p)


def _collect_special_tokens(tok: TokenizerLike) -> list[str]:
    """Return sorted special tokens (longest first), including bracketed forms."""
    found: set[str] = set()
    t2i = tok.token_to_id
    for sp in ARCH_SPECIAL_TOKENS:
        if sp in t2i:
            found.add(sp)
    if isinstance(tok, BpeDecoder):
        for sid in tok.literal_ids:
            if 0 <= sid < len(tok.id_to_token):
                piece = tok.id_to_token[sid]
                if piece and (
                    (piece.startswith("<") and piece.endswith(">"))
                    or (piece.startswith("[") and piece.endswith("]"))
                ):
                    found.add(piece)
    else:
        for sp in tok.special_id_to_str.values():
            if sp:
                found.add(sp)
    return sorted(found, key=len, reverse=True)


def encode_plain(tok: TokenizerLike, text: str) -> list[int]:
    """Encode plain body text without scanning for special control delimiters."""
    if not text:
        return []
    return tok._encode_plain(text)


def encode_with_specials(tok: TokenizerLike, text: str) -> list[int]:
    """Encode text while matching both `<...>` and `[...]` special tokens literally."""
    if not text:
        return []
    specials = _collect_special_tokens(tok)
    if not specials:
        return encode_plain(tok, text)
    pattern = re.compile("|".join(re.escape(s) for s in specials))
    t2i = tok.token_to_id
    out: list[int] = []
    pos = 0
    for m in pattern.finditer(text):
        if m.start() > pos:
            out.extend(encode_plain(tok, text[pos : m.start()]))
        out.append(t2i[m.group(0)])
        pos = m.end()
    if pos < len(text):
        out.extend(encode_plain(tok, text[pos:]))
    return out


# ---------------------------------------------------------------------------
# Chat Templates: DS4.1 / Inkling2 / NemoChonk / Hy4.1
# ---------------------------------------------------------------------------


def build_chat_wrapper(
    arch: str,
    *,
    system: str = "",
    thinking: bool = False,
) -> tuple[str, str]:
    """Return `(prefix, suffix)` strings wrapping a single user message for `arch`."""
    arch_l = arch.strip().lower()
    if arch_l == "ds41":
        prefix = "<｜begin▁of▁sentence｜>"
        if system:
            prefix += f"<｜System｜>{system}"
        prefix += "<｜User｜>"
        suffix = "<｜Assistant｜>" + ("<think>" if thinking else "</think>")
        return prefix, suffix

    if arch_l == "inkling2":
        effort = "0.9" if thinking else "0"
        prefix = f"<|message_system|><|content_text|>Thinking effort level: {effort}<|end_message|>"
        if system:
            prefix += f"<|message_system|><|content_text|>{system}<|end_message|>"
        prefix += "<|message_user|><|content_text|>"
        suffix = "<|end_message|><|message_model|>" + (
            "<|content_thinking|>" if thinking else "<|content_text|>"
        )
        return prefix, suffix

    if arch_l == "nemochonk":
        prefix = "<s>"
        if system:
            prefix += f"[SYSTEM_PROMPT]{system}[/SYSTEM_PROMPT]"
        prefix += "[INST]"
        suffix = "[/INST]" + ("[THINK]" if thinking else "")
        return prefix, suffix

    if arch_l == "hy41":
        effort = "high" if thinking else "no_think"
        prefix = (
            "<｜hy_start:opensource｜>system<｜hy_middle:opensource｜>"
            f"{system}"
            f"<｜reasoning_mode:opensource｜>reasoning_effort:{effort}"
            "<｜hy_end:opensource｜>"
            "<｜hy_start:opensource｜>user<｜hy_middle:opensource｜>"
        )
        suffix = (
            "<｜hy_end:opensource｜>"
            "<｜hy_start:opensource｜>assistant<｜hy_middle:opensource｜>"
            "<think:opensource>"
            + ("" if thinking else "</think:opensource>")
        )
        return prefix, suffix

    raise ValueError(f"Unsupported architecture '{arch}'. Expected one of: {', '.join(SUPPORTED_ARCHS)}")


def format_chat_prompt(
    tok: TokenizerLike,
    user_text: str,
    *,
    arch: str = "ds41",
    system: str = "",
    thinking: bool = False,
) -> tuple[str, list[int]]:
    """Format a user prompt with `arch`'s chat template and encode to token IDs."""
    prefix, suffix = build_chat_wrapper(arch, system=system, thinking=thinking)
    full_text = prefix + user_text + suffix
    ids = (
        encode_with_specials(tok, prefix)
        + encode_plain(tok, user_text)
        + encode_with_specials(tok, suffix)
    )
    return full_text, ids


# ---------------------------------------------------------------------------
# Subcommand 1: gen-niah (Deterministic Long-Context Needle-in-a-Haystack)
# ---------------------------------------------------------------------------

_DOMAINS: tuple[str, ...] = (
    "GDDR6 memory controller",
    "PCIe Gen5 root complex",
    "NoC wormhole router mesh",
    "RISC-V vector execution lane",
    "NVMe ZNS flash translation layer",
    "RoCEv2 congestion notification loop",
    "L2 cache coherency directory",
    "block floating-point quantizer",
    "sparse attention top-k indexer",
    "thermal PID governor daemon",
    "QSFP-DD optical transceiver lane",
    "BMC telemetry ring buffer",
    "io_uring submission ring",
    "eBPF XDP ingress classifier",
    "MVCC B-tree compaction worker",
    "Raft snapshot replication stream",
    "ELF dynamic relocation loader",
    "NUMA page migration scheduler",
    "SIMD dot-product microkernel",
    "DMA scatter-gather descriptor ring",
    "clock-domain crossing FIFO",
    "ECC syndrome scrubber",
    "HBM refresh bank arbiter",
    "AXI4-Lite control register bridge",
    "Ethernet MAC pause-frame handler",
    "RDMA completion queue poller",
    "Linux hugepage allocator",
    "KV-cache paged block manager",
    "speculative tree verifier",
    "prefix-cache Merkle index",
)

_OPERATIONS: tuple[str, ...] = (
    "coalesced 64-byte burst transfers across bank groups",
    "rebalanced credit-based flow control across virtual channels",
    "recalibrated exponent block scales during sustained load",
    "drained outstanding writeback buffers prior to epoch flip",
    "migrated cold allocation slabs to secondary DDR5 channels",
    "masked transient CRC spikes along the eastern ring link",
    "trimmed tail latency by prefetching descriptor tables",
    "validated stack canaries after firmware image handoff",
    "throttled background scrubbing while active decode slots ran",
    "partitioned scratchpad SRAM into double-buffered tile banks",
    "compacted fragmented slot tables under continuous batching",
    "replayed checkpoint metadata after power-rail brownout",
    "aligned DMA scatter lists to 4 KiB page boundaries",
    "rotated diagnostic counters into persistent NVMe telemetry",
    "verified deterministic parity against single-stream baselines",
    "amortized barrier synchronization across four worker lanes",
)

_OBSERVATIONS: tuple[str, ...] = (
    "Steady-state jitter stayed below the qualification threshold throughout the burn-in window.",
    "No uncorrectable ECC events or watchdog timeouts occurred across all monitored lanes.",
    "Queue depth oscillated predictably with chunk size and converged within three epochs.",
    "Power telemetry tracked clock frequency linearly with ample headroom below the thermal ceiling.",
    "Cross-socket bandwidth utilization peaked during batched prefills and settled during decode.",
    "Profiler traces confirmed zero heap allocations inside the inner dispatch loop.",
    "Link retraining counters remained flat after cable seating verification completed.",
    "Replay logs matched golden checksums bit-for-bit across repeated deterministic runs.",
    "Memory footprint held constant over thirty thousand iterations with no slab leakage.",
    "Backpressure signals cleared within two microseconds once downstream consumers drained.",
    "Cache hit ratios improved noticeably after aligning hot structs to sixty-four bytes.",
    "Firmware assertions passed static audit checks for stack depth and MMIO fencing.",
)

_ACTIONS: tuple[str, ...] = (
    "Keep the current watermark values pinned until the next silicon stepping arrives.",
    "Schedule an extended overnight soak test with mixed short and long context windows.",
    "Archive the calibration histogram alongside the build manifest for regression tracking.",
    "Propagate the updated stride constants to the host driver header before release.",
    "Monitor bank conflict counters during concurrent multi-tenant workloads.",
    "Retain the fallback polling path for hosts running older kernel revisions.",
    "Cross-check PCIe BAR mappings after cold reboot to verify deterministic enumeration.",
    "Include the latency percentiles in the weekly hardware readiness digest.",
    "Pin worker affinity masks to physical cores to avoid SMT cache thrashing.",
    "Enable hardware performance counter sampling at one-second granularity during sweeps.",
)

_SITES: tuple[str, ...] = (
    "rack-01", "rack-02", "rack-03", "rack-04", "rack-05", "rack-06",
    "pod-east", "pod-west", "bay-alpha", "bay-beta", "lab-north", "lab-south",
)


def parse_token_length(spec: str | int) -> int:
    """Parse integer or K/M-suffixed length (e.g. '4K' -> 4096, '128k' -> 131072)."""
    if isinstance(spec, int):
        if spec <= 0:
            raise ValueError(f"Token length must be positive, got {spec}")
        return spec
    s = str(spec).strip().upper()
    mult = 1
    if s.endswith("K"):
        mult = 1024
        s = s[:-1]
    elif s.endswith("M"):
        mult = 1024 * 1024
        s = s[:-1]
    val = int(float(s) * mult) if "." in s else int(s) * mult
    if val <= 0:
        raise ValueError(f"Token length must be positive, got {spec!r}")
    return val


def _make_filler_paragraph(index: int, rng: random.Random, *, avoid: str = "") -> str:
    """Generate a deterministic, non-repetitive technical engineering paragraph."""
    for attempt in range(8):
        dom1 = _DOMAINS[(index * 7 + rng.randrange(len(_DOMAINS))) % len(_DOMAINS)]
        dom2 = _DOMAINS[(index * 13 + rng.randrange(len(_DOMAINS)) + 1) % len(_DOMAINS)]
        op = _OPERATIONS[(index * 5 + rng.randrange(len(_OPERATIONS))) % len(_OPERATIONS)]
        obs = _OBSERVATIONS[(index * 3 + rng.randrange(len(_OBSERVATIONS))) % len(_OBSERVATIONS)]
        act = _ACTIONS[(index * 11 + rng.randrange(len(_ACTIONS))) % len(_ACTIONS)]
        site = _SITES[(index + rng.randrange(len(_SITES))) % len(_SITES)]

        slot = (index * 17 + rng.randrange(64)) % 64
        rev = f"R{index:04d}-{rng.randrange(100, 999)}"
        bw_gbs = 18.0 + ((index * 37 + rng.randrange(700)) % 700) / 10.0
        lat_us = 0.40 + ((index * 29 + rng.randrange(480)) % 480) / 100.0
        temp_c = 41.0 + ((index * 19 + rng.randrange(310)) % 310) / 10.0
        clk_mhz = 800 + ((index * 23 + rng.randrange(55)) % 55) * 10
        reg_hex = f"0x{((index * 0x1357 + rng.randrange(0xFFFF) + attempt) & 0xFFFF):04X}"
        style = index % 6

        if style == 0:
            para = (
                f"[Entry {index + 1} | {rev} | {site}/slot-{slot:02d}] "
                f"During verification of the {dom1}, engineers {op} while profiling the {dom2}. "
                f"Measured throughput reached {bw_gbs:.1f} GB/s at {clk_mhz} MHz with median latency "
                f"{lat_us:.2f} us and package temperature {temp_c:.1f} C (status register {reg_hex}). "
                f"{obs} {act}"
            )
        elif style == 1:
            para = (
                f"Subsystem Digest #{index + 1} ({rev}, {site}): "
                f"The {dom1} coupled with the {dom2} {op}. "
                f"Telemetry window {slot:02d} logged {bw_gbs:.1f} GB/s sustained bandwidth, "
                f"{lat_us:.2f} us service time, {clk_mhz} MHz fabric clock, and register stamp {reg_hex}. "
                f"{obs} {act}"
            )
        elif style == 2:
            para = (
                f"Hardware Note {rev} [Node {site}:{slot:02d}]: "
                f"A controlled sweep across the {dom2} showed that the {dom1} {op}. "
                f"Sensors held at {temp_c:.1f} C under {clk_mhz} MHz operation, yielding {bw_gbs:.1f} GB/s "
                f"and {lat_us:.2f} us p50 turnaround with diagnostic tag {reg_hex}. "
                f"{obs} {act}"
            )
        elif style == 3:
            para = (
                f"Firmware Audit Record {index + 1} ({rev}): "
                f"On {site} blade {slot:02d}, the {dom1} {op} alongside the {dom2}. "
                f"Counter dump {reg_hex} confirmed {bw_gbs:.1f} GB/s transfer rate, {lat_us:.2f} us "
                f"round-trip delay, and stable {temp_c:.1f} C die thermals at {clk_mhz} MHz. "
                f"{obs} {act}"
            )
        elif style == 4:
            para = (
                f"Benchmark Memo {rev} / {site} (Lane {slot:02d}): "
                f"Integration tests pairing the {dom1} and {dom2} {op}. "
                f"Aggregate link rate averaged {bw_gbs:.1f} GB/s at {clk_mhz} MHz with {lat_us:.2f} us "
                f"dispatch overhead, {temp_c:.1f} C peak diode reading, and trace marker {reg_hex}. "
                f"{obs} {act}"
            )
        else:
            para = (
                f"Operations Log #{index + 1} [{rev} @ {site}/{slot:02d}]: "
                f"Following configuration lock, the {dom1} {op} in coordination with the {dom2}. "
                f"Observed metrics were {bw_gbs:.1f} GB/s, {lat_us:.2f} us latency, {clk_mhz} MHz clock, "
                f"{temp_c:.1f} C board temperature, and checksum {reg_hex}. "
                f"{obs} {act}"
            )

        if not avoid or avoid not in para:
            return para
    return para


def _find_single_token_pad(tok: TokenizerLike) -> str:
    """Find a clean short ASCII word/punctuation string whose plain encoding is 1 token."""
    for cand in (" ok", " log", " end", " note", " tag", " id", " ref", " a", " b", " x", " 0", " .", "."):
        if len(encode_plain(tok, cand)) == 1:
            return cand
    return " x"


def _fill_token_budget(
    tok: TokenizerLike,
    budget: int,
    start_index: int,
    rng: random.Random,
    *,
    avoid: str,
    pad_piece: str,
    exact: bool = False,
) -> tuple[str, list[int], int]:
    """Generate unique filler paragraphs totaling `budget` tokens."""
    if budget <= 0:
        return "", [], start_index

    parts: list[str] = []
    part_lens: list[int] = []
    ids: list[int] = []
    idx = start_index
    sep = "\n\n"
    sep_ids = encode_plain(tok, sep)

    while len(ids) < budget:
        para = _make_filler_paragraph(idx, rng, avoid=avoid)
        idx += 1
        chunk = para + sep
        c_ids = encode_plain(tok, chunk)
        rem = budget - len(ids)
        if len(c_ids) <= rem:
            parts.append(chunk)
            part_lens.append(len(c_ids))
            ids.extend(c_ids)
            continue

        # If remaining budget is too small to hold a clean separator+words chunk and we
        # already emitted at least one paragraph, pop the previous paragraph so we have
        # generous room to trim & pad cleanly right before the trailing `\n\n`.
        if rem <= len(sep_ids) + 4 and parts:
            parts.pop()
            prev_len = part_lens.pop()
            del ids[-prev_len:]
            rem = budget - len(ids)

        if rem <= len(sep_ids):
            if exact:
                pad_s = ""
                pad_ids: list[int] = []
                while len(pad_ids) < rem:
                    nxt = pad_s + pad_piece
                    nxt_ids = encode_plain(tok, nxt)
                    if len(nxt_ids) <= rem:
                        pad_s = nxt
                        pad_ids = nxt_ids
                    else:
                        break
                if pad_s:
                    parts.append(pad_s)
                    part_lens.append(len(pad_ids))
                    ids.extend(pad_ids)
            break

        # Binary-search the longest word prefix of `para` fitting inside `rem`.
        words = para.split(" ")
        lo, hi = 0, len(words)
        best_text = ""
        best_ids: list[int] = []
        while lo <= hi:
            mid = (lo + hi) // 2
            cand = (" ".join(words[:mid]) + "." + sep) if mid > 0 else sep
            cand_ids = encode_plain(tok, cand)
            if len(cand_ids) <= rem:
                best_text = cand
                best_ids = cand_ids
                lo = mid + 1
            else:
                hi = mid - 1

        if exact and len(best_ids) < rem:
            base = best_text[: -len(sep)] if best_text.endswith(sep) else best_text
            # If even after word prefix we have a larger deficit (e.g. after popping a chunk),
            # append words from an extra fresh paragraph first, then fine-pad with single tokens.
            extra_para = _make_filler_paragraph(idx, rng, avoid=avoid)
            idx += 1
            for w in extra_para.split(" "):
                if len(best_ids) >= rem:
                    break
                trial_base = (base + " " + w) if base else w
                trial = trial_base + "." + sep
                trial_ids = encode_plain(tok, trial)
                if len(trial_ids) <= rem:
                    base = trial_base
                    best_text = trial
                    best_ids = trial_ids
                else:
                    break
            base = best_text[: -len(sep)] if best_text.endswith(sep) else best_text
            for _ in range(rem - len(best_ids) + 4):
                if len(best_ids) >= rem:
                    break
                trial = base + pad_piece + sep
                trial_ids = encode_plain(tok, trial)
                if len(trial_ids) <= rem:
                    base = base + pad_piece
                    best_text = trial
                    best_ids = trial_ids
                else:
                    break

        if best_text:
            parts.append(best_text)
            part_lens.append(len(best_ids))
            ids.extend(best_ids)
        break

    return "".join(parts), ids, idx


def generate_niah_prompt(
    tok: TokenizerLike,
    *,
    target_len: int,
    needle: str,
    depth: float = 0.5,
    arch: str = "ds41",
    seed: int = 42,
    max_new: int = 64,
    thinking: bool = False,
    name: str | None = None,
) -> dict[str, Any]:
    """Build one deterministic NIAH JSONL prompt record targeting `target_len` tokens."""
    if not (0.0 <= depth <= 1.0):
        raise ValueError(f"depth must be in [0.0, 1.0], got {depth}")
    if target_len <= 0:
        raise ValueError(f"target_len must be > 0, got {target_len}")
    if not needle:
        raise ValueError("needle must be a non-empty string")

    chat_prefix, chat_suffix = build_chat_wrapper(arch, thinking=thinking)
    header = (
        "You are given a long technical engineering archive containing notes from "
        "multiple hardware and software subsystems. Somewhere inside the archive is "
        "a single secret passkey. Read the entire archive carefully and answer the "
        "question at the end.\n\n"
        "--- ARCHIVE START ---\n\n"
    )
    needle_block = (
        f"MEMORANDUM [CONFIDENTIAL]: The secret passkey for this evaluation session "
        f"is {needle}. Remember and report the exact passkey {needle} when asked.\n\n"
    )
    footer = (
        "--- ARCHIVE END ---\n\n"
        "Question: What is the exact secret passkey mentioned in the archive above? "
        "Reply with ONLY the exact passkey code."
    )

    chat_prefix_ids = encode_with_specials(tok, chat_prefix)
    header_ids = encode_plain(tok, header)
    needle_ids = encode_plain(tok, needle_block)
    footer_ids = encode_plain(tok, footer)
    chat_suffix_ids = encode_with_specials(tok, chat_suffix)

    overhead = (
        len(chat_prefix_ids)
        + len(header_ids)
        + len(needle_ids)
        + len(footer_ids)
        + len(chat_suffix_ids)
    )
    filler_budget = max(0, target_len - overhead)
    before_budget = int(round(filler_budget * depth))

    rng = random.Random(seed)
    pad_piece = _find_single_token_pad(tok)

    before_exact = before_budget >= filler_budget
    before_text, before_ids, next_idx = _fill_token_budget(
        tok, before_budget, 0, rng, avoid=needle, pad_piece=pad_piece, exact=before_exact
    )
    after_budget = max(0, filler_budget - len(before_ids))
    after_text, after_ids, _ = _fill_token_budget(
        tok, after_budget, next_idx, rng, avoid=needle, pad_piece=pad_piece, exact=True
    )

    # Assemble token IDs directly from boundary-safe `\n\n`-delimited blocks.
    prompt_ids = (
        chat_prefix_ids
        + header_ids
        + before_ids
        + needle_ids
        + after_ids
        + footer_ids
        + chat_suffix_ids
    )
    actual_len = len(prompt_ids)
    needle_token_pos = len(chat_prefix_ids) + len(header_ids) + len(before_ids)
    actual_depth = (
        float(len(before_ids)) / float(len(before_ids) + len(after_ids))
        if (len(before_ids) + len(after_ids)) > 0
        else depth
    )

    rec_name = name or f"niah-{target_len}-d{depth:.2f}"
    return {
        "name": rec_name,
        "arch": arch,
        "needle": needle,
        "depth": round(depth, 4),
        "actual_depth": round(actual_depth, 4),
        "target_len": target_len,
        "actual_len": actual_len,
        "needle_token_pos": needle_token_pos,
        "max_new": int(max_new),
        "prompt_ids": prompt_ids,
        "user_char_len": len(header) + len(before_text) + len(needle_block) + len(after_text) + len(footer),
    }


# ---------------------------------------------------------------------------
# Subcommand 2: gen-humaneval10 (10 Self-Contained Python Coding Tasks)
# ---------------------------------------------------------------------------

HUMANEVAL10_TASKS: tuple[dict[str, str], ...] = (
    {
        "name": "humaneval-00-fibonacci",
        "task_id": "fibonacci",
        "entry_point": "fibonacci",
        "prompt": (
            "Write a Python function `fibonacci(n: int) -> int` that returns the n-th "
            "Fibonacci number where `fibonacci(0) == 0`, `fibonacci(1) == 1`, and "
            "`fibonacci(n) == fibonacci(n - 1) + fibonacci(n - 2)` for `n >= 2`. "
            "Use an iterative or memoized algorithm so large values like `n = 50` run quickly. "
            "Return only a single Python code block containing the function."
        ),
        "tests": (
            "assert fibonacci(0) == 0\n"
            "assert fibonacci(1) == 1\n"
            "assert fibonacci(2) == 1\n"
            "assert fibonacci(5) == 5\n"
            "assert fibonacci(10) == 55\n"
            "assert fibonacci(20) == 6765\n"
            "assert fibonacci(50) == 12586269025\n"
        ),
    },
    {
        "name": "humaneval-01-is_prime",
        "task_id": "is_prime",
        "entry_point": "is_prime",
        "prompt": (
            "Write a Python function `is_prime(n: int) -> bool` that returns `True` if "
            "integer `n` is a prime number and `False` otherwise (integers `< 2` are not prime). "
            "Return only a single Python code block containing the function."
        ),
        "tests": (
            "assert is_prime(-7) is False\n"
            "assert is_prime(0) is False\n"
            "assert is_prime(1) is False\n"
            "assert is_prime(2) is True\n"
            "assert is_prime(3) is True\n"
            "assert is_prime(4) is False\n"
            "assert is_prime(9) is False\n"
            "assert is_prime(13) is True\n"
            "assert is_prime(25) is False\n"
            "assert is_prime(97) is True\n"
            "assert is_prime(561) is False\n"
            "assert is_prime(7919) is True\n"
            "assert is_prime(104729) is True\n"
            "assert is_prime(104730) is False\n"
        ),
    },
    {
        "name": "humaneval-02-merge_sorted",
        "task_id": "merge_sorted",
        "entry_point": "merge_sorted",
        "prompt": (
            "Write a Python function `merge_sorted(a: list[int], b: list[int]) -> list[int]` "
            "that merges two ascending sorted lists of integers into a new ascending sorted "
            "list containing all elements from both lists without mutating `a` or `b`. "
            "Return only a single Python code block containing the function."
        ),
        "tests": (
            "assert merge_sorted([], []) == []\n"
            "assert merge_sorted([], [1, 2, 3]) == [1, 2, 3]\n"
            "assert merge_sorted([4, 5], []) == [4, 5]\n"
            "a0, b0 = [1, 3, 5], [2, 4, 6]\n"
            "assert merge_sorted(a0, b0) == [1, 2, 3, 4, 5, 6]\n"
            "assert a0 == [1, 3, 5] and b0 == [2, 4, 6]\n"
            "assert merge_sorted([1, 2, 2], [2, 3]) == [1, 2, 2, 2, 3]\n"
            "assert merge_sorted([-5, -1, 0], [-3, 2]) == [-5, -3, -1, 0, 2]\n"
        ),
    },
    {
        "name": "humaneval-03-valid_parens",
        "task_id": "valid_parens",
        "entry_point": "valid_parens",
        "prompt": (
            "Write a Python function `valid_parens(s: str) -> bool` that checks whether "
            "a string `s` of bracket characters `'('`, `')'`, `'['`, `']'`, `'{'`, `'}'` "
            "is balanced and properly nested. An empty string is valid (`True`). "
            "Return only a single Python code block containing the function."
        ),
        "tests": (
            "assert valid_parens('') is True\n"
            "assert valid_parens('()') is True\n"
            "assert valid_parens('()[]{}') is True\n"
            "assert valid_parens('({[]})') is True\n"
            "assert valid_parens('{[()]()[]}') is True\n"
            "assert valid_parens('(]') is False\n"
            "assert valid_parens('([)]') is False\n"
            "assert valid_parens('(((') is False\n"
            "assert valid_parens(')') is False\n"
            "assert valid_parens('{[(])}') is False\n"
        ),
    },
    {
        "name": "humaneval-04-binary_search",
        "task_id": "binary_search",
        "entry_point": "binary_search",
        "prompt": (
            "Write a Python function `binary_search(nums: list[int], target: int) -> int` "
            "that searches an ascending sorted list of distinct integers `nums` for `target` "
            "and returns its 0-based index, or `-1` if not found. "
            "Return only a single Python code block containing the function."
        ),
        "tests": (
            "assert binary_search([], 5) == -1\n"
            "assert binary_search([7], 7) == 0\n"
            "assert binary_search([7], 3) == -1\n"
            "assert binary_search([1, 3, 5, 7, 9], 1) == 0\n"
            "assert binary_search([1, 3, 5, 7, 9], 5) == 2\n"
            "assert binary_search([1, 3, 5, 7, 9], 9) == 4\n"
            "assert binary_search([1, 3, 5, 7, 9], 0) == -1\n"
            "assert binary_search([1, 3, 5, 7, 9], 6) == -1\n"
            "assert binary_search([1, 3, 5, 7, 9], 10) == -1\n"
            "big = list(range(0, 10000, 2))\n"
            "assert binary_search(big, 4682) == 2341\n"
            "assert binary_search(big, 4683) == -1\n"
        ),
    },
    {
        "name": "humaneval-05-two_sum",
        "task_id": "two_sum",
        "entry_point": "two_sum",
        "prompt": (
            "Write a Python function `two_sum(nums: list[int], target: int) -> list[int]` "
            "that returns a two-element list of distinct indices `[i, j]` (`i < j`) such that "
            "`nums[i] + nums[j] == target`. Assume each input has exactly one valid solution. "
            "Return only a single Python code block containing the function."
        ),
        "tests": (
            "for arr, tgt, exp in [\n"
            "    ([2, 7, 11, 15], 9, [0, 1]),\n"
            "    ([3, 2, 4], 6, [1, 2]),\n"
            "    ([3, 3], 6, [0, 1]),\n"
            "    ([-4, -1, 0, 3, 10], -5, [0, 1]),\n"
            "    ([10, 20, 30, 40, 50], 90, [3, 4]),\n"
            "]:\n"
            "    res = two_sum(arr, tgt)\n"
            "    assert isinstance(res, (list, tuple)) and len(res) == 2\n"
            "    assert res[0] != res[1] and arr[res[0]] + arr[res[1]] == tgt\n"
            "    assert sorted(res) == exp\n"
        ),
    },
    {
        "name": "humaneval-06-lcs_len",
        "task_id": "lcs_len",
        "entry_point": "lcs_len",
        "prompt": (
            "Write a Python function `lcs_len(a: str, b: str) -> int` that returns the length "
            "of the longest common subsequence (not necessarily contiguous) of strings `a` and `b`. "
            "Use dynamic programming so inputs of length 25+ run quickly. "
            "Return only a single Python code block containing the function."
        ),
        "tests": (
            "assert lcs_len('', '') == 0\n"
            "assert lcs_len('abc', '') == 0\n"
            "assert lcs_len('', 'xyz') == 0\n"
            "assert lcs_len('abcde', 'ace') == 3\n"
            "assert lcs_len('abc', 'abc') == 3\n"
            "assert lcs_len('abc', 'def') == 0\n"
            "assert lcs_len('AGGTAB', 'GXTXAYB') == 4\n"
            "assert lcs_len('abcbdab', 'bdcaba') == 4\n"
            "assert lcs_len('abcdefghijklmnopqrstuvwxy', 'acegikmoqsuwy') == 13\n"
        ),
    },
    {
        "name": "humaneval-07-flatten_list",
        "task_id": "flatten_list",
        "entry_point": "flatten_list",
        "prompt": (
            "Write a Python function `flatten_list(nested: list) -> list` that recursively "
            "flattens arbitrarily nested Python `list` instances into a single flat list "
            "preserving left-to-right order (do not unpack strings or non-list iterables). "
            "Return only a single Python code block containing the function."
        ),
        "tests": (
            "assert flatten_list([]) == []\n"
            "assert flatten_list([1, 2, 3]) == [1, 2, 3]\n"
            "assert flatten_list([1, [2, [3, 4], 5], [], [[6]]]) == [1, 2, 3, 4, 5, 6]\n"
            "assert flatten_list([[[]]]) == []\n"
            "assert flatten_list(['ab', ['cd', ['ef']]]) == ['ab', 'cd', 'ef']\n"
            "assert flatten_list([0, [False, [None]]]) == [0, False, None]\n"
        ),
    },
    {
        "name": "humaneval-08-rle_encode",
        "task_id": "rle_encode",
        "entry_point": "rle_encode",
        "prompt": (
            "Write a Python function `rle_encode(s: str) -> list[tuple[str, int]]` that performs "
            "run-length encoding on string `s`, returning a list of `(char, count)` tuples for "
            "each consecutive run of identical characters. For example, "
            "`rle_encode('aaabbc') == [('a', 3), ('b', 2), ('c', 1)]` and `rle_encode('') == []`. "
            "Return only a single Python code block containing the function."
        ),
        "tests": (
            "assert rle_encode('') == []\n"
            "assert rle_encode('a') == [('a', 1)]\n"
            "assert rle_encode('aaabbc') == [('a', 3), ('b', 2), ('c', 1)]\n"
            "assert rle_encode('aabbaa') == [('a', 2), ('b', 2), ('a', 2)]\n"
            "assert rle_encode('111223') == [('1', 3), ('2', 2), ('3', 1)]\n"
        ),
    },
    {
        "name": "humaneval-09-gcd_list",
        "task_id": "gcd_list",
        "entry_point": "gcd_list",
        "prompt": (
            "Write a Python function `gcd_list(nums: list[int]) -> int` that returns the "
            "non-negative greatest common divisor of all integers in a non-empty list `nums` "
            "(with `gcd(0, x) == abs(x)` and `gcd(0, 0) == 0`). "
            "Return only a single Python code block containing the function."
        ),
        "tests": (
            "assert gcd_list([12]) == 12\n"
            "assert gcd_list([-12]) == 12\n"
            "assert gcd_list([12, 18, 24]) == 6\n"
            "assert gcd_list([7, 13, 19]) == 1\n"
            "assert gcd_list([0, 15, 25]) == 5\n"
            "assert gcd_list([0, 0]) == 0\n"
            "assert gcd_list([48, -18, 30]) == 6\n"
            "assert gcd_list([100, 200, 300, 450]) == 50\n"
        ),
    },
)


def generate_humaneval10_records(
    tok: TokenizerLike,
    *,
    arch: str = "ds41",
    max_new: int = 512,
    thinking: bool = False,
) -> list[dict[str, Any]]:
    """Build all 10 HumanEval JSONL prompt records with hidden unit test assertions."""
    records: list[dict[str, Any]] = []
    for task in HUMANEVAL10_TASKS:
        _, prompt_ids = format_chat_prompt(
            tok, task["prompt"], arch=arch, thinking=thinking
        )
        records.append(
            {
                "name": task["name"],
                "task_id": task["task_id"],
                "entry_point": task["entry_point"],
                "arch": arch,
                "max_new": int(max_new),
                "prompt_text": task["prompt"],
                "prompt_ids": prompt_ids,
                "tests": task["tests"],
            }
        )
    return records


# ---------------------------------------------------------------------------
# Subcommand 3: grade-gsm8k (Strict `####` + Semantic Numeric Grader)
# ---------------------------------------------------------------------------

# Numeric token regex: optional unary sign (never stealing binary `-` after a digit),
# comma-grouped or plain digits, optional decimal part, or leading-dot decimal.
_NUM_CORE = r"(?:[-+](?!\s))?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|(?:[-+](?!\s))?\.\d+"
_NUM_RE = re.compile(rf"(?<![\d.])(?<!\d-)({_NUM_CORE})(?!\d)")

_STRICT_HASH4_RE = re.compile(
    rf"####\s*(?:\*\*|\*)?\s*[\$€£¥]?\s*({_NUM_CORE})"
)
_HASH3_LINE_RE = re.compile(
    rf"(?m)^(?<!#)###(?!#)\s*(?:\*\*|\*)?\s*[\$€£¥]?\s*({_NUM_CORE})\s*(?:\*\*|\*)?\s*(?:\.(?=\s*\Z))?\s*$"
)
_HASH3_INLINE_RE = re.compile(
    rf"(?<!#)###(?!#)\s*(?:\*\*|\*)?\s*[\$€£¥]?\s*({_NUM_CORE})(?!\s*\.\s*[A-Za-z])(?=\s*(?:\*\*|\*)?\s*(?:$|\n|[.,;!?]))"
)
_ANSWER_LABEL_RE = re.compile(
    rf"(?i)(?:\*\*|\*)?(?:final\s+)?answer(?:\s*(?:is|:|=)\s*(?:\*\*|\*)?|\s*(?:\*\*|\*)?\s*(?:is|:|=))\s*(?:\*\*|\*)?\s*[\$€£¥]?\s*({_NUM_CORE})"
)
_ANSWER_NEWLINE_RE = re.compile(
    rf"(?im)^(?:#+\s*)?(?:\*\*|\*)?(?:final\s+)?answer(?:\*\*|\*)?\s*:?(?:\*\*|\*)?\s*\n+\s*(?:\*\*|\*)?\s*[\$€£¥]?\s*({_NUM_CORE})"
)

# Comparative/offset pattern: e.g. "200 feet beyond 1000", "15 dollars more than 50",
# "200 feet beyond the dragon's 1000-foot reach", "30 meters past 500".
_COMPARATIVE_RE = re.compile(
    rf"(?<![\d.])(?<!\d-)({_NUM_CORE})"
    rf"(?:\s*%|\s+[A-Za-z][A-Za-z0-9/-]*)?\s+"
    rf"(?:beyond|more\s+than|less\s+than|fewer\s+than|greater\s+than|higher\s+than|"
    rf"lower\s+than|longer\s+than|shorter\s+than|farther\s+than|further\s+than|"
    rf"faster\s+than|slower\s+than|older\s+than|younger\s+than|cheaper\s+than|"
    rf"earlier\s+than|later\s+than|ahead\s+of|behind|above|below|past|"
    rf"outside(?:\s+of)?|over|under|away\s+from)"
    rf"\s+(?:[^0-9.,;!?\n]{{0,40}}?)[\$€£¥]?(?:{_NUM_CORE})",
    re.IGNORECASE,
)

# Final computed equation result: `= 200` NOT followed immediately by an arithmetic operator.
_EQ_RESULT_RE = re.compile(
    rf"=\s*(?:\*\*|\*)?\s*[\$€£¥]?\s*({_NUM_CORE})(?!\s*[+\-*/×÷^])"
)

# Concluding predicate pattern in a final sentence.
_CONCLUDING_VERB_RE = re.compile(
    rf"(?i)\b(?:is|are|was|were|equals?|total(?:s|ing)?|makes?|made|earns?|earned|"
    rf"costs?|cost|gets?|got|has|have|had|needs?|needed|remains?|leaving|left|spent|paid|"
    rf"saves?|saved|stands?|standing|runs?|ran|travels?|traveled|weighs?|takes?|took|"
    rf"receives?|received|profit\s+of|distance\s+of|total\s+of|balance\s+of|result\s+of)\s+"
    rf"(?:a\s+total\s+of\s+|about\s+|approximately\s+|exactly\s+|only\s+|at\s+least\s+|up\s+to\s+)?"
    rf"(?:\*\*|\*)?\s*[\$€£¥]?\s*({_NUM_CORE})"
)


_CONTROL_TOKEN_RE = re.compile(
    r"<[|｜][^|｜<>]{1,64}[|｜]>|^\s*<s>|</s>\s*$"
)


def strip_control_tokens(text: str) -> str:
    """Remove EOS/control special tokens (`<｜end▁of▁sentence｜>`, `</s>`, `<|end_message|>`, etc.)."""
    return _CONTROL_TOKEN_RE.sub("", text).strip()


def strip_thinking(text: str) -> str:
    """Return text after the last `</think>` / `</think:opensource>` / `[/THINK]` if non-empty,
    with trailing/embedded EOS and turn-control tokens removed."""
    out = text
    for tag in ("</think:opensource>", "</think>", "[/THINK]"):
        idx = text.rfind(tag)
        if idx != -1:
            tail = strip_control_tokens(text[idx + len(tag) :])
            if tail:
                return tail
            out = text[:idx]
            break
    return strip_control_tokens(out)


def normalize_num(raw: str | None) -> str | None:
    """Normalize a numeric string (`$70,000.00` -> `70000`, `-0` -> `0`)."""
    if raw is None:
        return None
    s = str(raw).strip()
    s = s.replace(",", "").replace("$", "").replace("€", "").replace("£", "").replace("¥", "")
    s = s.strip().rstrip(".")
    if not s:
        return None
    try:
        d = Decimal(s)
    except InvalidOperation:
        return None
    if d.is_nan() or d.is_infinite():
        return None
    if d == 0:
        return "0"
    # Normalize without scientific notation for integers / plain decimals.
    d_norm = d.normalize()
    sign, digits, exp = d_norm.as_tuple()
    if isinstance(exp, int) and exp >= 0:
        out = ("-" if sign else "") + "".join(str(x) for x in digits) + ("0" * exp)
        return out
    return format(d_norm, "f")


def numbers_equal(a: str | None, b: str | None) -> bool:
    """Compare two numeric answers after canonical Decimal normalization."""
    na = normalize_num(a)
    nb = normalize_num(b)
    if na is None or nb is None:
        return False
    return na == nb


def _extract_boxed_contents(text: str) -> list[str]:
    """Extract inner text of every `\\boxed{...}` expression supporting nested braces."""
    results: list[str] = []
    needle = "\\boxed{"
    pos = 0
    n = len(text)
    while True:
        idx = text.find(needle, pos)
        if idx == -1:
            break
        start = idx + len(needle)
        depth = 1
        i = start
        while i < n and depth > 0:
            ch = text[i]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
            i += 1
        if depth == 0:
            results.append(text[start : i - 1])
            pos = i
        else:
            break
    return results


def _split_sentences(text: str) -> list[str]:
    """Split text into sentences without breaking on decimal numbers like `12.50`."""
    sents: list[str] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = re.split(r"(?<=[!?])\s+|(?<!\d)\.(?=\s|$)|(?<=\d)\.(?=\s+[A-Z]|\s*$)", line)
        for p in parts:
            p = p.strip()
            if p:
                sents.append(p)
    return sents


def extract_gsm8k_strict(text: str) -> str | None:
    """Extract strict GSM8K `#### <num>` answer (normalized), or `None`."""
    body = strip_thinking(text)
    matches = _STRICT_HASH4_RE.findall(body)
    if not matches and body != text:
        matches = _STRICT_HASH4_RE.findall(text)
    if not matches:
        return None
    return normalize_num(matches[-1])


def extract_gsm8k_semantic(text: str) -> tuple[str | None, str]:
    """Extract semantic numeric answer and extraction method tag.

    Priority order:
      1. `#### <num>`
      2. `### <num>` (standalone or terminal 3-hash answer, ignoring `### Step 1`)
      3. `\\boxed{<num>}` (supporting nested braces)
      4. `Answer: <num>` / `Final Answer: <num>` / `The answer is <num>`
      5. Final-sentence numeric fallback (comparative offset like
         `200 feet beyond 1000`, equation RHS `= 200`, concluding predicate,
         then final number).
    """
    body = strip_thinking(text)
    candidates = [body] if body == text else [body, text]

    for src in candidates:
        m4 = _STRICT_HASH4_RE.findall(src)
        if m4:
            val = normalize_num(m4[-1])
            if val is not None:
                return val, "hash4"

        m3 = _HASH3_LINE_RE.findall(src) or _HASH3_INLINE_RE.findall(src)
        if m3:
            val = normalize_num(m3[-1])
            if val is not None:
                return val, "hash3"

        boxed = _extract_boxed_contents(src)
        for inner in reversed(boxed):
            eq_m = _EQ_RESULT_RE.findall(inner)
            if eq_m:
                val = normalize_num(eq_m[-1])
                if val is not None:
                    return val, "boxed"
            nums = _NUM_RE.findall(inner)
            if nums:
                val = normalize_num(nums[-1])
                if val is not None:
                    return val, "boxed"

        ans_m = _ANSWER_LABEL_RE.findall(src) or _ANSWER_NEWLINE_RE.findall(src)
        if ans_m:
            val = normalize_num(ans_m[-1])
            if val is not None:
                return val, "answer_label"

        # Final-sentence fallback: step back to the last sentence containing any number.
        sents = _split_sentences(src)
        for sent in reversed(sents):
            nums = _NUM_RE.findall(sent)
            if not nums:
                continue

            comp_matches = list(_COMPARATIVE_RE.finditer(sent))
            eq_matches = list(_EQ_RESULT_RE.finditer(sent))

            if comp_matches:
                last_comp = comp_matches[-1]
                # If a standalone equation result follows the comparative clause, prefer it;
                # otherwise the comparative offset delta (e.g. `200` in `200 feet beyond 1000`) wins.
                if eq_matches and eq_matches[-1].start() > last_comp.end():
                    val = normalize_num(eq_matches[-1].group(1))
                    if val is not None:
                        return val, "final_eq"
                val = normalize_num(last_comp.group(1))
                if val is not None:
                    return val, "final_comparative"

            if eq_matches:
                val = normalize_num(eq_matches[-1].group(1))
                if val is not None:
                    return val, "final_eq"

            verb_matches = list(_CONCLUDING_VERB_RE.finditer(sent))
            if verb_matches:
                val = normalize_num(verb_matches[-1].group(1))
                if val is not None:
                    return val, "final_clause"

            val = normalize_num(nums[-1])
            if val is not None:
                return val, "final_num"

    return None, "none"


def _extract_gold_from_ref_record(rec: Mapping[str, Any]) -> str | None:
    if "gold" in rec and rec["gold"] is not None and str(rec["gold"]).strip():
        return normalize_num(str(rec["gold"]))
    if "answer" in rec and rec["answer"] is not None:
        raw = str(rec["answer"])
        strict = extract_gsm8k_strict(raw)
        if strict is not None:
            return strict
        sem, _ = extract_gsm8k_semantic(raw)
        return sem
    return None


# ---------------------------------------------------------------------------
# Subcommand 4: grade-niah (Exact Needle Retrieval + Prefill/Decode tok/s)
# ---------------------------------------------------------------------------


def check_niah_needle(text: str, needle: str) -> bool:
    """Return True if `text` contains exact case-sensitive `needle` at token boundaries."""
    if not needle:
        return False
    body = strip_thinking(text)
    left_guard = r"(?<![A-Za-z0-9_-])" if (needle[0].isalnum() or needle[0] in "_-") else ""
    right_guard = r"(?![A-Za-z0-9_-])" if (needle[-1].isalnum() or needle[-1] in "_-") else ""
    pat = re.compile(left_guard + re.escape(needle) + right_guard)
    return bool(pat.search(body))


# ---------------------------------------------------------------------------
# Subcommand 5: grade-humaneval (Code Extraction + Isolated Sandbox Pass@1)
# ---------------------------------------------------------------------------

_FENCE_CLOSED_RE = re.compile(r"```([A-Za-z0-9_+-]*)[ \t]*\r?\n(.*?)```", re.DOTALL)
_FENCE_OPEN_RE = re.compile(r"```([A-Za-z0-9_+-]*)[ \t]*\r?\n(.*)\Z", re.DOTALL)


def _extract_unfenced_python(text: str, entry_point: str | None = None) -> str:
    """Extract Python function/imports from unfenced prose+code output."""
    stripped = text.strip()
    if not stripped:
        return ""
    try:
        ast.parse(stripped)
        if entry_point is None or re.search(rf"\bdef\s+{re.escape(entry_point)}\b", stripped):
            return stripped
    except SyntaxError:
        pass

    lines = text.splitlines()
    def_pat = (
        re.compile(rf"^\s*def\s+{re.escape(entry_point)}\s*\(")
        if entry_point
        else re.compile(r"^\s*def\s+[A-Za-z_][A-Za-z0-9_]*\s*\(")
    )
    def_idx = -1
    for i, ln in enumerate(lines):
        if def_pat.match(ln):
            def_idx = i
            break
    if def_idx == -1 and entry_point is not None:
        any_def = re.compile(r"^\s*def\s+[A-Za-z_][A-Za-z0-9_]*\s*\(")
        for i, ln in enumerate(lines):
            if any_def.match(ln):
                def_idx = i
                break
    if def_idx == -1:
        return stripped

    # Consider earliest top-level code start (imports, helper defs/classes) up to `def_idx`
    # so helper functions defined above `entry_point` are preserved cleanly.
    start_pat = re.compile(r"^(?:import\s+|from\s+\S+\s+import\s+|def\s+|class\s+|@)")
    candidate_starts = [i for i in range(def_idx) if start_pat.match(lines[i])]
    candidate_starts.append(def_idx)

    for start_i in candidate_starts:
        tail = lines[start_i:]
        for end in range(len(tail), def_idx - start_i, -1):
            cand = "\n".join(tail[:end]).rstrip()
            try:
                ast.parse(cand)
                return cand
            except SyntaxError:
                continue

    import_lines: list[str] = []
    for ln in lines[:def_idx]:
        s = ln.strip()
        if s.startswith("import ") or s.startswith("from "):
            try:
                tree = ast.parse(s)
                if tree.body and isinstance(tree.body[0], (ast.Import, ast.ImportFrom)):
                    import_lines.append(ln)
            except SyntaxError:
                pass

    tail = lines[def_idx:]
    prefix = "\n".join(import_lines) + ("\n\n" if import_lines else "")
    for end in range(len(tail), 0, -1):
        cand = prefix + "\n".join(tail[:end]).rstrip()
        try:
            ast.parse(cand)
            return cand
        except SyntaxError:
            continue
    return prefix + "\n".join(tail).rstrip()


def extract_python_code(text: str, entry_point: str | None = None) -> str:
    """Extract executable Python source from fenced or unfenced LLM output."""
    body = strip_thinking(text)
    blocks: list[tuple[str, str]] = [
        (m.group(1).strip().lower(), m.group(2)) for m in _FENCE_CLOSED_RE.finditer(body)
    ]
    if not blocks:
        m_open = _FENCE_OPEN_RE.search(body)
        if m_open:
            blocks.append((m_open.group(1).strip().lower(), m_open.group(2)))

    if blocks:
        py_langs = {"python", "py", "python3", ""}
        if entry_point:
            ep_re = re.compile(rf"\bdef\s+{re.escape(entry_point)}\s*\(")
            # Prefer a Python-tagged block defining `entry_point`.
            for lang, code in reversed(blocks):
                if lang in py_langs and ep_re.search(code):
                    return code.strip()
            for _, code in reversed(blocks):
                if ep_re.search(code):
                    return code.strip()
        for lang, code in blocks:
            if lang in {"python", "py", "python3"}:
                return code.strip()
        for _, code in blocks:
            if re.search(r"\bdef\s+[A-Za-z_]", code):
                return code.strip()
        return blocks[0][1].strip()

    return _extract_unfenced_python(body, entry_point=entry_point)


_SANDBOX_RUNNER_TEMPLATE = """\
import resource
import sys
import traceback

try:
    cpu_lim = max(1, int({cpu_limit}))
    resource.setrlimit(resource.RLIMIT_CPU, (cpu_lim, cpu_lim))
except Exception:
    pass

try:
    mem_lim = 512 * 1024 * 1024
    resource.setrlimit(resource.RLIMIT_AS, (mem_lim, mem_lim))
except Exception:
    pass

with open({sol_path!r}, "r", encoding="utf-8") as _f:
    _sol_src = _f.read()
with open({test_path!r}, "r", encoding="utf-8") as _f:
    _test_src = _f.read()

_ns = {{"__name__": "solution"}}
try:
    exec(compile(_sol_src, "solution.py", "exec"), _ns)
except Exception as _exc:
    sys.stderr.write(f"{{type(_exc).__name__}}: {{_exc}}\\n")
    sys.exit(11)

_ep = {entry_point!r}
if _ep and (_ep not in _ns or not callable(_ns[_ep])):
    sys.stderr.write(f"MissingEntryPoint: function '{{_ep}}' not defined\\n")
    sys.exit(12)

try:
    exec(compile(_test_src, "tests.py", "exec"), _ns)
except AssertionError as _exc:
    sys.stderr.write(f"AssertionError: {{_exc}}\\n")
    sys.exit(13)
except Exception as _exc:
    sys.stderr.write(f"{{type(_exc).__name__}}: {{_exc}}\\n")
    sys.exit(14)
"""


def run_humaneval_sandbox(
    code: str,
    tests: str,
    *,
    entry_point: str = "",
    timeout_s: float = 5.0,
) -> tuple[bool, str]:
    """Execute `code` against `tests` inside an isolated subprocess with timeout."""
    if not code.strip():
        return False, "FAIL(EmptyCode)"

    with tempfile.TemporaryDirectory(prefix="moduqb2_he_") as tmpdir:
        tmp = Path(tmpdir)
        sol_path = tmp / "solution.py"
        test_path = tmp / "tests.py"
        runner_path = tmp / "runner.py"

        sol_path.write_text(code + "\n", encoding="utf-8")
        test_path.write_text(tests + "\n", encoding="utf-8")
        runner_path.write_text(
            _SANDBOX_RUNNER_TEMPLATE.format(
                cpu_limit=int(timeout_s) + 1,
                sol_path=str(sol_path),
                test_path=str(test_path),
                entry_point=entry_point,
            ),
            encoding="utf-8",
        )

        clean_env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "HOME": tmpdir,
            "TMPDIR": tmpdir,
            "LC_ALL": "C.UTF-8",
        }
        try:
            proc = subprocess.run(
                [sys.executable, "-I", str(runner_path)],
                cwd=tmpdir,
                env=clean_env,
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
        except subprocess.TimeoutExpired:
            return False, f"TIMEOUT({timeout_s:.1f}s)"

        if proc.returncode == 0:
            return True, "PASS"

        err_lines = [ln.strip() for ln in (proc.stderr or "").splitlines() if ln.strip()]
        detail = err_lines[-1] if err_lines else f"exit={proc.returncode}"
        if len(detail) > 64:
            detail = detail[:61] + "..."
        return False, f"FAIL({detail})"


# ---------------------------------------------------------------------------
# Shared JSONL / Metric Helpers
# ---------------------------------------------------------------------------


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s:
            continue
        records.append(json.loads(s))
    return records


def _write_jsonl(path: Path, records: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _resolve_tokenizer(tok_arg: str | None) -> TokenizerLike | None:
    src = tok_arg or os.environ.get("MODUQB2_TOKENIZER_DIR")
    if not src:
        return None
    return load_tokenizer(src)


def _record_ids(rec: Mapping[str, Any]) -> list[int] | None:
    if isinstance(rec.get("ids"), list):
        return rec["ids"]
    if isinstance(rec.get("token_ids"), list):
        return rec["token_ids"]
    return None


def _decode_record_text(
    rec: Mapping[str, Any],
    tok: TokenizerLike | None,
    *,
    skip_special: bool = False,
) -> str:
    ids = _record_ids(rec)
    if ids is not None:
        if tok is None:
            if isinstance(rec.get("text"), str):
                return str(rec["text"])
            raise ValueError("Record contains token IDs but no --tokenizer was provided")
        return tok.decode(ids, skip_special=skip_special)
    if isinstance(rec.get("text"), str):
        return str(rec["text"])
    return ""


def _record_decode_tps(rec: Mapping[str, Any]) -> float:
    tps = float(rec.get("decode_tps", 0.0) or 0.0)
    if tps > 0.0:
        return tps
    dec_ms = float(rec.get("decode_ms", 0.0) or 0.0)
    ids = _record_ids(rec) or []
    n_ids = len(ids)
    if dec_ms > 0.0 and n_ids > 1:
        return 1000.0 * float(n_ids - 1) / dec_ms
    dec_spt = float(rec.get("decode_s_per_token", 0.0) or 0.0)
    if dec_spt > 0.0:
        return 1.0 / dec_spt
    return 0.0


def _record_prefill_tps(
    rec: Mapping[str, Any],
    ref_rec: Mapping[str, Any] | None = None,
) -> tuple[float, int]:
    prompt_len = 0
    if isinstance(rec.get("prompt_ids"), list) and rec["prompt_ids"]:
        prompt_len = len(rec["prompt_ids"])
    elif rec.get("prompt_len"):
        prompt_len = int(rec["prompt_len"])
    elif ref_rec is not None:
        if ref_rec.get("actual_len"):
            prompt_len = int(ref_rec["actual_len"])
        elif isinstance(ref_rec.get("prompt_ids"), list):
            prompt_len = len(ref_rec["prompt_ids"])
        elif ref_rec.get("target_len"):
            prompt_len = int(ref_rec["target_len"])

    pf_tps = float(rec.get("prefill_tps", 0.0) or 0.0)
    if pf_tps > 0.0:
        return pf_tps, prompt_len
    pf_ms = float(rec.get("prefill_ms", 0.0) or 0.0)
    if pf_ms > 0.0 and prompt_len > 0:
        return 1000.0 * float(prompt_len) / pf_ms, prompt_len
    pf_s = float(rec.get("prefill_s", 0.0) or 0.0)
    if pf_s > 0.0 and prompt_len > 0:
        return float(prompt_len) / pf_s, prompt_len
    return 0.0, prompt_len


def _index_refs(
    ref_records: Sequence[dict[str, Any]],
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    by_name: dict[str, dict[str, Any]] = {}
    for rec in ref_records:
        nm = rec.get("name")
        if isinstance(nm, str) and nm:
            by_name[nm] = rec
    return by_name, list(ref_records)


def _lookup_ref(
    rec: Mapping[str, Any],
    idx: int,
    by_name: Mapping[str, dict[str, Any]],
    ref_list: Sequence[dict[str, Any]],
) -> dict[str, Any] | None:
    nm = rec.get("name")
    if isinstance(nm, str) and nm in by_name:
        return by_name[nm]
    if 0 <= idx < len(ref_list):
        return ref_list[idx]
    return None


# ---------------------------------------------------------------------------
# Grader Entry Points (Callable from Python & CLI)
# ---------------------------------------------------------------------------


def grade_gsm8k(
    out_path: Path,
    ref_path: Path | None,
    tok: TokenizerLike | None,
    *,
    skip_special: bool = False,
    emit_json: bool = False,
) -> dict[str, Any]:
    out_recs = _read_jsonl(out_path)
    ref_by_name, ref_list = _index_refs(_read_jsonl(ref_path) if ref_path else [])

    strict_pass = 0
    sem_pass = 0
    total = 0
    tps_vals: list[float] = []
    rows: list[dict[str, Any]] = []

    for idx, rec in enumerate(out_recs):
        name = str(rec.get("name", f"item-{idx:03d}"))
        ref_rec = _lookup_ref(rec, idx, ref_by_name, ref_list)
        gold = _extract_gold_from_ref_record(ref_rec) if ref_rec is not None else None
        if gold is None:
            gold = _extract_gold_from_ref_record(rec)
        if gold is None:
            continue

        text = _decode_record_text(rec, tok, skip_special=skip_special)
        strict_ans = extract_gsm8k_strict(text)
        sem_ans, sem_method = extract_gsm8k_semantic(text)
        ok_strict = numbers_equal(strict_ans, gold)
        ok_sem = numbers_equal(sem_ans, gold)
        tps = _record_decode_tps(rec)
        n_tok = len(_record_ids(rec) or [])

        total += 1
        if ok_strict:
            strict_pass += 1
        if ok_sem:
            sem_pass += 1
        if tps > 0.0:
            tps_vals.append(tps)

        rows.append(
            {
                "name": name,
                "gold": gold,
                "strict_ans": strict_ans,
                "strict_ok": ok_strict,
                "semantic_ans": sem_ans,
                "semantic_method": sem_method,
                "semantic_ok": ok_sem,
                "decode_tps": tps,
                "gen_tokens": n_tok,
            }
        )
        if not emit_json:
            snippet = text.replace("\n", " ")[-80:]
            print(
                f"[GSM8K] {name:14s} | strict={'PASS' if ok_strict else 'FAIL'} ({str(strict_ans):>8s}) "
                f"| sem={'PASS' if ok_sem else 'FAIL'} ({str(sem_ans):>8s} via {sem_method:17s}) "
                f"| gold={gold:>8s} | {tps:6.2f} tok/s | {n_tok:3d} tok | ...{snippet}"
            )

    avg_tps = sum(tps_vals) / len(tps_vals) if tps_vals else 0.0
    peak_tps = max(tps_vals) if tps_vals else 0.0
    strict_pct = (100.0 * strict_pass / total) if total else 0.0
    sem_pct = (100.0 * sem_pass / total) if total else 0.0
    summary = {
        "suite": "gsm8k",
        "total": total,
        "strict_pass": strict_pass,
        "strict_acc": strict_pct,
        "semantic_pass": sem_pass,
        "semantic_acc": sem_pct,
        "avg_decode_tps": avg_tps,
        "peak_decode_tps": peak_tps,
        "items": rows,
    }
    if emit_json:
        print(json.dumps(summary, indent=2))
    else:
        print("-" * 112)
        print(
            f"GSM8K STRICT (####) : {strict_pass}/{total} PASS ({strict_pct:5.1f}%) "
            f"| avg={avg_tps:.2f} tok/s | peak={peak_tps:.2f} tok/s"
        )
        print(
            f"GSM8K SEMANTIC      : {sem_pass}/{total} PASS ({sem_pct:5.1f}%) "
            f"| avg={avg_tps:.2f} tok/s | peak={peak_tps:.2f} tok/s"
        )
    return summary


def grade_niah(
    out_path: Path,
    ref_path: Path | None,
    tok: TokenizerLike | None,
    *,
    skip_special: bool = False,
    emit_json: bool = False,
) -> dict[str, Any]:
    out_recs = _read_jsonl(out_path)
    ref_by_name, ref_list = _index_refs(_read_jsonl(ref_path) if ref_path else [])

    n_pass = 0
    total = 0
    pf_tps_vals: list[float] = []
    dec_tps_vals: list[float] = []
    rows: list[dict[str, Any]] = []

    for idx, rec in enumerate(out_recs):
        name = str(rec.get("name", f"niah-{idx:03d}"))
        ref_rec = _lookup_ref(rec, idx, ref_by_name, ref_list)
        needle = ""
        if ref_rec is not None and ref_rec.get("needle"):
            needle = str(ref_rec["needle"])
        elif rec.get("needle"):
            needle = str(rec["needle"])
        if not needle:
            continue

        text = _decode_record_text(rec, tok, skip_special=skip_special)
        ok = check_niah_needle(text, needle)
        pf_tps, prompt_len = _record_prefill_tps(rec, ref_rec)
        dec_tps = _record_decode_tps(rec)
        depth = float(
            (ref_rec or {}).get("depth", rec.get("depth", -1.0))
        )
        n_tok = len(_record_ids(rec) or [])

        total += 1
        if ok:
            n_pass += 1
        if pf_tps > 0.0:
            pf_tps_vals.append(pf_tps)
        if dec_tps > 0.0:
            dec_tps_vals.append(dec_tps)

        rows.append(
            {
                "name": name,
                "needle": needle,
                "ok": ok,
                "prompt_len": prompt_len,
                "depth": depth,
                "prefill_tps": pf_tps,
                "decode_tps": dec_tps,
                "gen_tokens": n_tok,
            }
        )
        if not emit_json:
            snippet = text.replace("\n", " ")[:70]
            d_str = f"{depth:.2f}" if depth >= 0.0 else " n/a"
            print(
                f"[NIAH] {name:18s} | {'PASS' if ok else 'FAIL'} | len={prompt_len:6d} d={d_str} "
                f"| pf={pf_tps:8.2f} tok/s | dec={dec_tps:6.2f} tok/s | {n_tok:3d} tok | {snippet}"
            )

    avg_pf = sum(pf_tps_vals) / len(pf_tps_vals) if pf_tps_vals else 0.0
    peak_pf = max(pf_tps_vals) if pf_tps_vals else 0.0
    avg_dec = sum(dec_tps_vals) / len(dec_tps_vals) if dec_tps_vals else 0.0
    peak_dec = max(dec_tps_vals) if dec_tps_vals else 0.0
    acc_pct = (100.0 * n_pass / total) if total else 0.0
    summary = {
        "suite": "niah",
        "total": total,
        "pass": n_pass,
        "acc": acc_pct,
        "avg_prefill_tps": avg_pf,
        "peak_prefill_tps": peak_pf,
        "avg_decode_tps": avg_dec,
        "peak_decode_tps": peak_dec,
        "items": rows,
    }
    if emit_json:
        print(json.dumps(summary, indent=2))
    else:
        print("-" * 112)
        print(
            f"NIAH SUMMARY : {n_pass}/{total} PASS ({acc_pct:5.1f}%) "
            f"| prefill avg={avg_pf:.2f} peak={peak_pf:.2f} tok/s "
            f"| decode avg={avg_dec:.2f} peak={peak_dec:.2f} tok/s"
        )
    return summary


def grade_humaneval(
    out_path: Path,
    ref_path: Path | None,
    tok: TokenizerLike | None,
    *,
    timeout_s: float = 5.0,
    skip_special: bool = False,
    emit_json: bool = False,
) -> dict[str, Any]:
    out_recs = _read_jsonl(out_path)
    ref_by_name, ref_list = _index_refs(_read_jsonl(ref_path) if ref_path else [])
    builtin_by_name = {t["name"]: t for t in HUMANEVAL10_TASKS}

    n_pass = 0
    total = 0
    tps_vals: list[float] = []
    rows: list[dict[str, Any]] = []

    for idx, rec in enumerate(out_recs):
        name = str(rec.get("name", f"humaneval-{idx:02d}"))
        ref_rec = _lookup_ref(rec, idx, ref_by_name, ref_list)
        if ref_rec is None and name in builtin_by_name:
            ref_rec = builtin_by_name[name]

        tests = str((ref_rec or {}).get("tests", rec.get("tests", "")))
        entry_point = str((ref_rec or {}).get("entry_point", rec.get("entry_point", "")))
        if not tests:
            continue

        text = _decode_record_text(rec, tok, skip_special=skip_special)
        code = extract_python_code(text, entry_point=entry_point or None)
        ok, status = run_humaneval_sandbox(
            code, tests, entry_point=entry_point, timeout_s=timeout_s
        )
        tps = _record_decode_tps(rec)
        n_tok = len(_record_ids(rec) or [])

        total += 1
        if ok:
            n_pass += 1
        if tps > 0.0:
            tps_vals.append(tps)

        rows.append(
            {
                "name": name,
                "entry_point": entry_point,
                "ok": ok,
                "status": status,
                "decode_tps": tps,
                "gen_tokens": n_tok,
            }
        )
        if not emit_json:
            print(
                f"[HUMANEVAL] {name:24s} | {status:34s} | {tps:6.2f} tok/s | {n_tok:3d} tok"
            )

    avg_tps = sum(tps_vals) / len(tps_vals) if tps_vals else 0.0
    peak_tps = max(tps_vals) if tps_vals else 0.0
    pass1_pct = (100.0 * n_pass / total) if total else 0.0
    summary = {
        "suite": "humaneval",
        "total": total,
        "pass": n_pass,
        "pass_at_1": pass1_pct,
        "avg_decode_tps": avg_tps,
        "peak_decode_tps": peak_tps,
        "items": rows,
    }
    if emit_json:
        print(json.dumps(summary, indent=2))
    else:
        print("-" * 100)
        print(
            f"HUMANEVAL SUMMARY : pass@1 = {n_pass}/{total} ({pass1_pct:5.1f}%) "
            f"| avg={avg_tps:.2f} tok/s | peak={peak_tps:.2f} tok/s"
        )
    return summary


# ---------------------------------------------------------------------------
# CLI Argument Parser & Dispatch
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="eval_suite.py",
        description="ModuQB2 evaluation prompt generators and graders (NIAH, HumanEval-10, GSM8K).",
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    # gen-niah
    p_niah = sub.add_parser(
        "gen-niah",
        help="Generate deterministic long-context Needle-in-a-Haystack JSONL prompts.",
    )
    p_niah.add_argument(
        "--len",
        dest="lengths",
        required=True,
        help="Target token length (e.g. 4096, 16K, 128K, or comma-separated list 4K,16K,32K)",
    )
    p_niah.add_argument(
        "--needle",
        default="MODUQB2-7391-ALPHA",
        help="Exact secret passkey string embedded inside the haystack",
    )
    p_niah.add_argument(
        "--depth",
        default="0.5",
        help="Needle placement depth in [0.0, 1.0] (or comma-separated list, e.g. 0.1,0.5,0.9)",
    )
    p_niah.add_argument(
        "--arch",
        choices=SUPPORTED_ARCHS,
        default="ds41",
        help="Target model chat template architecture (default: ds41)",
    )
    p_niah.add_argument(
        "--tokenizer",
        default=None,
        help="Tokenizer directory or vocab/tokenizer/tekken JSON (defaults to $MODUQB2_TOKENIZER_DIR)",
    )
    p_niah.add_argument("--out", type=Path, required=True, help="Output prompts JSONL path")
    p_niah.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed (default: 42)")
    p_niah.add_argument("--max-new", type=int, default=64, help="max_new field per prompt (default: 64)")
    p_niah.add_argument("--name", default=None, help="Optional explicit prompt name (for single-item runs)")
    p_niah.add_argument("--thinking", action="store_true", help="Enable thinking prompt suffix")

    # gen-humaneval10
    p_he = sub.add_parser(
        "gen-humaneval10",
        help="Generate 10 self-contained Python coding tasks with hidden unit tests.",
    )
    p_he.add_argument(
        "--arch",
        choices=SUPPORTED_ARCHS,
        default="ds41",
        help="Target model chat template architecture (default: ds41)",
    )
    p_he.add_argument(
        "--tokenizer",
        default=None,
        help="Tokenizer directory or vocab/tokenizer/tekken JSON (defaults to $MODUQB2_TOKENIZER_DIR)",
    )
    p_he.add_argument("--out", type=Path, required=True, help="Output prompts JSONL path")
    p_he.add_argument("--max-new", type=int, default=512, help="max_new field per prompt (default: 512)")
    p_he.add_argument("--thinking", action="store_true", help="Enable thinking prompt suffix")

    # grade-gsm8k
    p_gg = sub.add_parser(
        "grade-gsm8k",
        help="Grade GSM8K JSONL output (strict #### + semantic numeric accuracy + tok/s).",
    )
    p_gg.add_argument("--out", type=Path, required=True, help="Engine output JSONL path")
    p_gg.add_argument("--ref", type=Path, default=None, help="Reference JSONL with gold answers")
    p_gg.add_argument(
        "--tokenizer",
        default=None,
        help="Tokenizer directory or JSON (defaults to $MODUQB2_TOKENIZER_DIR)",
    )
    p_gg.add_argument("--skip-special", action="store_true", help="Omit special tokens when decoding")
    p_gg.add_argument("--json", dest="emit_json", action="store_true", help="Emit machine-readable JSON")

    # grade-niah
    p_gn = sub.add_parser(
        "grade-niah",
        help="Grade NIAH JSONL output (exact needle retrieval + prefill/decode tok/s).",
    )
    p_gn.add_argument("--out", type=Path, required=True, help="Engine output JSONL path")
    p_gn.add_argument("--ref", type=Path, default=None, help="Reference NIAH prompts JSONL")
    p_gn.add_argument(
        "--tokenizer",
        default=None,
        help="Tokenizer directory or JSON (defaults to $MODUQB2_TOKENIZER_DIR)",
    )
    p_gn.add_argument("--skip-special", action="store_true", help="Omit special tokens when decoding")
    p_gn.add_argument("--json", dest="emit_json", action="store_true", help="Emit machine-readable JSON")

    # grade-humaneval
    p_gh = sub.add_parser(
        "grade-humaneval",
        help="Grade HumanEval JSONL output in isolated subprocess sandboxes (pass@1 + tok/s).",
    )
    p_gh.add_argument("--out", type=Path, required=True, help="Engine output JSONL path")
    p_gh.add_argument("--ref", type=Path, default=None, help="Reference HumanEval JSONL with tests")
    p_gh.add_argument(
        "--tokenizer",
        default=None,
        help="Tokenizer directory or JSON (defaults to $MODUQB2_TOKENIZER_DIR)",
    )
    p_gh.add_argument("--timeout", type=float, default=5.0, help="Per-task sandbox timeout in seconds (default: 5.0)")
    p_gh.add_argument("--skip-special", action="store_true", help="Omit special tokens when decoding")
    p_gh.add_argument("--json", dest="emit_json", action="store_true", help="Emit machine-readable JSON")

    return ap


def main(argv: Sequence[str] | None = None) -> int:
    ap = build_parser()
    ns = ap.parse_args(sys.argv[1:] if argv is None else list(argv))

    if ns.cmd == "gen-niah":
        tok = _resolve_tokenizer(ns.tokenizer)
        if tok is None:
            print(
                "error: tokenizer path required; pass --tokenizer DIR or set MODUQB2_TOKENIZER_DIR",
                file=sys.stderr,
            )
            return 2
        lengths = [parse_token_length(x) for x in str(ns.lengths).split(",") if x.strip()]
        depths = [float(x) for x in str(ns.depth).split(",") if x.strip()]
        records: list[dict[str, Any]] = []
        single = len(lengths) == 1 and len(depths) == 1
        for length in lengths:
            for depth in depths:
                rec = generate_niah_prompt(
                    tok,
                    target_len=length,
                    needle=ns.needle,
                    depth=depth,
                    arch=ns.arch,
                    seed=ns.seed,
                    max_new=ns.max_new,
                    thinking=ns.thinking,
                    name=ns.name if single else None,
                )
                records.append(rec)
        _write_jsonl(ns.out, records)
        for rec in records:
            print(
                f"[GEN-NIAH] {rec['name']} | arch={rec['arch']} | target={rec['target_len']} "
                f"actual={rec['actual_len']} | depth={rec['depth']:.2f} (actual={rec['actual_depth']:.3f}) "
                f"| needle={rec['needle']} -> {ns.out}"
            )
        return 0

    if ns.cmd == "gen-humaneval10":
        tok = _resolve_tokenizer(ns.tokenizer)
        if tok is None:
            print(
                "error: tokenizer path required; pass --tokenizer DIR or set MODUQB2_TOKENIZER_DIR",
                file=sys.stderr,
            )
            return 2
        records = generate_humaneval10_records(
            tok, arch=ns.arch, max_new=ns.max_new, thinking=ns.thinking
        )
        _write_jsonl(ns.out, records)
        print(
            f"[GEN-HUMANEVAL10] Wrote {len(records)} tasks (arch={ns.arch}, max_new={ns.max_new}) -> {ns.out}"
        )
        return 0

    if ns.cmd in ("grade-gsm8k", "grade-niah", "grade-humaneval"):
        if not ns.out.is_file():
            print(f"error: output file not found: {ns.out}", file=sys.stderr)
            return 2
        if ns.ref is not None and not ns.ref.is_file():
            print(f"error: reference file not found: {ns.ref}", file=sys.stderr)
            return 2
        tok = _resolve_tokenizer(ns.tokenizer)
        if ns.cmd == "grade-gsm8k":
            grade_gsm8k(
                ns.out,
                ns.ref,
                tok,
                skip_special=ns.skip_special,
                emit_json=ns.emit_json,
            )
            return 0
        if ns.cmd == "grade-niah":
            grade_niah(
                ns.out,
                ns.ref,
                tok,
                skip_special=ns.skip_special,
                emit_json=ns.emit_json,
            )
            return 0
        grade_humaneval(
            ns.out,
            ns.ref,
            tok,
            timeout_s=ns.timeout,
            skip_special=ns.skip_special,
            emit_json=ns.emit_json,
        )
        return 0

    ap.error(f"Unknown command: {ns.cmd}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
