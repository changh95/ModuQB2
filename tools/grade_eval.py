#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Decode and grade ModuQB2 evaluation JSONL outputs (core-7 quality + GSM8K accuracy + speed summary)."""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tokenizer import BpeDecoder, load_decoder  # noqa: E402


def check_bench7(name: str, text: str) -> tuple[bool, str]:
    s = text.strip()
    if len(s) < 4:
        return False, "empty"
    if "\ufffd" in s:
        return False, "replacement_char"
    if re.search(r"([^\s\-\=\*\#])\1{18,}", s):
        return False, "char_loop"
    if name == "EN1":
        ok = bool(re.search(r"RISC-V|instruction|open|processor|accelerator", s, re.I)) and len(s) >= 40
        return ok, "PASS" if ok else "FAIL(en1)"
    if name == "KO1":
        h = len(re.findall(r"[\uac00-\ud7a3]", s))
        return h >= 15, f"{'PASS' if h >= 15 else 'FAIL'}(hangul={h})"
    if name == "MATH":
        ok = bool(re.search(r"\b391\b", s))
        return ok, "PASS(391)" if ok else "FAIL(no_391)"
    if name == "CODE":
        ok = bool(re.search(r"def\s+fibonacci\s*\(", s)) and bool(re.search(r"\b(for|while)\b", s))
        return ok, "PASS(py_dp)" if ok else "FAIL(no_py_fib)"
    if name == "EN2":
        ok = len(s) >= 40 and bool(re.search(r"expert|compute|scal|efficien|capacit|spar|cost", s, re.I))
        return ok, "PASS" if ok else "FAIL(en2)"
    if name == "CODE2":
        ok = bool(re.search(r"vector\s*<\s*int\s*>", s)) and bool(re.search(r"\bwhile\b", s)) and bool(re.search(r"\bmid\b|/\s*2", s))
        return ok, "PASS(cpp_bsearch)" if ok else "FAIL(no_cpp_bsearch)"
    if name == "THINK":
        ok = bool(re.search(r"\b80\b", s))
        return ok, "PASS(80)" if ok else "FAIL(no_80)"
    return True, "PASS"


def extract_gsm_num(text: str) -> str | None:
    m = re.findall(r"####\s*([-+]?\$?\d[\d,]*(?:\.\d+)?)", text)
    if m:
        return m[-1].replace("$", "").replace(",", "").rstrip(".")
    m = re.findall(r"\\boxed\{([^}]+)\}", text)
    if m:
        nums = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", m[-1])
        if nums:
            return nums[-1].replace(",", "")
    nums = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", text)
    return nums[-1].replace(",", "") if nums else None


def parse_args(argv: list[str]) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Decode and grade ModuQB2 evaluation JSONL outputs.",
        usage="%(prog)s <out.jsonl> [ref.jsonl] [--ref FILE] [--tokenizer DIR]",
    )
    ap.add_argument("out_path", type=Path, help="Engine output JSONL with generated token IDs")
    ap.add_argument("ref_pos", nargs="?", type=Path, default=None, help="Optional reference JSONL with gold answers")
    ap.add_argument("--ref", dest="ref_opt", type=Path, default=None, help="Reference JSONL with gold answers (overrides positional ref)")
    ap.add_argument(
        "--tokenizer",
        dest="tokenizer",
        default=None,
        help="Tokenizer directory or vocab JSON (defaults to $MODUQB2_TOKENIZER_DIR)",
    )
    ap.add_argument("--skip-special", action="store_true", help="Omit control/special tokens when decoding")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    ns = parse_args(sys.argv[1:] if argv is None else argv)
    tok_src = ns.tokenizer or os.environ.get("MODUQB2_TOKENIZER_DIR")
    if not tok_src:
        print(
            "error: tokenizer path required; pass --tokenizer DIR or set MODUQB2_TOKENIZER_DIR",
            file=sys.stderr,
        )
        return 2

    out_path: Path = ns.out_path
    if not out_path.is_file():
        print(f"error: output file not found: {out_path}", file=sys.stderr)
        return 2

    ref_path: Path | None = ns.ref_opt if ns.ref_opt is not None else ns.ref_pos
    golds: dict[str, str] = {}
    if ref_path is not None:
        if not ref_path.is_file():
            print(f"error: reference file not found: {ref_path}", file=sys.stderr)
            return 2
        for line in ref_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if "gold" in r:
                golds[r["name"]] = str(r["gold"]).strip()

    tok: BpeDecoder = load_decoder(tok_src)
    b7_pass, b7_tot, b7_tps = 0, 0, []
    g_pass, g_tot, g_tps = 0, 0, []

    for line in out_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        name = r["name"]
        text = tok.decode(r["ids"], skip_special=ns.skip_special)
        tps = float(r.get("decode_tps", 0.0))
        if name.startswith("gsm8k-"):
            g_tot += 1
            if tps > 0:
                g_tps.append(tps)
            gold = golds.get(name, str(r.get("gold", "")).strip())
            ans = extract_gsm_num(text)
            ok = (ans == gold) if gold else False
            if ok:
                g_pass += 1
            snippet = text.replace("\n", " ")[-90:]
            print(f"[GSM8K] {name:10s} | {'PASS' if ok else 'FAIL'} (ans={ans} gold={gold}) | {tps:6.2f} tok/s | {len(r['ids']):3d} tok | ...{snippet}")
        else:
            b7_tot += 1
            if tps > 0:
                b7_tps.append(tps)
            ok, msg = check_bench7(name, text)
            if ok:
                b7_pass += 1
            snippet = text.replace("\n", " ")[:110]
            print(f"[CORE7] {name:10s} | {msg:18s} | {tps:6.2f} tok/s | {len(r['ids']):3d} tok | {snippet}")

    print("-" * 96)
    if b7_tot:
        avg7 = sum(b7_tps) / len(b7_tps) if b7_tps else 0.0
        peak7 = max(b7_tps) if b7_tps else 0.0
        print(f"CORE7 SUMMARY : {b7_pass}/{b7_tot} PASS | avg={avg7:.2f} tok/s | peak={peak7:.2f} tok/s")
    if g_tot:
        avgg = sum(g_tps) / len(g_tps) if g_tps else 0.0
        peakg = max(g_tps) if g_tps else 0.0
        print(f"GSM8K SUMMARY : {g_pass}/{g_tot} PASS | avg={avgg:.2f} tok/s | peak={peakg:.2f} tok/s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
