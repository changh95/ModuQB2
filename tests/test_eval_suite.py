#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Device-free, offline unit & CLI verification suite for `tools/eval_suite.py`.

Covers every subcommand (`gen-niah`, `gen-humaneval10`, `grade-gsm8k`,
`grade-niah`, `grade-humaneval`), all 4 chat templates (`ds41`, `inkling2`,
`nemochonk`, `hy41`), Tekken tokenizer loading, GSM8K edge cases (`### 48`,
`200 feet beyond 1000`, `\\boxed{}`, `Answer:`, `####`), NIAH length/depth
accuracy & non-repetitive filler, and HumanEval fenced/unfenced extraction &
isolated subprocess sandbox execution (pass, fail, syntax error, timeout).
"""
from __future__ import annotations

import base64
import io
import json
import subprocess
import sys
import tempfile
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import eval_suite  # noqa: E402
from tokenizer import BYTE_TO_UNICODE  # noqa: E402


# ---------------------------------------------------------------------------
# Offline Synthetic Tokenizer Fixtures (Zero external files or hardware)
# ---------------------------------------------------------------------------


def build_synthetic_bpe_dir(root: Path) -> Path:
    """Create a self-contained byte-level BPE tokenizer directory with all 4 arch specials."""
    tok_dir = root / "tok_bpe"
    tok_dir.mkdir(parents=True, exist_ok=True)

    # All 256 byte-level tokens guarantee lossless UTF-8 round-trip for any text.
    tokens: list[str] = [BYTE_TO_UNICODE[b] for b in range(256)]

    # Add common multi-char English / Python tokens + merges so BPE behaves realistically.
    merges: list[tuple[str, str]] = []
    common_words = [
        "the", "and", "for", "with", "from", "that", "this", "return", "def",
        "while", "else", "elif", "pass", "import", "range", "len", "int", "str",
        "list", "True", "False", "None", "feet", "beyond", "answer", "secret",
        "passkey", "archive", "controller", "memory", "latency", "throughput",
        "GB", "MHz", "us", "note", "log", "end", "ok", "ref",
    ]

    def _to_bpe(s: str) -> str:
        return "".join(BYTE_TO_UNICODE[b] for b in s.encode("utf-8"))

    tok_set = set(tokens)
    for raw in ["\n\n", "  ", "    "] + [" " + w for w in common_words] + common_words:
        mapped = _to_bpe(raw)
        cur = mapped[0]
        for ch in mapped[1:]:
            nxt = cur + ch
            if nxt not in tok_set:
                tokens.append(nxt)
                tok_set.add(nxt)
                merges.append((cur, ch))
            cur = nxt

    added_tokens: list[dict[str, Any]] = []
    for sp in eval_suite.ARCH_SPECIAL_TOKENS:
        if sp not in tok_set:
            idx = len(tokens)
            tokens.append(sp)
            tok_set.add(sp)
            added_tokens.append({"id": idx, "content": sp, "special": True})

    vocab = {tok: i for i, tok in enumerate(tokens)}
    (tok_dir / "vocab.json").write_text(json.dumps(vocab), encoding="utf-8")
    (tok_dir / "merges.txt").write_text(
        "#version: 0.2\n" + "\n".join(f"{a} {b}" for a, b in merges) + "\n",
        encoding="utf-8",
    )
    (tok_dir / "tokenizer.json").write_text(
        json.dumps(
            {
                "added_tokens": added_tokens,
                "special_ids": {
                    "bos": vocab["<｜begin▁of▁sentence｜>"],
                    "eos": vocab["<｜end▁of▁sentence｜>"],
                },
            }
        ),
        encoding="utf-8",
    )
    return tok_dir


def build_synthetic_tekken_dir(root: Path) -> Path:
    """Create a self-contained Mistral Tekken tokenizer directory (`tekken.json`)."""
    tok_dir = root / "tok_tekken"
    tok_dir.mkdir(parents=True, exist_ok=True)
    specials = [
        {"rank": 0, "token_str": "<unk>", "is_control": True},
        {"rank": 1, "token_str": "<s>", "is_control": True},
        {"rank": 2, "token_str": "</s>", "is_control": True},
        {"rank": 3, "token_str": "[INST]", "is_control": True},
        {"rank": 4, "token_str": "[/INST]", "is_control": True},
        {"rank": 17, "token_str": "[SYSTEM_PROMPT]", "is_control": True},
        {"rank": 18, "token_str": "[/SYSTEM_PROMPT]", "is_control": True},
        {"rank": 34, "token_str": "[THINK]", "is_control": False},
        {"rank": 35, "token_str": "[/THINK]", "is_control": False},
    ]
    vocab: list[dict[str, Any]] = [
        {
            "rank": b,
            "token_bytes": base64.b64encode(bytes([b])).decode("ascii"),
            "token_str": chr(b) if 32 <= b < 127 else None,
        }
        for b in range(256)
    ]
    extra_pieces = [b"\n\n", b" the", b" passkey", b" ok", b" log", b" end", b" note", b" ref"]
    for piece in extra_pieces:
        vocab.append(
            {
                "rank": len(vocab),
                "token_bytes": base64.b64encode(piece).decode("ascii"),
                "token_str": piece.decode("utf-8"),
            }
        )
    data = {
        "config": {"default_num_special_tokens": 64, "version": "v15"},
        "special_tokens": specials,
        "vocab": vocab,
    }
    (tok_dir / "tekken.json").write_text(json.dumps(data), encoding="utf-8")
    return tok_dir


def _run_cli(argv: list[str]) -> tuple[int, str]:
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = eval_suite.main(argv)
    return rc, buf.getvalue()


# ---------------------------------------------------------------------------
# Reference Solutions for all 10 HumanEval Tasks (mix of fenced & unfenced!)
# ---------------------------------------------------------------------------

REFERENCE_SOLUTIONS: dict[str, str] = {
    "fibonacci": (
        "```python\n"
        "def fibonacci(n: int) -> int:\n"
        "    a, b = 0, 1\n"
        "    for _ in range(n):\n"
        "        a, b = b, a + b\n"
        "    return a\n"
        "```\n"
    ),
    "is_prime": (
        "Here is an O(sqrt(n)) primality test:\n\n"
        "def is_prime(n: int) -> bool:\n"
        "    if n < 2:\n"
        "        return False\n"
        "    if n % 2 == 0:\n"
        "        return n == 2\n"
        "    d = 3\n"
        "    while d * d <= n:\n"
        "        if n % d == 0:\n"
        "            return False\n"
        "        d += 2\n"
        "    return True\n\n"
        "This handles negative numbers and Carmichael numbers cleanly."
    ),
    "merge_sorted": (
        "```python\n"
        "def merge_sorted(a: list[int], b: list[int]) -> list[int]:\n"
        "    i = j = 0\n"
        "    out = []\n"
        "    while i < len(a) and j < len(b):\n"
        "        if a[i] <= b[j]:\n"
        "            out.append(a[i])\n"
        "            i += 1\n"
        "        else:\n"
        "            out.append(b[j])\n"
        "            j += 1\n"
        "    out.extend(a[i:])\n"
        "    out.extend(b[j:])\n"
        "    return out\n"
        "```"
    ),
    "valid_parens": (
        "```\n"
        "def valid_parens(s: str) -> bool:\n"
        "    pairs = {')': '(', ']': '[', '}': '{'}\n"
        "    stack = []\n"
        "    for ch in s:\n"
        "        if ch in '([{':\n"
        "            stack.append(ch)\n"
        "        elif ch in pairs:\n"
        "            if not stack or stack.pop() != pairs[ch]:\n"
        "                return False\n"
        "    return not stack\n"
        "```"
    ),
    "binary_search": (
        "def binary_search(nums: list[int], target: int) -> int:\n"
        "    lo, hi = 0, len(nums) - 1\n"
        "    while lo <= hi:\n"
        "        mid = (lo + hi) // 2\n"
        "        if nums[mid] == target:\n"
        "            return mid\n"
        "        if nums[mid] < target:\n"
        "            lo = mid + 1\n"
        "        else:\n"
        "            hi = mid - 1\n"
        "    return -1<｜end▁of▁sentence｜>"
    ),
    "two_sum": (
        "<think>Use a hash map for O(n) lookup.</think>\n"
        "```python\n"
        "def two_sum(nums: list[int], target: int) -> list[int]:\n"
        "    seen = {}\n"
        "    for i, x in enumerate(nums):\n"
        "        if target - x in seen:\n"
        "            return [seen[target - x], i]\n"
        "        seen[x] = i\n"
        "    return []\n"
        "```"
    ),
    "lcs_len": (
        "```py\n"
        "def lcs_len(a: str, b: str) -> int:\n"
        "    m, n = len(a), len(b)\n"
        "    dp = [0] * (n + 1)\n"
        "    for i in range(1, m + 1):\n"
        "        prev = 0\n"
        "        for j in range(1, n + 1):\n"
        "            cur = dp[j]\n"
        "            if a[i - 1] == b[j - 1]:\n"
        "                dp[j] = prev + 1\n"
        "            elif dp[j - 1] > dp[j]:\n"
        "                dp[j] = dp[j - 1]\n"
        "            prev = cur\n"
        "    return dp[n]\n"
        "```"
    ),
    "flatten_list": (
        "```python\n"
        "def flatten_list(nested: list) -> list:\n"
        "    out = []\n"
        "    for item in nested:\n"
        "        if isinstance(item, list):\n"
        "            out.extend(flatten_list(item))\n"
        "        else:\n"
        "            out.append(item)\n"
        "    return out\n"
        "```"
    ),
    "rle_encode": (
        "Sure! Here is an unclosed fenced block (truncated right at max_new):\n"
        "```python\n"
        "def rle_encode(s: str) -> list[tuple[str, int]]:\n"
        "    if not s:\n"
        "        return []\n"
        "    out = []\n"
        "    cur, cnt = s[0], 1\n"
        "    for ch in s[1:]:\n"
        "        if ch == cur:\n"
        "            cnt += 1\n"
        "        else:\n"
        "            out.append((cur, cnt))\n"
        "            cur, cnt = ch, 1\n"
        "    out.append((cur, cnt))\n"
        "    return out\n"
    ),
    "gcd_list": (
        "We define a small helper and fold over the input list:\n\n"
        "def _gcd2(a: int, b: int) -> int:\n"
        "    a, b = abs(a), abs(b)\n"
        "    while b:\n"
        "        a, b = b, a % b\n"
        "    return a\n\n"
        "def gcd_list(nums: list[int]) -> int:\n"
        "    res = abs(nums[0])\n"
        "    for x in nums[1:]:\n"
        "        res = _gcd2(res, x)\n"
        "    return res\n\n"
        "Complexity is O(n log M)."
    ),
}


# ---------------------------------------------------------------------------
# Test Cases
# ---------------------------------------------------------------------------


def test_chat_templates_and_tekken(bpe_dir: Path, tekken_dir: Path) -> None:
    tok = eval_suite.load_tokenizer(bpe_dir)
    expected_markers = {
        "ds41": ("<｜begin▁of▁sentence｜>", "<｜User｜>", "<｜Assistant｜>", "</think>"),
        "inkling2": ("<|message_system|>", "<|message_user|>", "<|message_model|>", "<|content_text|>"),
        "nemochonk": ("<s>", "[INST]", "[/INST]"),
        "hy41": ("<｜hy_start:opensource｜>", "<｜hy_middle:opensource｜>", "<｜hy_end:opensource｜>", "</think:opensource>"),
    }
    for arch, markers in expected_markers.items():
        text, ids = eval_suite.format_chat_prompt(tok, "Ping check 123", arch=arch)
        dec = tok.decode(ids, skip_special=False)
        assert dec == text, f"Round-trip mismatch for {arch}"
        for m in markers:
            assert m in text, f"Missing marker {m} in {arch} template"
            assert tok.token_to_id[m] in ids, f"Special token {m} was not encoded as single ID for {arch}"

        # Thinking mode check
        t_text, t_ids = eval_suite.format_chat_prompt(tok, "Ping", arch=arch, thinking=True)
        assert tok.decode(t_ids, skip_special=False) == t_text
        assert t_text != text

    # Tekken tokenizer loading & nemochonk encoding round-trip
    ttok = eval_suite.load_tokenizer(tekken_dir)
    n_text, n_ids = eval_suite.format_chat_prompt(ttok, "Hello nemochonk 42", arch="nemochonk")
    assert n_ids[0] == 1 and 3 in n_ids and 4 in n_ids  # <s>, [INST], [/INST]
    assert ttok.decode(n_ids, skip_special=False) == n_text
    assert ttok.decode(n_ids, skip_special=True) == "Hello nemochonk 42"
    print("[PASS] Chat templates (ds41/inkling2/nemochonk/hy41) & Tekken tokenizer verified")


def test_gen_niah_cli_lengths_depths_determinism(bpe_dir: Path, tmp: Path) -> None:
    tok = eval_suite.load_tokenizer(bpe_dir)
    needle = "COBALT-7492-QUARTZ"

    # 1. Exact prompt length accuracy across 4K, 16K, 32K, 64K, 128K!
    for spec, expected_len in [
        ("4096", 4096),
        ("16K", 16384),
        ("32K", 32768),
        ("64K", 65536),
        ("128K", 131072),
    ]:
        out_file = tmp / f"niah_{expected_len}.jsonl"
        rc, stdout = _run_cli(
            [
                "gen-niah",
                "--len", spec,
                "--needle", needle,
                "--depth", "0.5",
                "--arch", "ds41",
                "--tokenizer", str(bpe_dir),
                "--out", str(out_file),
            ]
        )
        assert rc == 0 and "[GEN-NIAH]" in stdout
        recs = [json.loads(ln) for ln in out_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(recs) == 1
        rec = recs[0]
        actual = len(rec["prompt_ids"])
        assert actual == rec["actual_len"] == expected_len, (
            f"Length mismatch for {spec}: got {actual}, expected {expected_len}"
        )
        assert abs(rec["actual_depth"] - 0.5) <= 0.02, f"Depth drift: {rec['actual_depth']}"

    # 2. Verify determinism, non-repetitive paragraphs, and exact needle embedding on 4K prompt
    f_a = tmp / "niah_det_a.jsonl"
    f_b = tmp / "niah_det_b.jsonl"
    for f in (f_a, f_b):
        rc, _ = _run_cli(
            [
                "gen-niah",
                "--len", "4096",
                "--needle", needle,
                "--depth", "0.5",
                "--arch", "inkling2",
                "--seed", "1337",
                "--tokenizer", str(bpe_dir),
                "--out", str(f),
            ]
        )
        assert rc == 0
    rec_a = json.loads(f_a.read_text(encoding="utf-8").splitlines()[0])
    rec_b = json.loads(f_b.read_text(encoding="utf-8").splitlines()[0])
    assert rec_a["prompt_ids"] == rec_b["prompt_ids"], "gen-niah is not deterministic!"

    decoded = tok.decode(rec_a["prompt_ids"], skip_special=True)
    assert needle in decoded, "Needle missing from decoded NIAH prompt!"
    archive_body = decoded.split("--- ARCHIVE START ---", 1)[1].split("--- ARCHIVE END ---", 1)[0]
    paragraphs = [p.strip() for p in archive_body.split("\n\n") if p.strip() and needle not in p]
    assert len(paragraphs) >= 10, f"Too few filler paragraphs: {len(paragraphs)}"
    assert len(set(paragraphs)) == len(paragraphs), "Filler paragraphs must be non-repetitive!"

    # 3. Verify depth sweep monotonicity (0.0 -> 0.25 -> 0.5 -> 0.75 -> 1.0) + all 4 archs
    positions: list[int] = []
    for d in (0.0, 0.25, 0.5, 0.75, 1.0):
        r = eval_suite.generate_niah_prompt(tok, target_len=4096, needle=needle, depth=d, arch="hy41")
        assert len(r["prompt_ids"]) == 4096
        assert abs(r["actual_depth"] - d) <= 0.02, f"Depth {d}: got {r['actual_depth']}"
        positions.append(r["needle_token_pos"])
    assert positions == sorted(positions) and positions[0] < positions[2] < positions[-1], (
        f"Needle positions not strictly increasing with depth: {positions}"
    )

    for arch in ("ds41", "inkling2", "nemochonk", "hy41"):
        out_arch = tmp / f"niah_{arch}.jsonl"
        rc, _ = _run_cli(
            [
                "gen-niah",
                "--len", "1024",
                "--needle", "ARCH-9911",
                "--depth", "0.3",
                "--arch", arch,
                "--tokenizer", str(bpe_dir),
                "--out", str(out_arch),
            ]
        )
        assert rc == 0
        r = json.loads(out_arch.read_text(encoding="utf-8").splitlines()[0])
        assert r["arch"] == arch and len(r["prompt_ids"]) == 1024
    print("[PASS] gen-niah verified (4K/16K/32K/64K/128K exact length, depths 0.0..1.0, deterministic, non-repetitive)")


def test_grade_gsm8k_edge_cases_and_cli(bpe_dir: Path, tmp: Path) -> None:
    # 1. Unit tests on tricky extraction cases
    cases = [
        # (text, expected_strict, expected_semantic, expected_method_prefix)
        ("Step 1: 9 * 2 = 18.\n#### 18", "18", "18", "hash4"),
        ("Total profit = $70,000.\n#### $70,000", "70000", "70000", "hash4"),
        ("Calculation: 6 * 8 = 48.\n### 48", None, "48", "hash3"),
        ("Calculation: 6 * 8 = 48.\n### 48<｜end▁of▁sentence｜>", None, "48", "hash3"),
        ("Done!\n### $1,250", None, "1250", "hash3"),
        ("### Step 1: 6 * 8 = 48\n### 2. Conclusion\nThe answer is 48.", None, "48", "answer_label"),
        ("Therefore the answer is \\boxed{540}.", None, "540", "boxed"),
        ("Thus \\boxed{\\text{$70,000}}.", None, "70000", "boxed"),
        ("So \\boxed{1200 - 1000 = 200}.", None, "200", "boxed"),
        ("**Final answer:** 460", None, "460", "answer_label"),
        ("Answer: 200 feet beyond 1000.", None, "200", "answer_label"),
        ("200 feet beyond 1000", None, "200", "final_comparative"),
        ("Therefore, Polly can stand 200 feet beyond 1000.", None, "200", "final_comparative"),
        (
            "Polly throws 3 * 400 = 1200 feet, so she can stand 200 feet beyond the dragon's 1000-foot flame reach.",
            None,
            "200",
            "final_comparative",
        ),
        ("She has 15 dollars more than 50.", None, "15", "final_comparative"),
        ("1200 - 1000 = 200 feet.\nDone!", None, "200", "final_eq"),
        ("Eliza earns $460 in total for the 45-hour week.", None, "460", "final_clause"),
        ("The net change is -15 degrees.", None, "-15", "final_clause"),
        ("Final count: 48.00", None, "48", "final_num"),
        ("<think>Maybe 999?</think>6 * 8 = 48.\n### 48", None, "48", "hash3"),
        ("No numbers at all.", None, None, "none"),
    ]
    for txt, exp_s, exp_sem, exp_m in cases:
        got_s = eval_suite.extract_gsm8k_strict(txt)
        got_sem, got_m = eval_suite.extract_gsm8k_semantic(txt)
        assert got_s == exp_s, f"Strict mismatch on {txt!r}: got={got_s!r} exp={exp_s!r}"
        assert got_sem == exp_sem, f"Semantic mismatch on {txt!r}: got={got_sem!r} ({got_m}) exp={exp_sem!r}"
        assert got_m == exp_m, f"Method mismatch on {txt!r}: got={got_m!r} exp={exp_m!r}"

    # 2. End-to-end CLI test with tokenized outputs
    tok = eval_suite.load_tokenizer(bpe_dir)
    ref_recs = [
        {"name": "gsm8k-000", "gold": "18"},
        {"name": "gsm8k-001", "gold": "48"},
        {"name": "gsm8k-002", "gold": "200"},
        {"name": "gsm8k-003", "gold": "70000"},
        {"name": "gsm8k-004", "gold": "460"},
        {"name": "gsm8k-005", "gold": "99"},
    ]
    out_texts = [
        ("gsm8k-000", "9 * 2 = 18.\n#### 18", 120.0),
        ("gsm8k-001", "6 * 8 = 48.\n### 48", 140.0),
        ("gsm8k-002", "With the sapphire she throws 1200 feet, which is 200 feet beyond 1000.", 160.0),
        ("gsm8k-003", "Profit is \\boxed{$70,000}.", 130.0),
        ("gsm8k-004", "**Final answer:** 460", 150.0),
        ("gsm8k-005", "I think it is #### 42", 110.0),  # intentional wrong answer
    ]
    ref_path = tmp / "gsm8k_ref.jsonl"
    out_path = tmp / "gsm8k_out.jsonl"
    ref_path.write_text("\n".join(json.dumps(r) for r in ref_recs) + "\n", encoding="utf-8")
    out_recs = [
        {"name": nm, "ids": eval_suite.encode_plain(tok, txt), "decode_tps": tps}
        for nm, txt, tps in out_texts
    ]
    out_path.write_text("\n".join(json.dumps(r) for r in out_recs) + "\n", encoding="utf-8")

    rc, stdout = _run_cli(
        [
            "grade-gsm8k",
            "--out", str(out_path),
            "--ref", str(ref_path),
            "--tokenizer", str(bpe_dir),
        ]
    )
    assert rc == 0
    assert "GSM8K STRICT (####) : 1/6 PASS" in stdout, stdout
    assert "GSM8K SEMANTIC      : 5/6 PASS" in stdout, stdout
    assert "avg=135.00 tok/s" in stdout and "peak=160.00 tok/s" in stdout, stdout

    rc_j, stdout_j = _run_cli(
        [
            "grade-gsm8k",
            "--out", str(out_path),
            "--ref", str(ref_path),
            "--tokenizer", str(bpe_dir),
            "--json",
        ]
    )
    assert rc_j == 0
    j = json.loads(stdout_j)
    assert j["strict_pass"] == 1 and j["semantic_pass"] == 5 and j["total"] == 6
    assert abs(j["avg_decode_tps"] - 135.0) < 1e-6 and abs(j["peak_decode_tps"] - 160.0) < 1e-6
    print("[PASS] grade-gsm8k verified (####, ### 48, \\boxed{}, Answer:, '200 feet beyond 1000', strict vs semantic)")


def test_grade_niah_cli_and_boundaries(bpe_dir: Path, tmp: Path) -> None:
    # 1. Exact needle boundary unit tests
    assert eval_suite.check_niah_needle("COBALT-7492-QUARTZ", "COBALT-7492-QUARTZ") is True
    assert eval_suite.check_niah_needle("COBALT-7492-QUARTZ<｜end▁of▁sentence｜>", "COBALT-7492-QUARTZ") is True
    assert eval_suite.check_niah_needle("The passkey is **COBALT-7492-QUARTZ**.<|content_model_end_sampling|>", "COBALT-7492-QUARTZ") is True
    assert eval_suite.check_niah_needle("cobalt-7492-quartz", "COBALT-7492-QUARTZ") is False
    assert eval_suite.check_niah_needle("COBALT-7492-QUARTZ-EXTRA", "COBALT-7492-QUARTZ") is False
    assert eval_suite.check_niah_needle("14928170", "492817") is False
    assert eval_suite.check_niah_needle("Code: 492817!", "492817") is True
    assert eval_suite.check_niah_needle("<think>COBALT-7492-QUARTZ</think>Unknown", "COBALT-7492-QUARTZ") is False
    assert eval_suite.check_niah_needle("<think>found it</think>COBALT-7492-QUARTZ", "COBALT-7492-QUARTZ") is True

    # 2. End-to-end CLI test (gen-niah -> simulated engine out -> grade-niah)
    tok = eval_suite.load_tokenizer(bpe_dir)
    ref_path = tmp / "niah_ref.jsonl"
    rc, _ = _run_cli(
        [
            "gen-niah",
            "--len", "1024,2048",
            "--needle", "ZEPHYR-8831-DELTA",
            "--depth", "0.5",
            "--arch", "ds41",
            "--tokenizer", str(bpe_dir),
            "--out", str(ref_path),
        ]
    )
    assert rc == 0
    ref_recs = [json.loads(ln) for ln in ref_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(ref_recs) == 2

    out_recs = [
        {
            "name": ref_recs[0]["name"],
            "prompt_ids": ref_recs[0]["prompt_ids"],
            "ids": eval_suite.encode_plain(tok, "The secret passkey is ZEPHYR-8831-DELTA."),
            "prefill_ms": 500.0,  # 1024 / 0.5s = 2048.0 tok/s
            "decode_tps": 142.5,
        },
        {
            "name": ref_recs[1]["name"],
            "prompt_ids": ref_recs[1]["prompt_ids"],
            "ids": eval_suite.encode_plain(tok, "ZEPHYR-8831-WRONG"),
            "prefill_ms": 800.0,  # 2048 / 0.8s = 2560.0 tok/s
            "decode_tps": 137.5,
        },
    ]
    out_path = tmp / "niah_out.jsonl"
    out_path.write_text("\n".join(json.dumps(r) for r in out_recs) + "\n", encoding="utf-8")

    rc, stdout = _run_cli(
        [
            "grade-niah",
            "--out", str(out_path),
            "--ref", str(ref_path),
            "--tokenizer", str(bpe_dir),
        ]
    )
    assert rc == 0
    assert "NIAH SUMMARY : 1/2 PASS ( 50.0%)" in stdout, stdout
    assert "prefill avg=2304.00 peak=2560.00 tok/s" in stdout, stdout
    assert "decode avg=140.00 peak=142.50 tok/s" in stdout, stdout
    print("[PASS] grade-niah verified (exact needle boundary matching + prefill/decode tok/s)")


def test_gen_and_grade_humaneval10(bpe_dir: Path, tmp: Path) -> None:
    tok = eval_suite.load_tokenizer(bpe_dir)
    ref_path = tmp / "humaneval10_ref.jsonl"

    rc, stdout = _run_cli(
        [
            "gen-humaneval10",
            "--arch", "ds41",
            "--tokenizer", str(bpe_dir),
            "--out", str(ref_path),
        ]
    )
    assert rc == 0 and "Wrote 10 tasks" in stdout

    ref_recs = [json.loads(ln) for ln in ref_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(ref_recs) == 10
    expected_tasks = [
        "fibonacci", "is_prime", "merge_sorted", "valid_parens", "binary_search",
        "two_sum", "lcs_len", "flatten_list", "rle_encode", "gcd_list",
    ]
    assert [r["entry_point"] for r in ref_recs] == expected_tasks
    for r in ref_recs:
        assert len(r["prompt_ids"]) > 10 and "assert " in r["tests"]

    # 1. All 10 passing (mix of fenced, unlabeled fenced, unclosed fenced, unfenced + prose + helper!)
    out_pass_path = tmp / "humaneval10_pass.jsonl"
    pass_recs = []
    for i, r in enumerate(ref_recs):
        sol = REFERENCE_SOLUTIONS[r["entry_point"]]
        pass_recs.append(
            {
                "name": r["name"],
                "ids": eval_suite.encode_with_specials(tok, sol),
                "decode_tps": 100.0 + i * 10.0,  # avg=145.0, peak=190.0
            }
        )
    out_pass_path.write_text("\n".join(json.dumps(x) for x in pass_recs) + "\n", encoding="utf-8")

    rc, stdout = _run_cli(
        [
            "grade-humaneval",
            "--out", str(out_pass_path),
            "--ref", str(ref_path),
            "--tokenizer", str(bpe_dir),
        ]
    )
    assert rc == 0
    assert "HUMANEVAL SUMMARY : pass@1 = 10/10 (100.0%)" in stdout, stdout
    assert "avg=145.00 tok/s | peak=190.00 tok/s" in stdout, stdout

    # 2. Mixed pass / wrong answer / syntax error / missing entry point / infinite-loop timeout
    mixed_outputs = [
        # PASS (fenced)
        (ref_recs[0]["name"], REFERENCE_SOLUTIONS["fibonacci"], 120.0),
        # PASS (unfenced + prose)
        (ref_recs[1]["name"], REFERENCE_SOLUTIONS["is_prime"], 130.0),
        # FAIL (wrong logic -> AssertionError)
        (ref_recs[2]["name"], "```python\ndef merge_sorted(a, b):\n    return a + b\n```", 110.0),
        # FAIL (SyntaxError)
        (ref_recs[3]["name"], "```python\ndef valid_parens(s):\n    return (\n```", 105.0),
        # FAIL (MissingEntryPoint)
        (ref_recs[4]["name"], "```python\ndef wrong_name(nums, target):\n    return -1\n```", 115.0),
        # FAIL (Timeout via infinite loop inside isolated subprocess!)
        (ref_recs[5]["name"], "```python\ndef two_sum(nums, target):\n    while True:\n        pass\n```", 140.0),
    ]
    out_mix_path = tmp / "humaneval_mix.jsonl"
    out_mix_path.write_text(
        "\n".join(
            json.dumps({"name": nm, "ids": eval_suite.encode_plain(tok, txt), "decode_tps": tps})
            for nm, txt, tps in mixed_outputs
        )
        + "\n",
        encoding="utf-8",
    )

    rc, stdout_j = _run_cli(
        [
            "grade-humaneval",
            "--out", str(out_mix_path),
            "--ref", str(ref_path),
            "--tokenizer", str(bpe_dir),
            "--timeout", "0.5",
            "--json",
        ]
    )
    assert rc == 0
    res = json.loads(stdout_j)
    assert res["pass"] == 2 and res["total"] == 6, res
    statuses = {it["name"]: it["status"] for it in res["items"]}
    assert statuses[ref_recs[0]["name"]] == "PASS"
    assert statuses[ref_recs[1]["name"]] == "PASS"
    assert "AssertionError" in statuses[ref_recs[2]["name"]]
    assert "SyntaxError" in statuses[ref_recs[3]["name"]]
    assert "MissingEntryPoint" in statuses[ref_recs[4]["name"]]
    assert "TIMEOUT" in statuses[ref_recs[5]["name"]]
    assert abs(res["avg_decode_tps"] - 120.0) < 1e-6 and abs(res["peak_decode_tps"] - 140.0) < 1e-6
    print("[PASS] gen-humaneval10 & grade-humaneval verified (10/10 fenced+unfenced pass@1, fail/syntax/missing/timeout sandbox)")


def test_cli_subprocess_entrypoint(bpe_dir: Path, tmp: Path) -> None:
    script = str(ROOT / "tools" / "eval_suite.py")
    p_help = subprocess.run([sys.executable, script, "--help"], capture_output=True, text=True, timeout=10.0)
    assert p_help.returncode == 0
    for cmd in ("gen-niah", "gen-humaneval10", "grade-gsm8k", "grade-niah", "grade-humaneval"):
        assert cmd in p_help.stdout, f"Missing subcommand {cmd} in --help output"

    out_niah = tmp / "subproc_niah.jsonl"
    p_gen = subprocess.run(
        [
            sys.executable, script, "gen-niah",
            "--len", "4096", "--needle", "SUBPROC-777", "--depth", "0.5",
            "--arch", "ds41", "--tokenizer", str(bpe_dir), "--out", str(out_niah),
        ],
        capture_output=True,
        text=True,
        timeout=15.0,
    )
    assert p_gen.returncode == 0 and out_niah.is_file(), p_gen.stderr
    rec = json.loads(out_niah.read_text(encoding="utf-8").splitlines()[0])
    assert len(rec["prompt_ids"]) == 4096

    # Missing file returns clean non-zero exit code 2
    p_bad = subprocess.run(
        [sys.executable, script, "grade-gsm8k", "--out", str(tmp / "does_not_exist.jsonl")],
        capture_output=True,
        text=True,
        timeout=10.0,
    )
    assert p_bad.returncode == 2
    print("[PASS] CLI subprocess entrypoint verified (--help, gen-niah 4K, error exit code)")


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="moduqb2_eval_test_") as td:
        tmp = Path(td)
        bpe_dir = build_synthetic_bpe_dir(tmp)
        tekken_dir = build_synthetic_tekken_dir(tmp)

        test_chat_templates_and_tekken(bpe_dir, tekken_dir)
        test_gen_niah_cli_lengths_depths_determinism(bpe_dir, tmp)
        test_grade_gsm8k_edge_cases_and_cli(bpe_dir, tmp)
        test_grade_niah_cli_and_boundaries(bpe_dir, tmp)
        test_gen_and_grade_humaneval10(bpe_dir, tmp)
        test_cli_subprocess_entrypoint(bpe_dir, tmp)

    print("=== ALL eval_suite.py TESTS PASSED (6/6 suites, 100%) ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
