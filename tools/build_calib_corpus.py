#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Build a real multi-domain calibration corpus for DeepSeek-V4.1-Flash (TaSQ / OptR).

Fetches 100% real public multi-domain text (zero synthetic boilerplate),
tokenizes with `tools/tokenizer.py` (`load_decoder`), prepends BOS token `0` to
each window, and slices into exact disjoint 2,048-token windows with balanced
deterministic `train` / `val` splits across three domains:

  - General Prose / Encyclopedia (`wikitext103`, 12 windows = 24,576 tokens: 10 train, 2 val)
      Salesforce/wikitext (`wikitext-103-raw-v1`, `train` split via HF Datasets Server)
  - Math & Reasoning (`gsm8k`, 12 windows = 24,576 tokens: 10 train, 2 val)
      openai/gsm8k (`main`, `train` split via HF Datasets Server; zero test overlap)
  - Python Code (`codeparrot`, 8 windows = 16,384 tokens: 6 train, 2 val)
      codeparrot/codeparrot-clean-valid (`file-000000000054.json.gz` via `hf_hub_download`,
      exact TaSQ Sec. 5.1 dataset)

Output JSONL schema (one record per line):
  {"name": "calib_prose_00", "domain": "wikitext103", "split": "train", "prompt_ids": [0, ...]}
"""
from __future__ import annotations

import argparse
import collections
import gzip
import hashlib
import json
import math
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tokenizer import BpeDecoder, load_decoder  # noqa: E402

DEFAULT_TOKENIZER = "/home/ttuser/experiments/strata/strata-data/tokenizer-ds41-1214"
DEFAULT_OUT = "/home/ttuser/experiments/strata/strata-data/calib/ds41_calib_32x2048.jsonl"
DEFAULT_WINDOW_LEN = 2048
DEFAULT_PROSE_WINDOWS = 12
DEFAULT_MATH_WINDOWS = 12
DEFAULT_CODE_WINDOWS = 8
DEFAULT_VAL_PER_DOMAIN = 2
DEFAULT_GSM8K_MIN_ROWS = 600

HF_DATASETS_SERVER = "https://datasets-server.huggingface.co/rows"
CODEPARROT_REPO = "codeparrot/codeparrot-clean-valid"
CODEPARROT_FILE = "file-000000000054.json.gz"
USER_AGENT = "ModuQB2-CalibBuilder/1.0"

# Matches WikiText-103 top-level article headers such as " = Valkyria Chronicles III = "
# while excluding subsection headers (" = = Gameplay = = ").
_WIKI_TOP_HEADER_RE = re.compile(r"^\s*=\s+[^=].*?[^=]\s+=\s*$")


def _fetch_hf_rows(
    dataset: str,
    config: str,
    split: str,
    offset: int,
    length: int = 100,
    *,
    retries: int = 6,
    timeout: float = 30.0,
) -> list[dict[str, Any]]:
    """Fetch one page of rows from the HuggingFace Datasets Server REST API."""
    params = urllib.parse.urlencode(
        {
            "dataset": dataset,
            "config": config,
            "split": split,
            "offset": offset,
            "length": length,
        }
    )
    url = f"{HF_DATASETS_SERVER}?{params}"
    last_err: Exception | None = None

    for attempt in range(retries):
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            rows = payload.get("rows")
            if not isinstance(rows, list):
                raise RuntimeError(f"Unexpected payload from {url}: missing 'rows' list")
            return [entry["row"] for entry in rows if isinstance(entry, dict) and isinstance(entry.get("row"), dict)]
        except urllib.error.HTTPError as exc:
            last_err = exc
            if exc.code in (429, 500, 502, 503, 504) and attempt + 1 < retries:
                retry_after = exc.headers.get("Retry-After") if exc.headers else None
                delay = float(retry_after) if (retry_after and retry_after.isdigit()) else (2.0 * (2**attempt))
                delay = min(delay, 60.0)
                print(
                    f"[warn] HTTP {exc.code} fetching {dataset} offset={offset}; retrying in {delay:.1f}s "
                    f"(attempt {attempt + 1}/{retries})",
                    file=sys.stderr,
                )
                time.sleep(delay)
                continue
            raise RuntimeError(f"HTTP {exc.code} fetching {url}: {exc}") from exc
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            last_err = exc
            if attempt + 1 < retries:
                delay = min(2.0 * (2**attempt), 30.0)
                print(
                    f"[warn] {type(exc).__name__} fetching {dataset} offset={offset}; retrying in {delay:.1f}s "
                    f"(attempt {attempt + 1}/{retries})",
                    file=sys.stderr,
                )
                time.sleep(delay)
                continue
            raise RuntimeError(f"Failed to fetch {url}: {exc}") from exc

    raise RuntimeError(f"Exhausted retries fetching {url}: {last_err}")


def _iter_wikitext103_articles(
    *,
    start_offset: int = 0,
    page_size: int = 100,
    max_rows: int = 20000,
    polite_delay_s: float = 0.2,
) -> Iterator[str]:
    """Stream clean contiguous WikiText-103 train articles with empty lines removed."""
    cur_lines: list[str] = []
    offset = start_offset
    fetched = 0

    while fetched < max_rows:
        rows = _fetch_hf_rows(
            "Salesforce/wikitext",
            "wikitext-103-raw-v1",
            "train",
            offset=offset,
            length=page_size,
        )
        if not rows:
            break
        fetched += len(rows)
        offset += len(rows)

        for row in rows:
            raw = str(row.get("text", ""))
            line = raw.strip()
            if not line:
                continue
            if _WIKI_TOP_HEADER_RE.match(line):
                if cur_lines:
                    article = "\n".join(cur_lines)
                    if len(article) >= 200:
                        yield article
                cur_lines = [line]
            else:
                cur_lines.append(line)

        if polite_delay_s > 0:
            time.sleep(polite_delay_s)

    if cur_lines:
        article = "\n".join(cur_lines)
        if len(article) >= 200:
            yield article


def _fetch_gsm8k_train_items(
    min_rows: int = DEFAULT_GSM8K_MIN_ROWS,
    *,
    page_size: int = 100,
    polite_delay_s: float = 0.2,
) -> list[str]:
    """Fetch real GSM8K train Q&As formatted as `question\\nanswer` (zero test overlap)."""
    items: list[str] = []
    offset = 0
    while len(items) < min_rows:
        rows = _fetch_hf_rows(
            "openai/gsm8k",
            "main",
            "train",
            offset=offset,
            length=page_size,
        )
        if not rows:
            break
        offset += len(rows)
        for row in rows:
            q = str(row.get("question", "")).strip()
            a = str(row.get("answer", "")).strip()
            if q and a:
                items.append(f"{q}\n{a}")
        if polite_delay_s > 0 and len(items) < min_rows:
            time.sleep(polite_delay_s)

    if len(items) < min_rows:
        raise RuntimeError(f"Expected at least {min_rows} GSM8K train rows, got {len(items)}")
    return items


def _is_clean_python_source(text: str) -> bool:
    """Filter for genuine, readable, non-degenerate Python source files."""
    if len(text) < 400:
        return False
    if not ("def " in text or "class " in text or "import " in text):
        return False
    lines = text.splitlines()
    if len(lines) < 15:
        return False
    avg_line_len = len(text) / max(len(lines), 1)
    if avg_line_len > 140.0:
        return False
    if max(len(ln) for ln in lines) > 500:
        return False
    # Reject minified/encoded data blobs or binary garbage.
    printable = sum(1 for ch in text if ch.isprintable() or ch in "\n\r\t")
    if printable / len(text) < 0.98:
        return False
    alpha = sum(1 for ch in text if ch.isalpha())
    if alpha / len(text) < 0.35:
        return False
    # Ensure actual Python code appears within the opening portion (not only a huge license wall).
    head = text[:2000]
    if not ("def " in head or "class " in head or "import " in head):
        return False
    return True


def _iter_codeparrot_files() -> Iterator[str]:
    """Stream clean Python files from `codeparrot/codeparrot-clean-valid` via `hf_hub_download`."""
    from huggingface_hub import hf_hub_download

    local_path = hf_hub_download(
        repo_id=CODEPARROT_REPO,
        filename=CODEPARROT_FILE,
        repo_type="dataset",
    )
    with gzip.open(local_path, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            content = obj.get("content")
            if not isinstance(content, str):
                continue
            cleaned = content.replace("\r\n", "\n").replace("\r", "\n").strip()
            if _is_clean_python_source(cleaned):
                yield cleaned


def _pack_disjoint_windows(
    docs: Iterable[str],
    tok: BpeDecoder,
    n_windows: int,
    window_len: int,
    bos_id: int,
    *,
    seen_hashes: set[bytes] | None = None,
    sep: str = "\n\n",
) -> tuple[list[list[int]], int]:
    """Pack distinct documents into `n_windows` disjoint `window_len`-token windows.

    Every window starts with `bos_id` followed by `window_len - 1` clean,
    non-special content tokens beginning on a fresh document boundary. No
    document is ever shared across two windows.
    """
    if n_windows <= 0:
        return [], 0
    body_len = window_len - 1
    if body_len <= 0:
        raise ValueError(f"window_len must be >= 2, got {window_len}")

    sep_ids = tok.encode(sep, add_bos=False)
    special_ids = tok.special_ids
    hashes = seen_hashes if seen_hashes is not None else set()

    windows: list[list[int]] = []
    buf: list[int] = []
    docs_used = 0

    for raw_doc in docs:
        doc = raw_doc.replace("\r\n", "\n").replace("\r", "\n").strip()
        if not doc:
            continue
        digest = hashlib.sha256(doc.encode("utf-8")).digest()
        if digest in hashes:
            continue

        ids = tok.encode(doc, add_bos=False)
        if not ids:
            continue
        if any(tid in special_ids for tid in ids):
            continue

        hashes.add(digest)
        docs_used += 1
        if buf:
            buf.extend(sep_ids)
        buf.extend(ids)

        if len(buf) >= body_len:
            windows.append([bos_id] + buf[:body_len])
            buf.clear()
            if len(windows) >= n_windows:
                break

    if len(windows) < n_windows:
        raise RuntimeError(
            f"Source exhausted after {docs_used} docs: built only {len(windows)}/{n_windows} windows "
            f"(refusing synthetic fallback)"
        )
    return windows, docs_used


def _shannon_entropy_bits(token_ids: Sequence[int]) -> float:
    """Compute empirical unigram Shannon entropy (bits/token) of a token sequence."""
    n = len(token_ids)
    if n == 0:
        return 0.0
    counts = collections.Counter(token_ids)
    return -sum((c / n) * math.log2(c / n) for c in counts.values())


def verify_corpus(
    out_path: Path,
    tok: BpeDecoder,
    *,
    expected_total: int,
    window_len: int,
    bos_id: int,
    expected_domains: dict[str, tuple[int, int]],
) -> dict[str, Any]:
    """Read back the written JSONL corpus and strictly assert all structural & quality checks."""
    if not out_path.is_file():
        raise RuntimeError(f"Output file does not exist: {out_path}")

    records: list[dict[str, Any]] = []
    with out_path.open("r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if not isinstance(rec, dict):
                raise AssertionError(f"Line {lineno} is not a JSON object")
            records.append(rec)

    if len(records) != expected_total:
        raise AssertionError(f"Expected {expected_total} records, got {len(records)}")

    seen_names: set[str] = set()
    seen_window_hashes: set[bytes] = set()
    seen_ngrams: dict[tuple[int, ...], str] = {}
    ngram_size = 64

    domain_split_counts: dict[str, collections.Counter[str]] = collections.defaultdict(collections.Counter)
    domain_tokens: dict[str, list[int]] = collections.defaultdict(list)
    first_by_domain: dict[str, dict[str, Any]] = {}

    for rec in records:
        for key in ("name", "domain", "split", "prompt_ids"):
            if key not in rec:
                raise AssertionError(f"Record missing required key {key!r}: {rec.get('name')}")
        name = rec["name"]
        domain = rec["domain"]
        split = rec["split"]
        pids = rec["prompt_ids"]

        if name in seen_names:
            raise AssertionError(f"Duplicate record name: {name!r}")
        seen_names.add(name)

        if split not in ("train", "val"):
            raise AssertionError(f"Unexpected split {split!r} in {name!r}")
        if not isinstance(pids, list) or len(pids) != window_len:
            raise AssertionError(f"Record {name!r} has len(prompt_ids)={len(pids) if isinstance(pids, list) else type(pids)}, expected {window_len}")
        if not all(isinstance(x, int) and 0 <= x < tok.vocab_size for x in pids):
            raise AssertionError(f"Record {name!r} contains out-of-range or non-int token IDs")
        if pids[0] != bos_id:
            raise AssertionError(f"Record {name!r} starts with token {pids[0]}, expected BOS={bos_id}")
        if any(tid in tok.special_ids for tid in pids[1:]):
            raise AssertionError(f"Record {name!r} contains special token ID inside body [1:]")

        whash = hashlib.sha256(json.dumps(pids, separators=(",", ":")).encode("ascii")).digest()
        if whash in seen_window_hashes:
            raise AssertionError(f"Duplicate window content detected in {name!r}")
        seen_window_hashes.add(whash)

        # Verify strict disjointness across windows via strided 64-gram fingerprints.
        body = pids[1:]
        for pos in range(0, len(body) - ngram_size + 1, 32):
            ng = tuple(body[pos : pos + ngram_size])
            prev = seen_ngrams.get(ng)
            if prev is not None and prev != name:
                raise AssertionError(
                    f"Overlapping {ngram_size}-token span detected between {prev!r} and {name!r}"
                )
            seen_ngrams[ng] = name

        domain_split_counts[domain][split] += 1
        domain_tokens[domain].extend(body)
        first_by_domain.setdefault(domain, rec)

    for domain, (exp_train, exp_val) in expected_domains.items():
        got_train = domain_split_counts[domain]["train"]
        got_val = domain_split_counts[domain]["val"]
        if (got_train, got_val) != (exp_train, exp_val):
            raise AssertionError(
                f"Domain {domain!r} split mismatch: got train={got_train}, val={got_val}; "
                f"expected train={exp_train}, val={exp_val}"
            )

    all_body_tokens = [tid for toks in domain_tokens.values() for tid in toks]
    samples: dict[str, str] = {}
    for domain, rec in first_by_domain.items():
        decoded = tok.decode(rec["prompt_ids"][1:], skip_special=True)
        samples[domain] = decoded[:100]

    return {
        "total_records": len(records),
        "window_len": window_len,
        "total_tokens": len(records) * window_len,
        "train_windows": sum(c["train"] for c in domain_split_counts.values()),
        "val_windows": sum(c["val"] for c in domain_split_counts.values()),
        "domain_splits": {d: dict(c) for d, c in domain_split_counts.items()},
        "unique_tokens_overall": len(set(all_body_tokens)),
        "entropy_bits_overall": _shannon_entropy_bits(all_body_tokens),
        "domain_stats": {
            d: {
                "unique_tokens": len(set(toks)),
                "entropy_bits": _shannon_entropy_bits(toks),
            }
            for d, toks in domain_tokens.items()
        },
        "samples": samples,
    }


def _build_domain_records(
    windows: Sequence[list[int]],
    *,
    prefix: str,
    domain: str,
    n_val: int,
) -> list[dict[str, Any]]:
    """Attach deterministic `name`, `domain`, and `train`/`val` split tags."""
    n_total = len(windows)
    n_train = n_total - n_val
    if n_train < 0:
        raise ValueError(f"n_val={n_val} exceeds total windows {n_total} for domain {domain!r}")
    out: list[dict[str, Any]] = []
    for idx, pids in enumerate(windows):
        split = "train" if idx < n_train else "val"
        out.append(
            {
                "name": f"{prefix}_{idx:02d}",
                "domain": domain,
                "split": split,
                "prompt_ids": pids,
            }
        )
    return out


def build_corpus(ns: argparse.Namespace) -> int:
    tok = load_decoder(ns.tokenizer)
    bos_id = int(ns.bos_id)
    tok_bos = tok.named_special_ids.get("bos", 0)
    if bos_id != tok_bos:
        raise ValueError(f"Configured --bos-id={bos_id} does not match tokenizer BOS={tok_bos}")

    out_path = Path(ns.out)
    expected_domains = {
        "wikitext103": (ns.prose_windows - ns.val_per_domain, ns.val_per_domain),
        "gsm8k": (ns.math_windows - ns.val_per_domain, ns.val_per_domain),
        "codeparrot": (ns.code_windows - ns.val_per_domain, ns.val_per_domain),
    }
    expected_total = ns.prose_windows + ns.math_windows + ns.code_windows

    if not ns.verify_only:
        print(
            f"[calib] Loaded tokenizer from {ns.tokenizer} "
            f"(vocab={tok.vocab_size}, merges={len(tok.bpe_ranks)}, bos={bos_id})"
        )

        # 1. General Prose / Encyclopedia: WikiText-103 train (contiguous articles)
        print(f"[calib] Fetching WikiText-103 (wikitext-103-raw-v1, train) for {ns.prose_windows} windows...")
        prose_windows, prose_docs = _pack_disjoint_windows(
            _iter_wikitext103_articles(),
            tok,
            ns.prose_windows,
            ns.window_len,
            bos_id,
        )
        print(f"[calib] Built {len(prose_windows)} wikitext103 windows from {prose_docs} contiguous articles.")

        # 2. Math & Reasoning: GSM8K train (>= 600 Q&As, zero overlap with test)
        n_math_train = ns.math_windows - ns.val_per_domain
        print(f"[calib] Fetching >= {ns.gsm8k_min_rows} GSM8K train Q&As for {ns.math_windows} windows...")
        gsm8k_items = _fetch_gsm8k_train_items(min_rows=ns.gsm8k_min_rows)
        val_start = max(len(gsm8k_items) - 100, (len(gsm8k_items) * 5) // 6)
        math_seen: set[bytes] = set()
        math_train_windows, math_train_docs = _pack_disjoint_windows(
            gsm8k_items[:val_start],
            tok,
            n_math_train,
            ns.window_len,
            bos_id,
            seen_hashes=math_seen,
        )
        math_val_windows, math_val_docs = _pack_disjoint_windows(
            gsm8k_items[val_start:],
            tok,
            ns.val_per_domain,
            ns.window_len,
            bos_id,
            seen_hashes=math_seen,
        )
        math_windows = math_train_windows + math_val_windows
        print(
            f"[calib] Built {len(math_windows)} gsm8k windows from {math_train_docs + math_val_docs} "
            f"distinct train Q&As (fetched pool={len(gsm8k_items)})."
        )

        # 3. Python Code: codeparrot/codeparrot-clean-valid (TaSQ Sec. 5.1)
        print(f"[calib] Streaming {CODEPARROT_REPO}/{CODEPARROT_FILE} for {ns.code_windows} windows...")
        code_windows, code_docs = _pack_disjoint_windows(
            _iter_codeparrot_files(),
            tok,
            ns.code_windows,
            ns.window_len,
            bos_id,
        )
        print(f"[calib] Built {len(code_windows)} codeparrot windows from {code_docs} clean Python files.")

        records = (
            _build_domain_records(prose_windows, prefix="calib_prose", domain="wikitext103", n_val=ns.val_per_domain)
            + _build_domain_records(math_windows, prefix="calib_math", domain="gsm8k", n_val=ns.val_per_domain)
            + _build_domain_records(code_windows, prefix="calib_code", domain="codeparrot", n_val=ns.val_per_domain)
        )

        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
        with tmp_path.open("w", encoding="utf-8") as fh:
            for rec in records:
                fh.write(json.dumps(rec, separators=(",", ":")) + "\n")
        tmp_path.replace(out_path)
        print(f"[calib] Wrote {len(records)} records to {out_path} ({out_path.stat().st_size:,} bytes)")

    summary = verify_corpus(
        out_path,
        tok,
        expected_total=expected_total,
        window_len=ns.window_len,
        bos_id=bos_id,
        expected_domains=expected_domains,
    )

    print("\n=== Calibration Corpus Verification PASSED ===")
    print(
        f"Records: {summary['total_records']} x {summary['window_len']} = {summary['total_tokens']:,} tokens "
        f"(train={summary['train_windows']} [{summary['train_windows'] * ns.window_len:,} tok], "
        f"val={summary['val_windows']} [{summary['val_windows'] * ns.window_len:,} tok])"
    )
    print(
        f"Overall body vocab diversity: {summary['unique_tokens_overall']:,} unique tokens | "
        f"Shannon entropy: {summary['entropy_bits_overall']:.2f} bits/tok"
    )
    for domain in ("wikitext103", "gsm8k", "codeparrot"):
        sp = summary["domain_splits"][domain]
        st = summary["domain_stats"][domain]
        print(
            f"  {domain:<12} | train={sp.get('train', 0):2d} val={sp.get('val', 0):2d} | "
            f"unique={st['unique_tokens']:5,d} | H={st['entropy_bits']:.2f} bits/tok"
        )
    print("\nRound-trip decoded first 100 chars (post-BOS):")
    for domain in ("wikitext103", "gsm8k", "codeparrot"):
        print(f"  [{domain}] {summary['samples'][domain]!r}")
    return 0


def _parse_args(argv: Sequence[str]) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Build and verify the real multi-domain TaSQ/OptR calibration corpus for DeepSeek-V4.1-Flash."
    )
    ap.add_argument("--tokenizer", default=DEFAULT_TOKENIZER, help="Tokenizer directory path")
    ap.add_argument("--out", default=DEFAULT_OUT, help="Output JSONL file path")
    ap.add_argument("--window-len", type=int, default=DEFAULT_WINDOW_LEN, help="Exact tokens per window including BOS")
    ap.add_argument("--prose-windows", type=int, default=DEFAULT_PROSE_WINDOWS, help="Number of WikiText-103 windows")
    ap.add_argument("--math-windows", type=int, default=DEFAULT_MATH_WINDOWS, help="Number of GSM8K train windows")
    ap.add_argument("--code-windows", type=int, default=DEFAULT_CODE_WINDOWS, help="Number of CodeParrot windows")
    ap.add_argument("--val-per-domain", type=int, default=DEFAULT_VAL_PER_DOMAIN, help="Held-out val windows per domain")
    ap.add_argument("--gsm8k-min-rows", type=int, default=DEFAULT_GSM8K_MIN_ROWS, help="Minimum GSM8K train rows to fetch")
    ap.add_argument("--bos-id", type=int, default=0, help="BOS token ID placed at window index 0")
    ap.add_argument("--verify-only", action="store_true", help="Verify an existing output JSONL without fetching")
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    ns = _parse_args(sys.argv[1:] if argv is None else argv)
    return build_corpus(ns)


if __name__ == "__main__":
    raise SystemExit(main())
