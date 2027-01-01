#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Device-free unit tests for tools/serve.py one-command launcher & GGUF tokenizer extraction."""
from __future__ import annotations

import json
import struct
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import serve  # noqa: E402
from tokenizer import load_decoder  # noqa: E402


def _pack_gguf_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _write_synthetic_gguf(path: Path, kvs: list[tuple[str, int, bytes]]) -> None:
    with path.open("wb") as fh:
        fh.write(b"GGUF")
        fh.write(struct.pack("<IQQ", 3, 0, len(kvs)))
        for k, vtype, payload in kvs:
            fh.write(_pack_gguf_str(k))
            fh.write(struct.pack("<I", vtype))
            fh.write(payload)


def _pack_str_array(items: list[str]) -> bytes:
    return struct.pack("<IQ", 8, len(items)) + b"".join(_pack_gguf_str(x) for x in items)


def _pack_i32_array(items: list[int]) -> bytes:
    return struct.pack("<IQ", 5, len(items)) + struct.pack(f"<{len(items)}i", *items)


def test_gguf_embedded_tokenizer_and_auto_discovery() -> None:
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        model_dir = tmp / "DeepSeek-V4.1-Flash-1214"
        model_dir.mkdir()
        cache_dir = tmp / "cache"

        tokens = ["<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>", "H", "i", "Hi", "!", "Ġworld"]
        ttypes = [3, 3, 1, 1, 1, 1, 1]
        merges = ["H i"]
        gguf = model_dir / "DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00001-of-00005.gguf"
        _write_synthetic_gguf(
            gguf,
            [
                ("general.architecture", 8, _pack_gguf_str("deepseek41")),
                ("general.basename", 8, _pack_gguf_str("DeepSeek-V4.1-Flash-1214")),
                ("tokenizer.ggml.tokens", 9, _pack_str_array(tokens)),
                ("tokenizer.ggml.token_type", 9, _pack_i32_array(ttypes)),
                ("tokenizer.ggml.merges", 9, _pack_str_array(merges)),
                ("tokenizer.ggml.bos_token_id", 4, struct.pack("<I", 0)),
                ("tokenizer.ggml.eos_token_id", 4, struct.pack("<I", 1)),
            ],
        )
        dspark = model_dir / "dspark-DeepSeek-V4.1-Flash-1214-MXFP4.gguf"
        dspark.write_bytes(b"GGUF")

        ns, extra = serve.parse_args(
            [str(model_dir), "--cache-dir", str(cache_dir), "--port", "9090", "--", "--max-ctx", "131072"]
        )
        plan = serve.build_launch_plan(ns, extra)

        assert plan.model_name == "DeepSeek-V4.1-Flash-1214", plan.model_name
        assert plan.arch == "deepseek41", plan.arch
        assert plan.dspark_path == dspark.resolve(), plan.dspark_path
        assert plan.cache_dir == cache_dir.resolve(), plan.cache_dir
        assert plan.tokenizer_path.is_dir(), plan.tokenizer_path
        assert "extracted from" in plan.tokenizer_source, plan.tokenizer_source
        assert "--max-ctx" in plan.server_cmd and "131072" in plan.server_cmd
        assert "--dspark" in plan.server_cmd and str(dspark.resolve()) in plan.server_cmd

        dec = load_decoder(plan.tokenizer_path)
        assert dec.vocab_size == len(tokens)
        assert dec.named_special_ids["bos"] == 0
        assert dec.named_special_ids["eos"] == 1
        assert dec.encode("Hi!", add_bos=True) == [0, 4, 5], dec.encode("Hi!", add_bos=True)
        assert dec.decode([4, 5]) == "Hi!"

        tok_path2, _ = serve.resolve_tokenizer(model_dir, gguf, cache_dir, None, extract=True)
        assert tok_path2 == plan.tokenizer_path


def test_tokenizer_priority_and_optional_flags() -> None:
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        model_dir = tmp / "Inkling-2-Mini"
        (model_dir / "tokenizer").mkdir(parents=True)
        (model_dir / "tokenizer" / "tokenizer.json").write_text(
            json.dumps({"model": {"vocab": {"a": 0, "b": 1}, "merges": []}}),
            encoding="utf-8",
        )
        gguf = model_dir / "Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf"
        _write_synthetic_gguf(
            gguf,
            [
                ("general.architecture", 8, _pack_gguf_str("inkling2_loop")),
                ("general.basename", 8, _pack_gguf_str("Inkling-2-Mini")),
            ],
        )
        (model_dir / "dspark-Inkling-2-Mini-Q8_0.gguf").write_bytes(b"GGUF")

        ns, extra = serve.parse_args([str(model_dir), "--no-cache", "--no-gsq-opt", "--dry-run"])
        plan = serve.build_launch_plan(ns, extra)

        assert plan.model_name == "Inkling-2-Mini"
        assert plan.pack_path == gguf.resolve()
        assert plan.tokenizer_path == (model_dir / "tokenizer").resolve()
        assert plan.dspark_path is None
        assert plan.cache_dir is None
        assert "--cache-dir" not in plan.server_cmd
        assert "--gsq-opt" not in plan.server_cmd
        assert "--dspark" not in plan.server_cmd


def test_multi_quant_hf_repo_isolation() -> None:
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        # 1. Full HF repo clone with multiple sharded DS4.1 quants + Engram + DSpark + mmproj
        ds_dir = tmp / "ds41-full-hf"
        ds_dir.mkdir()
        cache_dir = tmp / "cache"
        tokens = ["<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>", "ok"]
        for quant in ("IQ1_S", "IQ1_M", "IQ2_XXS"):
            _write_synthetic_gguf(
                ds_dir / f"DeepSeek-V4.1-Flash-1214-GSQ-RCO-{quant}-00001-of-00002.gguf",
                [
                    ("general.architecture", 8, _pack_gguf_str("deepseek41")),
                    ("general.basename", 8, _pack_gguf_str("DeepSeek-V4.1-Flash-1214")),
                    ("tokenizer.ggml.tokens", 9, _pack_str_array(tokens)),
                ],
            )
            (ds_dir / f"DeepSeek-V4.1-Flash-1214-GSQ-RCO-{quant}-00002-of-00002.gguf").write_bytes(b"GGUF")
        (ds_dir / "DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf").write_bytes(b"GGUF")
        (ds_dir / "dspark-DeepSeek-V4.1-Flash-1214-MXFP4.gguf").write_bytes(b"GGUF")
        (ds_dir / "mmproj-DeepSeek-V4.1-Flash-1214-BF16.gguf").write_bytes(b"GGUF")

        # Default prefers IQ2_XXS over IQ1_M/IQ1_S and isolates only its shards + Engram
        ns, extra = serve.parse_args([str(ds_dir), "--cache-dir", str(cache_dir)])
        plan = serve.build_launch_plan(ns, extra)
        assert "IQ2_XXS" in plan.build_name
        assert plan.multi_quant_note is not None
        staged_names = sorted(p.name for p in plan.pack_path.iterdir())
        assert staged_names == [
            "DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf",
            "DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00001-of-00002.gguf",
            "DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00002-of-00002.gguf",
        ], staged_names

        # Explicit --quant IQ1_M switches cleanly
        ns2, extra2 = serve.parse_args([str(ds_dir), "--quant", "IQ1_M", "--cache-dir", str(cache_dir)])
        plan2 = serve.build_launch_plan(ns2, extra2)
        assert "IQ1_M" in plan2.build_name
        assert plan2.multi_quant_note is None
        staged2 = sorted(p.name for p in plan2.pack_path.iterdir())
        assert staged2 == [
            "DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf",
            "DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_M-00001-of-00002.gguf",
            "DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_M-00002-of-00002.gguf",
        ], staged2

        # 2. Full HF repo clone of single-file Inkling-2-Mini selects IQ3_S directly without symlinks
        ink_dir = tmp / "inkling-full-hf"
        ink_dir.mkdir()
        for q in ("IQ2_S", "Q2_K_XL", "IQ3_XXS", "IQ3_S"):
            _write_synthetic_gguf(
                ink_dir / f"Inkling-2-Mini-GSQ-RCO-{q}.gguf",
                [
                    ("general.architecture", 8, _pack_gguf_str("inkling2_loop")),
                    ("general.basename", 8, _pack_gguf_str("Inkling-2-Mini")),
                    ("tokenizer.ggml.tokens", 9, _pack_str_array(tokens)),
                ],
            )
        ns3, extra3 = serve.parse_args([str(ink_dir), "--cache-dir", str(cache_dir)])
        plan3 = serve.build_launch_plan(ns3, extra3)
        assert plan3.pack_path == (ink_dir / "Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf").resolve()


def test_hf_repo_detection_and_file_selection() -> None:
    assert serve.looks_like_hf_repo("ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF")
    assert serve.looks_like_hf_repo("ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF")
    assert not serve.looks_like_hf_repo("./models/Inkling-2-Mini")
    assert not serve.looks_like_hf_repo("/tmp/model")
    assert not serve.looks_like_hf_repo("~/models/ds41")

    ds_repo_files = [
        "README.md",
        "DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf",
        "DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_M-00001-of-00002.gguf",
        "DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_M-00002-of-00002.gguf",
        "DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00001-of-00002.gguf",
        "DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00002-of-00002.gguf",
        "dspark-DeepSeek-V4.1-Flash-1214-MXFP4.gguf",
        "mmproj-DeepSeek-V4.1-Flash-1214-BF16.gguf",
    ]
    bname, wanted = serve.select_hf_files(ds_repo_files, quant="IQ1_M", include_dspark=True)
    assert "IQ1_M" in bname
    assert wanted == [
        "DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_M-00001-of-00002.gguf",
        "DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_M-00002-of-00002.gguf",
        "DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf",
        "dspark-DeepSeek-V4.1-Flash-1214-MXFP4.gguf",
    ], wanted

    ink_repo_files = [
        "Inkling-2-Mini-GSQ-RCO-IQ2_S.gguf",
        "Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf",
        "dspark-Inkling-2-Mini-BF16.gguf",
        "dspark-Inkling-2-Mini-Q8_0.gguf",
        "mmproj-Inkling-2-Mini-BF16.gguf",
    ]
    bname2, wanted2 = serve.select_hf_files(ink_repo_files, quant=None, include_dspark=True)
    assert "IQ3_S" in bname2
    assert wanted2 == ["Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf"], wanted2


def main() -> int:
    test_gguf_embedded_tokenizer_and_auto_discovery()
    test_tokenizer_priority_and_optional_flags()
    test_multi_quant_hf_repo_isolation()
    test_hf_repo_detection_and_file_selection()
    print("[PASS] test_serve_launcher: all checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
