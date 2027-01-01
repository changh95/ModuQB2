#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""ModuQB2 one-command server launcher.

Accepts either a Hugging Face repo ID (e.g. `ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF`)
or a local GGUF directory / file. Automatically downloads the selected quant build,
detects model metadata, extracts the tokenizer from GGUF metadata when needed,
enables optional `dspark*.gguf` drafters, caches TP=4 packed weights under
`~/.cache/moduqb2`, and runs the sysfs `< 85 C` thermal guard alongside
`engine/server/moduqb2_server.py`.

Usage:
    python3 tools/serve.py ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF
    python3 tools/serve.py ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF --quant IQ1_M
    python3 tools/serve.py ./models/Inkling-2-Mini
    python3 tools/serve.py ./models/DeepSeek-V4.1-Flash-1214 -- --max-ctx 131072
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ENGINE = REPO_ROOT / "build" / "moduqb2"
DEFAULT_SERVER = REPO_ROOT / "engine" / "server" / "moduqb2_server.py"
DEFAULT_THERMAL = REPO_ROOT / "tools" / "thermal_log.py"
DEFAULT_CACHE_ROOT = Path(os.environ.get("MODUQB2_CACHE_DIR", Path.home() / ".cache" / "moduqb2"))

_AUX_GGUF_MARKERS = ("dspark", "dfly", "mtp", "engram", "mmproj")
_SHARD_SUFFIX_RE = re.compile(r"-\d{5}-of-\d{5}$", re.IGNORECASE)
_HF_REPO_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
_PREFERRED_QUANTS = ("iq3_s", "iq2_xxs", "iq1_m", "q2_k_xl", "iq3_xxs", "iq2_s", "iq1_s")
_PREFERRED_DSPARK = ("mxfp4", "q8_0", "bf16")
_TOKENIZER_FILES = {"tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "token_type.json"}

# GGUF value type codes (spec v2 / v3)
_GGUF_SCALAR_FMTS: dict[int, tuple[str, int]] = {
    0: ("<B", 1),   # UINT8
    1: ("<b", 1),   # INT8
    2: ("<H", 2),   # UINT16
    3: ("<h", 2),   # INT16
    4: ("<I", 4),   # UINT32
    5: ("<i", 4),   # INT32
    6: ("<f", 4),   # FLOAT32
    7: ("<?", 1),   # BOOL
    10: ("<Q", 8),  # UINT64
    11: ("<q", 8),  # INT64
    12: ("<d", 8),  # FLOAT64
}
_GGUF_TYPE_STRING = 8
_GGUF_TYPE_ARRAY = 9


def _read_exact(fh: Any, n: int) -> bytes:
    buf = fh.read(n)
    if len(buf) != n:
        raise ValueError(f"Unexpected EOF while reading GGUF header (wanted {n} bytes, got {len(buf)})")
    return buf


def _read_gguf_str(fh: Any) -> str:
    n = struct.unpack("<Q", _read_exact(fh, 8))[0]
    return _read_exact(fh, n).decode("utf-8", errors="replace")


def _skip_gguf_str(fh: Any) -> None:
    n = struct.unpack("<Q", _read_exact(fh, 8))[0]
    fh.seek(n, os.SEEK_CUR)


def _read_gguf_value(fh: Any, vtype: int, keep: bool) -> Any:
    if vtype in _GGUF_SCALAR_FMTS:
        fmt, sz = _GGUF_SCALAR_FMTS[vtype]
        if not keep:
            fh.seek(sz, os.SEEK_CUR)
            return None
        return struct.unpack(fmt, _read_exact(fh, sz))[0]

    if vtype == _GGUF_TYPE_STRING:
        if not keep:
            _skip_gguf_str(fh)
            return None
        return _read_gguf_str(fh)

    if vtype == _GGUF_TYPE_ARRAY:
        elem_type, count = struct.unpack("<IQ", _read_exact(fh, 12))
        if elem_type in _GGUF_SCALAR_FMTS:
            fmt, sz = _GGUF_SCALAR_FMTS[elem_type]
            if not keep:
                fh.seek(count * sz, os.SEEK_CUR)
                return None
            raw = _read_exact(fh, count * sz)
            return list(struct.unpack(f"<{count}{fmt[1]}", raw)) if count else []

        if elem_type == _GGUF_TYPE_STRING:
            if not keep:
                for _ in range(count):
                    _skip_gguf_str(fh)
                return None
            return [_read_gguf_str(fh) for _ in range(count)]

        if not keep:
            for _ in range(count):
                _read_gguf_value(fh, elem_type, keep=False)
            return None
        return [_read_gguf_value(fh, elem_type, keep=True) for _ in range(count)]

    raise ValueError(f"Unsupported GGUF metadata type: {vtype}")


def read_gguf_metadata(gguf_path: Path, keys: set[str]) -> dict[str, Any]:
    """Read selected metadata keys from a GGUF v2/v3 file header (stdlib only)."""
    out: dict[str, Any] = {}
    with gguf_path.open("rb") as fh:
        magic = _read_exact(fh, 4)
        if magic != b"GGUF":
            raise ValueError(f"Not a GGUF file: {gguf_path}")
        version, _n_tensors, n_kv = struct.unpack("<IQQ", _read_exact(fh, 20))
        if version not in (2, 3):
            raise ValueError(f"Unsupported GGUF version {version} in {gguf_path}")
        for _ in range(n_kv):
            key = _read_gguf_str(fh)
            vtype = struct.unpack("<I", _read_exact(fh, 4))[0]
            want = key in keys
            val = _read_gguf_value(fh, vtype, keep=want)
            if want:
                out[key] = val
                if len(out) == len(keys):
                    break
    return out


def looks_like_hf_repo(spec: str) -> bool:
    """Return True when `spec` looks like a Hugging Face `org/repo` ID rather than a local path."""
    if not spec or spec.startswith((".", "/", "~")):
        return False
    if Path(spec).expanduser().exists():
        return False
    return bool(_HF_REPO_RE.match(spec))


def group_gguf_names(filenames: Sequence[str]) -> dict[str, list[str]]:
    """Group primary `.gguf` filenames by quant build prefix (stripping `-00001-of-00005`)."""
    groups: dict[str, list[str]] = {}
    for name in sorted(filenames):
        lo = name.lower()
        if not lo.endswith(".gguf"):
            continue
        if any(m in lo for m in _AUX_GGUF_MARKERS):
            continue
        stem = name[:-5]
        build_key = _SHARD_SUFFIX_RE.sub("", stem)
        groups.setdefault(build_key, []).append(name)
    return groups


def select_build_group(
    groups: dict[str, list[Any]], quant: str | None
) -> tuple[str, list[Any], bool]:
    """Select one quant build group when a directory or HF repo contains multiple quants.

    Returns `(build_name, items, had_multiple)`.
    """
    if not groups:
        raise FileNotFoundError("No primary .gguf model files found.")

    names = sorted(groups.keys())
    if quant:
        qlo = quant.lower()
        matched = [n for n in names if qlo in n.lower()]
        if not matched:
            raise FileNotFoundError(
                f"No GGUF build matching --quant '{quant}'. Available builds: {', '.join(names)}"
            )
        chosen = matched[0]
        return chosen, groups[chosen], len(names) > 1

    if len(names) == 1:
        chosen = names[0]
        return chosen, groups[chosen], False

    def _rank(name: str) -> tuple[int, str]:
        lo = name.lower()
        for idx, pref in enumerate(_PREFERRED_QUANTS):
            if pref in lo:
                return (idx, name)
        return (len(_PREFERRED_QUANTS), name)

    chosen = min(names, key=_rank)
    return chosen, groups[chosen], True


def select_hf_files(
    repo_files: Sequence[str],
    *,
    quant: str | None = None,
    include_dspark: bool = True,
) -> tuple[str, list[str]]:
    """Select the minimal set of files to download from a Hugging Face GGUF repo."""
    groups = group_gguf_names(repo_files)
    build_name, shards, _ = select_build_group(groups, quant)
    wanted: list[str] = list(shards)

    for name in sorted(repo_files):
        lo = name.lower()
        if lo.endswith(".gguf") and "engram" in lo:
            wanted.append(name)
        elif name in _TOKENIZER_FILES or (name.startswith("tokenizer/") and Path(name).name in _TOKENIZER_FILES):
            wanted.append(name)

    if include_dspark and "inkling2" not in build_name.lower() and "inkling-2" not in build_name.lower():
        dsparks = [n for n in sorted(repo_files) if n.lower().endswith(".gguf") and "dspark" in n.lower()]
        if dsparks:
            def _dspark_rank(n: str) -> tuple[int, str]:
                lo = n.lower()
                for idx, pref in enumerate(_PREFERRED_DSPARK):
                    if pref in lo:
                        return (idx, n)
                return (len(_PREFERRED_DSPARK), n)
            wanted.append(min(dsparks, key=_dspark_rank))

    return build_name, wanted


def list_hf_repo_files(repo_id: str) -> list[str]:
    """List top-level files in a Hugging Face model repository via the public Hub API."""
    url = f"https://huggingface.co/api/models/{repo_id}/tree/main"
    headers = {"User-Agent": "ModuQB2/0.1"}
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            entries = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raise RuntimeError(
            f"Hugging Face Hub lookup failed for '{repo_id}' (HTTP {exc.code}). "
            "Check the repo ID or set HF_TOKEN for private/gated models."
        ) from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Could not reach Hugging Face Hub for '{repo_id}': {exc.reason}") from exc

    return [str(e["path"]) for e in entries if isinstance(e, dict) and e.get("type") == "file" and "path" in e]


def find_hf_cli() -> list[str]:
    """Locate the installed Hugging Face CLI (`hf` or legacy `huggingface-cli`)."""
    hf = shutil.which("hf")
    if hf:
        return [hf, "download"]
    legacy = shutil.which("huggingface-cli")
    if legacy:
        return [legacy, "download"]
    raise FileNotFoundError(
        "Hugging Face CLI ('hf' or 'huggingface-cli') not found. "
        "Install it with: pip install -U huggingface_hub"
    )


def ensure_hf_model(
    repo_id: str,
    dest_dir: Path,
    *,
    quant: str | None,
    include_dspark: bool,
    force_download: bool,
    dry_run: bool,
) -> tuple[Path, list[str] | None]:
    """Download required GGUF files for `repo_id` into `dest_dir` if not already present.

    Returns `(dest_dir, download_cmd_or_None)`.
    """
    existing_groups = group_model_ggufs(dest_dir) if dest_dir.is_dir() else {}
    try:
        repo_files = list_hf_repo_files(repo_id)
    except RuntimeError:
        # Offline fallback: if the repo was already downloaded locally, use it directly.
        if existing_groups and not force_download:
            return dest_dir, None
        raise

    build_name, wanted_files = select_hf_files(repo_files, quant=quant, include_dspark=include_dspark)
    missing = [f for f in wanted_files if force_download or not (dest_dir / f).is_file()]
    if not missing:
        return dest_dir, None

    cli = find_hf_cli()
    dl_cmd = [*cli, repo_id, *wanted_files, "--local-dir", str(dest_dir)]
    if force_download:
        dl_cmd.append("--force-download")

    if dry_run:
        return dest_dir, dl_cmd

    dest_dir.mkdir(parents=True, exist_ok=True)
    sys.stderr.write(
        f"[moduqb2] Download  : {repo_id} ({build_name}, {len(missing)}/{len(wanted_files)} files) -> {dest_dir}\n"
    )
    sys.stderr.flush()
    rc = subprocess.call(dl_cmd)
    if rc != 0:
        raise RuntimeError(f"Hugging Face download failed with exit code {rc} for '{repo_id}'.")
    return dest_dir, dl_cmd


def group_model_ggufs(model_path: Path) -> dict[str, list[Path]]:
    """Group primary model `.gguf` files by quant build name (stripping `-00001-of-00005` shard suffix)."""
    if model_path.is_file():
        if model_path.suffix.lower() != ".gguf":
            return {}
        key = _SHARD_SUFFIX_RE.sub("", model_path.stem)
        if _SHARD_SUFFIX_RE.search(model_path.stem):
            siblings = sorted(
                p for p in model_path.parent.iterdir()
                if p.is_file() and p.suffix.lower() == ".gguf" and _SHARD_SUFFIX_RE.sub("", p.stem) == key
            )
            return {key: siblings or [model_path]}
        return {key: [model_path]}

    if not model_path.is_dir():
        return {}

    groups: dict[str, list[Path]] = {}
    for entry in sorted(model_path.iterdir()):
        if not entry.is_file():
            continue
        lo = entry.name.lower()
        if not lo.endswith(".gguf"):
            continue
        if any(m in lo for m in _AUX_GGUF_MARKERS):
            continue
        build_key = _SHARD_SUFFIX_RE.sub("", entry.stem)
        groups.setdefault(build_key, []).append(entry)
    return groups


def stage_isolated_pack_dir(
    build_name: str,
    shards: list[Path],
    base_dir: Path,
    cache_root: Path,
) -> Path:
    """Create a symlink-only pack directory when multiple sharded quant builds share one folder."""
    engrams = sorted(
        p for p in base_dir.iterdir()
        if p.is_file() and p.name.lower().endswith(".gguf") and "engram" in p.name.lower()
    )
    targets = [*shards, *engrams]
    sig = "|".join(str(p.resolve()) for p in targets).encode("utf-8")
    tag = hashlib.sha256(sig).hexdigest()[:12]
    pack_dir = cache_root / "packs" / f"{build_name[:48]}-{tag}"
    pack_dir.mkdir(parents=True, exist_ok=True)

    wanted_names = {p.name for p in targets}
    for existing in list(pack_dir.iterdir()):
        if existing.name not in wanted_names:
            existing.unlink()
    for src in targets:
        dst = pack_dir / src.name
        if dst.is_symlink():
            if dst.resolve() == src.resolve():
                continue
            dst.unlink()
        elif dst.exists():
            dst.unlink()
        dst.symlink_to(src.resolve())
    return pack_dir


def find_primary_gguf(model_path: Path) -> Path | None:
    """Locate the primary model GGUF shard inside a file or directory."""
    groups = group_model_ggufs(model_path)
    if not groups:
        return None
    _, shards, _ = select_build_group(groups, quant=None)
    return shards[0]


def find_optional_dspark(base_dir: Path, arch: str | None) -> Path | None:
    """Auto-discover an optional `dspark*.gguf` speculative drafter inside `base_dir`."""
    if arch == "inkling2_loop" or not base_dir.is_dir():
        return None
    matches = sorted(
        p for p in base_dir.iterdir()
        if p.is_file() and p.name.lower().endswith(".gguf") and "dspark" in p.name.lower()
    )
    return matches[0] if matches else None


def _has_tokenizer_files(directory: Path) -> bool:
    if not directory.is_dir():
        return False
    return (directory / "tokenizer.json").is_file() or (directory / "vocab.json").is_file()


def extract_gguf_tokenizer(gguf_path: Path, cache_root: Path) -> Path:
    """Extract embedded GGUF tokenizer metadata into a reusable directory for `tools/tokenizer.py`."""
    st = gguf_path.stat()
    sig_src = f"{gguf_path.resolve()}|{st.st_size}|{st.st_mtime_ns}".encode("utf-8")
    tag = hashlib.sha256(sig_src).hexdigest()[:16]
    out_dir = cache_root / "tokenizers" / f"{gguf_path.stem[:40]}-{tag}"
    marker = out_dir / ".ready"
    if marker.is_file() and (out_dir / "vocab.json").is_file():
        return out_dir

    keys = {
        "tokenizer.ggml.tokens",
        "tokenizer.ggml.token_type",
        "tokenizer.ggml.merges",
        "tokenizer.ggml.bos_token_id",
        "tokenizer.ggml.eos_token_id",
        "tokenizer.ggml.padding_token_id",
        "tokenizer.ggml.unknown_token_id",
        "tokenizer.ggml.pre",
    }
    meta = read_gguf_metadata(gguf_path, keys)
    tokens = meta.get("tokenizer.ggml.tokens")
    if not isinstance(tokens, list) or not tokens:
        raise FileNotFoundError(
            f"No external tokenizer directory found and {gguf_path.name} has no embedded "
            f"'tokenizer.ggml.tokens'. Pass --tokenizer /path/to/tokenizer-dir explicitly."
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "vocab.json").write_text(json.dumps(tokens, ensure_ascii=False), encoding="utf-8")

    ttypes = meta.get("tokenizer.ggml.token_type")
    if isinstance(ttypes, list) and len(ttypes) == len(tokens):
        (out_dir / "token_type.json").write_text(json.dumps(ttypes), encoding="utf-8")

    merges = meta.get("tokenizer.ggml.merges")
    if isinstance(merges, list) and merges:
        (out_dir / "merges.txt").write_text("\n".join(str(m) for m in merges) + "\n", encoding="utf-8")

    special_ids: dict[str, int] = {}
    for gkey, skey in (
        ("tokenizer.ggml.bos_token_id", "bos"),
        ("tokenizer.ggml.eos_token_id", "eos"),
        ("tokenizer.ggml.padding_token_id", "pad"),
        ("tokenizer.ggml.unknown_token_id", "unk"),
    ):
        val = meta.get(gkey)
        if isinstance(val, int) and val >= 0:
            special_ids[skey] = val

    tok_meta: dict[str, Any] = {"special_ids": special_ids}
    if isinstance(meta.get("tokenizer.ggml.pre"), str):
        tok_meta["pre"] = meta["tokenizer.ggml.pre"]
    (out_dir / "tokenizer.json").write_text(json.dumps(tok_meta, indent=1), encoding="utf-8")
    marker.write_text("ok\n", encoding="utf-8")
    return out_dir


def resolve_tokenizer(
    model_path: Path,
    primary_gguf: Path | None,
    cache_root: Path,
    explicit: str | None,
    *,
    extract: bool = True,
) -> tuple[Path, str]:
    """Resolve tokenizer path: explicit flag -> `<dir>/tokenizer` -> `<dir>` -> GGUF embedded."""
    if explicit:
        p = Path(explicit).expanduser().resolve()
        if not p.exists():
            raise FileNotFoundError(f"Tokenizer path does not exist: {p}")
        return p, "explicit (--tokenizer)"

    base_dir = model_path if model_path.is_dir() else model_path.parent
    if _has_tokenizer_files(base_dir / "tokenizer"):
        return (base_dir / "tokenizer").resolve(), "auto (<model>/tokenizer)"
    if _has_tokenizer_files(base_dir):
        return base_dir.resolve(), "auto (<model>)"

    if primary_gguf is not None:
        if extract:
            extracted = extract_gguf_tokenizer(primary_gguf, cache_root)
            return extracted, f"auto (extracted from {primary_gguf.name})"
        return cache_root / "tokenizers" / f"{primary_gguf.stem[:40]}-auto", (
            f"auto (will extract from {primary_gguf.name})"
        )

    raise FileNotFoundError(
        f"Could not find a tokenizer in {base_dir} and no primary .gguf file was found. "
        "Pass --tokenizer /path/to/tokenizer-dir explicitly."
    )


def resolve_model_name(model_path: Path, meta: dict[str, Any], explicit: str | None) -> str:
    if explicit:
        return explicit
    for key in ("general.basename", "general.name"):
        val = meta.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return model_path.stem if model_path.is_file() else model_path.name


@dataclass
class LaunchPlan:
    model_name: str
    arch: str | None
    build_name: str
    pack_path: Path
    tokenizer_path: Path
    tokenizer_source: str
    dspark_path: Path | None
    cache_dir: Path | None
    server_cmd: list[str]
    host: str
    port: int
    thermal_guard: bool
    abort_c: float
    multi_quant_note: str | None = None
    download_cmd: list[str] | None = None


def build_launch_plan(ns: argparse.Namespace, extra_engine_args: list[str]) -> LaunchPlan:
    cache_root = Path(ns.cache_dir).expanduser().resolve() if ns.cache_dir else DEFAULT_CACHE_ROOT
    tp4_cache_dir = None if ns.no_cache else (
        Path(ns.cache_dir).expanduser().resolve() if ns.cache_dir else (cache_root / "tp4-cache")
    )

    download_cmd: list[str] | None = None
    if looks_like_hf_repo(ns.model):
        models_root = Path(ns.models_dir).expanduser().resolve() if ns.models_dir else (cache_root / "models")
        dest_dir = models_root / ns.model.replace("/", "--")
        model_path, download_cmd = ensure_hf_model(
            ns.model,
            dest_dir,
            quant=ns.quant,
            include_dspark=not ns.no_dspark,
            force_download=ns.force_download,
            dry_run=ns.dry_run,
        )
        # In --dry-run mode before the model is actually downloaded on disk, return a preview plan.
        if ns.dry_run and download_cmd is not None and not group_model_ggufs(model_path):
            engine_path = Path(ns.engine).expanduser().resolve()
            model_name = ns.model_name or ns.model.split("/", 1)[1]
            tok_preview = cache_root / "tokenizers" / f"{model_name[:40]}-auto"
            engine_flags = ["--pack", str(model_path)]
            if tp4_cache_dir is not None:
                engine_flags.extend(["--cache-dir", str(tp4_cache_dir)])
            if not ns.no_gsq_opt:
                engine_flags.append("--gsq-opt")
            engine_flags.extend(extra_engine_args)
            server_cmd = [
                sys.executable, str(DEFAULT_SERVER),
                "--host", ns.host, "--port", str(ns.port),
                "--model-name", model_name,
                "--tokenizer", str(tok_preview),
                "--engine", str(engine_path),
                "--", *engine_flags,
            ]
            return LaunchPlan(
                model_name=model_name,
                arch=None,
                build_name=ns.quant or "auto",
                pack_path=model_path,
                tokenizer_path=tok_preview,
                tokenizer_source="auto (will extract from downloaded GGUF)",
                dspark_path=None,
                cache_dir=tp4_cache_dir,
                server_cmd=server_cmd,
                host=ns.host,
                port=ns.port,
                thermal_guard=not ns.no_thermal_guard,
                abort_c=float(ns.abort_c),
                download_cmd=download_cmd,
            )
    else:
        model_path = Path(ns.model).expanduser().resolve()
        if not model_path.exists():
            raise FileNotFoundError(
                f"Model path not found: {model_path}\n"
                "Pass a Hugging Face repo ID (e.g. ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF) "
                "or a local GGUF directory."
            )

    groups = group_model_ggufs(model_path)
    if not groups:
        raise FileNotFoundError(
            f"No primary .gguf model file found in {model_path}. "
            "Pass a Hugging Face repo ID, a GGUF directory, or a single .gguf file."
        )

    build_name, shards, had_multiple = select_build_group(groups, ns.quant)
    primary_gguf = shards[0]

    meta = read_gguf_metadata(primary_gguf, {"general.architecture", "general.basename", "general.name"})
    arch = meta.get("general.architecture") if isinstance(meta.get("general.architecture"), str) else None
    model_name = resolve_model_name(model_path, meta, ns.model_name)

    tok_path, tok_src = resolve_tokenizer(
        model_path, primary_gguf, cache_root, ns.tokenizer, extract=not ns.dry_run
    )

    base_dir = model_path if model_path.is_dir() else model_path.parent
    dspark_path: Path | None = None
    if ns.dspark:
        dspark_path = Path(ns.dspark).expanduser().resolve()
        if not dspark_path.exists():
            raise FileNotFoundError(f"DSpark drafter GGUF not found: {dspark_path}")
    elif not ns.no_dspark:
        dspark_path = find_optional_dspark(base_dir, arch)

    multi_quant_note: str | None = None
    if had_multiple and not ns.quant:
        multi_quant_note = (
            f"multiple quant builds found ({', '.join(sorted(groups))}); "
            f"selected {build_name} (override with --quant)"
        )

    if len(shards) == 1 and arch != "deepseek41":
        pack_path = shards[0]
    elif had_multiple:
        if ns.dry_run:
            pack_path = cache_root / "packs" / f"{build_name[:48]}-isolated"
        else:
            pack_path = stage_isolated_pack_dir(build_name, shards, base_dir, cache_root)
    else:
        pack_path = base_dir

    engine_path = Path(ns.engine).expanduser().resolve()
    server_cmd: list[str] = [
        sys.executable,
        str(DEFAULT_SERVER),
        "--host",
        ns.host,
        "--port",
        str(ns.port),
        "--model-name",
        model_name,
        "--tokenizer",
        str(tok_path),
        "--engine",
        str(engine_path),
    ]
    if ns.api_key:
        server_cmd.extend(["--api-key", ns.api_key])

    engine_flags: list[str] = ["--pack", str(pack_path)]
    if dspark_path is not None:
        engine_flags.extend(["--dspark", str(dspark_path)])
    if tp4_cache_dir is not None:
        engine_flags.extend(["--cache-dir", str(tp4_cache_dir)])
    if not ns.no_gsq_opt:
        engine_flags.append("--gsq-opt")
    engine_flags.extend(extra_engine_args)

    server_cmd.append("--")
    server_cmd.extend(engine_flags)

    return LaunchPlan(
        model_name=model_name,
        arch=arch,
        build_name=build_name,
        pack_path=pack_path,
        tokenizer_path=tok_path,
        tokenizer_source=tok_src,
        dspark_path=dspark_path,
        cache_dir=tp4_cache_dir,
        server_cmd=server_cmd,
        host=ns.host,
        port=ns.port,
        thermal_guard=not ns.no_thermal_guard,
        abort_c=float(ns.abort_c),
        multi_quant_note=multi_quant_note,
        download_cmd=download_cmd,
    )


def _has_tenstorrent_sysfs() -> bool:
    root = Path("/sys/class/tenstorrent")
    return root.is_dir() and any(root.glob("tenstorrent!*"))


def _print_plan(plan: LaunchPlan) -> None:
    arch_str = f" ({plan.arch})" if plan.arch else ""
    dspark_str = str(plan.dspark_path) if plan.dspark_path else "none (optional)"
    cache_str = str(plan.cache_dir) if plan.cache_dir else "disabled"
    if plan.multi_quant_note:
        sys.stderr.write(f"[moduqb2] Note      : {plan.multi_quant_note}\n")
    if plan.download_cmd:
        sys.stderr.write(f"[moduqb2] Download  : {' '.join(plan.download_cmd)}\n")
    sys.stderr.write(
        f"[moduqb2] Model     : {plan.model_name}{arch_str}\n"
        f"[moduqb2] Build     : {plan.build_name}\n"
        f"[moduqb2] Pack      : {plan.pack_path}\n"
        f"[moduqb2] Tokenizer : {plan.tokenizer_path} [{plan.tokenizer_source}]\n"
        f"[moduqb2] Drafter   : {dspark_str}\n"
        f"[moduqb2] Cache     : {cache_str}\n"
        f"[moduqb2] Endpoint  : http://{plan.host}:{plan.port} (/v1/chat/completions, /v1/messages, /dashboard)\n"
    )
    sys.stderr.flush()


def parse_args(argv: Sequence[str] | None = None) -> tuple[argparse.Namespace, list[str]]:
    raw = list(sys.argv[1:] if argv is None else argv)
    if "--" in raw:
        idx = raw.index("--")
        own_argv, extra_engine = raw[:idx], raw[idx + 1 :]
    else:
        own_argv, extra_engine = raw, []

    ap = argparse.ArgumentParser(
        prog="tools/serve.py",
        description="ModuQB2 one-command OpenAI/Anthropic server launcher (HF repo ID or local GGUF path).",
    )
    ap.add_argument("model", help="Hugging Face repo ID (e.g. ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF) or local path")
    ap.add_argument("--quant", default=None, help="Select quant build when multiple quants exist (e.g. IQ1_M, IQ3_S)")
    ap.add_argument("--models-dir", default=os.environ.get("MODUQB2_MODELS_DIR"), help="Download dir for HF repos (default: ~/.cache/moduqb2/models)")
    ap.add_argument("--force-download", action="store_true", help="Re-download HF model files even if present locally")
    ap.add_argument("--host", default="0.0.0.0", help="Bind host (default: 0.0.0.0)")
    ap.add_argument("--port", type=int, default=8080, help="Bind port (default: 8080)")
    ap.add_argument("--model-name", default=None, help="Override served model ID (default: auto from GGUF)")
    ap.add_argument("--tokenizer", default=None, help="Override tokenizer path (default: auto / GGUF embedded)")
    ap.add_argument("--dspark", default=None, help="Optional DSpark drafter .gguf path (default: auto if in model dir)")
    ap.add_argument("--no-dspark", action="store_true", help="Disable automatic DSpark drafter discovery")
    ap.add_argument("--cache-dir", default=None, help="TP=4 weight cache dir (default: ~/.cache/moduqb2/tp4-cache)")
    ap.add_argument("--no-cache", action="store_true", help="Disable persistent TP=4 weight cache")
    ap.add_argument("--no-gsq-opt", action="store_true", help="Disable --gsq-opt expert exponent optimization")
    ap.add_argument("--engine", default=str(DEFAULT_ENGINE), help="Path to moduqb2 binary (default: ./build/moduqb2)")
    ap.add_argument("--api-key", default=os.environ.get("MODUQB2_API_KEY"), help="Optional API key")
    ap.add_argument("--abort-c", type=float, default=85.0, help="Thermal guard abort temperature in C (default: 85)")
    ap.add_argument("--no-thermal-guard", action="store_true", help="Disable automatic thermal_log.py background guard")
    ap.add_argument("--dry-run", action="store_true", help="Print resolved config and command without starting")
    return ap.parse_args(own_argv), extra_engine


def main(argv: Sequence[str] | None = None) -> int:
    ns, extra_engine = parse_args(argv)
    try:
        plan = build_launch_plan(ns, extra_engine)
    except Exception as exc:
        sys.stderr.write(f"[moduqb2] Error: {exc}\n")
        return 1

    _print_plan(plan)

    if ns.dry_run:
        if plan.download_cmd:
            print(" ".join(plan.download_cmd))
        print(" ".join(plan.server_cmd))
        return 0

    engine_bin = Path(ns.engine).expanduser().resolve()
    if not engine_bin.is_file():
        sys.stderr.write(f"[moduqb2] Error: Engine binary not found at {engine_bin}. Run 'make' first.\n")
        return 1

    if plan.cache_dir is not None:
        plan.cache_dir.mkdir(parents=True, exist_ok=True)

    therm_proc: subprocess.Popen[str] | None = None
    stop_file: Path | None = None
    if plan.thermal_guard and _has_tenstorrent_sysfs() and DEFAULT_THERMAL.is_file():
        fd, stop_name = tempfile.mkstemp(prefix="moduqb2_therm_", suffix=".stop")
        os.close(fd)
        stop_file = Path(stop_name)
        stop_file.unlink(missing_ok=True)
        therm_out = (plan.cache_dir.parent if plan.cache_dir else Path(tempfile.gettempdir())) / "thermal.jsonl"
        therm_cmd = [
            sys.executable,
            str(DEFAULT_THERMAL),
            "log",
            "--out",
            str(therm_out),
            "--interval",
            "1",
            "--abort-c",
            str(plan.abort_c),
            "--stop-file",
            str(stop_file),
        ]
        sys.stderr.write(f"[moduqb2] Thermal   : guard active (< {plan.abort_c:.0f} C, log -> {therm_out})\n")
        sys.stderr.flush()
        therm_proc = subprocess.Popen(therm_cmd)

    srv_proc = subprocess.Popen(plan.server_cmd)

    def _forward_signal(signum: int, _frame: Any) -> None:
        if srv_proc.poll() is None:
            srv_proc.send_signal(signum)

    signal.signal(signal.SIGINT, _forward_signal)
    signal.signal(signal.SIGTERM, _forward_signal)

    try:
        return srv_proc.wait()
    finally:
        if stop_file is not None:
            try:
                stop_file.write_text("stop\n", encoding="utf-8")
            except OSError:
                pass
        if therm_proc is not None:
            try:
                therm_proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                therm_proc.terminate()
                therm_proc.wait(timeout=3)
        if stop_file is not None:
            stop_file.unlink(missing_ok=True)


if __name__ == "__main__":
    raise SystemExit(main())
