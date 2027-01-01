#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Zero-dependency GPT-2 byte-level BPE decoder for ModuQB2.

Uses only the Python standard library (`json`, `pathlib`) to decode token ID
sequences from HuggingFace tokenizer directories, extracted vocab directories
(`vocab.json`, optional `token_type.json` / `tokenizer.json` /
`tokenizer_config.json`), or standalone GGUF-extracted vocab JSON files.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Iterable, Mapping, Sequence


def _build_byte_to_unicode() -> dict[int, str]:
    """Standard GPT-2 byte-to-unicode bijection.

    Printable ASCII 0x21..0x7E and Latin-1 0xA1..0xAC, 0xAE..0xFF map to
    themselves; the remaining 68 byte values map in ascending order to
    U+0100..U+0143.
    """
    bs = list(range(0x21, 0x7F)) + list(range(0xA1, 0xAD)) + list(range(0xAE, 0x100))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(0x100 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


BYTE_TO_UNICODE: dict[int, str] = _build_byte_to_unicode()
UNICODE_TO_BYTE: dict[str, int] = {ch: b for b, ch in BYTE_TO_UNICODE.items()}

# GGUF token type constants (llama.cpp / GGUF tokenizer.ggml.token_type)
TOKEN_TYPE_NORMAL = 1
TOKEN_TYPE_UNKNOWN = 2
TOKEN_TYPE_CONTROL = 3
TOKEN_TYPE_USER_DEFINED = 4
TOKEN_TYPE_UNUSED = 5
TOKEN_TYPE_BYTE = 6


def _looks_like_special(piece: str) -> bool:
    """Return True if a token string matches standard <|...|> or <｜...｜> delimiters."""
    return (
        (len(piece) >= 4 and piece.startswith("<|") and piece.endswith("|>"))
        or (len(piece) >= 4 and piece.startswith("<｜") and piece.endswith("｜>"))
    )


def _extract_token_text(entry: object) -> str | None:
    if isinstance(entry, str):
        return entry
    if isinstance(entry, Mapping):
        content = entry.get("content")
        if isinstance(content, str):
            return content
    return None


def _vocab_to_list(raw_vocab: object) -> list[str | None]:
    """Convert either a {token: id} dict or a [token, ...] list into an ID-indexed list."""
    if isinstance(raw_vocab, list):
        return [str(tok) if tok is not None else None for tok in raw_vocab]
    if isinstance(raw_vocab, Mapping):
        if not raw_vocab:
            return []
        max_id = max(int(idx) for idx in raw_vocab.values())
        tokens: list[str | None] = [None] * (max_id + 1)
        for tok, idx in raw_vocab.items():
            tokens[int(idx)] = str(tok)
        return tokens
    raise ValueError(f"Unsupported vocab format: {type(raw_vocab).__name__}")


def _set_token(tokens: list[str | None], idx: int, piece: str) -> None:
    if idx < 0:
        return
    if idx >= len(tokens):
        tokens.extend([None] * (idx + 1 - len(tokens)))
    tokens[idx] = piece


class BpeDecoder:
    """GPT-2 byte-level BPE token ID decoder with safe special-token handling."""

    def __init__(
        self,
        id_to_token: Sequence[str | None],
        *,
        token_types: Sequence[int] | None = None,
        special_ids: Iterable[int] = (),
        literal_ids: Iterable[int] = (),
        named_special_ids: Mapping[str, int] | None = None,
    ) -> None:
        self.id_to_token: list[str | None] = list(id_to_token)
        self.token_types: list[int] | None = [int(t) for t in token_types] if token_types is not None else None
        self.named_special_ids: dict[str, int] = {
            str(k): int(v) for k, v in (named_special_ids or {}).items() if isinstance(v, int)
        }

        self.special_ids: set[int] = {int(i) for i in special_ids}
        self.literal_ids: set[int] = {int(i) for i in literal_ids}

        for idx in self.named_special_ids.values():
            self.special_ids.add(idx)

        if self.token_types is not None:
            for idx, ttype in enumerate(self.token_types):
                if ttype == TOKEN_TYPE_CONTROL:
                    self.special_ids.add(idx)
                elif ttype == TOKEN_TYPE_USER_DEFINED:
                    self.literal_ids.add(idx)

        for idx, piece in enumerate(self.id_to_token):
            if piece is not None and _looks_like_special(piece):
                self.special_ids.add(idx)

        # Every special token is also emitted literally (never GPT-2 byte-decoded).
        self.literal_ids.update(self.special_ids)

    @property
    def vocab_size(self) -> int:
        return len(self.id_to_token)

    def is_special(self, token_id: int) -> bool:
        return int(token_id) in self.special_ids

    def decode_token(self, token_id: int, skip_special: bool = False) -> str:
        return self.decode([token_id], skip_special=skip_special)

    def decode(self, ids: Iterable[int], skip_special: bool = False) -> str:
        """Decode a sequence of token IDs into a UTF-8 string.

        Accumulates contiguous GPT-2 byte-mapped characters into a single byte
        buffer so multi-byte UTF-8 sequences split across adjacent BPE tokens
        (e.g. CJK / Hangul / emoji) decode without corruption. Flushes the byte
        buffer cleanly around special/control tokens, user-defined literal
        tokens, or raw Unicode characters outside `UNICODE_TO_BYTE`.
        """
        out: list[str] = []
        buf = bytearray()

        def flush() -> None:
            if buf:
                out.append(buf.decode("utf-8", errors="replace"))
                buf.clear()

        n_vocab = len(self.id_to_token)
        ttypes = self.token_types
        n_ttypes = len(ttypes) if ttypes is not None else 0
        special = self.special_ids
        literal = self.literal_ids
        u2b = UNICODE_TO_BYTE

        for raw_id in ids:
            tid = int(raw_id)
            if tid < 0 or tid >= n_vocab:
                continue
            piece = self.id_to_token[tid]
            if piece is None:
                continue

            if tid in special:
                flush()
                if not skip_special:
                    out.append(piece)
                continue

            if tid in literal:
                flush()
                out.append(piece)
                continue

            if ttypes is not None and tid < n_ttypes and ttypes[tid] == TOKEN_TYPE_BYTE:
                if len(piece) == 6 and piece.startswith("<0x") and piece.endswith(">"):
                    try:
                        buf.append(int(piece[3:5], 16))
                        continue
                    except ValueError:
                        pass

            for ch in piece:
                b = u2b.get(ch)
                if b is not None:
                    buf.append(b)
                else:
                    flush()
                    out.append(ch)

        flush()
        return "".join(out)

    @classmethod
    def from_path(cls, path: str | Path) -> "BpeDecoder":
        """Load a `BpeDecoder` from a tokenizer directory or standalone vocab JSON file."""
        return load_decoder(path)


def _apply_tokenizer_json(
    data: Mapping[str, object],
    tokens: list[str | None],
    special_ids: set[int],
    literal_ids: set[int],
    named_special_ids: dict[str, int],
) -> None:
    """Ingest metadata from either a HuggingFace `tokenizer.json` or an extracted metadata JSON."""
    added = data.get("added_tokens")
    if isinstance(added, list):
        for entry in added:
            if not isinstance(entry, Mapping):
                continue
            idx = entry.get("id")
            content = entry.get("content")
            if isinstance(idx, int) and isinstance(content, str):
                _set_token(tokens, idx, content)
                literal_ids.add(idx)
                if entry.get("special"):
                    special_ids.add(idx)

    sids = data.get("special_ids")
    if isinstance(sids, Mapping):
        for name, val in sids.items():
            if isinstance(val, int):
                named_special_ids[str(name)] = val
                special_ids.add(val)


def _apply_tokenizer_config(
    data: Mapping[str, object],
    tokens: list[str | None],
    special_ids: set[int],
    literal_ids: set[int],
    named_special_ids: dict[str, int],
) -> None:
    """Ingest added/special token metadata from HuggingFace `tokenizer_config.json`."""
    decoder_map = data.get("added_tokens_decoder")
    if isinstance(decoder_map, Mapping):
        for raw_idx, entry in decoder_map.items():
            try:
                idx = int(raw_idx)
            except (TypeError, ValueError):
                continue
            if not isinstance(entry, Mapping):
                continue
            content = entry.get("content")
            if isinstance(content, str):
                _set_token(tokens, idx, content)
                literal_ids.add(idx)
                if entry.get("special"):
                    special_ids.add(idx)

    tok_to_id = {tok: idx for idx, tok in enumerate(tokens) if tok is not None}
    for key, short in (("bos_token", "bos"), ("eos_token", "eos"), ("pad_token", "pad"), ("unk_token", "unk")):
        txt = _extract_token_text(data.get(key))
        if txt is not None and txt in tok_to_id:
            tid = tok_to_id[txt]
            named_special_ids.setdefault(short, tid)
            special_ids.add(tid)

    extra = data.get("additional_special_tokens")
    if isinstance(extra, list):
        for entry in extra:
            txt = _extract_token_text(entry)
            if txt is not None and txt in tok_to_id:
                special_ids.add(tok_to_id[txt])


def _load_json(path: Path) -> object:
    return json.loads(path.read_text(encoding="utf-8"))


def load_decoder(path: str | Path) -> BpeDecoder:
    """Load a `BpeDecoder` from a tokenizer directory or a GGUF/HF JSON file.

    Supported inputs:
    - Directory containing `vocab.json` (and optional `token_type.json`,
      `tokenizer.json`, `tokenizer_config.json`).
    - Directory containing a HuggingFace `tokenizer.json` (with `model.vocab`).
    - Direct JSON file: HuggingFace `tokenizer.json`, `vocab.json`, or a
      GGUF-extracted JSON (`{"tokens": [...], "token_type": [...]}` or
      `{"vocab": ..., "token_type": ...}`).
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Tokenizer path does not exist: {p}")

    tokens: list[str | None] | None = None
    token_types: list[int] | None = None
    special_ids: set[int] = set()
    literal_ids: set[int] = set()
    named_special_ids: dict[str, int] = {}

    if p.is_dir():
        vocab_file = p / "vocab.json"
        tok_json_file = p / "tokenizer.json"
        ttype_file = p / "token_type.json"
        cfg_file = p / "tokenizer_config.json"

        if vocab_file.is_file():
            tokens = _vocab_to_list(_load_json(vocab_file))

        if tok_json_file.is_file():
            tdata = _load_json(tok_json_file)
            if isinstance(tdata, Mapping):
                if tokens is None:
                    model = tdata.get("model")
                    if isinstance(model, Mapping) and "vocab" in model:
                        tokens = _vocab_to_list(model["vocab"])
                    elif "vocab" in tdata:
                        tokens = _vocab_to_list(tdata["vocab"])
                    elif "tokens" in tdata:
                        tokens = _vocab_to_list(tdata["tokens"])
                if tokens is not None:
                    _apply_tokenizer_json(tdata, tokens, special_ids, literal_ids, named_special_ids)
                if token_types is None:
                    for key in ("token_type", "token_types", "types"):
                        if isinstance(tdata.get(key), list):
                            token_types = [int(x) for x in tdata[key]]
                            break

        if tokens is None:
            raise FileNotFoundError(
                f"No vocab.json or tokenizer.json with model.vocab found in directory: {p}"
            )

        if ttype_file.is_file():
            raw_tt = _load_json(ttype_file)
            if isinstance(raw_tt, list):
                token_types = [int(x) for x in raw_tt]

        if cfg_file.is_file():
            cdata = _load_json(cfg_file)
            if isinstance(cdata, Mapping):
                _apply_tokenizer_config(cdata, tokens, special_ids, literal_ids, named_special_ids)

        return BpeDecoder(
            tokens,
            token_types=token_types,
            special_ids=special_ids,
            literal_ids=literal_ids,
            named_special_ids=named_special_ids,
        )

    # Standalone file path (vocab.json, tokenizer.json, or GGUF-extracted vocab JSON)
    data = _load_json(p)
    if isinstance(data, list):
        tokens = _vocab_to_list(data)
    elif isinstance(data, Mapping):
        model = data.get("model")
        if isinstance(model, Mapping) and "vocab" in model:
            tokens = _vocab_to_list(model["vocab"])
            _apply_tokenizer_json(data, tokens, special_ids, literal_ids, named_special_ids)
        elif "tokens" in data and isinstance(data["tokens"], list):
            tokens = _vocab_to_list(data["tokens"])
            _apply_tokenizer_json(data, tokens, special_ids, literal_ids, named_special_ids)
        elif "vocab" in data and isinstance(data["vocab"], (Mapping, list)):
            tokens = _vocab_to_list(data["vocab"])
            _apply_tokenizer_json(data, tokens, special_ids, literal_ids, named_special_ids)
        else:
            tokens = _vocab_to_list(data)

        for key in ("token_type", "token_types", "types"):
            if isinstance(data.get(key), list):
                token_types = [int(x) for x in data[key]]
                break
    else:
        raise ValueError(f"Unsupported tokenizer JSON root type in {p}: {type(data).__name__}")

    return BpeDecoder(
        tokens,
        token_types=token_types,
        special_ids=special_ids,
        literal_ids=literal_ids,
        named_special_ids=named_special_ids,
    )


def _main(argv: Sequence[str]) -> int:
    ap = argparse.ArgumentParser(description="Decode token IDs using a GPT-2 byte-level BPE tokenizer.")
    ap.add_argument("--tokenizer", required=True, help="Tokenizer directory or vocab/tokenizer JSON file")
    ap.add_argument("--skip-special", action="store_true", help="Omit control/special tokens from decoded text")
    ap.add_argument("ids", nargs="+", type=int, help="Token IDs to decode")
    ns = ap.parse_args(argv)
    dec = load_decoder(ns.tokenizer)
    sys.stdout.write(dec.decode(ns.ids, skip_special=ns.skip_special) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv[1:]))
