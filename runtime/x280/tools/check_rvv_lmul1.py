#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Static RVV 1.0 vrgather.vv LMUL=1 disassembly auditor for Blackhole SiFive X280 firmware.

On SiFive X280 (VLEN=512), vrgather.vv with LMUL > 1 (m2/m4/m8) incurs quadratic micro-op
expansion. This tool parses `riscv-tt-elf-objdump -d` output, builds a per-function control-flow
graph, propagates all reaching vsetvli/vsetivli/vsetvl LMUL states to every vrgather instruction,
and fails if:
  1. Zero `vrgather.vv` instructions exist in the ELF, OR
  2. Any `vrgather.vv` / `vrgatherei16.vv` can be reached with LMUL != m1 (m2/m4/m8/mf*/unknown).
"""

import re
import subprocess
import sys
from collections import defaultdict

FUNC_RE = re.compile(r"^([0-9a-fA-F]+)\s+<([^>]+)>:")
INSN_RE = re.compile(r"^\s*([0-9a-fA-F]+):\s+([0-9a-fA-F]+)\s+(\S+)(?:\s+(.*))?$")
VSET_RE = re.compile(r"\b(e8|e16|e32|e64)\s*,\s*(mf8|mf4|mf2|m1|m2|m4|m8)\b")
HEX_TARGET_RE = re.compile(r"\b([0-9a-fA-F]+)\s+<[^>]+>")

UNCOND_BRANCH_OPS = {"j", "jr", "ret", "c.j", "c.jr", "tail"}
COND_BRANCH_OPS = {
    "beq", "bne", "blt", "bge", "bltu", "bgeu", "beqz", "bnez",
    "blez", "bgez", "bltz", "bgtz", "bgt", "ble", "bgtu", "bleu",
    "c.beqz", "c.bnez",
}
CALL_OPS = {"call", "jal", "jalr", "c.jal", "c.jalr"}


def parse_objdump(disasm: str):
    functions = []
    cur_func = None
    for line in disasm.splitlines():
        m_fn = FUNC_RE.match(line)
        if m_fn:
            cur_func = {"addr": int(m_fn.group(1), 16), "name": m_fn.group(2), "insns": []}
            functions.append(cur_func)
            continue
        if cur_func is None:
            continue
        m_in = INSN_RE.match(line)
        if m_in:
            addr = int(m_in.group(1), 16)
            mnem = m_in.group(3)
            ops = (m_in.group(4) or "").strip()
            cur_func["insns"].append((addr, mnem, ops))
    return functions


def audit_function(fn):
    insns = fn["insns"]
    if not insns:
        return [], []

    addr_to_idx = {addr: idx for idx, (addr, _, _) in enumerate(insns)}
    n = len(insns)

    # Build CFG successors for each instruction index.
    succs = [[] for _ in range(n)]
    for i, (addr, mnem, ops) in enumerate(insns):
        target_idx = None
        m_tgt = HEX_TARGET_RE.search(ops)
        if m_tgt:
            tgt_addr = int(m_tgt.group(1), 16)
            target_idx = addr_to_idx.get(tgt_addr)

        if mnem in UNCOND_BRANCH_OPS:
            if target_idx is not None:
                succs[i].append(target_idx)
        elif mnem in COND_BRANCH_OPS:
            if i + 1 < n:
                succs[i].append(i + 1)
            if target_idx is not None:
                succs[i].append(target_idx)
        elif mnem == "jal":
            # `jal zero, target` is an unconditional jump; otherwise a call.
            if ops.startswith("zero,"):
                if target_idx is not None:
                    succs[i].append(target_idx)
            else:
                if i + 1 < n:
                    succs[i].append(i + 1)
        elif mnem in CALL_OPS:
            if i + 1 < n:
                succs[i].append(i + 1)
        else:
            if i + 1 < n:
                succs[i].append(i + 1)

    # Forward dataflow analysis tracking reaching (lmul, vset_desc) sets.
    in_states = [set() for _ in range(n)]
    out_states = [set() for _ in range(n)]
    in_states[0].add(("UNKNOWN_ENTRY", "<function entry>"))

    changed = True
    while changed:
        changed = False
        for i, (addr, mnem, ops) in enumerate(insns):
            if mnem in ("vsetvli", "vsetivli"):
                m_vs = VSET_RE.search(ops)
                lmul = m_vs.group(2) if m_vs else "UNKNOWN_VSET"
                new_out = {(lmul, f"0x{addr:x}: {mnem} {ops}")}
            elif mnem == "vsetvl":
                new_out = {("DYNAMIC_VSETVL", f"0x{addr:x}: {mnem} {ops}")}
            elif mnem in CALL_OPS and not (mnem == "jal" and ops.startswith("zero,")):
                # Calls clobber vtype per RVV calling convention.
                new_out = {("CLOBBERED_BY_CALL", f"0x{addr:x}: {mnem} {ops}")}
            else:
                new_out = set(in_states[i])

            if new_out != out_states[i]:
                out_states[i] = new_out
                changed = True
            for s in succs[i]:
                before = len(in_states[s])
                in_states[s].update(out_states[i])
                if len(in_states[s]) != before:
                    changed = True

    verified = []
    violations = []
    for i, (addr, mnem, ops) in enumerate(insns):
        if mnem in ("vrgather.vv", "vrgatherei16.vv"):
            reaching = sorted(in_states[i])
            bad = [st for st in reaching if st[0] != "m1"]
            entry = {
                "func": fn["name"],
                "addr": addr,
                "mnem": mnem,
                "ops": ops,
                "reaching": reaching,
            }
            if bad or not reaching:
                entry["bad"] = bad
                violations.append(entry)
            else:
                verified.append(entry)
    return verified, violations


def main() -> int:
    if len(sys.argv) != 3:
        print(f"Usage: {sys.argv[0]} <riscv-objdump> <elf-path>", file=sys.stderr)
        return 2

    objdump_bin, elf_path = sys.argv[1], sys.argv[2]
    proc = subprocess.run(
        [objdump_bin, "-d", elf_path],
        capture_output=True,
        text=True,
        check=True,
    )
    functions = parse_objdump(proc.stdout)

    all_verified = []
    all_violations = []
    for fn in functions:
        ver, vio = audit_function(fn)
        all_verified.extend(ver)
        all_violations.extend(vio)

    total_vrgather_vv = sum(1 for e in all_verified + all_violations if e["mnem"] == "vrgather.vv")

    for e in all_verified:
        doms = "; ".join(src for _, src in e["reaching"])
        print(f"  [OK  m1] 0x{e['addr']:x} <{e['func']}>: {e['mnem']} {e['ops']}  <-- {doms}")

    for e in all_violations:
        doms = "; ".join(f"{lmul} ({src})" for lmul, src in e["reaching"])
        print(
            f"  [FAIL]   0x{e['addr']:x} <{e['func']}>: {e['mnem']} {e['ops']}  <-- {doms}",
            file=sys.stderr,
        )

    if total_vrgather_vv == 0:
        print(
            "RVV_VRGATHER_LMUL1_AUDIT=FAIL (0 vrgather.vv instructions emitted in ELF!)",
            file=sys.stderr,
        )
        return 1

    if all_violations:
        print(
            f"RVV_VRGATHER_LMUL1_AUDIT=FAIL ({len(all_violations)} LMUL!=m1 violation(s) found!)",
            file=sys.stderr,
        )
        return 1

    print(
        f"RVV_VRGATHER_LMUL1_AUDIT=PASS "
        f"({total_vrgather_vv} vrgather.vv verified, all dominating vsetvli/vsetivli use m1, 0 violations)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
