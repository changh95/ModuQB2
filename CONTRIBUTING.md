# Contributing to ModuQB2

ModuQB2 is an Apache-2.0 open-source heterogeneous MoE inference framework built for Tenstorrent QuietBox 2. Contributions across bare-metal Blackhole firmware, X280 RVV kernels, Zen 5 AVX-512 host lanes, quantization, compressed KV engines, speculative decoding, model adapters, tooling, and documentation are welcome.

## Workflow & Scope

- **Discuss large changes first**: Open an issue before starting major architectural refactors, ABI changes in `runtime/blackhole/src/bh_gsq_abi.h`, new weight formats, or changes to default engine settings.
- **One problem per pull request**: Keep PRs focused, reviewable, and bisect-friendly.
- **Preserve opt-in behavior**: New experimental kernels, quantization schemes, or KV compression modes should be opt-in behind an explicit flag until validated on silicon against the current baseline.

## Pull Request Conventions

Prefix every issue and pull request title with its subsystem area:

- `[Runtime]` — Blackhole Tensix/ERISC firmware, X280 runtime, PCIe/DMA driver
- `[Engine]` — Host execution lanes, `LoopGraph` IR, CLI, HTTP server
- `[Quant]` — GSQ/RCO packers, quantization formats, calibration tools
- `[KV]` — `kv-engine` arenas, `OptR`, `TaSQ`, `LoopVQ`, prefix cache
- `[Spec]` — Speculative drafters, tree verification, lossless `T>0` sampling
- `[Models]` — Model family adapters and graph definitions
- `[Tools]` — Evaluation, thermal monitoring, profiling, and CI scripts
- `[Docs]` — Architecture specs, roadmap updates, guides

Structure PR descriptions cleanly:

1. **Problem & Result**: What changed and the measured impact.
2. **Approach**: Key design choices and ABI or memory-layout implications.
3. **Validation**: Separate what **passed**, **failed**, and **was not run** (e.g., host-only tests vs. 4-chip QB2 silicon runs).
4. **Limits**: Known edge cases, hardware assumptions, or follow-up work.

## Testing Requirements

Run host tests before submitting any change:

```sh
make
make test
```

When modifying `runtime/blackhole/` firmware or SFPU microcode:

- Rebuild firmware cleanly (`make -C runtime/blackhole`) and ensure all static checks pass (`check_tp.py`, `check_reads.py`, `check_stack.py`).
- Verify `BH_STACK_CANARY_MAGIC` remains intact and no L1 layout region overlaps or clobbers the ARC scratch window `[0x10, 0x20)`.
- Run silicon validation under `tools/thermal_log.py` with `< 85 °C` thermal protection and attach the summary output.

## Benchmark & Measurement Honesty

- **Never fabricate or extrapolate numbers**: Report only measurements you personally executed.
- **Compare apples to apples**: Benchmark changes against a same-day run of `main` on the same machine, model pack, context length, flags, and thermal starting state.
- **Report full context**: Include exact CLI flags, `tt_aiclk` MHz, peak ASIC temperature, thermal trip count (`0` required for valid speed runs), and quality/accuracy checks (`tools/grade_eval.py`).
- **Label static analysis clearly**: If a finding or throughput estimate comes from reading code or cycle math without a silicon run, explicitly mark it as unconfirmed static analysis.

## Licensing & Attribution

All contributions are submitted under the **Apache License, Version 2.0** (see `LICENSE`). Add `// SPDX-License-Identifier: Apache-2.0` (or `# SPDX-License-Identifier: Apache-2.0`) to new source files and preserve all third-party attributions in `NOTICE`.
