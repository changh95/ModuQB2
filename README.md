<p align="center">
  <img src="docs/logo.svg" alt="ModuQB2" width="424">
</p>

<p align="center">
  <strong>QB2 for everyone — ModuQB2</strong><br>
  Modular 5-tier heterogeneous Mixture-of-Experts (MoE) inference framework for Tenstorrent QuietBox 2.<br>
  <a href="https://tenstorrent.com/en/hardware/tt-quietbox"><em>but wait, what is QuietBox2?</em></a>
</p>

---

## Supported Models

| Model | Architecture | Status |
| :--- | :--- | :---: |
| **DeepSeek-V4.1-Flash-1214** | 748.5B · 40L MoE (`384E` top-6) · MLA + Engram + DSpark-3 | Supported |
| **Inkling-2-Mini** | 26.4B · 24L → 48 looped visits (`12L×3`) · `128E` top-8 | Supported |
| **Mistral 5 Flash (`NemoChonk`)** | 95B · 40L hybrid recurrent + Sparse MQA · `512E` top-10 | In Progress |
| **GLM-5.4** | 744B · 78L → 106 looped visits (`28L×2`) · MLA + DSA | Roadmap |
| **Hy4.1-Flash** | 220B · 42L Sparse/SWA MoE · `512E` top-16 + Engram | Roadmap |
| **K-EXAONE 2.0 / Ling 3.3 Flash / Motif-3 / Qwen3.8-Flash-Next** | Hybrid GQA / Flash MoE / GDN (`LoopGraph` IR) | Roadmap |

Full model specifications live in [docs/ROADMAP.md](docs/ROADMAP.md).

---

## Setup

### Prerequisites

- **OS**: Linux x86-64 (Ubuntu 24.04 on QuietBox 2)
- **Host toolchain**: `g++` (C++20, OpenMP, AVX-512), `cmake` (optional `ninja`), `python3` (stdlib only)
- **Blackhole RISC-V toolchain**: Tenstorrent SFPI (`riscv-tt-elf-g++`, auto-detected at `/opt/tenstorrent/sfpi/compiler/bin` or override via `SFPI_BIN=...`)

### Build & Test

```sh
git clone https://github.com/changh95/ModuQB2.git
cd ModuQB2

# Build the ModuQB2 engine and bare-metal Blackhole firmware
make

# Run device-free host unit tests
make test
```

---

## How to Run

### OpenAI & Anthropic Compatible HTTP Server

Launch the standalone HTTP/SSE server (serves `/v1/chat/completions`, `/v1/messages`, `/v1/telemetry`, and `/dashboard`):

```sh
python3 engine/server/moduqb2_server.py \
  --host 0.0.0.0 --port 8080 \
  --model-name DeepSeek-V4.1-Flash-1214 \
  --tokenizer /path/to/tokenizer-dir \
  -- \
  --pack /path/to/model-gguf-dir \
  --dspark /path/to/dspark3-mxfp4.gguf \
  --cache-dir /path/to/nvme-tp4-cache \
  --expert-mode hybrid \
  --gsq-opt
```

### Direct CLI Inference

Always run silicon workloads alongside the sysfs thermal guard (`< 85 °C` auto-abort):

```sh
# Start sysfs-only thermal guard
rm -f /tmp/moduqb2.stop
python3 tools/thermal_log.py log --out /tmp/thermal.jsonl --abort-c 85 --stop-file /tmp/moduqb2.stop &
THERM_PID=$!

# Run 4-chip inference
./build/moduqb2 \
  --pack /path/to/model-gguf-dir \
  --dspark /path/to/dspark3-mxfp4.gguf \
  --cache-dir /path/to/nvme-tp4-cache \
  --expert-mode hybrid \
  --gsq-opt \
  --prompts /path/to/prompts.jsonl \
  --out /tmp/eval_out.jsonl \
  --max-new 384

# Stop thermal guard & print summary
touch /tmp/moduqb2.stop && wait "$THERM_PID"
python3 tools/thermal_log.py summary /tmp/thermal.jsonl
```

---

## Hardware

ModuQB2 treats **Tenstorrent QuietBox 2** as a unified 5-tier compute and memory fabric:

| Tier | Resource | Capacity / Role |
| :--- | :--- | :--- |
| **Tier 0** | `2× Blackhole P300c` (`4×` ASICs) | `480` Tensix tiles, `127.5 GiB` usable GDDR6, `400G ERISC1` 2-link bidirectional ring |
| **Tier 1** | `16× SiFive X280` RVV 1.0 | `4×` on-die cores/ASIC for routing, SSM recurrence, sampling, and async KV flush |
| **Tier 2** | **AMD Ryzen 7 9700X** | Zen 5 AVX-512/VNNI for Stage-1 KV scan, Engram lookup, cold experts, and HTTP serving |
| **Tier 3** | **Host DDR5** | `256 GiB` (`249 GiB` usable) for warm/cold experts, Engram tables, and 1M+ KV arenas |
| **Tier 4** | **NVMe SSD** | `4 TB` (`3.6 TB` usable) for pre-packed TP=4 caches, `io_uring` swap, and `*.pfx` prefix caches |

The topology planner also supports `1× P150a`, `QB2 4× Blackhole`, and `8× Blackhole` multi-card configurations.

### Operational Safety

- Run **one device process at a time** against `/dev/tenstorrent/*`.
- Always run silicon workloads under `tools/thermal_log.py log --abort-c 85`.
- Run `tt-smi -r` when switching between ModuQB2 and another firmware stack. **Never** run `tt-flash` or `tt-smi -glx_reset*`.

---

## Docs

- [Architecture](docs/ARCHITECTURE.md) — 5-tier dataflow, Blackhole L1/DMA/GDDR6 ABI, and memory invariants
- [Roadmap](docs/ROADMAP.md) — Target model roster, `kv-engine` (`OptR`, `TaSQ`, `LoopVQ`), and M1–M6 milestones
- [ERISC1 400G Ring Firmware](runtime/blackhole/erisc/README.md) — 4-chip bidirectional Ethernet collective protocol
- [SiFive X280 RVV Plane](runtime/x280/README.md) — On-die 16-core co-processor bring-up and mailbox ABI
- [Contributing](CONTRIBUTING.md) — Workflow, testing, and PR conventions

---

## Buy Tenstorrent QuietBox 2

[Buy Tenstorrent QuietBox 2](https://tenstorrent.com/en/hardware/tt-quietbox)

---

## License

ModuQB2 is licensed under the **Apache License, Version 2.0**. See [LICENSE](LICENSE) for full terms and [NOTICE](NOTICE) for third-party attributions.
