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

### Ready to Run

- [DeepSeek-V4.1-Flash-1214](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF)
- [Inkling-2-Mini](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF)
- [NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF)
- [Hy4.1-flash](https://huggingface.co/ISTA-DASLab/Hy4.1-flash-GSQ-RCO-GGUF)

### In Progress / Roadmap

- [GLM-5.4](https://huggingface.co/zai-org/GLM-5.4)
- [K-EXAONE 2.0](https://huggingface.co/LGAI-EXAONE/K-EXAONE-2.0-750B-A37B)
- [Ling-3.3-flash](https://huggingface.co/inclusionAI/Ling-3.3-flash)
- [Motif-3](https://huggingface.co/Motif-Technologies/Motif-3)
- [Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next)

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

Pass a Hugging Face model ID (downloaded automatically on first run) or a local GGUF directory:

```sh
# Quick start: Inkling-2-Mini (~11.4 GB)
python3 tools/serve.py ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF

# Flagship: DeepSeek-V4.1-Flash-1214 (748.5B MoE; pass --quant IQ1_M or IQ2_XXS)
python3 tools/serve.py ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF --quant IQ1_M

# Or run from an already-downloaded local directory
python3 tools/serve.py ./models/Inkling-2-Mini
```

`tools/serve.py` automatically downloads only the selected quant (plus Engram and optional DSpark drafter when present), extracts the tokenizer directly from the GGUF file, caches TP=4 packed weights under `~/.cache/moduqb2`, and runs the `< 85 °C` sysfs thermal guard in the background.

Endpoints exposed on `http://localhost:8080`:

- **OpenAI API**: `POST /v1/chat/completions`
- **Anthropic API**: `POST /v1/messages`
- **Live Telemetry Dashboard**: `GET /dashboard`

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
- Always run silicon workloads under the `< 85 °C` thermal guard (enabled automatically by `tools/serve.py`, or manually via `tools/thermal_log.py log --abort-c 85`).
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

<p align="center">
  <a href="https://tenstorrent.com/en/hardware/tt-quietbox">
    <img src="https://cdn.sanity.io/images/jpb4ed5r/production/463acfef6d293ecd0a90e98abd18385c7c857a7b-4948x2720.png?w=1200" alt="Tenstorrent TT-QuietBox 2 (Blackhole)" width="640">
  </a>
</p>

<p align="center">
  <strong><a href="https://tenstorrent.com/en/hardware/tt-quietbox">BUY TT QuietBox 2</a></strong> — <strong>$9,999 USD</strong>
</p>

| Category | Specification |
| :--- | :--- |
| **Model / Price** | **TT-QuietBox 2 (Blackhole)** (`TW-04003`) · **$9,999 USD** *(direct from Tenstorrent)* |
| **AI Accelerators** | `2× Blackhole p300c` liquid-cooled cards (`4×` Blackhole ASICs, SKU `TC-03007 × 2`) |
| **Tensix Cores & Clock** | `480` Tensix cores (`120` per chip, `240` per card) @ `1.35 GHz` AI clock |
| **On-Chip SRAM** | `720 MB` total (`180 MB` per chip, `1.5 MB` per Tensix core) |
| **Accelerator Memory** | `128 GB GDDR6` (`32 GB` per chip, `64 GB` per card) |
| **Memory Bandwidth** | `2,048 GB/s` total (`1,024 GB/s` per card, `512 GB/s` per ASIC) |
| **Chip Interconnect** | `800 Gbps` between any two ASICs · `1.6 Tbps` card-to-card (internal Samtec ARP6 cable) |
| **Host CPU & Board** | `AMD Ryzen 7 9700X` (8-core, `3.8 GHz`, 65 W) · `ASRock B850M-C` (mATX) |
| **System Memory** | `256 GB` (`4× 64 GB`) `DDR5-5600` UDIMM (CL46) |
| **Storage** | `4 TB` WD Blue SN5000 NVMe SSD (PCIe Gen4 x4) |
| **Operating System** | `Ubuntu 24.04 LTS` (pre-installed with Tenstorrent open-source stack) |
| **Power Supply & Draw** | `1,600 W` Cooler Master V Platinum 1600 V2 · `320 W` idle · up to `1,300 W` max system (`1,100 W` cards) |
| **Cooling & Acoustics** | Liquid + forced air · **`38 dBA`** under max load |
| **Connectivity & I/O** | `1× HDMI`, `8× USB` (`1×` 3.2 Gen2 Type-A, `1×` 3.2 Gen2 Type-C, `2×` 3.2 Gen1, `4×` USB 2.0), Gigabit LAN, Wi-Fi 6 (`802.11ax`), Bluetooth `5.3` |
| **Dimensions & Weight** | `15.6" × 9.1" × 17.8"` (`39.5 × 23.1 × 45.2 cm`) · `20 kg` (`44 lbs`) |

Official product specifications: [docs.tenstorrent.com — TT-QuietBox 2 Specifications](https://docs.tenstorrent.com/systems/quietbox/quietbox-bh-2/specifications.html)

---

## License

ModuQB2 is licensed under the **Apache License, Version 2.0**. See [LICENSE](LICENSE) for full terms and [NOTICE](NOTICE) for third-party attributions.
