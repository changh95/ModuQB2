# Blackhole ERISC1 400G Bidirectional Ring Firmware (M3.1 Staged)

This directory contains the bare-metal **ERISC1** firmware and shared protocol ABI for QuietBox 2 (`4` Blackhole chips, `2` 400G links per direction = `4` active Ethernet tiles per chip, `16` active ERISC1 cores ring-wide), staged for **ModuQB2 M3.1** collective integration.

## Design Overview

- **Core & NoC Isolation**: Runs exclusively on **ERISC1** using **ETH TXQ0** (`0xFFB90000`) and **NoC 1** (`0xFFB30000`), leaving ERISC0 base link firmware and NoC 0 untouched. At boot, `erisc_main()` disables NoC 1 command FIFOs (`NIU_CFG_0` bit 16 cleared) and resets request counters so `CMD_CTRL` backpressures and `noc_idle()` tracks every issued transaction deterministically.
- **Deadlock-Free 2-VC 2-Hop Ring**:
  - **VC0 (`RX0`, 6 slots)**: Carries Hop-1 local quarters — Phase 0 (`my_q_fwd`, written locally and forwarded over NoC 1 to the same-chip partner ERISC's `FWD` arena for Hop-2) and Phase 1 (`my_q_other`, direct peer delivery).
  - **VC1 (`RX1`, 6 slots)**: Carries Hop-2 forwarded quarters — written unconditionally to destination without requiring `FWD` credits. TX strictly prioritizes VC1 over VC0, guaranteeing `FWD` drain and deadlock freedom for any payload size.
- **L1 Arena Layout (`0x4000..0x60000+`)**:
  - `TT_ETH_CHUNK_MAX = 13696` B, `TT_ETH_SLOT_STRIDE = 13760` B (`+64` B sequence/magic trailer).
  - `TX` (6 slots at `0x4000`), `RX0` (6 slots), `RX1` (6 slots), `FWD` (8 slots: 6 in-flight + 2 drain margin) — 26 slots (`357,760` B) fitting below `TT_ETH_TRIGGER_ADDR` (`0x5E000`).
  - Control & firmware regions: trigger (`0x5E000`), ETH peer credits (`0x5E040`), partner FWD credits (`0x5E050`), staging lines (`0x5E080`), static config (`0x5F000`), firmware image (`0x60000`).
- **Disjoint NoC 1 Transaction IDs (`0..15`)**:
  - `0..5`: RX0 writes (destination + partner FWD)
  - `6..11`: RX1 writes (destination)
  - `12..13`: Local TX reads (source -> TX slot)
  - `14`: Partner FWD credit write
  - `15`: Completion notification to local Tensix lead (`TT_L1_ETH_DONE_ADDR = 0x6200`)

## Files

| File | Role |
| --- | --- |
| `erisc_entry.S` | `_start` entry in `.text.entry`; sets `sp = 0xFFB02000` and invokes `erisc_main`. |
| `erisc.ld` | Linker script placing flat firmware at `0x60000` (`TT_ETH_FW_ADDR`) and asserting `SIZEOF(.bss) == 0`. |
| `erisc.h` | Low-level ETH TXQ0 (`txq_busy`, `eth_send`) and NoC 1 (`noc_read`, `noc_write`, `noc_idle`) MMIO helpers, including the BH-55 `CMD`-before-`STATUS` poll guard. |
| `qb2_eth.h` | Shared host / Tensix / ERISC1 ABI (`TtQb2EthConfig`, `TtQb2EthTrigger`, L1 addresses, slot geometry, and mode flags). |
| `erisc_qb2.cpp` | Pipelined 2-VC ring collective firmware supporting contiguous All-Gather, `TT_ETH_FLAG_STRIPED8` (8-ch DRAM All-Gather), `TT_ETH_FLAG_RS_STRIPED8` (8-ch DRAM Reduce-Scatter), `TT_ETH_FLAG_L1_QUAD` (4-quadrant L1 All-Gather), and `TT_ETH_FLAG_HOP1_NOTIFY` (early Hop-1 commit notification). |

## M3.1 Integration Plan

1. Add SFPI build targets for `erisc_qb2.elf` / `erisc_qb2.inc` in `runtime/blackhole/Makefile` with `.bss == 0` and static stack checks.
2. Wire host-side ERISC1 link discovery, `TtQb2EthConfig` upload, and reset release across all 4 QuietBox 2 chips.
3. Replace host PCIe bounce collectives with direct 400G ERISC1 ring All-Gather and Reduce-Scatter triggered from Tensix lead cores (`early_done` background credit drain overlapping post-collective compute).
