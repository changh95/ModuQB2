# SPDX-License-Identifier: Apache-2.0
SFPI_BIN ?= $(firstword $(wildcard \
  $(abspath $(CURDIR)/../../../*/tt-lab-eval/sfpi-*/compiler/bin) \
  $(abspath $(CURDIR)/../../../*/sfpi-*/compiler/bin) \
  $(HOME)/sfpi-7.76.0/compiler/bin \
  /opt/tenstorrent/sfpi/compiler/bin))
RISCV_GXX := $(SFPI_BIN)/riscv-tt-elf-g++
RISCV_OBJCOPY := $(SFPI_BIN)/riscv-tt-elf-objcopy
RISCV_OBJDUMP := $(SFPI_BIN)/riscv-tt-elf-objdump

HOST_CXX := g++
HOST_FLAGS := -O3 -std=gnu++20 -march=x86-64-v4 -ffp-contract=off -Isrc -Ibuild \
              -Wall -Wextra -Wpedantic -Wshadow -Werror -Wno-unused-parameter

SFPI_MARCH ?= rv32imf_zba_zbb_zicsr_zifencei_xtttensixbh
SFPI_FLAGS := -O2 -std=gnu++20 -Wall -Wextra -Werror -Wno-unused-parameter \
              -fno-exceptions -fno-rtti -fno-threadsafe-statics \
              -ffreestanding -fno-builtin -ffp-contract=fast \
              -mcpu=tt-bh -march=$(SFPI_MARCH) -mabi=ilp32f -fcallgraph-info=su,da \
              -Isrc -Ibuild

.PHONY: all clean check test

all: build/bh-gsq build/test-bh-gsq

build:
	mkdir -p build

build/bh_gsq_sfpu.inc: src/bh_gsq_kernels.sfpu tools/sfpu.py | build
	python3 tools/sfpu.py src/bh_gsq_kernels.sfpu -o $@

build/brisc_bh_gsq.elf: src/bh_gsq_entry.S src/brisc_bh_gsq.cpp src/bh_gsq.ld src/bh_gsq_abi.h build/bh_gsq_sfpu.inc | build
	$(RISCV_GXX) $(SFPI_FLAGS) -nostdlib -Wl,-T,src/bh_gsq.ld -Wl,--no-warn-rwx-segments \
		-o $@ src/bh_gsq_entry.S src/brisc_bh_gsq.cpp

build/brisc_bh_gsq.bin: build/brisc_bh_gsq.elf
	$(RISCV_OBJCOPY) -O binary $< $@

build/brisc_bh_gsq.inc: build/brisc_bh_gsq.bin
	python3 -c 'import pathlib; b=pathlib.Path("$<").read_bytes(); pathlib.Path("$@").write_text("static const uint8_t brisc_bh_gsq_bin[] = {\n" + ",".join(f"0x{x:02x}" for x in b) + "\n};\n")'

build/bh-gsq: src/bh_gsq_main.cpp src/bh_gsq_quant.cpp src/bh_gsq_device.cpp src/bh_glimmer.cpp src/safetensors.cpp src/json.cpp src/bh_gsq_abi.h src/bh_gsq_quant.h src/bh_gsq_device.h build/brisc_bh_gsq.inc | build
	$(HOST_CXX) $(HOST_FLAGS) -o $@ src/bh_gsq_main.cpp src/bh_gsq_quant.cpp src/bh_gsq_device.cpp src/bh_glimmer.cpp src/safetensors.cpp src/json.cpp -lpthread

build/test-bh-gsq: tests/test_bh_gsq.cpp src/bh_gsq_quant.cpp src/bh_gsq_abi.h src/bh_gsq_quant.h | build
	$(HOST_CXX) $(HOST_FLAGS) -o $@ tests/test_bh_gsq.cpp src/bh_gsq_quant.cpp

build/bench-m5-silicon: tests/bench_m5_silicon.cpp src/bh_gsq_quant.cpp src/bh_gsq_device.cpp src/bh_gsq_abi.h src/bh_gsq_quant.h src/bh_gsq_device.h build/brisc_bh_gsq.inc | build
	$(HOST_CXX) $(HOST_FLAGS) -o $@ tests/bench_m5_silicon.cpp src/bh_gsq_quant.cpp src/bh_gsq_device.cpp -lpthread

check: build/brisc_bh_gsq.elf build/brisc_bh_gsq.bin
	@echo "=== ELF size & forbidden FP instruction audit (zero fdiv.s/fsqrt.s/fcvt.w.s.*rtz) ==="
	size build/brisc_bh_gsq.elf || ls -lh build/brisc_bh_gsq.bin
	@! $(RISCV_OBJDUMP) -d build/brisc_bh_gsq.elf | grep -E '\b(fdiv\.s|fsqrt\.s|fcvt\.w\.s.*rtz)\b'
	@echo "FORBIDDEN_FP_INSN_CHECK=PASS (0 hits)"
	@echo "=== Static stack depth audit (tools/check_stack.py) ==="
	python3 tools/check_stack.py build/brisc_bh_gsq.elf-brisc_bh_gsq.ci brisc_main 7168
	@echo "=== ARC scratch [0x10, 0x20) preservation audit ==="
	python3 -c 'import pathlib; b=pathlib.Path("build/brisc_bh_gsq.bin").read_bytes(); assert b[0x10:0x20]==bytes(16), "ARC scratch nonzero!"; print("ARC_SCRATCH_ZERO_CHECK=PASS")'

test: build/test-bh-gsq check
	./build/test-bh-gsq

clean:
	rm -rf build
