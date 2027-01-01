# SPDX-License-Identifier: Apache-2.0
# ModuQB2 On-Die SiFive X280 RV64GCV Co-Processor Firmware Build & Static Audit (M3.2)

SFPI_BIN ?= $(firstword $(wildcard \
  $(abspath $(CURDIR)/../../../*/tt-lab-eval/sfpi-*/compiler/bin) \
  $(abspath $(CURDIR)/../../../*/sfpi-*/compiler/bin) \
  $(HOME)/sfpi-7.76.0/compiler/bin \
  /opt/tenstorrent/sfpi/compiler/bin))

RISCV_GXX     := $(SFPI_BIN)/riscv-tt-elf-g++
RISCV_OBJCOPY := $(SFPI_BIN)/riscv-tt-elf-objcopy
RISCV_OBJDUMP := $(SFPI_BIN)/riscv-tt-elf-objdump
RISCV_SIZE    := $(SFPI_BIN)/riscv-tt-elf-size

X280_FLAGS := -O2 -std=gnu++20 -Wall -Wextra -Werror -Wno-unused-parameter \
              -march=rv64gcv -mabi=lp64d -mcmodel=medany \
              -ffreestanding -fno-builtin -fno-exceptions -fno-rtti -fno-threadsafe-statics \
              -I.

.PHONY: all check clean

all: build/x280_fw.elf build/x280_fw.bin build/x280_fw.inc

build:
	mkdir -p $@

build/x280_fw.elf: fw/x280_entry.S fw/x280_fw.cpp fw/x280.ld x280_abi.h x280_mailbox.h | build
	$(RISCV_GXX) $(X280_FLAGS) -nostdlib -Wl,-T,fw/x280.ld -Wl,--no-warn-rwx-segments \
		-o $@ fw/x280_entry.S fw/x280_fw.cpp

build/x280_fw.bin: build/x280_fw.elf
	$(RISCV_OBJCOPY) -O binary $< $@

build/x280_fw.inc: build/x280_fw.bin
	python3 -c 'import pathlib; b=pathlib.Path("$<").read_bytes(); pathlib.Path("$@").write_text("// SPDX-License-Identifier: Apache-2.0\nstatic const uint8_t x280_fw_bin[] = {\n" + ",".join(f"0x{x:02x}" for x in b) + "\n};\n")'

check: build/x280_fw.elf build/x280_fw.bin
	@echo "=== X280 RV64GCV ELF Section Sizes ==="
	$(RISCV_SIZE) build/x280_fw.elf
	@echo "=== X280 RVV 1.0 vrgather.vv LMUL=1 Disassembly Audit ==="
	python3 tools/check_rvv_lmul1.py $(RISCV_OBJDUMP) build/x280_fw.elf

clean:
	rm -rf build
