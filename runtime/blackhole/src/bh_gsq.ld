/* SPDX-License-Identifier: Apache-2.0 */
ENTRY(_start)

SECTIONS {
    . = 0x000000;
    .text.boot : {
        KEEP(*(.text.boot))
    }
    ASSERT(. <= 0x000010, "boot stub overlaps ARC throttle scratch [0x10, 0x20)")

    . = 0x000020;
    .text : {
        *(.text.startup)
        *(.text .text.*)
    }
    .rodata : ALIGN(16) {
        *(.rodata .rodata.*)
        *(.srodata .srodata.*)
    }
    .data : ALIGN(16) {
        *(.data .data.*)
        *(.sdata .sdata.*)
    }
    .bss (NOLOAD) : ALIGN(16) {
        __bss_start = .;
        *(.bss .bss.*)
        *(.sbss .sbss.*)
        *(COMMON)
        . = ALIGN(16);
        __bss_end = .;
    }
    ASSERT(. <= 0x024000, "BRISC firmware exceeds BH_FW_END (0x024000)")

    .once 0x024000 : {
        *(.once)
    }
    ASSERT(. <= 0x026000, ".once overlaps BH_CTRL_BASE (0x026000)")
}
