/* SPDX-License-Identifier: Apache-2.0 */
/* Bare-metal RV64GCV linker script for on-die SiFive X280 co-processor firmware. */

OUTPUT_ARCH(riscv)
ENTRY(_start)

MEMORY
{
    L2RAM (rwx) : ORIGIN = 0x0000000080000000, LENGTH = 256K
}

SECTIONS
{
    .text : ALIGN(16) {
        *(.text.entry)
        *(.text .text.*)
    } > L2RAM

    .rodata : ALIGN(16) {
        *(.rodata .rodata.* .srodata .srodata.*)
    } > L2RAM

    .data : ALIGN(16) {
        *(.data .data.* .sdata .sdata.*)
    } > L2RAM

    .bss (NOLOAD) : ALIGN(16) {
        __bss_start = .;
        *(.bss .bss.* .sbss .sbss.*)
        *(COMMON)
        . = ALIGN(8);
        __bss_end = .;
    } > L2RAM

    ASSERT(SIZEOF(.bss) == 0, "X280 bare-metal firmware must not rely on nonzero .bss")

    . = ALIGN(16);
    __stack_bottom = .;
    . += 16K;
    __stack_top = .;

    ASSERT(__stack_top <= ORIGIN(L2RAM) + LENGTH(L2RAM), "X280 firmware + stack exceeds 256K L2RAM window")

    /DISCARD/ : {
        *(.eh_frame*)
        *(.comment)
    }
}
