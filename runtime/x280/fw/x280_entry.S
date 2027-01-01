// SPDX-License-Identifier: Apache-2.0
// Bare-metal RV64GCV startup entrypoint for Tenstorrent Blackhole on-die SiFive X280 cores.

.section .text.entry, "ax"
.global _start
.extern x280_main
.extern __bss_start
.extern __bss_end
.extern __stack_top

_start:
    // Preserve incoming a0 (optional caller-supplied X280CoreMailbox* address).
    // Initialize stack pointer (16-byte aligned per RV64 LP64D ABI).
    la      sp, __stack_top
    andi    sp, sp, -16

    // Zero .bss section if non-empty.
    la      t0, __bss_start
    la      t1, __bss_end
1:
    bgeu    t0, t1, 2f
    sd      zero, 0(t0)
    addi    t0, t0, 8
    j       1b
2:
    // Enter freestanding RVV 1.0 mailbox dispatch loop.
    call    x280_main

    // Park cleanly after X280_OP_SHUTDOWN or unexpected return.
3:
    wfi
    j       3b
