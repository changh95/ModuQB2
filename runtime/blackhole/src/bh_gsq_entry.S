// SPDX-License-Identifier: Apache-2.0
.section .text.boot, "ax"
.global _start
.extern brisc_main

_start:
    j _bh_start
    nop
    nop
    nop

.section .text.startup, "ax"
.global trisc0_entry
.global trisc1_entry
.global trisc2_entry
.global ncrisc_entry
.extern trisc_worker_main

_bh_start:
    li sp, 0xFFB02000
    // Write 64-byte stack canary at [0xFFB00000, 0xFFB00040)
    li t0, 0xFFB00000
    li t1, 0xFFB00040
    li t2, 0x5A5A3C3C
1:
    sw t2, 0(t0)
    addi t0, t0, 4
    bltu t0, t1, 1b

    // Zero .bss
    la t0, __bss_start
    la t1, __bss_end
2:
    bgeu t0, t1, 3f
    sw zero, 0(t0)
    addi t0, t0, 4
    j 2b
3:
    call brisc_main
4:
    j 4b

.balign 16
trisc0_entry:
    li sp, 0xFFB01000
    li a0, 0
    call trisc_worker_main
1:
    j 1b

.balign 16
trisc1_entry:
    li sp, 0xFFB01000
    li a0, 1
    call trisc_worker_main
1:
    j 1b

.balign 16
trisc2_entry:
    li sp, 0xFFB01000
    li a0, 2
    call trisc_worker_main
1:
    j 1b

.balign 16
ncrisc_entry:
    li sp, 0xFFB01000
    li a0, 3
    call trisc_worker_main
1:
    j 1b
