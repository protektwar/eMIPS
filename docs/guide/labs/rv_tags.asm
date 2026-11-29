# Lab 97 — Pointer masking: tagged pointers and a use-after-free (guide 5.13).
# M-mode turns on pointer masking for itself (mseccfg.PMM = 10: PMLEN 7,
# bits 63:57 ignored by every load and store).  `alloc` hands out 16-byte
# blocks whose pointers carry a 7-bit tag in bits 63:57, and writes the same
# tag into a tag table (one byte per block).  `check` compares a pointer's
# tag with its block's: what HWASAN does in software.  `free` retags the
# block, so a stale pointer no longer matches.
        .data
msg1:   .asciz  "value "
msg2:   .asciz  "\ntag mismatch: pointer tag "
msg3:   .asciz  ", memory tag "
nl:     .asciz  "\n"
        .align  4
heap:   .space  64                  # four 16-byte blocks
tags:   .space  4                   # their tags
next:   .word   1                   # the next tag to hand out
        .text
main:   li      t0, 2               # mseccfg.PMM = 10: PMLEN 7 in M-mode
        slli    t0, t0, 32
        csrs    mseccfg, t0
        li      a0, 0
        jal     alloc               # p = alloc(block 0)
        mv      s0, a0
        li      t0, 5
        sw      t0, 0(s0)           # a store through the tagged pointer
        mv      a0, s0
        jal     check
        lw      s1, 0(s0)           # ... and a load
        la      a0, msg1
        li      a7, 4
        ecall
        mv      a0, s1
        li      a7, 1
        ecall
        li      a0, 0
        jal     free                # free(p): block 0 gets a new tag
        mv      a0, s0
        jal     check               # the stale pointer: caught
        lw      s1, 0(s0)
        li      a7, 10
        ecall

# a0 = the block number -> a0 = a tagged pointer to it
alloc:  la      t0, next
        lw      t1, 0(t0)           # the tag
        addi    t2, t1, 1
        sw      t2, 0(t0)
        la      t2, tags
        add     t2, t2, a0
        sb      t1, 0(t2)           # the block's memory tag
        la      t2, heap
        slli    a0, a0, 4
        add     a0, a0, t2
        slli    t1, t1, 57          # the pointer's tag in bits 63:57
        or      a0, a0, t1
        ret

# a0 = the block number: retag it (stale pointers stop matching)
free:   la      t0, next
        lw      t1, 0(t0)
        addi    t2, t1, 1
        sw      t2, 0(t0)
        la      t2, tags
        add     t2, t2, a0
        sb      t1, 0(t2)
        ret

# a0 = a tagged pointer: compare its tag with its block's
check:  srli    t0, a0, 57          # the pointer's tag
        slli    t1, a0, 7           # the address without the tag ...
        srli    t1, t1, 7
        la      t2, heap
        sub     t1, t1, t2
        srli    t1, t1, 4           # ... its block
        la      t2, tags
        add     t2, t2, t1
        lbu     t1, 0(t2)           # the memory tag
        beq     t0, t1, 1f
        mv      t3, t1
        la      a0, msg2
        li      a7, 4
        ecall
        mv      a0, t0
        li      a7, 1
        ecall
        la      a0, msg3
        li      a7, 4
        ecall
        mv      a0, t3
        li      a7, 1
        ecall
        la      a0, nl
        li      a7, 4
        ecall
        li      a7, 10              # (a real checker would report and stop)
        ecall
1:      ret
# eMIPS: --arch rv64 --rv-ext imafdc_zicsr_zifencei_zicntr_smmpm_smnpm_ssnpm
