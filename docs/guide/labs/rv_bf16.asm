# Lab 99 — BF16: a float with half the bits (guide 5.13).
# For each single-precision value in `vals` the program converts it to BF16
# (FCVT.BF16.S, round to nearest even), prints the BF16 bits in hex, then the
# value converted back to single (FCVT.S.BF16: exact) and whether the
# conversion was inexact (fflags.NX).
        .data
vals:   .word   0x40490fdb          # pi
        .word   0x3eaaaaab          # 1/3
        .word   0x3f808000          # 1 + 2^-8: half-way between two BF16s
        .word   0x3f818000          # 1 + 3 * 2^-8: half-way too
        .word   0x47c35000          # 100000
        .word   0x7f7fffff          # the largest single
        .word   0x00000001          # the smallest single (a subnormal)
msg1:   .asciz  " -> "
msg2:   .asciz  "  inexact\n"
nl:     .asciz  "\n"
        .text
main:   la      s0, vals
        li      s1, 7
loop:   flw     ft0, 0(s0)
        csrwi   fflags, 0
        fcvt.bf16.s fa0, ft0, rne
        csrr    s2, fflags
        fmv.x.h a0, fa0
        slli    a0, a0, 48          # (the 16 BF16 bits only)
        srli    a0, a0, 48
        li      a7, 34              # print in hex
        ecall
        la      a0, msg1
        li      a7, 4
        ecall
        fcvt.s.bf16 fa0, fa0
        li      a7, 2               # print_float
        ecall
        andi    s2, s2, 1
        la      a0, nl
        beqz    s2, 1f
        la      a0, msg2
1:      li      a7, 4
        ecall
        addi    s0, s0, 4
        addi    s1, s1, -1
        bnez    s1, loop
        li      a7, 10
        ecall
# eMIPS: --arch rv64 --rv-ext imafdc_zicsr_zifencei_zicntr_zfbfmin
