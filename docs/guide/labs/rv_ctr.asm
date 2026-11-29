# Lab 98 — Control transfer records: what led to the crash (guide 5.13).
# M-mode turns on CTR for itself (mctrctl.M) and runs `main`, which calls
# `walk` three times on a small list of "handlers"; the third entry is a
# broken pointer to code that is not a handler and crashes with an illegal
# instruction.  The trap handler freezes CTR, then reads the newest records
# through siselect / sireg / sireg3
# (logical entry 0 = the youngest) and prints, for each, its type (Table
# 28: 1 exception, 5 taken branch, 9 direct call, 10 indirect jump, 13
# return ...) and where it came from (the source PC - main).
        .data
list:   .dword  node1, node2, bad
msg1:   .asciz  "type "
msg2:   .asciz  " from main+"
nl:     .asciz  "\n"
        .text
main:   la      t0, trap
        csrw    mtvec, t0
        li      t0, 4               # mctrctl.M: record M-mode's transfers
        csrw    0x34e, t0
        li      a0, 0
        la      s0, list
        li      s1, 3
loop:   ld      t1, 0(s0)
        jal     walk
        addi    s0, s0, 8
        addi    s1, s1, -1
        bnez    s1, loop
        li      a7, 10
        ecall
walk:   jr      t1                  # an indirect jump to the handler
node1:  addi    a0, a0, 1
        ret
node2:  addi    a0, a0, 2
        ret
bad:    unimp                       # (no handler: an illegal instruction)

        .balign 4
trap:   li      t0, 1
        slli    t0, t0, 31          # sctrstatus.FROZEN: the handler's own
        csrs    0x14f, t0           # branches are not recorded
        li      s2, 0               # the logical entry
        li      s3, 6               # how many to print
next:   addi    t0, s2, 0x200       # siselect = 0x200 + entry
        csrw    0x150, t0
        csrr    t0, 0x153           # sireg3 = ctrdata
        andi    t0, t0, 0xf         # TYPE
        la      a0, msg1
        li      a7, 4
        ecall
        mv      a0, t0
        li      a7, 1
        ecall
        la      a0, msg2
        li      a7, 4
        ecall
        csrr    a0, 0x151           # sireg = ctrsource (bit 0: V)
        andi    a0, a0, -2
        la      t0, main
        sub     a0, a0, t0
        li      a7, 1
        ecall
        la      a0, nl
        li      a7, 4
        ecall
        addi    s2, s2, 1
        blt     s2, s3, next
        li      a7, 10
        ecall
# eMIPS: --arch rv64 --rv-ext imafdc_zicsr_zifencei_zicntr_smcsrind_smctr
