# Lab 96 — Double traps: a handler that faults too early (guide 5.13).
# M-mode delegates illegal instructions to S-mode, turns on Ssdbltrp for it
# (menvcfg.DTE) and runs `smain` in S-mode.  smain's illegal instruction
# traps into `strap`: SDT is now 1 until the handler is ready for a second
# trap.  But the handler reads mhartid — a machine-level CSR, illegal in
# S-mode — before it has saved anything.
        .data
msg1:   .asciz  "S handler: scause "
msg2:   .asciz  "M handler: mcause "
msg3:   .asciz  ", mtval2 "
msg4:   .asciz  ", at strap + "
nl:     .asciz  "\n"
        .text
main:   la      t0, mtrap
        csrw    mtvec, t0
        la      t0, strap
        csrw    stvec, t0
        li      t0, 1 << 2          # medeleg: illegal instructions to S-mode
        csrw    medeleg, t0
        li      t0, 1
        slli    t0, t0, 59          # menvcfg.DTE: Ssdbltrp on for S-mode
        csrs    menvcfg, t0
        li      t0, 0x1800          # MPP = S
        csrc    mstatus, t0
        li      t0, 0x800
        csrs    mstatus, t0
        la      t0, smain
        csrw    mepc, t0
        mret
smain:  unimp                       # an illegal instruction: to strap
        li      a7, 10
        ecall
        .balign 4
strap:  csrr    t1, mhartid         # the bug: M-level, illegal in S-mode
        csrw    sscratch, t1
        li      t0, 1 << 24         # sstatus.SDT = 0: ready for another trap
        csrc    sstatus, t0
        la      a0, msg1
        li      a7, 4
        ecall
        csrr    a0, scause
        li      a7, 1
        ecall
        la      a0, nl
        li      a7, 4
        ecall
        csrr    t0, sepc
        addi    t0, t0, 4           # skip the faulting instruction
        csrw    sepc, t0
        sret
        .balign 4
mtrap:  la      a0, msg2
        li      a7, 4
        ecall
        csrr    a0, mcause          # 16: a double trap
        li      a7, 1
        ecall
        la      a0, msg3
        li      a7, 4
        ecall
        csrr    a0, mtval2          # the cause the second trap had
        li      a7, 1
        ecall
        la      a0, msg4
        li      a7, 4
        ecall
        csrr    a0, mepc
        la      t0, strap
        sub     a0, a0, t0          # where it happened
        li      a7, 1
        ecall
        la      a0, nl
        li      a7, 4
        ecall
        li      a7, 10
        ecall
# eMIPS: --arch rv64 --rv-ext imafdc_zicsr_zifencei_zicntr_smdbltrp_ssdbltrp
