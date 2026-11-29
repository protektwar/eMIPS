"""Control Transfer Records: Smctr / Ssctr (LF20; The RISC-V Instruction Set
Manual, Volume II: Privileged Architecture 20250508, ch. 11).

:class:`CTR` is a hart's CTR state (``RVMachine.ctr``, None without the
extensions): the control registers (mctrctl; sctrctl is its view without M /
MTE; vsctrctl with H), sctrdepth, sctrstatus (WRPTR, FROZEN), the circular
buffer of 256 records (ctrsource, ctrtarget, ctrdata) and the elapsed-cycle
counter.  The hart calls :meth:`CTR.retire` after every retired instruction
(branches, jumps, trap returns), :meth:`CTR.trap` after every trap entry and
:meth:`CTR.tick` with its cycles; the CSRs reach it through ``emips.rvcsr``
(sireg* with siselect 0x200-0x2FF: the logical entries).

Every optional field is implemented: the transfer-type filters and NTBREN,
the external-trap enables, RAS emulation, BPFRZ / LCOFIFRZ, TYPE, cycle
counting with four exponent bits (a 27-bit counter), every depth 16-256.
MISP is read-only 0 (the hart predicts nothing; the pipelines' prediction is
timing only).  Choices: ``sim.DEVIATIONS["RISC-V control transfer records"]``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .riscv import RV
    from .simrv import RVMachine

M64 = 0xFFFFFFFFFFFFFFFF
#: xctrctl (Figure 42): the mode enables, RASEMU, the external-trap enables, the
#: freezes, the transfer-type filters 47:32
U, S, M = 1, 2, 4
RASEMU, STE, MTE, BPFRZ, LCOFIFRZ = 1 << 7, 1 << 8, 1 << 9, 1 << 11, 1 << 12
EXCINH, INTRINH, TRETINH, NTBREN, TKBRINH = (1 << b for b in (33, 34, 35, 36, 37))
FILTERS = sum(1 << b for b in (33, 34, 35, 36, 37, 40, 41, 42, 43, 44, 45, 46, 47))
#: sctrstatus (Figure 45)
FROZEN = 1 << 31
#: the transfer types (Table 28: E-Trace's itype encodings)
EXCEPTION, INTERRUPT, TRAP_RETURN, NOT_TAKEN, TAKEN = 1, 2, 3, 4, 5
INDIRECT_CALL, DIRECT_CALL, INDIRECT_JUMP, DIRECT_JUMP = 8, 9, 10, 11
CO_ROUTINE_SWAP, FUNCTION_RETURN, OTHER_INDIRECT, OTHER_DIRECT = 12, 13, 14, 15
TYPE_NAMES = {1: "exception", 2: "interrupt", 3: "trap return", 4: "not-taken branch",
              5: "taken branch", 8: "indirect call", 9: "direct call",
              10: "indirect jump", 11: "direct jump", 12: "co-routine swap",
              13: "function return", 14: "other indirect jump (with linkage)",
              15: "other direct jump (with linkage)"}
#: the filter bit of each type (Table 21; not-taken branches: NTBREN enables)
INHIBIT = {1: 33, 2: 34, 3: 35, 5: 37, 8: 40, 9: 41, 10: 42, 11: 43, 12: 44, 13: 45,
           14: 46, 15: 47}
#: ctrdata's implemented bits (Figure 48: TYPE 3:0, CCV 15, CC 31:16)
DATA_MASK = 0xF | 1 << 15 | 0xFFFF << 16
#: the elapsed-cycle counter's width with four CCE bits (Table 30)
COUNTER_BITS = 27
_BRANCHES = frozenset(("beq", "bne", "blt", "bge", "bltu", "bgeu"))
_LINK = (1, 5)
_RETURNS = frozenset(("mret", "sret", "mnret"))
#: LCOFI (Sscofpmf 20.1) and the breakpoint exception (3.1.15)
LCOFI, BREAKPOINT = 13, 3


def transfer_type(i: "RV", pc: int, npc: int) -> int:
    """The type of a retired instruction's transfer (Table 29; 0: none):
    by opcode — a JALR is indirect whatever rs1 holds."""
    name = i.base.name
    if name in _BRANCHES:
        return TAKEN if npc != (pc + i.size) & M64 else NOT_TAKEN
    f = i.f
    if name == "jal":
        rd = f.get("rd", 0)
        return DIRECT_CALL if rd in _LINK else DIRECT_JUMP if rd == 0 else OTHER_DIRECT
    if name == "jalr":
        rd, rs = f.get("rd", 0), f.get("rs1", 0)
        if rd in _LINK:
            return CO_ROUTINE_SWAP if rs in _LINK and rs != rd else INDIRECT_CALL
        if rs in _LINK:
            return FUNCTION_RETURN
        return INDIRECT_JUMP if rd == 0 else OTHER_INDIRECT
    rn = i.name
    if rn in ("cm.popret", "cm.popretz"):
        return FUNCTION_RETURN
    if rn == "cm.jalt":                         # (CM.JT: index < 32)
        return DIRECT_CALL if f.get("index", 0) >= 32 else DIRECT_JUMP
    return 0


def encode_cc(count: int) -> int:
    """11.5.3: the 16-bit CC of an elapsed-cycle count — CCE 0 and CCM the
    count below 4096, else CCE = the index of the top one bit - 11 and CCM
    the 12 bits below it (CCE + 10 .. CCE - 1); saturating."""
    if count >= 1 << COUNTER_BITS:
        return 0xFFFF
    if count < 4096:
        return count
    e = count.bit_length() - 1 - 11
    return e << 12 | (count >> (e - 1)) & 0xFFF


def decode_cc(cc: int) -> int:
    """The count software computes from CC (11.5.3)."""
    cce, ccm = cc >> 12, cc & 0xFFF
    return ccm if cce == 0 else (4096 + ccm) << (cce - 1)


class CTR:
    """A hart's Control Transfer Records (see the module docstring)."""

    def __init__(self, m: "RVMachine") -> None:
        self.m = m
        c = m.csrs
        self.smctr = c.smctr
        self.mctrctl = 0
        self.vsctrctl = 0
        self.depth_field = 0                    # sctrdepth.DEPTH: 16 entries
        self.wrptr = 0
        self.frozen = False
        self.entries = [[0, 0, 0] for _ in range(256)]
        self.counter = 0                        # CtrCycleCounter
        self.ccv = False                        # (no record since a reset / write / clear)
        #: the mask of mctrctl's implemented bits (11.1.1: LCOFIFRZ with Sscofpmf)
        self.mask = M | S | U | RASEMU | STE | MTE | BPFRZ | FILTERS \
            | (LCOFIFRZ if c.sscofpmf else 0)
        if not self.smctr:                      # (Ssctr alone: no M-mode recording)
            self.mask &= ~(M | MTE)
        if m.xlen == 32:                        # (RV32: bits 63:32 not reachable — they
            pass                                # read 0 and the filters stay off)

    # -- the CSRs ------------------------------------------------------------------

    @property
    def depth(self) -> int:
        return 16 << self.depth_field

    def read_ctrl(self, which: str) -> int:
        """mctrctl / sctrctl (11.1.2: M and MTE read 0) / vsctrctl."""
        v = self.vsctrctl if which == "vs" else self.mctrctl
        if which != "m":
            v &= ~(M | MTE)
        return v & self.m.amask

    def write_ctrl(self, which: str, v: int) -> None:
        """A write of xctrctl; resets the cycle counter (11.5.3)."""
        if self.m.xlen == 32:                   # (RV32: the upper half stays)
            old = self.vsctrctl if which == "vs" else self.mctrctl
            v = (old & ~0xFFFFFFFF) | (v & 0xFFFFFFFF)
        mk = self.mask if which == "m" else self.mask & ~(M | MTE)
        if which == "vs":
            self.vsctrctl = (self.vsctrctl & ~mk) | (v & mk)
        else:
            self.mctrctl = (self.mctrctl & ~mk) | (v & mk)
        self.counter, self.ccv = 0, False

    def read_depth(self) -> int:
        return self.depth_field

    def write_depth(self, v: int) -> None:
        """sctrdepth.DEPTH: 0-4 (16-256); 5-7 reserved — the old value stays
        (WARL); WRPTR keeps its bits below the new depth."""
        d = v & 7
        if d <= 4:
            self.depth_field = d
            self.wrptr &= self.depth - 1

    def read_status(self) -> int:
        return (FROZEN if self.frozen else 0) | self.wrptr

    def write_status(self, v: int) -> None:
        self.frozen = bool(v & FROZEN)
        self.wrptr = v & (self.depth - 1)

    def _physical(self, logical: int) -> int | None:
        if logical >= self.depth:
            return None
        return (self.wrptr - logical - 1) % self.depth

    def read_entry(self, logical: int, k: int) -> int:
        """sireg (k 1: ctrsource), sireg2 (ctrtarget), sireg3 (ctrdata) of
        logical entry ``logical``; entries at or beyond the depth read 0."""
        y = self._physical(logical)
        if y is None or k > 3:
            return 0
        return self.entries[y][k - 1] & self.m.amask

    def write_entry(self, logical: int, k: int, v: int) -> None:
        y = self._physical(logical)
        if y is None or k > 3:
            return
        v &= self.m.amask
        if k == 2:
            v &= ~1                             # (MISP: read-only 0)
        elif k == 3:
            v &= DATA_MASK
        self.entries[y][k - 1] = v

    def clear(self) -> None:
        """SCTRCLR (11.3.1): every entry 0, the cycle counter and CCV."""
        for e in self.entries:
            e[0] = e[1] = e[2] = 0
        self.counter, self.ccv = 0, False

    # -- recording -----------------------------------------------------------------

    def enabled(self, mode: tuple[int, int]) -> bool:
        """11.1: the mode's enable — mctrctl.M (Smctr), sctrctl.S / U, and with
        V = 1 vsctrctl.S / U."""
        priv, v = mode
        if v:
            return bool(self.vsctrctl & (S if priv == 1 else U))
        return bool(self.mctrctl & (M if priv == 3 else S if priv == 1 else U))

    def active(self) -> bool:
        m = self.m
        return not self.frozen and not m.debug_mode and self.enabled((m.priv, m.v))

    def tick(self, cycles: int) -> None:
        """CtrCycleCounter counts the cycles CTR is active (11.5.3)."""
        if self.active():
            self.counter = min(self.counter + cycles, 1 << COUNTER_BITS)

    def _ctrl(self, a: tuple[int, int], b: tuple[int, int]) -> int:
        """The control register whose fields decide (11.5.1.1): vsctrctl when
        either mode is virtual, else mctrctl."""
        return self.vsctrctl if a[1] or b[1] else self.mctrctl

    def _inhibited(self, ctrl: int, typ: int) -> bool:
        if typ == NOT_TAKEN:
            return not ctrl & NTBREN
        bit = INHIBIT.get(typ)
        return bit is not None and bool(ctrl >> bit & 1)

    def _push(self, src: int, tgt: int, typ: int, ras: bool = False) -> None:
        data = typ | ((1 << 15 | encode_cc(self.counter) << 16) if self.ccv and not ras else 0)
        e = self.entries[self.wrptr]
        e[0], e[1], e[2] = (src & ~1) | 1, tgt & ~1, data
        self.wrptr = (self.wrptr + 1) % self.depth
        self.counter, self.ccv = 0, True

    def retire(self, pc: int, i: "RV", npc: int, before: tuple[int, int],
               after: tuple[int, int]) -> None:
        """A retired instruction: a branch or jump (in one mode), or a trap
        return (MRET / SRET / MNRET: Table 26)."""
        if self.frozen or self.m.debug_mode:
            return
        if i.base.name in _RETURNS:
            self._trap_return(pc, npc, before, after)
            return
        typ = transfer_type(i, pc, npc)
        if not typ or not self.enabled(before):
            return
        ctrl = self._ctrl(before, before)
        if ctrl & RASEMU:                       # (11.5.4: a return-address stack)
            if typ in (INDIRECT_CALL, DIRECT_CALL):
                self._push(pc, npc, typ, ras=True)
            elif typ == FUNCTION_RETURN:
                self.wrptr = (self.wrptr - 1) % self.depth
                self.entries[self.wrptr][0] &= ~1       # (V = 0)
            elif typ == CO_ROUTINE_SWAP:
                self.wrptr = (self.wrptr - 1) % self.depth
                self._push(pc, npc, typ, ras=True)       # (logical 0 overwritten)
            return
        if self._inhibited(ctrl, typ):
            return
        self._push(pc, npc, typ)

    def _trap_return(self, pc: int, npc: int, before, after) -> None:
        """Table 26: enabled -> enabled recorded, enabled -> disabled with
        ctrtarget.PC 0, from a disabled mode not at all."""
        if not self.enabled(before):
            return
        ctrl = self._ctrl(before, after)
        if ctrl & RASEMU or ctrl & TRETINH:
            return
        self._push(pc, npc if self.enabled(after) else 0, TRAP_RETURN)

    def _external_ok(self, before: tuple[int, int], to: tuple[int, int]) -> bool:
        """Table 27: the external-trap enables of the target mode and of every
        mode in between."""
        s_te, vs_te = self.mctrctl & STE, self.vsctrctl & STE
        m_te = self.mctrctl & MTE
        need = []
        sp, sv = before
        tp, tv = to
        if tp == 3:
            need.append(m_te)
        if sv and tv == 0 and tp >= 1:          # (out of the guest: HS's STE)
            need.append(s_te)
        if not sv and sp == 0 and tp >= 1:      # (U -> S / M: S's STE)
            need.append(s_te)
        if sv:                                  # (from VS / VU)
            if sp == 0 and (tv or tp >= 1):     # (VU -> VS / HS / M: VS's STE)
                need.append(vs_te)
        return all(need)

    def trap(self, epc: int, handler: int, cause: int, interrupt: bool,
             before: tuple[int, int], to: tuple[int, int]) -> None:
        """A trap taken (Table 26, 11.5.1.2, 11.5.5): freeze on a breakpoint /
        LCOFI with BPFRZ / LCOFIFRZ (the target's control register: vsctrctl
        into VS-mode, else sctrctl), else record it."""
        if self.frozen or self.m.debug_mode:
            return
        frz = self.vsctrctl if to[1] else self.mctrctl
        if (not interrupt and cause == BREAKPOINT and frz & BPFRZ) or \
                (interrupt and cause == LCOFI and frz & LCOFIFRZ):
            self.frozen = True
            return
        src_on, dst_on = self.enabled(before), self.enabled(to)
        if not src_on and not dst_on:
            return
        ctrl = self._ctrl(before, to)
        if ctrl & RASEMU:
            return
        typ = INTERRUPT if interrupt else EXCEPTION
        if src_on and not dst_on:               # (an external trap: 11.5.1.2)
            if self._external_ok(before, to):
                self._push(epc, 0, typ)
            return
        if self._inhibited(ctrl, typ):
            return
        self._push(epc if src_on else 0, handler, typ)

    # -- views ---------------------------------------------------------------------

    def records(self) -> list[tuple[int, int, int, int]]:
        """(logical entry, source, target, data) of the valid records, youngest
        first."""
        out = []
        for x in range(self.depth):
            y = self._physical(x)
            src, tgt, data = self.entries[y]
            if src & 1:
                out.append((x, src & ~1, tgt, data))
        return out

    def lines(self) -> list[str]:
        """The debugger's ``ctr`` and the Debug tab."""
        mc = self.mctrctl
        modes = [n for n, b in (("M", M), ("S", S), ("U", U)) if mc & b and (
            b != M or self.smctr)]
        vs = [n for n, b in (("VS", S), ("VU", U)) if self.vsctrctl & b]
        out = [f"CTR: recording in {', '.join(modes + vs) or 'no mode'}; depth {self.depth}, "
               f"WRPTR {self.wrptr}" + ("; FROZEN" if self.frozen else "")
               + ("; RAS emulation" if mc & RASEMU else "")]
        recs = self.records()
        for x, src, tgt, data in recs[:16]:
            typ = data & 0xF
            cc = (f", {decode_cc(data >> 16)} cycles" if data >> 15 & 1 else "")
            out.append(f"  {x:3d}: 0x{src:x} -> 0x{tgt:x}  "
                       f"{TYPE_NAMES.get(typ, f'type {typ}')}{cc}")
        if len(recs) > 16:
            out.append(f"  ... {len(recs) - 16} older records")
        if not recs:
            out.append("  (no record)")
        return out
