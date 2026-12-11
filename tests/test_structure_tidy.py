"""The text rewrites applied to structured code. Each is checked again on every
function by verification; these pin down the shapes they accept and refuse."""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from ps2decomp import structure  # noqa: E402


class TestTidy(unittest.TestCase):
    def test_comparison_tested_against_zero_is_the_comparison(self):
        self.assertEqual(structure.tidy("if (((u64)((s64)s1 < (s64)0x6ull)) != 0ull) {"),
                         "if ((s64)s1 < 6) {")
        self.assertEqual(structure.tidy("if (((u64)(a0 < v1)) == 0ull) {"),
                         "if (!(a0 < v1)) {")

    def test_small_sign_extended_literal(self):
        self.assertEqual(structure.tidy("v1 = Sx32(0x9u);"), "v1 = 0x9ull;")
        # 0x80000000 and above change under sign extension.
        self.assertEqual(structure.tidy("v1 = Sx32(0x80000000u);"), "v1 = Sx32(0x80000000u);")

    def test_inner_sign_extension_of_an_addend(self):
        self.assertEqual(structure.tidy("v0 = Sx32(s0 + (Sx32((u32)s1 << 2)));"),
                         "v0 = Sx32(s0 + ((u32)s1 << 2));")
        self.assertEqual(
            structure.tidy("v0 = Sx32(s0 + (Sx32((u32)(Sx32((Sx32((u32)s1 << 3)) - s1)) << 4)));"),
            "v0 = Sx32(s0 + ((u32)(((u32)s1 << 3) - s1) << 4));")

    def test_inner_sign_extension_kept_under_other_operators(self):
        # Under a shift right the high bits reach the low 32; only sums and
        # differences are rewritten.
        line = "v0 = Sx32(s0 >> (Sx32(a0 + a1)));"
        self.assertEqual(structure.tidy(line), line)


class TestFoldConstants(unittest.TestCase):
    def test_two_steps_are_one_constant_named_by_its_string(self):
        self.assertEqual(structure.fold_constants(["    v0 = 0x4B0000ull;", "    v0 = Sx32(v0 + 0x1518u);"],
                                                  {0x4B1518: "exception"}),
                         ["    v0 = 0x4B0000ull;", '    v0 = 0x004B1518ull;  /* "exception" */'])

    def test_lui_alone_is_not_a_string(self):
        # A string beginning where lui's half points is no reason to name it.
        self.assertEqual(structure.fold_constants(["    v0 = 0x4C0000ull;"], {0x4C0000: "Slip Speed"}),
                         ["    v0 = 0x4C0000ull;"])


class TestFoldAddresses(unittest.TestCase):
    def test_memory_address_is_folded(self):
        self.assertEqual(structure.fold_addresses(["    t1 = ReadS32((u32)0x4A0000ull + 0xFFFFB0A0u);"]),
                         ["    t1 = ReadS32(0x0049B0A0u);"])
        self.assertEqual(structure.fold_addresses(["    Write32((u32)0x520000ull + 0xFFFFBAA8u, (u32)v1);"]),
                         ["    Write32(0x0051BAA8u, (u32)v1);"])

    def test_sign_extended_address_is_folded(self):
        self.assertEqual(structure.fold_addresses(["    a0 = Sx32((0x4C0000ull) + 0xFFFF9AD0u);"]),
                         ["    a0 = 0x004B9AD0ull;"])
        # Past 0x7FFFFFFF it is sign-extended, as Sx32 would.
        self.assertEqual(structure.fold_addresses(["    a0 = Sx32((0x80000000ull) + 0x10u);"]),
                         ["    a0 = 0xFFFFFFFF80000010ull;"])

    def test_known_string_is_named(self):
        self.assertEqual(structure.fold_addresses(["    a0 = Sx32((0x4C0000ull) + 0xFFFF9AD0u);"],
                                                  {0x4B9AD0: "dbcman : SendData2"}),
                         ['    a0 = 0x004B9AD0ull;  /* "dbcman : SendData2" */'])
        # The upper half alone (lui's, an offset still to come) is no string's
        # address, even where one begins.
        self.assertEqual(structure.fold_addresses(["    v0 = 0x4C0000ull;"], {0x4C0000: "Slip Speed"}),
                         ["    v0 = 0x4C0000ull;"])

    def test_a_sum_inside_a_larger_expression_is_kept(self):
        # Only a whole argument folds: here the sum is one operand of more.
        line = "    v0 = ReadS32((u32)0x4A0000ull + 0xFFFFB0A0u + a1);"
        self.assertEqual(structure.fold_addresses([line]), [line])
        line = "    v0 = a1 * (u32)0x4A0000ull + 0x10u;"
        self.assertEqual(structure.fold_addresses([line]), [line])


class TestDoWhile(unittest.TestCase):
    LOOP = ["    for (;;) {",
            "        Tick(c, 0x00100000u);",
            "        s1 = Sx32(s1 + 0x1u);",
            "        if ((s64)s1 < 6) {",
            "                continue;",
            "        } else {",
            "                break;",
            "        }",
            "    }"]

    def test_loop_ending_in_its_test(self):
        self.assertEqual(structure.loops_to_do_while(self.LOOP),
                         ["    do {",
                          "        Tick(c, 0x00100000u);",
                          "        s1 = Sx32(s1 + 0x1u);",
                          "    } while ((s64)s1 < 6);"])

    def test_reversed_test_is_negated(self):
        loop = list(self.LOOP)
        loop[4], loop[6] = "                break;", "                continue;"
        self.assertEqual(structure.loops_to_do_while(loop)[-1], "    } while (!((s64)s1 < 6));")

    def test_other_continue_keeps_the_for(self):
        loop = self.LOOP[:2] + ["        if (a0 != 0ull) { continue; }"] + self.LOOP[2:]
        self.assertEqual(structure.loops_to_do_while(loop), loop)


class TestLoopShapes(unittest.TestCase):
    def test_negate(self):
        self.assertEqual(structure.negate("v1 != 0ull"), "v1 == 0ull")
        self.assertEqual(structure.negate("(s64)s1 < 6"), "(s64)s1 >= 6")
        self.assertEqual(structure.negate("!(a && b)"), "a && b")
        self.assertEqual(structure.negate("ReadS32((u32)a0) == 0ull"), "!(ReadS32((u32)a0) == 0ull)")

    def test_independent_delay_slot_is_hoisted(self):
        lines = ["    { const bool t = v1 != 0ull;",
                 "      s2 = Sx32(s2 + s4);",
                 "      if (t) {",
                 "            a0 = s2;",
                 "      } else {",
                 "            a0 = s3;",
                 "      } }"]
        self.assertEqual(structure.hoist_delay_slots(lines),
                         ["    s2 = Sx32(s2 + s4);",
                          "    if (v1 != 0ull) {",
                          "            a0 = s2;",
                          "    } else {",
                          "            a0 = s3;",
                          "    }"])

    def test_dependent_delay_slot_stays(self):
        lines = ["    { const bool t = v1 != 0ull;",
                 "      v1 = Sx32(s2 + s4);",
                 "      if (t) {",
                 "      } }"]
        self.assertEqual(structure.hoist_delay_slots(lines), lines)
        stored = ["    { const bool t = v1 != 0ull;",
                  "      Write32((u32)a0, (u32)v1);",
                  "      if (t) {",
                  "      } }"]
        self.assertEqual(structure.hoist_delay_slots(stored), stored)

    def test_empty_then_is_inverted(self):
        lines = ["    if (at == 0ull) {", "    } else {", "            v1 = 0x1ull;", "    }"]
        self.assertEqual(structure.invert_empty_then(lines),
                         ["    if (at != 0ull) {", "            v1 = 0x1ull;", "    }"])

    def test_guarded_loop_becomes_while(self):
        lines = ["    for (;;) {",
                 "        Tick(c, 0x00101D78u);",
                 "        if (v0 == v1) {",
                 "                a0 = Sx32(a0 + 0x1u);",
                 "                continue;",
                 "        } else {",
                 "                break;",
                 "        }",
                 "    }"]
        self.assertEqual(structure.loop_guards(lines),
                         ["    while (v0 == v1) {",
                          "        Tick(c, 0x00101D78u);",
                          "        a0 = Sx32(a0 + 0x1u);",
                          "    }"])

    def test_guard_after_other_statements_breaks(self):
        lines = ["    for (;;) {",
                 "        Tick(c, 0x00101D78u);",
                 "        v0 = ReadU8((u32)a0);",
                 "        if (v0 == v1) {",
                 "                a0 = Sx32(a0 + 0x1u);",
                 "                continue;",
                 "        } else {",
                 "                break;",
                 "        }",
                 "    }"]
        self.assertEqual(structure.loop_guards(lines),
                         ["    for (;;) {",
                          "        Tick(c, 0x00101D78u);",
                          "        v0 = ReadU8((u32)a0);",
                          "        if (v0 != v1) break;",
                          "        a0 = Sx32(a0 + 0x1u);",
                          "    }"])


class TestLinks(unittest.TestCase):
    def test_link_joins_its_call(self):
        self.assertEqual(structure.fold_links(["    ra = 0x0014ECF4ull;",
                                               "    out(); Call(c, 0x0015E8A0u); in();"]),
                         ["    out(); Call(c, 0x0015E8A0u, 0x0014ECF4u); in();"])

    def test_link_without_a_call_stays(self):
        lines = ["    ra = 0x0014ECF4ull;", "    a0 = s0;", "    out(); Call(c, 0x0015E8A0u); in();"]
        self.assertEqual(structure.fold_links(lines), lines)


class TestBackwardGotos(unittest.TestCase):
    def test_a_goto_back_spends_budget(self):
        lines = ["    a0 = s0;",
                 "L_001A9B70:;",
                 "    out(); Call(c, 0x00128B18u, 0x001A9B78u); in();",
                 "    if (v0 != v1) {",
                 "            a0 = s0;",
                 "            goto L_001A9B70;",
                 "    }"]
        out = structure.tick_backward_gotos(lines)
        self.assertEqual(out[5], "            { Tick(c, 0x001A9B70u); goto L_001A9B70; }")
        self.assertEqual(out[:5] + out[6:], lines[:5] + lines[6:])

    def test_a_goto_forward_is_left(self):
        lines = ["    if (a0 == 0ull) {", "        goto L_00100020;", "    }", "L_00100020:;",
                 "    v0 = a0;"]
        self.assertEqual(structure.tick_backward_gotos(lines), lines)

    def test_a_loop_header_with_its_tick_is_not_ticked_twice(self):
        lines = ["L_00100010:;", "    Tick(c, 0x00100010u);", "    a0 = a0 + 1;",
                 "    if (a0 != a1) goto L_00100010;"]
        self.assertEqual(structure.tick_backward_gotos(lines), lines)


class TestJumpSafeTemporaries(unittest.TestCase):
    """A label inside a `{ const bool t = C;` block: assigned instead (llvm-mingw refuses the jump past it)."""

    def test_a_block_with_a_label_assigns_its_temporary(self):
        lines = ["    { Tick(c, 0x0020E888u); goto L_0020E888; }",
                 "    { const bool t = (s64)v1 > 0;",
                 "      Write32((u32)s2 + 0x14u, (u32)v0);",
                 "      if (t) {",
                 "            ra = a0;",
                 "      } else {",
                 "L_0020E888:;",
                 "            v0 = 0x2ull;",
                 "      } }"]
        out = structure.jump_safe_temporaries(lines)
        self.assertEqual(out[1], "    { bool t; t = (s64)v1 > 0;")
        self.assertEqual(out[:1] + out[2:], lines[:1] + lines[2:])

    def test_a_block_without_a_label_is_left(self):
        lines = ["    { const bool t = v0 == 0ull;", "      a0 = v1;", "      if (t) {", "            v1 = a0;",
                 "      } }", "L_00100020:;", "    v0 = a0;"]
        self.assertEqual(structure.jump_safe_temporaries(lines), lines)


class TestMacroFlagsUnread(unittest.TestCase):
    """Cop2NoFlags where the next FMAC overwrites MAC and STATUS unread (GoW II's F_00179A48, 2026-12-02)."""
    MUL = "    Cop2(c, 0x4BE2306Au);  /* vmul.xyzw $vf1, $vf6, $vf2 */"
    ADDA = "    Cop2(c, 0x4B01083Du);  /* vadday.x $vf1, $vf1 */"
    MAX = "    Cop2(c, 0x4BE00213u);  /* vmaxw.xyzw $vf8, $vf0, $vf0 */"
    STORE = "    { u32 q = ((u32)sp + 0x10u) & ~0xFu; Write32(q + 0, c.vf[2][0]); }"
    QMFC2 = "    out(); Cop2Move(c, 0x48230800u, 3);  /* qmfc2 */ in();"
    CFC2 = "    out(); Cop2Move(c, 0x48418800u, 1);  /* cfc2 */ in();"

    def test_overwritten_through_neutral_statements(self):
        out = structure.macro_flags_unread([self.MUL, self.STORE, self.MAX, self.QMFC2, "    f1 = (u32)0ull;", self.ADDA])
        self.assertTrue(out[0].strip().startswith("Cop2NoFlags(c, 0x4BE2306Au);"))
        self.assertEqual(out[2], self.MAX)          # MAX writes no flags: left
        self.assertEqual(out[5], self.ADDA)         # the last one's flags reach the end: kept

    def test_a_reader_or_control_flow_keeps_them(self):
        for between in (self.CFC2, "    out(); Call(c, 0x00100000u); in();", "    if (v0 != 0ull) {", "L_00100000:;",
                        "    out(); Vcallms(c, 0x0000u);  /* vcallms */ in();"):
            out = structure.macro_flags_unread([self.MUL, between, self.ADDA])
            self.assertEqual(out[0], self.MUL, between)

    def test_vopmula_overwrites_too(self):
        out = structure.macro_flags_unread([self.MUL, "    Cop2(c, 0x4A2112BEu);  /* vopmula.xyz $ACC, $vf2, $vf1 */"])
        self.assertTrue(out[0].strip().startswith("Cop2NoFlags("))


class TestMacroChains(unittest.TestCase):
    """Consecutive macro FMACs as one MacroChain, the EE statements between them first (2026-12-02)."""
    MUL = "    Cop2NoFlags(c, 0x4BE2306Au);  /* vmul.xyzw $vf1, $vf6, $vf2 */"
    ADDA = "    Cop2(c, 0x4B01083Du);  /* vadday.x $vf1, $vf1 */"
    MOVE = "    Cop2(c, 0x4BE7433Cu);  /* vmove.xyzw $vf8, $vf7 */"
    EE = "    f1 = (u32)0ull;"
    LQC2 = "    { u32 q = ((u32)a3) & ~0xFu; u32 l0 = (u32)ReadU32(q + 0); c.vf[2][0] = l0; }"

    def test_a_chain_with_ee_statements_moved_before(self):
        out = structure.macro_chains([self.MUL, self.EE, self.ADDA, "    v0 = 0x18ull;"])
        self.assertEqual(out, [self.EE, "    MacroChain<0x14BE2306Aull, 0x4B01083Dull>(c);  /* vmul.xyzw; vadday.x */",
                               "    v0 = 0x18ull;"])

    MUL5 = "    Cop2NoFlags(c, 0x4BE2316Au);  /* vmul.xyzw $vf5, $vf6, $vf2 */"

    @staticmethod
    def lq(reg):
        return ("    { u32 q = ((u32)a3) & ~0xFu; u32 l0 = (u32)ReadU32(q + 0); u32 l1 = (u32)ReadU32(q + 4); "
                "u32 l2 = (u32)ReadU32(q + 8); u32 l3 = (u32)ReadU32(q + 12); c.vf[%d][0] = l0; c.vf[%d][1] = l1; "
                "c.vf[%d][2] = l2; c.vf[%d][3] = l3; }" % (reg, reg, reg, reg))

    @staticmethod
    def sq(reg):
        return ("    { u32 q = ((u32)sp + 0x10u) & ~0xFu; Write32(q + 0, c.vf[%d][0]); Write32(q + 4, c.vf[%d][1]); "
                "Write32(q + 8, c.vf[%d][2]); Write32(q + 12, c.vf[%d][3]); }" % (reg, reg, reg, reg))

    def test_an_lqc2_of_an_untouched_register_goes_before(self):
        out = structure.macro_chains([self.MUL, self.lq(9), self.ADDA])
        self.assertEqual(out, [self.lq(9), "    MacroChain<0x14BE2306Aull, 0x4B01083Dull>(c);  /* vmul.xyzw; vadday.x */"])

    def test_an_lqc2_of_a_register_the_chain_touched_ends_it(self):
        out = structure.macro_chains([self.MUL, self.lq(2), self.ADDA])
        self.assertEqual(out, [self.MUL, self.lq(2), self.ADDA])

    def test_an_sqc2_goes_after_where_no_later_fmac_touches_it(self):
        out = structure.macro_chains([self.MUL, self.sq(1), self.MUL5])
        self.assertEqual(out, ["    MacroChain<0x14BE2306Aull, 0x14BE2316Aull>(c);  /* vmul.xyzw; vmul.xyzw */",
                               self.sq(1)])

    def test_an_sqc2_whose_register_a_later_fmac_writes_ends_it(self):
        out = structure.macro_chains([self.MUL, self.sq(1), self.MUL])
        self.assertEqual(out, [self.MUL, self.sq(1), self.MUL])

    def test_an_sqc2_whose_register_a_later_fmac_only_reads_goes_after(self):
        # (vadday.x reads $vf1 and writes ACC: the register the store reads ends the chain as it stood.)
        out = structure.macro_chains([self.MUL, self.sq(1), self.ADDA])
        self.assertEqual(out, ["    MacroChain<0x14BE2306Aull, 0x4B01083Dull>(c);  /* vmul.xyzw; vadday.x */",
                               self.sq(1)])

    MUL1 = "    Cop2NoFlags(c, 0x4BE2306Au);  /* vmul.xyzw $vf1, $vf6, $vf2 */"
    MUL_TO_2 = "    Cop2(c, 0x4BE218AAu);  /* vmul.xyzw $vf2, $vf3, $vf2 */"

    def test_a_store_gone_after_is_not_passed_by_a_later_write_of_its_register(self):
        # (F_00179A48, 2026-12-10: sqc2 $vf2 between two FMACs, the store committed to go after the chain at the
        # second one - then a later vmul wrote $vf2 and the store, moved past it, wrote the new value.)
        out = structure.macro_chains([self.MUL1, self.sq(2), self.MUL5, self.ADDA, self.MUL_TO_2, self.ADDA])
        self.assertEqual(out, ["    MacroChain<0x14BE2306Aull, 0x14BE2316Aull, 0x4B01083Dull>(c);  "
                               "/* vmul.xyzw; vmul.xyzw; vadday.x */", self.sq(2),
                               "    MacroChain<0x4BE218AAull, 0x4B01083Dull>(c);  /* vmul.xyzw; vadday.x */"])

    def test_after_a_store_gone_after_an_ee_statement_ends_it(self):
        # (A statement moved before the chain would go before the store too: its address or memory.)
        out = structure.macro_chains([self.MUL1, self.sq(2), self.MUL5, "    sp = Sx32(sp + 0x20u);", self.ADDA])
        self.assertEqual(out[:2], ["    MacroChain<0x14BE2306Aull, 0x14BE2316Aull>(c);  /* vmul.xyzw; vmul.xyzw */",
                                   self.sq(2)])
        self.assertEqual(out[2], "    sp = Sx32(sp + 0x20u);")

    def test_after_an_sqc2_an_ee_statement_ends_it(self):
        out = structure.macro_chains([self.MUL, self.sq(1), self.EE, self.MUL5])
        self.assertEqual(out, [self.MUL, self.sq(1), self.EE, self.MUL5])

    def test_vu_state_or_a_slow_op_ends_it(self):
        for between in (self.LQC2, self.MOVE, "    out(); Cop2Move(c, 0x48230800u, 3);  /* qmfc2 */ in();",
                        "    if (v0 != 0ull) {"):
            out = structure.macro_chains([self.MUL, between, self.ADDA])
            self.assertEqual(out, [self.MUL, between, self.ADDA], between)


class TestSaveSlots(unittest.TestCase):
    PROLOGUE = [0x27BDFFE0, 0x7FB00000]          # addiu $sp, -0x20; sq $s0, 0($sp)
    EPILOGUE = [0x7BB00000, 0x03E00008, 0x27BD0020]  # lq $s0, 0($sp); jr $ra; addiu $sp, 0x20

    def slots(self, body):
        words = self.PROLOGUE + body + self.EPILOGUE
        code = [structure.DISASM.decode(w, 0x100000 + 4 * i) for i, w in enumerate(words)]
        return structure._save_slots(code, 0x100000)

    def test_a_saved_register_written_as_usual_elides(self):
        self.assertEqual(self.slots([0x24100005]), {("s0", 0)})     # addiu $s0, $zero, 5

    def test_a_cop2_move_of_a_saved_register_keeps_the_saves(self):
        # qmfc2 $s0, $vf1 writes $s0 through the context, past the local.
        self.assertIsNone(self.slots([0x48300800]))

    def test_a_128_bit_load_into_a_saved_register_keeps_the_saves(self):
        self.assertIsNone(self.slots([0x78900010]))                 # lq $s0, 0x10($a0)

    def test_a_store_after_the_register_is_set_is_data_not_a_save(self):
        # daddu $s0, $a3, $zero; sd $s0, 8($sp): before the first call, but
        # $s0 is no longer the caller's - an argument the callee reads from
        # the stack (0x00817898 in Resident Evil Outbreak's single.bin).
        self.assertEqual(self.slots([0x00E0802D, 0xFFB00008]), {("s0", 0)})


if __name__ == "__main__":
    unittest.main()
