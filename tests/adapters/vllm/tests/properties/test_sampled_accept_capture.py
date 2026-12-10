"""CPU checks for the sampled accept capture's count of floating-point instructions across compiles."""
from __future__ import annotations

from tests.properties import sampled_accept_capture_gpu as X


def test_float_ops_count_packed_and_three_source_sass_as_two_and_skip_constant_moves() -> None:
    sass = "\n".join([
        "        /*0070*/                   FFMA.FTZ R1, R2, R3, R4 ;",
        "        /*0080*/              @!P0 FFMA.FTZ R1, R2, R3, R4 ;",
        "        /*0090*/                   FFMA2 R4, R6.F32x2.HI_LO, R8.F32, R10 ;",
        "        /*00a0*/                   MUFU.EX2 R5, R5 ;",
        "        /*00b0*/                   HFMA2.MMA R7, -RZ, RZ, 0, 0 ;",
        "        /*00c0*/                   IMAD.MOV.U32 R1, RZ, RZ, R2 ;",
        "        /*00d0*/                   FMNMX R72, R5, R4, !PT ;",
        "        /*00e0*/                   FMNMX3 R72, R72, R6, R7, !PT ;",
    ])
    assert X.float_ops(sass) == {"FFMA": 2, "FFMA.FTZ": 2, "FMNMX": 3, "MUFU.EX2": 1}


def test_ptx_float_ops_count_packed_and_three_source_as_two_and_leave_selects_out() -> None:
    ptx = "\n".join([
        "\tadd.f32 \t%r1, %r2, %r3;",
        "\tadd.f32x2 \t%rd1, %rd2, %rd3;",
        "\tfma.rn.ftz.f32 \t%r4, %r5, %r6, %r7;",
        "\tmul.lo.s32 \t%r8, %r9, 3;",
        "\tmax.f32 \t%r125, %r50, %r51;",
        "\tmax.f32 \t%r126, %r125, %r52, %r53;",
        "\tselp.f32 \t%r84, 0fFF800000, %r83, %p11;",
        "\tselp.b64 \t%rd80, %rd48, %rd53, %p9;",
    ])
    assert X.ptx_float_ops(ptx) == {"add.f32": 3, "fma.rn.ftz.f32": 1, "max.f32": 3}


def test_sm90_twin_without_its_compile_is_not_code_ok(tmp_path) -> None:
    card = tmp_path / "card" / "HASH"
    card.mkdir(parents=True)
    (card / "_resample_kernel.ptx").write_text("")
    twin = X.sm90_twin({"ptx": card / "_resample_kernel.ptx", "cubin": card / "_resample_kernel.cubin"},
                       tmp_path / "sm90", "_resample_kernel")
    assert twin["code_ok"] is False
