import evidence.Constructions.Flock.Prover.OpenMasked
import evidence.Constructions.Flock.Prover.OpenCheck

/-! The masked opening at a tiny schedule: level 0's rows padded and four
    lanes wider, the prover's masked opening answering live coins, and the
    masked verifier's opening replaying the rounds it recorded. -/
set_option autoImplicit false
namespace Verity.Flock.Argument.Prover.OpenMaskedCheck
open _root_.Flock
open _root_.Flock.Transcript
open Verity.Local
open OpenCheck (ms sch table basis T salts tape domain basisAt flipRow)

/-- Six pads to a lane, as `--zk` pads level 0 (`t_pad = 2 q_0`). -/
def mk : Masking where
  lay := Zk.PadLayout.new 13 7 sch.k0
  h := (Array.range (Zk.PadLayout.new 13 7 sch.k0).len).map fun i => ⟨(9 * i + 4).toUInt64,(i * i + 3).toUInt64⟩
  rep := 1
  tPad := 6
  extra := fun e c => ⟨(13 * e + c + 1).toUInt64,(e + 7 * c).toUInt64⟩
  lanePad := fun l i => ⟨(5 * l + 3 * i + 2).toUInt64,(l * i + 11).toUInt64⟩

def level0 : Committed :=
  let lv := sch.levels[0]!
  committed ms lv.cap lv.d (maskedCodeword mk lv table) salts[0]!

def started : Started := maskedStart mk sch tape T level0.cap table basis (Transcript.init #[] domain)

def proved : LigeritoProof × Transcript := maskedOpening mk ms sch tape salts T level0 table basis (Transcript.init #[] domain)

/-- The masked verifier's opening, replaying the rounds the prover's sends recorded. -/
def verdict (change : LigeritoProof → LigeritoProof) : V Unit := do
  let _ ← (Verifier.opening (some ⟨mk.tPad,mk.rep,started.msgs⟩) ms sch T level0.cap (change proved.1) basisAt).run
    (Transcript.init proved.2.rounds domain)

#guard !(stopped mk sch tape T level0.cap table basis (Transcript.init #[] domain))
#guard (verdict id).toOption.isSome
#guard (verdict fun p => { p with initialProof := flipRow p.initialProof }).toOption.isNone
#guard (verdict fun p => { p with finalProof := { p.finalProof with rows := (flipRow ⟨p.finalProof.rows,#[],#[]⟩).rows } }).toOption.isNone

end Verity.Flock.Argument.Prover.OpenMaskedCheck
