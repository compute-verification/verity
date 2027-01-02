module

public import Mathlib.Tactic.Ring
public import Proofs.Flock.Soundness.Refine.Arith
public import constructions.Flock.Verifier.FlockEqual

/-! Plain sumchecks and the deployed decision use the same field arithmetic.
Multiplication on 128-bit words agrees with multiplication in GF128. -/

@[expose] public section

namespace FlockArgument

open Verity Verity.Flock.Argument FlockSoundness.Refine

/-- Multiplication of the verifier's 128-bit words is commutative. -/
theorem f128_comm : Verifier.Comm := by
  intro a b
  apply fOf_injective
  simp only [fOf_mul]
  ring

/-- Multiplication of the verifier's 128-bit words is associative. -/
theorem f128_assoc : Verifier.Assoc := by
  intro a b c
  apply fOf_injective
  simp only [fOf_mul]
  ring

/-- The deployed zerocheck and lincheck are the shared sumchecks in the clear. -/
theorem plain_sumchecks (st : _root_.Flock.Setup) (p : _root_.Flock.Proof) :
    (do let zc ← _root_.Flock.bindAndZerocheck st.m st.digest (p.cap.foldl (· ++ ·) ByteArray.empty) p.zerocheck
        let lc ← _root_.Flock.lincheck st.fold zc p.lincheck
        return (zc, lc)) =
      Verifier.Reduced.plain p <$> Verifier.sumchecks Verifier.clear (Verifier.plainReducing st) none p :=
  Verifier.plain_sumchecks f128_comm f128_assoc st p

/-- The shared session checks give the exact deployed decision. -/
theorem plain_decide (s : Setting) (messages : List Rounds.Message) :
    Verifier.decisionCheck Verifier.plain s messages = decisionWith Verity.Flock.Plain.ops s messages :=
  Verifier.plain_decide f128_comm f128_assoc s messages

end FlockArgument
