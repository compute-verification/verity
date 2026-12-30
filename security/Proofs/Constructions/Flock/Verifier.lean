module

public import Mathlib.Tactic.Ring
public import Proofs.Flock.Soundness.Refine.Arith
public import constructions.Flock.Verifier.FlockEqual

/-!
# Flock's verifier graph is the deployed verifier

`plain_sumchecks`, `plain_decide` and `plain_graph` of the verifier's dataflow, with the two laws of the field they take proved: the
executable's words multiply as `GF128` does (`fOf_mul`).
-/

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

/-- Flock's decision is the evaluation of the decision's graph. -/
theorem plain_decide (s : Setting) (messages : List Rounds.Message) :
    Verifier.decide Verifier.plain s messages = decisionWith Verity.Flock.Plain.ops s messages :=
  Verifier.plain_decide f128_comm f128_assoc s messages

/-- The graph Core runs with the decision's dataflow in place of the black box is the graph every theorem about Flock
is stated for. -/
theorem plain_graph (s : Setting) :
    graphWith Verity.Flock.Plain.ops s (Verifier.decide Verifier.plain) = graphWith Verity.Flock.Plain.ops s :=
  Verifier.plain_graph f128_comm f128_assoc s

end FlockArgument
