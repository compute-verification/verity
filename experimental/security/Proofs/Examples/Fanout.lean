import security.Proofs.Accounting.Compute.Bound
import security.Proofs.Examples.Count
import security.Proofs.Examples.Nested

namespace Verity.Example.Fanout
open Salted

/-- With the right operand unchanged, an error in the shared input
    reaches exactly the locally consistent products whose right bit is one. -/
theorem sensitivity (τ : Bits 19) (j : Fin 4) (intended : Bool) (ok : ¬ M τ j) :
    τ (resultGate j) ≠ (intended && τ (right j)) ↔
      τ 0 ≠ intended ∧ τ (right j) = true := by
  unfold M at ok
  rw [(Decidable.byContradiction ok).2.2]
  cases τ (right j) <;> simp

private def plain : Commit 1 2 := Opening.encode
private def left : Opening 1 := ⟨true,fun _ => true⟩
private def reg := some (plain left).get
private def flip (w : Witness 1) (gate : Fin 19) : Witness 1 :=
  fun s g => if g == gate then {w s g with value := !(w s g).value} else w s g

private def first := prover left (fun i => i != 2) (fun _ _ => false)
private def bad := flip first (resultGate 2)  -- replaces zero by one
private def child (rhs : Bits 4) := prover (bad true (resultGate 2)) rhs (fun _ _ => false)

private def errors (w : Witness 1) (s : Bool) :=
  let τ := fun g => (w s g).value
  (List.finRange 4).countP fun j => @decide (M τ j) (by unfold M; infer_instance)

-- Compare each pair, including every choice of both extra challenge bits.
private def compare (next : Fin 4 → Witness 1) :=
  let good := Memory.clocks true
  let expected := possible (fun g => (bad true g).value) (fun i g => (next i false g).value)
  let same := pairs.all fun (i,j) =>
    let later := next i
    let f := (declare plain true bad).get
    let g := (declare plain false later).get
    let a := choices true i Fin.elim0
    let b := choices false j Fin.elim0
    let direct := runLinked plain (Opening.disclose (relation plain)) 2 reg bad later a b f g good good
    direct == expected (i,j) && [false,true].all fun u => [false,true].all fun v =>
      let ca := choices true i (fun _ : Fin 1 => u)
      let cb := choices false j (fun _ : Fin 1 => v)
      runLinked plain (interactive (relation plain)) 2 reg bad later ca cb f g good good == direct &&
      runLinked plain (nested (relation plain)) 2 reg bad later ca cb f g good good == direct
  (pairs.countP expected,same)

-- Local errors in each period, changed child outputs, successful sample pairs.
private def counts (later : Witness 1) :=
  let intended := (first true (resultGate 2)).value
  let changed := (List.finRange 4).countP fun j =>
    (later false (resultGate j)).value != (intended && (later false (right j)).value)
  (errors bad true, errors later false, changed, compare (fun _ => later))

#guard counts (child (fun _ => false)) == (1,0,0,12,true)
#guard counts (child (fun j => j.val % 2 == 1)) == (1,0,2,12,true)
#guard counts (child (fun _ => true)) == (1,0,4,12,true)
-- A second error restores one intended output. A shared noise error can
-- invalidate every child product even when all outputs are unchanged.
#guard counts (flip (child (fun _ => true)) (resultGate 0)) == (1,1,3,9,true)
#guard counts (flip (child (fun _ => false)) noisy) == (1,4,0,0,true)

-- Of the surviving first samples, two leave four successful choices
-- and one leaves three. A single fixed second assignment cannot fit all.
private def adaptive (i : Fin 4) := if i == 0 then flip (child (fun _ => true)) (resultGate 0)
  else child (fun _ => true)
#guard compare adaptive == (11,true)

/-- Even letting later proof coins and measured devices vary with the
    sample cannot improve on 11 of 16 for these adaptive early messages. -/
theorem eleven (proof : ProductProof (Obs 2) 1 2)
    (sound : ∀ claim h, establishes proof.verify (hasWitness (relation plain)) claim h)
    (u : Fin 4 → Bits (Schedule.challengeBits proof.order) × Bits 26 × Memory.Clocks)
    (v : Fin 4 → Fin 4 → Bits (Schedule.challengeBits proof.order) × Bits 26 × Memory.Clocks) :
    hits pairs (fun (i,j) =>
      let (c,f,t) := u i
      let (c',f',t') := v i j
      runLinked plain proof 2 reg bad (adaptive i)
        (choices true i c) (choices false j c') f f' t t' = true) ≤ 11 := by
  let d : Declaration 2 := ⟨(plain left).get,true,(declare plain true bad).get⟩
  let e := fun i => Declaration.mk (resultCommitment d.sent 2) false (declare plain false (adaptive i)).get
  let old := fun g => (bad true g).value
  let later := fun i g => (adaptive i false g).value
  have earlier : fixed plain d old := fixed_disclosure d.left true bad rfl rfl
  have after (i : Fin 4) : fixed plain (e i) (later i) := by
    apply fixed_disclosure (resultCommitment d.sent 2) false (adaptive i)
    · revert i; decide
    · simp only [resultCommitment,d,declare,word_pack,early_resultSlot]
      revert i; decide
  have bound := countPlays plain proof 2 reg old later
    (senders plain proof reg bad)
    (fun i => senders plain proof (some (resultCommitment d.sent 2)) (adaptive i))
    true (fun _ => false) u v sound (by
      intro i a b ha hb
      cases Option.some.inj (show some d = some a from ha)
      cases Option.some.inj (show some (e i) = some b from hb)
      exact ⟨earlier,after i⟩)
  refine Nat.le_trans (hits.mono pairs ?_) (Nat.le_trans bound ?_)
  · rintro ⟨i,j⟩ yes
    exact (runLinked_play plain proof 2 reg bad (adaptive i)
      (choices true i (u i).1) (choices false j (v i j).1)
      (u i).2.1 (v i j).2.1 (u i).2.2 (v i j).2.2).symm.trans yes
  · decide

private def extra (p : Fin 4 × Fin 4) : Prop :=
  let old := fun g => (bad true g).value
  let later := fun i g => (adaptive i false g).value
  possible old later p = true ∧
    ¬PoUW.covers (fun b => b == (false,2)) (incorrect old later p)

/-- The exclusion covers the first error. An additional error occurs only
    following first sample zero. Three choices of the second sample miss it. -/
theorem three : hits pairs extra = 3 := by
  have eq : ∀ i j, extra (i,j) ↔ i = 0 ∧ j ≠ 0 := by
    unfold extra PoUW.covers incorrect M
    simp only [Prod.forall, Bool.forall_bool]
    decide
  rw [hits.count _ (fun w : Fin 4 × Fin 4 => w.1 == 0 && w.2 != 0) (event := extra)
    (by intro w; simpa using eq w.1 w.2)]
  decide

end Verity.Example.Fanout
