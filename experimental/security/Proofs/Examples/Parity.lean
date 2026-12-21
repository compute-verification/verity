import security.Proofs.Examples.Protection
import security.Proofs.Examples.SharedWork
import security.Proofs.Examples.Growing
import security.Proofs.Examples.Count

namespace Verity.Example.SharedWork
open PoUW Binary

def runs : List (Bits 3) :=
  [false,true].flatMap fun a => [false,true].flatMap fun b =>
    [false,true].map fun c => fun i => if i == 0 then a else if i == 1 then b else c

private def slots : List Position := [(false,0),(true,0)]
private def noneLost : Chain.Block [0] → Bool := fun _ => false
private def first : Fin source.outputCount := ⟨0, by decide⟩

def parity (w : Bits 3) (y : Fin source.outputCount → Bool) := y first = xor (w 1) (w 2)

private theorem count (f : Bits 3 → Bool) :
    hits runs (fun w => f w = xor (w 1) (w 2)) =
    runs.countP (fun w => f w == xor (w 1) (w 2)) := by
  apply hits.count
  intro w
  simp only [beq_iff_eq]

/-- After both substitutions a fixed wire is all that remains. Each
    available wire agrees with the target on exactly four assignments. -/
theorem four (y : Bits 3 → Fin source.outputCount → Bool)
    (small : fits eval (fun _ => True) (given source actual value slots) y 0) :
    hits runs (fun w => parity w (y w)) = 4 := by
  obtain ⟨pick,h⟩ := Verity.wires eval small
  have eq : y = fun w => given source actual value slots w ∘ pick := funext fun w => (h w trivial).symm
  rw [eq]
  change hits runs (fun w => given source actual value slots w (pick first) = xor (w 1) (w 2)) = 4
  rw [count (fun w => given source actual value slots w (pick first))]
  cases pick first with
  | inl g =>
    simp only [given,Sum.elim_inl,inputs,values]
    revert g
    decide
  | inr p =>
    obtain ⟨p,mem⟩ := p
    simp [slots] at mem
    rcases mem with rfl | rfl <;> simp only [given,Sum.elim_inr] <;> decide

private abbrev Seed := Bits 3
private abbrev T := Seed × Fin 4 × Fin 4
private def root : Commit 0 1 := Opening.encode
private def child : ProductProof (Obs 1) 0 1 := Opening.disclose (relation root)
private def reg (w : Seed) := some (root ⟨w 0, Fin.elim0⟩).get
private def wit (x : Bool) : Witness 0 :=
  fun salt g => ⟨Salted.trace x (fun _ => true) salt g,Fin.elim0⟩
private def declaration (w : Seed) (t : Bool) : Declaration 1 :=
  ⟨(root ⟨w 0, Fin.elim0⟩).get, if t then w 2 else w 1,
    (declare root (if t then w 2 else w 1) (wit (w 0))).get⟩

private def registration (w : Seed) (t : Bool) :=
  if t then some (resultCommitment (declaration w false).sent 0) else reg w

private def seen (w : Seed) (t : Bool) (i : Fin 4) : Transcript root child :=
  let d := declaration w t
  sample root child (senders root child (registration w t) (wit (w 0))) d.salt i
    (Fin.elim0,d.sent,Memory.clocks true)

private theorem carried (w : Seed) : registration w true = reg w := by
  simp [registration,resultCommitment,declaration,declare]
  have h : Salted.trace (w 0) (fun _ => true) (w 1) (Salted.resultGate 0) = w 0 := (carry w 0).symm
  simp only [wit,h]
  rfl

private theorem supportedRun (w : Seed) (t : Bool) (i : Fin 4) :
    supports root child (declaration w t) (seen w t i) (period w t) := by
  exact ⟨fixed_disclosure (declaration w t).left (declaration w t).salt (wit (w 0)) rfl rfl,
    Opening.disclose_establishes (O := Obs 1) (relation root) _ _⟩

private def records (w : T) (i : Nat) :=
  if i == 0 then seen w.1 false w.2.1 else seen w.1 true w.2.2

private def series (w : T) (i : Nat) := period w.1 (i != 0)
private def supportedHistory := Chain.explained root child [0] (reg ∘ Prod.fst) records series

private theorem supportedPair (w : T) : supportedHistory w := by
  rcases w with ⟨s,i,j⟩
  intro time bound d hd
  have casesTime : time = 0 ∨ time = 1 := by simp at bound; omega
  rcases casesTime with rfl | rfl
  · cases Option.some.inj (show some (declaration s false) = some d from hd)
    exact supportedRun s false i
  · change (system root child 2).result .verifier
      (registration s true,()) (seen s true j) = some d at hd
    rw [carried] at hd
    cases Option.some.inj (show some (declaration s true) = some d from hd)
    exact supportedRun s true j

def trials := runs.flatMap fun w => pairs.map (Prod.mk w)

def passed (w : T) :=
  Chain.verify root child (reg w.1) (records w) [0] Growing.periods 13 6 = true

private theorem decision (w : T) :
    passed w ↔ (linked root child 0).verify (reg w.1)
      (records w 0,records w 1) = true := by
  unfold passed
  have eq := Chain.protocol_eq root child (reg w.1) (records w) [0] Growing.periods 13 6
  have same := (Growing.budgets root child 0 (reg w.1)
    (records w 0,records w 1)).2.1
  exact iff_of_eq (congrArg (· = true) (eq.symm.trans same))

/-- The event in the bound uses the actual composed verifier with a
    single initial registration. The prover uses only the issued salt. -/
theorem played (w : Seed) (i j : Fin 4) :
    passed (w,i,j) ↔
      runLinked root child 0 (reg w) (wit (w 0)) (wit (w 0))
        (choices (w 1) i Fin.elim0) (choices (w 2) j Fin.elim0)
        (declaration w false).sent (declaration w true).sent
        (Memory.clocks true) (Memory.clocks true) = true := by
  rw [decision]
  erw [runLinked_play root child 0]
  rfl

private theorem scale (p : Seed → Prop) :
    hits trials (fun w => p w.1) = hits runs p * 16 := by
  unfold trials hits
  generalize runs = l
  induction l with
  | nil => rfl
  | cons w ws ih =>
    simp only [List.flatMap_cons,List.countP_append,List.countP_map,List.countP_cons,ih]
    by_cases h : p w <;> simp [Function.comp_def,h,show pairs.length = 16 by decide] <;> omega

private theorem hardness (y : T → Fin source.outputCount → Bool)
    (small : fits eval (fun _ => True)
      (given source (actual ∘ Prod.fst) (value ∘ Prod.fst) slots) y 0) :
    hits trials (fun w => parity w.1 (y w)) ≤ 64 := by
  obtain ⟨pick,h⟩ := Verity.wires eval small
  let z := fun w => given source actual value slots w ∘ pick
  have ok : fits eval (fun _ => True) (given source actual value slots) z 0 := by
    obtain ⟨q,b,f,o,e⟩ := small
    exact ⟨q,b,f,o,fun w _ => (e (w,0,0) trivial).trans (h (w,0,0) trivial).symm⟩
  have eq : y = fun w => z w.1 := funext fun w => (h w trivial).symm
  rw [eq, scale (fun w => parity w (z w)), four z ok]
  decide

private theorem noErrors (w : T) : covers noneLost (Chain.errors series [0] w) := by
  intro b _
  exact localOK _ _ _

private theorem zero (e : T → Prop) (h : ∀ w, ¬e w) : hits trials e = 0 := by
  simp [hits,show e = (fun _ => False) from funext fun w => propext (iff_false_intro (h w))]

/-- Bound the joint event for actual linked transcripts. Only two raw
    product bits are charged, with no inference about audit cost. -/
theorem parityBound :
    hits trials (fun w => passed w ∧ parity w.1 (actual w.1 ∘ source.output)) ≤ 64 := by
  have h := Chain.protection root child [0] (reg ∘ Prod.fst) records series Growing.periods 13 6
    trials [noneLost] (fun w => parity w.1 (actual w.1 ∘ source.output)) (fun _ => 64) (by
      intro D mem
      obtain rfl := List.mem_singleton.mp mem
      refine PoUW.bound source eval trials (fun w => passed w ∧ supportedHistory w)
        (Chain.errors series [0]) noneLost (actual ∘ Prod.fst) (value ∘ Prod.fst)
        (fun w _ => valid w.1) slots (fun p => [(if p.1 then 1 else 0,p.2)])
        ?_ ?_ (fun w => parity w.1) 64 hardness
      · intro p _
        obtain ⟨g,hg,h⟩ := supplied p trivial
        exact ⟨g,hg,fun w _ => h w.1 trivial⟩
      · change slots.Pairwise _
        refine List.pairwise_cons.mpr ⟨?_,List.pairwise_singleton ..⟩
        intro p hp
        obtain rfl := List.mem_singleton.mp hp
        refine ⟨(fun i => i == 2,0,0),⟨⟨?_,supportedPair _⟩,noErrors _⟩,?_⟩
        · apply (decision _).mpr
          decide +kernel
        · decide)
  have bad := zero (fun w => passed w ∧ ¬ supportedHistory w)
    (fun w e => e.2 (supportedPair w))
  have miss := zero (Chain.missed root child [0] records series [noneLost]) (fun w e => e.2 ⟨noneLost,by simp,noErrors w⟩)
  exact Nat.le_trans h (Nat.add_le_add (Nat.le_of_eq bad) (Nat.add_le_add (Nat.le_of_eq miss) (Nat.le_refl _)))

/-- In this toy experiment the prohibited set is a fixed predicate of the
    actual trace. The first output predicts the parity of the two salts. -/
def predicts (τ : source.Trace) := τ (source.output first) = xor (τ ⟨1,by decide⟩) (τ ⟨3,by decide⟩)

theorem prediction :
    Security.Sound passed (actual ∘ Prod.fst) predicts (fun event => hits trials event ≤ 64) :=
  sound (one := passed) (task := fun w : T => parity w.1 (actual w.1 ∘ source.output))
    (actual ∘ Prod.fst) predicts (by
      intro w h
      change predicts (actual w.1) at h
      unfold predicts at h
      rw [values] at h
      rw [values]
      exact h) parityBound

theorem tight : hits trials (fun w => parity w.1 (actual w.1 ∘ source.output)) = 64 := by
  rw [scale (fun s => parity s (actual s ∘ source.output))]
  unfold parity
  rw [count (fun w => (actual w ∘ source.output) first)]
  simp only [values]
  decide

/- The fixture reaches the bound. The task count above is a theorem.
    This executable check runs the verifier at every sample pair. -/
#guard trials.length == 128 && trials.all fun w =>
  Chain.verify root child (reg w.1) (records w) [0] Growing.periods 13 6

end Verity.Example.SharedWork
