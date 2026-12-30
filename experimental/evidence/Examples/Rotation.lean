module

public import evidence.Examples.RoPE
public import security.Definitions.Protocols.SPOT

@[expose] public section

namespace Verity.Example.RoPE

/-- The declared operation fixes the joint result of the two halves. -/
abbrev Pair := Nat → Nat → Nat → Nat → Nat × Nat
abbrev Values := Fin 3 → Fin 64 → Nat

def eval (pair : Pair) : ∀ {a}, Op a → (Fin a → Nat) → Nat
  | _, .low, x => (pair (x 0) (x 1) (x 2) (x 3)).1
  | _, .high, x => (pair (x 0) (x 1) (x 2) (x 3)).2

def words (τ : Fin 6144 → Nat) (h : Fin 32) : Values := fun p w => τ (gate h p w)

def claim {I : Type} (ids : I → Fin 32) (opens : Fin 32 → Values → Prop) (pair : Pair) :=
  Security.Sampled ids (fun h τ => opens h (words τ h))
    (fun h τ => ∀ w, circuit.correctAt (eval pair) τ (gate h 2 w))

def computes (pair : Pair) (v : Values) : Prop :=
  ∀ j : Fin 32, let a : Fin 64 := ⟨j.val,by omega⟩
                 let b : Fin 64 := ⟨j.val+32,by omega⟩
                 (v 2 a,v 2 b) = pair (v 0 a) (v 0 b) (v 1 a) (v 1 b)

private theorem correct {pair : Pair} {τ : Fin 6144 → Nat} {h : Fin 32}
    (ok : computes pair (words τ h)) (w : Fin 64) :
    circuit.correctAt (eval pair) τ (gate h 2 w) := by
  rw [correct_word]
  have res := ok ⟨w.val % 32,by omega⟩
  by_cases low : w.val < 32
  · have e : (⟨w.val % 32,by omega⟩ : Fin 64) = w := by ext; simp; omega
    simpa [eval,low,source,words,e,Nat.add_comm,show (3 : Fin 4).val = 3 from rfl] using congrArg Prod.fst res
  · have e : (⟨32 + w.val % 32,by omega⟩ : Fin 64) = w := by ext; simp; omega
    simpa [eval,low,source,words,e,Nat.add_comm,show (3 : Fin 4).val = 3 from rfl] using congrArg Prod.snd res

/-- In this description heads have disjoint addresses. Choose once per
    selected head, even if it occurs several times in the transcript. -/
theorem batch {I : Type} {ids : I → Fin 32} {opens : Fin 32 → Values → Prop} {pair : Pair}
    (ok : ∀ i, ∃ v, opens (ids i) v ∧ computes pair v) : claim ids opens pair := by
  have all : ∀ h, ∃ v : Values, (∃ i, ids i = h) → opens h v ∧ computes pair v := by
    intro h
    by_cases selected : ∃ i, ids i = h
    · obtain ⟨i,rfl⟩ := selected
      obtain ⟨v,hv⟩ := ok i
      exact ⟨v,fun _ => hv⟩
    · exact ⟨fun _ _ => 0,fun e => (selected e).elim⟩
  obtain ⟨v,hv⟩ := Classical.skolem.mp all
  let τ : Fin 6144 → Nat := fun g => v ⟨(g.val/64)%32,by omega⟩ ⟨g.val/2048,by omega⟩ ⟨g.val%64,by omega⟩
  have read (h : Fin 32) : words τ h = v h := by
    funext p w
    simp only [words,τ,gate]
    congr 1 <;> apply Fin.ext <;> simp <;> omega
  refine ⟨τ, fun i => ?_⟩
  have yes := hv (ids i) ⟨i,rfl⟩
  rw [← read] at yes
  exact ⟨yes.1, correct yes.2⟩

/-- Exactly the per-head condition for this disjoint layout. -/
theorem claim_iff {I : Type} {ids : I → Fin 32} {opens : Fin 32 → Values → Prop} {pair : Pair} :
    claim ids opens pair ↔ ∀ i, ∃ v, opens (ids i) v ∧ computes pair v := by
  refine ⟨?_,batch⟩
  rintro ⟨τ,all⟩ i
  obtain ⟨op,yes⟩ := all i
  refine ⟨_,op,fun j => ?_⟩
  let a : Fin 64 := ⟨j.val,by omega⟩
  let b : Fin 64 := ⟨j.val+32,by omega⟩
  have hi : ¬ b.val < 32 := by simp [b]
  have lo : a.val < 32 := j.isLt
  have left : a.val % 32 = j.val := Nat.mod_eq_of_lt j.isLt
  have right : b.val % 32 = j.val := by simp [b,Nat.mod_eq_of_lt j.isLt]
  apply Prod.ext
  · simpa [correct_word,lo,eval,source,left,words,Nat.add_comm,show (3 : Fin 4).val = 3 from rfl] using yes a
  · simpa [correct_word,hi,eval,source,right,words,Nat.add_comm,show (3 : Fin 4).val = 3 from rfl] using yes b

/-- Sampling bounds use a trace fixed before the challenge. Here all four
    sources and the result belong to the same opened head. -/
theorem fixed {I : Type} {ids : I → Fin 32} {opens : Fin 32 → Values → Prop} {pair : Pair}
    (τ : Fin 6144 → Nat) (bound : ∀ h v, opens h v → v = words τ h)
    (ok : claim ids opens pair) (i : I) (w : Fin 64) :
    circuit.correctAt (eval pair) τ (gate (ids i) 2 w) := by
  obtain ⟨σ,all⟩ := ok
  obtain ⟨op,yes⟩ := all i
  have same := bound _ _ op
  have atWord (p : Fin 3) (j : Fin 64) :
      σ (gate (ids i) p j) = τ (gate (ids i) p j) := congrFun (congrFun same p) j
  simpa only [correct_word,source,atWord] using yes w

end Verity.Example.RoPE
