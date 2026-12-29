import security.Proofs.Examples.Transfer.Product
import verity.circuits.Evaluation

/-! The ideal check has fixed input pins. They may repeat, come directly
from any primary input, or come from a computed gate anywhere in C. -/
set_option autoImplicit false
namespace Verity.Transfer.FullHash
open Verity Program Classical
variable {t m n : Nat} {C : CircuitDescription BitOp}

structure Prover (C : CircuitDescription BitOp) (t m n : Nat) where
  feed : C.Gate → Port t m n
  pin : Index t m → C.Gate

namespace Prover
variable (P : Prover C t m n)
def trace (x : Bits n) (s : Tape t m) :=
  C.evaluate BitOp.eval (inputs x s ∘ P.feed)

def answer (x : Bits n) (s : Tape t m) := P.trace x s ∘ P.pin

/-- In the proof r denotes the effective operands. The actual challenge
is the uniform tape shift row x r. -/
def correct (row : Row t n) (x : Bits n) (r : Tape t m) :=
  P.answer x (shift row x r) = required r

/-- All distinct computed wires on the input to the ideal hash. -/
noncomputable def used : List C.Gate :=
  C.computedGates.filter fun g => decide (∃ p, P.pin p = g)

theorem used_mem {g : C.Gate} :
    g ∈ P.used ↔ g ∈ C.computedGates ∧ ∃ p, P.pin p = g := by simp [used]

/-- Identify repeated occurrences of one primary input. -/
def source (a : Index t m) : C.Gate ⊕ Port t m n :=
  if C.computed (P.pin a) then .inl (P.pin a) else .inr (P.feed (P.pin a))

def value (x : Bits n) (s : Tape t m) := Sum.elim (P.trace x s) (inputs x s)

theorem source_eq {row : Row t n} {x : Bits n} {r : Tape t m}
    (h : P.correct row x r) (a : Index t m) :
    P.value x (shift row x r) (P.source a) = required r a := by
  rw [← show P.answer x (shift row x r) = required r from h]
  unfold source
  cases e : C.computed (P.pin a)
  · simp [value,answer,trace,C.evaluate_input _ _ _ e]
  · rfl
end Prover

variable (P : Prover C t m n) (row : Row t n) (x : Bits n) (l : List (Fin t))

def CompleteTests : Prop := ∀ i ∈ l, ∀ j : Fin m, ∃ r : Tape t m, ∀ p,
  ∃ s, P.correct row x s ∧ ∀ k ∈ l, move i j p r k = s k

theorem separate (tests : CompleteTests P row x l)
    {a b : Index t m} (ha : a.1 ∈ l) (hb : b.1 ∈ l)
    (same : P.source a = P.source b) : a = b := by
  obtain ⟨i,j,k⟩ := a
  obtain ⟨u,v⟩ := b
  obtain ⟨r,h⟩ := tests i ha j
  have eq (p : Probe) : tile (alter (r i) j p) (j,k) = tile (move i j p r u) v := by
    obtain ⟨s,ok,keep⟩ := h p
    have e := congrArg (P.value x (shift row x s)) same
    rw [P.source_eq ok,P.source_eq ok] at e
    change tile (s i) (j,k) = tile (s u) v at e
    rw [← keep i ha,← keep u hb,show move i j p r i = _ from ite_eq_left rfl] at e
    exact e
  by_cases h : u = i
  · subst u
    exact Prod.ext rfl (distinguish (r i) j k v (by simpa [move] using eq))
  · exfalso
    apply changing (r i) j k (tile (r u) v)
    simpa [move,h] using eq

theorem primary (tests : CompleteTests P row x l)
    {a : Index t m} (ha : a.1 ∈ l) {b : Port t m n}
    (same : P.source a = .inr b) :
    ∃ i ∉ l, ∃ q : Salt m, b = .inr (i,q) := by
  obtain ⟨i,j,k⟩ := a
  obtain ⟨r,h⟩ := tests i ha j
  have eq (p : Probe) : ∃ s, (∀ u ∈ l, move i j p r u = s u) ∧
      tile (alter (r i) j p) (j,k) = inputs x (shift row x s) b := by
    obtain ⟨s,ok,keep⟩ := h p
    refine ⟨s,keep,?_⟩
    have e := P.source_eq ok (i,j,k)
    rw [same] at e
    change inputs x (shift row x s) b = tile (s i) (j,k) at e
    rw [← keep i ha,show move i j p r i = _ from ite_eq_left rfl] at e
    exact e.symm
  rcases b with b|⟨u,q⟩
  · exfalso
    apply changing (r i) j k (raw x b)
    intro p
    obtain ⟨_,_,ok⟩ := eq p
    exact ok
  by_cases live : u ∈ l
  · exfalso
    by_cases sameTile : u = i
    · subst u
      apply differs_raw (r i) j k q (fun z => x (row i z))
      intro p
      obtain ⟨s,keep,ok⟩ := eq p
      simpa [inputs,shift,← keep i ha,move] using ok
    · apply changing (r i) j k (shift row x r u q)
      intro p
      obtain ⟨s,keep,ok⟩ := eq p
      simpa [inputs,shift,← keep u live,move,sameTile] using ok
  · exact ⟨u,live,q,rfl⟩

def salts (m : Nat) : List (Salt m) :=
  bits.map Sum.inl ++ (pairs (List.finRange m) bits).map Sum.inr

theorem salts_all (q : Salt m) : q ∈ salts m := by
  rcases q with b|⟨i,b⟩ <;> cases b <;> simp [salts,bits]

theorem count_distinct (tests : CompleteTests P row x l) (nd : l.Nodup) :
    l.length * (m*6) ≤ P.used.length + (t - l.length) * (2 + m*2) := by
  let lost := (List.finRange t).filter fun i => decide (i ∉ l)
  let names := pairs l (pairs (List.finRange m) (List.finRange 6))
  let available : List (C.Gate ⊕ Port t m n) :=
    P.used.map Sum.inl ++ (pairs lost (salts m)).map (Sum.inr ∘ Sum.inr)
  have lost_count : lost.length + l.length ≤ t := by
    have both : (lost ++ l).Nodup := by
      apply List.nodup_append.mpr
      refine ⟨(List.nodup_finRange _).filter _,nd,?_⟩
      intro i hi j hj e
      exact (of_decide_eq_true (List.mem_filter.mp hi).2) (e.symm ▸ hj)
    have := both.length_le_of_subset (l₂ := List.finRange t) (fun _ _ => List.mem_finRange _)
    simpa using this
  have active {a : Index t m} (ha : a ∈ names) : a.1 ∈ l :=
    (pairs_mem.mp ha).1
  have uniq : (names.map P.source).Nodup := by
    have unique : names.Nodup :=
      pairs_unique nd (pairs_unique (List.nodup_finRange _) (List.nodup_finRange _))
    apply List.pairwise_map.mpr
    exact unique.imp_of_mem fun ha hb ne e =>
      ne (separate P row x l tests (active ha) (active hb) e)
  have sub : names.map P.source ⊆ available := by
    intro g hg
    obtain ⟨a,ha,rfl⟩ := List.mem_map.mp hg
    cases e : C.computed (P.pin a)
    · have same : P.source a = .inr (P.feed (P.pin a)) := by simp [Prover.source,e]
      obtain ⟨i,hi,q,hq⟩ := primary P row x l tests (active ha) same
      rw [same,hq]
      have h : (i,q) ∈ pairs lost (salts m) := by
        simp [lost,hi,salts_all]
      exact List.mem_append_right _ (List.mem_map_of_mem (f := Sum.inr ∘ Sum.inr) h)
    · have mem : P.pin a ∈ P.used := P.used_mem.mpr
        ⟨List.mem_filter.mpr ⟨List.mem_finRange _,e⟩,a,rfl⟩
      rw [show P.source a = .inl (P.pin a) by simp [Prover.source,e]]
      exact List.mem_append_left _ (List.mem_map_of_mem mem)
  have cnt := uniq.length_le_of_subset sub
  have w : (salts m).length = 2 + m * 2 := by simp [salts, show bits.length = 2 by decide]
  simp only [names,available,List.length_map,List.length_append,pairs_length,List.length_finRange,w] at cnt
  exact Nat.le_trans cnt (Nat.add_le_add_left (Nat.mul_le_mul_right _ (by omega)) _)

/-- Even a prover with small success probability must supply many
distinct computed wires. d is the number of tiles we can afford to lose. -/
theorem forced {rs : List (Tape t m)} (u : Uniform rs) (d : Nat)
    (high : 15^(d+1) * rs.length < 16^(d+1) * hits rs (P.correct row x)) :
    t * (m*6) ≤ P.used.length + d * (m*6 + (2 + m*2)) := by
  obtain ⟨l,nd,len,tests⟩ := batch probes num_probes probes_all move
    (fun i j p => u.perm _ (move_twice i j p)) (fun i r => r i)
    (fun _ _ _ _ _ ne => by simp [move,ne]) (P.correct row x) (d+1)
    (List.finRange t) (List.nodup_finRange _) _ (fun r h => ⟨r,h,fun _ _ => rfl⟩) high
  have count := count_distinct P row x l tests nd
  rw [List.length_finRange] at len
  have h1 := Nat.mul_le_mul_right (m*6) (show t ≤ l.length + d by omega)
  have h2 := Nat.mul_le_mul_right (2+m*2) (show t - l.length ≤ d by omega)
  rw [Nat.add_mul] at h1
  rw [Nat.mul_add d (m*6)]
  omega

end Verity.Transfer.FullHash
