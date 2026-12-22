import security.Proofs.Accounting.Storage
import security.Proofs.Finite

/-! Several fresh reads in one pass. Each read may depend on the earlier
    addresses, so the device's state before a read is a node of a tree. -/
set_option autoImplicit false
namespace Verity.Storage
open PoUS
variable {n : Nat}

/-- All address vectors of c reads, in release order. -/
def vectors (n : Nat) : Nat → List (List (Fin n))
  | 0 => [[]]
  | c+1 => (List.finRange n).flatMap fun i => (vectors n c).map (i :: ·)

/-- Every read passes, each given the addresses released before it. -/
def reads (ok : List (Fin n) → Fin n → Bool) (before : List (Fin n)) : List (Fin n) → Bool
  | [] => true
  | i :: later => ok before i && reads ok (before ++ [i]) later

theorem mem_vectors {c : Nat} {ι : List (Fin n)} : ι ∈ vectors n c ↔ ι.length = c := by
  induction c generalizing ι with
  | zero => simp [vectors]
  | succ c ih =>
    cases ι with
    | nil => simp [vectors]
    | cons i ι => simp [vectors,ih]

theorem vectors_length (c : Nat) : (vectors n c).length = n^c := by
  induction c with
  | zero => rfl
  | succ c ih =>
    have each (l : List (Fin n)) :
        (l.flatMap fun i => (vectors n c).map (i :: ·)).length = l.length * n^c := by
      induction l with
      | nil => simp
      | cons _ _ step => simp [step,ih,Nat.succ_mul,Nat.add_comm]
    rw [vectors,each,List.length_finRange,Nat.pow_succ,Nat.mul_comm]

private theorem guarded {α : Type} (l : List α) (p : α → Bool) (cost : α → Nat) (bound : Nat)
    (each : ∀ i, cost i ≤ bound) :
    (l.map fun i => if p i then cost i else 0).sum ≤ l.countP p * bound := by
  induction l with
  | nil => simp
  | cons i l ih =>
    have := each i
    cases h : p i <;> simp [h,Nat.succ_mul] <;> omega

private theorem branch (ok : List (Fin n) → Fin n → Bool) (before : List (Fin n)) (c : Nat) :
    (vectors n (c+1)).countP (reads ok before) =
      ((List.finRange n).map fun i =>
        if ok before i then (vectors n c).countP (reads ok (before ++ [i])) else 0).sum := by
  rw [vectors,List.countP_flatMap]
  congr 1
  apply List.map_congr_left
  intro i _
  simp only [Function.comp_apply,List.countP_map]
  cases h : ok before i <;> simp [Function.comp_def,reads,h]

/-- A state from which every read misses more than e addresses, whatever
    was asked before, passes at most (n-(e+1))^c of the n^c vectors. -/
theorem low_reads (ok : List (Fin n) → Fin n → Bool) (e c : Nat) (before : List (Fin n))
    (low : ∀ ι : List (Fin n), ι.length < c → high e (ok (before ++ ι)) = false) :
    (vectors n c).countP (reads ok before) ≤ (n-(e+1))^c := by
  induction c generalizing before with
  | zero => simp [vectors,reads]
  | succ c ih =>
    have first : (List.finRange n).countP (ok before) ≤ n-(e+1) := by
      have h := low [] (Nat.succ_pos c)
      simp only [List.append_nil,high,decide_eq_false_iff_not] at h
      omega
    rw [branch,Nat.pow_succ,Nat.mul_comm]
    refine Nat.le_trans (guarded _ _ _ _ fun i => ih (before ++ [i]) fun ι short => ?_)
      (Nat.mul_le_mul_right _ first)
    simpa using low (i :: ι) (by simpa using short)

/-- **Several reads.** Count every world and every vector of c fresh
    addresses. If, before each read and whatever was asked earlier, at
    most N worlds pass at all but e addresses, the reads compound for
    every other world. -/
theorem several {W : Type} (worlds : List W) (ok : W → List (Fin n) → Fin n → Bool) (e c N : Nat)
    (node : ∀ before : List (Fin n), before.length < c →
      worlds.countP (fun w => high e (ok w before)) ≤ N) :
    (worlds.flatMap fun w => (vectors n c).map (Prod.mk w)).countP
      (fun z => reads (ok z.1) [] z.2) ≤
      (n-(e+1))^c * worlds.length + n^c * (((List.range c).map (n^·)).sum * N) := by
  classical
  let good := fun w => ∃ before : List (Fin n), before.length < c ∧ high e (ok w before) = true
  have one (w : W) : (vectors n c).countP (reads (ok w) []) ≤
      (n-(e+1))^c + n^c * if good w then 1 else 0 := by
    by_cases h : good w
    · have full := List.countP_le_length (p := reads (ok w) []) (l := vectors n c)
      rw [vectors_length] at full
      simp only [h,ite_true,Nat.mul_one]
      omega
    · simp only [h,ite_false,Nat.mul_zero,Nat.add_zero]
      refine low_reads (ok w) e c [] fun ι short => ?_
      cases at_ : high e (ok w ([] ++ ι))
      · rfl
      · exact (h ⟨ι,short,by simpa using at_⟩).elim
  have total (ws : List W) : (ws.flatMap fun w => (vectors n c).map (Prod.mk w)).countP
      (fun z => reads (ok z.1) [] z.2) ≤ (n-(e+1))^c * ws.length + n^c * hits ws good := by
    induction ws with
    | nil => simp [hits]
    | cons w ws ih =>
      have h := one w
      have next : hits (w :: ws) good = hits ws good + if good w then 1 else 0 := by
        simp only [hits,List.countP_cons,decide_eq_true_eq]
      rw [List.flatMap_cons,List.countP_append,List.countP_map,next,List.length_cons,
        Nat.mul_succ,Nat.mul_add]
      change (vectors n c).countP (reads (ok w) []) + _ ≤ _
      omega
  let nodes := (List.range c).flatMap (vectors n)
  have listed : hits worlds good ≤ (nodes.map fun _ => N).sum := by
    have small (before : List (Fin n)) (mem : before ∈ nodes) :
        hits worlds (fun w => high e (ok w before) = true) ≤ N := by
      obtain ⟨k,short,at_⟩ := List.mem_flatMap.mp mem
      rw [hits.count worlds (fun w => high e (ok w before)) (fun _ => Iff.rfl)]
      exact node before (by rw [mem_vectors.mp at_]; exact List.mem_range.mp short)
    refine Nat.le_trans (hits.mono worlds ?_) (hits.union worlds nodes _ (fun _ => N) small)
    rintro w ⟨before,short,at_⟩
    exact ⟨before,List.mem_flatMap.mpr ⟨_,List.mem_range.mpr short,mem_vectors.mpr rfl⟩,at_⟩
  have size : (nodes.map fun _ => N).sum = ((List.range c).map (n^·)).sum * N := by
    have const (l : List (List (Fin n))) : (l.map fun _ => N).sum = l.length * N := by
      induction l with
      | nil => simp
      | cons _ _ ih => simp [ih,Nat.succ_mul,Nat.add_comm]
    rw [const,List.length_flatMap]
    congr 2
    exact List.map_congr_left fun k _ => vectors_length k
  rw [← size]
  exact Nat.le_trans (total worlds) (Nat.add_le_add_left (Nat.mul_le_mul_left _ listed) _)

/-- Passing each read given the addresses before it is passing the vector. -/
theorem reads_of_each (ok : List (Fin n) → Fin n → Bool) (before ι : List (Fin n))
    (each : ∀ j (h : j < ι.length), ok (before ++ ι.take j) ι[j] = true) :
    reads ok before ι = true := by
  induction ι generalizing before with
  | nil => rfl
  | cons i ι ih =>
    have first := each 0 (Nat.succ_pos _)
    simp only [List.take_zero,List.append_nil,List.getElem_cons_zero] at first
    simp only [reads,first,Bool.true_and]
    refine ih (before ++ [i]) fun j h => ?_
    simpa using each (j+1) (Nat.succ_lt_succ h)

end Verity.Storage
