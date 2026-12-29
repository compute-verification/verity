import constructions.Common.Count

/-! The counting: the family of coin sequences, a count along one coin, and a count at the first
    window that is bad. Every theorem is a COUNT over a family; no assumption. It reads neither the
    protocol nor a primitive. -/
set_option autoImplicit false
namespace Constructions.PoUB
open Verity Common

variable {A B : Type}

/-- A sum whose every term is at most num/den of the other's is at most that share of it. -/
theorem sum_share (num den : Nat) (f g : A → Nat) : ∀ l : List A, (∀ t ∈ l, f t * den ≤ num * g t) →
    (l.map f).sum * den ≤ num * (l.map g).sum
  | [], _ => by simp
  | t :: l, each => by
    simp only [List.map_cons,List.sum_cons,Nat.add_mul,Nat.mul_add]
    exact Nat.add_le_add (each t List.mem_cons_self) (sum_share num den f g l fun s m => each s (List.mem_cons_of_mem _ m))

theorem hits_share (C : List A) (f : A → List B) (P Q : B → Prop) (num den : Nat)
    (each : ∀ c ∈ C, hits (f c) P * den ≤ num * hits (f c) Q) :
    hits (C.flatMap f) P * den ≤ num * hits (C.flatMap f) Q := by
  rw [hits.flatMap,hits.flatMap]
  exact sum_share num den _ _ C each

private theorem hits_columns (C : List Nat) (P Q : List Nat → Prop) (num den : Nat) (W : List (List Nat))
    (each : ∀ w ∈ W, hits C (fun c => P (c :: w)) * den ≤ num * hits C (fun c => Q (c :: w))) :
    hits (C.flatMap fun c => W.map (c :: ·)) P * den ≤ num * hits (C.flatMap fun c => W.map (c :: ·)) Q := by
  simp only [List.map_eq_flatMap]
  rw [hits_swap _ P,hits_swap _ Q]
  refine hits_share W _ _ _ num den fun w hw => ?_
  rw [← List.map_eq_flatMap,hits_map,hits_map]
  exact each w hw

/-- **A count along one coin.** COUNT over the coin sequences. If the event `during` does not read
    coin i, and for every sequence in it the values of coin i at which `event` holds are at most
    num/den of them, then the sequences in both are at most num/den of those in `during`. -/
theorem slice (num den : Nat) : ∀ (Cs : List (List Nat)) (i : Nat) (event during : List Nat → Prop),
    i < Cs.length → (∀ v c, during (v.set i c) ↔ during v) →
    (∀ v ∈ vectors Cs, during v →
      hits (Cs.getD i []) (fun c => event (v.set i c)) * den ≤ num * (Cs.getD i []).length) →
    hits (vectors Cs) (fun v => event v ∧ during v) * den ≤ num * hits (vectors Cs) during
  | [], _, _, _, lt, _, _ => by cases lt
  | C :: Cs, 0, event, during, _, blind, few => by
    refine hits_columns C _ _ num den _ fun w hw => ?_
    by_cases some : ∃ c ∈ C, during (c :: w)
    · obtain ⟨c₀,m₀,d₀⟩ := some
      have all : ∀ c, during (c :: w) := fun c => (blind (c₀ :: w) c).mpr d₀
      rw [hits.all C fun c _ => all c]
      refine Nat.le_trans (Nat.mul_le_mul_right den (hits.mono C fun c h => ?_))
        (few (c₀ :: w) (mem_vectors_cons.mpr ⟨m₀,hw⟩) d₀)
      exact h.1
    · rw [hits.zero C fun c m h => some ⟨c,m,h.2⟩]
      simp
  | C :: Cs, j+1, event, during, lt, blind, few => by
    refine hits_share C _ _ _ num den fun c hc => ?_
    rw [hits_map,hits_map]
    exact slice num den Cs j (fun w => event (c :: w)) (fun w => during (c :: w)) (by simpa using lt)
      (fun w x => blind (c :: w) x) fun w hw d => few (c :: w) (mem_vectors_cons.mpr ⟨hc,hw⟩) d

/-- **A count at the first bad index.** COUNT over any family of runs. If for each index t the runs
    in `event` among those whose first bad index is t are at most num/den of those, then the runs in
    `event` with a bad index are at most num/den of all. -/
theorem first_bad {R : Type} (runs : List R) (event : R → Prop) (bad : Nat → R → Prop) (num den n : Nat)
    (each : ∀ t < n, hits runs (fun r => event r ∧ bad t r ∧ ∀ s < t, ¬bad s r) * den ≤
      num * hits runs (fun r => bad t r ∧ ∀ s < t, ¬bad s r)) :
    hits runs (fun r => event r ∧ ∃ t < n, bad t r) * den ≤ num * runs.length := by
  suffices h : hits runs (fun r => event r ∧ ∃ t < n, bad t r) * den ≤ num * hits runs (fun r => ∃ t < n, bad t r) from
    Nat.le_trans h (Nat.mul_le_mul_left num List.countP_le_length)
  induction n with
  | zero => simp [hits]
  | succ n ih =>
    have a := ih fun t lt => each t (Nat.lt_succ_of_lt lt)
    have b := each n (Nat.lt_succ_self n)
    have cover : hits runs (fun r => event r ∧ ∃ t < n+1, bad t r) ≤
        hits runs (fun r => event r ∧ ∃ t < n, bad t r) + hits runs (fun r => event r ∧ bad n r ∧ ∀ s < n, ¬bad s r) :=
      hits.split runs fun r ⟨e,t,lt,bt⟩ => by
        by_cases earlier : ∃ s < n, bad s r
        · exact .inl ⟨e,earlier⟩
        · have : t = n := by
            rcases Nat.lt_succ_iff_lt_or_eq.mp lt with lt | eq
            · exact absurd ⟨t,lt,bt⟩ earlier
            · exact eq
          exact .inr ⟨e,this ▸ bt,fun s lt bs => earlier ⟨s,lt,bs⟩⟩
    have apart : hits runs (fun r => ∃ t < n, bad t r) + hits runs (fun r => bad n r ∧ ∀ s < n, ¬bad s r) ≤
        hits runs (fun r => ∃ t < n+1, bad t r) :=
      Nat.le_trans (Nat.le_of_eq (hits_disjoint runs _ _ fun r _ ⟨s,lt,bs⟩ ⟨_,no⟩ => no s lt bs).symm)
        (hits.mono runs fun r h => by
          rcases h with ⟨t,lt,bt⟩ | ⟨bn,_⟩
          · exact ⟨t,Nat.lt_succ_of_lt lt,bt⟩
          · exact ⟨n,Nat.lt_succ_self n,bn⟩)
    calc hits runs (fun r => event r ∧ ∃ t < n+1, bad t r) * den
        ≤ (hits runs (fun r => event r ∧ ∃ t < n, bad t r) +
            hits runs (fun r => event r ∧ bad n r ∧ ∀ s < n, ¬bad s r)) * den := Nat.mul_le_mul_right den cover
      _ ≤ num * (hits runs (fun r => ∃ t < n, bad t r) + hits runs (fun r => bad n r ∧ ∀ s < n, ¬bad s r)) := by
          rw [Nat.add_mul,Nat.mul_add]; exact Nat.add_le_add a b
      _ ≤ num * hits runs (fun r => ∃ t < n+1, bad t r) := Nat.mul_le_mul_left num apart

end Constructions.PoUB
