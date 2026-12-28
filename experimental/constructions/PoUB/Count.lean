import security.Proofs.Finite

/-! The counting: the family of coin sequences, a count along one coin, and a count at the first
    window that is bad. Every theorem is a COUNT over a family; no assumption. It reads neither the
    protocol nor a primitive. -/
set_option autoImplicit false
namespace Constructions.PoUB
open Verity

/-- Every sequence whose i-th entry is from the i-th set. -/
def vectors : List (List Nat) → List (List Nat)
  | [] => [[]]
  | C :: Cs => C.flatMap fun c => (vectors Cs).map (c :: ·)

theorem mem_vectors_cons {C : List Nat} {Cs : List (List Nat)} {c : Nat} {w : List Nat} (hc : c ∈ C)
    (hw : w ∈ vectors Cs) : c :: w ∈ vectors (C :: Cs) :=
  List.mem_flatMap.mpr ⟨c,hc,List.mem_map.mpr ⟨w,hw,rfl⟩⟩

theorem length_of_mem_vectors : ∀ (Cs : List (List Nat)) (v : List Nat), v ∈ vectors Cs → v.length = Cs.length
  | [], v, mem => by simp [vectors] at mem; simp [mem]
  | C :: Cs, v, mem => by
    obtain ⟨c,-,m⟩ := List.mem_flatMap.mp mem
    obtain ⟨w,hw,rfl⟩ := List.mem_map.mp m
    simp [length_of_mem_vectors Cs w hw]

variable {A B : Type}

theorem hits_append (xs ys : List A) (P : A → Prop) : hits (xs ++ ys) P = hits xs P + hits ys P :=
  List.countP_append

theorem hits_map (f : A → B) (xs : List A) (P : B → Prop) : hits (xs.map f) P = hits xs fun x => P (f x) := by
  unfold hits; rw [List.countP_map]; rfl

theorem hits_cons (x : A) (xs : List A) (P : A → Prop) :
    hits (x :: xs) P = hits xs P + (open Classical in if P x then 1 else 0) := by
  unfold hits; rw [List.countP_cons]; congr 1; by_cases p : P x <;> simp [p]

theorem hits_le_length (xs : List A) (P : A → Prop) : hits xs P ≤ xs.length := List.countP_le_length

theorem hits_all (xs : List A) (P : A → Prop) (all : ∀ x ∈ xs, P x) : hits xs P = xs.length := by
  unfold hits; exact List.countP_eq_length.mpr fun x m => by simpa using all x m

theorem hits_none (xs : List A) (P : A → Prop) (no : ∀ x ∈ xs, ¬P x) : hits xs P = 0 := by
  unfold hits; exact List.countP_eq_zero.mpr fun x m => by simpa using no x m

theorem hits_mem (xs : List A) (P Q : A → Prop) (sub : ∀ x ∈ xs, P x → Q x) : hits xs P ≤ hits xs Q := by
  rw [hits.restrict xs P,hits.restrict xs Q]
  exact hits.mono xs fun x ⟨m,p⟩ => ⟨m,sub x m p⟩

/-- Two events of which no run is in both: the runs in either are those in one and those in the other. -/
theorem hits_exclusive (xs : List A) (P Q : A → Prop) (apart : ∀ x, ¬(P x ∧ Q x)) :
    hits xs P + hits xs Q ≤ hits xs fun x => P x ∨ Q x := by
  induction xs with
  | nil => simp [hits]
  | cons x xs ih =>
    rw [hits_cons,hits_cons,hits_cons]
    have := apart x
    by_cases p : P x <;> by_cases q : Q x <;> simp [p,q] at this ⊢ <;> omega

theorem hits_flatMap (C : List A) (f : A → List B) (P Q : B → Prop) (num den : Nat)
    (each : ∀ c ∈ C, hits (f c) P * den ≤ num * hits (f c) Q) :
    hits (C.flatMap f) P * den ≤ num * hits (C.flatMap f) Q := by
  induction C with
  | nil => simp [hits]
  | cons c C ih =>
    have a := each c List.mem_cons_self
    have b := ih fun x m => each x (List.mem_cons_of_mem _ m)
    rw [List.flatMap_cons,hits_append,hits_append,Nat.add_mul,Nat.mul_add]
    exact Nat.add_le_add a b

private theorem hits_column (C : List Nat) (w : List Nat) (W : List (List Nat)) (P : List Nat → Prop) :
    hits (C.flatMap fun c => (w :: W).map (c :: ·)) P =
      hits C (fun c => P (c :: w)) + hits (C.flatMap fun c => W.map (c :: ·)) P := by
  induction C with
  | nil => simp [hits]
  | cons c C ih =>
    rw [List.flatMap_cons,List.flatMap_cons,hits_append,hits_append,ih,List.map_cons,hits_cons,hits_cons]
    omega

private theorem hits_columns (C : List Nat) (P Q : List Nat → Prop) (num den : Nat) : ∀ W : List (List Nat),
    (∀ w ∈ W, hits C (fun c => P (c :: w)) * den ≤ num * hits C (fun c => Q (c :: w))) →
    hits (C.flatMap fun c => W.map (c :: ·)) P * den ≤ num * hits (C.flatMap fun c => W.map (c :: ·)) Q
  | [], _ => by
    have e : (C.flatMap fun c => ([] : List (List Nat)).map (c :: ·)) = [] := by simp
    rw [e]; simp [hits]
  | w :: W, each => by
    have a := each w List.mem_cons_self
    have b := hits_columns C P Q num den W fun x m => each x (List.mem_cons_of_mem _ m)
    rw [hits_column,hits_column,Nat.add_mul,Nat.mul_add]
    exact Nat.add_le_add a b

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
      rw [hits_all C _ fun c _ => all c]
      refine Nat.le_trans (Nat.mul_le_mul_right den (hits.mono C fun c h => ?_))
        (few (c₀ :: w) (mem_vectors_cons m₀ hw) d₀)
      exact h.1
    · rw [hits_none C _ fun c m h => some ⟨c,m,h.2⟩]
      simp
  | C :: Cs, j+1, event, during, lt, blind, few => by
    refine hits_flatMap C _ _ _ num den fun c hc => ?_
    rw [hits_map,hits_map]
    exact slice num den Cs j (fun w => event (c :: w)) (fun w => during (c :: w)) (by simpa using lt)
      (fun w x => blind (c :: w) x) fun w hw d => few (c :: w) (mem_vectors_cons hc hw) d

/-- **A count at the first bad index.** COUNT over any family of runs. If for each index t the runs
    in `event` among those whose first bad index is t are at most num/den of those, then the runs in
    `event` with a bad index are at most num/den of all. -/
theorem first_bad {R : Type} (runs : List R) (event : R → Prop) (bad : Nat → R → Prop) (num den n : Nat)
    (each : ∀ t < n, hits runs (fun r => event r ∧ bad t r ∧ ∀ s < t, ¬bad s r) * den ≤
      num * hits runs (fun r => bad t r ∧ ∀ s < t, ¬bad s r)) :
    hits runs (fun r => event r ∧ ∃ t < n, bad t r) * den ≤ num * runs.length := by
  suffices h : hits runs (fun r => event r ∧ ∃ t < n, bad t r) * den ≤ num * hits runs (fun r => ∃ t < n, bad t r) from
    Nat.le_trans h (Nat.mul_le_mul_left num (hits_le_length _ _))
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
      Nat.le_trans (hits_exclusive runs _ _ fun r ⟨⟨s,lt,bs⟩,_,no⟩ => no s lt bs)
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
