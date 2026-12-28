/-! Credit for a sequence of reads.

    The model, which is a hypothesis about the hardware and nothing acceptance shows: the chip holds
    the encodings of at most c blocks; a read's digest is computed from its block's encoding on the
    chip; an encoding not on the chip gets there by a load, which is one block of traffic from memory
    or one encode. A policy chooses what the chip holds after each read. Only reads of credited blocks
    (Expiry) enter the sequence.

    The credit bounds traffic: blocks moved onto the chip, a share of memory bandwidth. It says nothing
    of space; what is held between reads is `Region`'s question (Sound), a share of memory. -/
set_option autoImplicit false
namespace Verity.ForcedReads

/-- The distinct entries of a sequence. -/
def distinct : List Nat → List Nat
  | [] => []
  | a :: l => if a ∈ distinct l then distinct l else a :: distinct l

theorem mem_distinct {x : Nat} : ∀ {l : List Nat}, x ∈ distinct l ↔ x ∈ l
  | [] => Iff.rfl
  | a :: l => by
    unfold distinct
    split
    · next h => rw [mem_distinct,List.mem_cons]; exact ⟨.inr,fun m => m.elim (fun e => e ▸ mem_distinct.mp h) id⟩
    · rw [List.mem_cons,List.mem_cons,mem_distinct]

theorem nodup_distinct : ∀ l : List Nat, (distinct l).Nodup
  | [] => List.nodup_nil
  | a :: l => by
    unfold distinct
    split
    · exact nodup_distinct l
    · next h => exact List.nodup_cons.mpr ⟨h,nodup_distinct l⟩

/-- **The credit of a sequence of reads cut into consecutive windows**: in each window, the distinct
    blocks read beyond the c the chip can already hold. -/
def credit (c : Nat) (windows : List (List Nat)) : Nat :=
  (windows.map fun w => (distinct w).length - c).sum

/-- A policy's steps: each read with what the chip holds after it. -/
abbrev Steps := List (Nat × List Nat)

/-- The policy is one of the model's: after each read the chip holds that read's block, and at most c. -/
def Valid (c : Nat) (steps : Steps) : Prop := ∀ step ∈ steps, step.1 ∈ step.2 ∧ step.2.length ≤ c

/-- The blocks loaded: at each step, those on the chip after it that were not before. -/
def loaded (chip : List Nat) : Steps → List Nat
  | [] => []
  | (_,next) :: rest => next.filter (· ∉ chip) ++ loaded next rest

/-- What the chip holds after the steps. -/
def after (chip : List Nat) : Steps → List Nat
  | [] => chip
  | (_,next) :: rest => after next rest

private theorem length_le_of_subset : ∀ {l L : List Nat}, l.Nodup → (∀ x ∈ l, x ∈ L) → l.length ≤ L.length
  | [], _, _, _ => Nat.zero_le _
  | a :: l, L, nodup, sub => by
    obtain ⟨fresh,nodup⟩ := List.nodup_cons.mp nodup
    have inside : a ∈ L := sub a List.mem_cons_self
    have := length_le_of_subset (L := L.erase a) nodup fun x m =>
      (List.mem_erase_of_ne (fun e : x = a => fresh (by rw [← e]; exact m))).mpr (sub x (List.mem_cons_of_mem a m))
    rw [List.length_erase_of_mem inside] at this
    have := List.length_pos_of_mem inside
    simp only [List.length_cons]; omega

private theorem read_covered (c : Nat) : ∀ (steps : Steps) (chip : List Nat), Valid c steps →
    ∀ x ∈ steps.map (·.1), x ∈ chip ∨ x ∈ loaded chip steps
  | [], _, _, _, m => nomatch m
  | (r,next) :: rest, chip, valid, x, m => by
    have here : ∀ y ∈ next, y ∈ chip ∨ y ∈ loaded chip ((r,next) :: rest) := fun y my => by
      by_cases old : y ∈ chip
      · exact .inl old
      · exact .inr (List.mem_append_left _ (List.mem_filter.mpr ⟨my,by simpa using old⟩))
    rcases List.mem_cons.mp m with rfl | m
    · exact here _ (valid _ List.mem_cons_self).1
    · rcases read_covered c rest next (fun s ms => valid s (List.mem_cons_of_mem _ ms)) x m with on | later
      · exact here x on
      · exact .inr (List.mem_append_right _ later)

/-- One window: its distinct blocks number at most what the chip held plus what was loaded. -/
theorem window (c : Nat) (steps : Steps) (chip : List Nat) (valid : Valid c steps) :
    (distinct (steps.map (·.1))).length ≤ chip.length + (loaded chip steps).length := by
  rw [← List.length_append]
  exact length_le_of_subset (nodup_distinct _) fun x m =>
    List.mem_append.mpr (read_covered c steps chip valid x (mem_distinct.mp m))

private theorem loaded_append (chip : List Nat) (a b : Steps) :
    loaded chip (a ++ b) = loaded chip a ++ loaded (after chip a) b := by
  induction a generalizing chip with
  | nil => rfl
  | cons s a ih => simp [loaded,after,ih]

private theorem after_le (c : Nat) : ∀ (steps : Steps) (chip : List Nat), Valid c steps → chip.length ≤ c →
    (after chip steps).length ≤ c
  | [], _, _, le => le
  | s :: rest, _, valid, _ =>
    after_le c rest s.2 (fun t mt => valid t (List.mem_cons_of_mem _ mt)) (valid s List.mem_cons_self).2

/-- **The credit is a lower bound on loads, for every policy and every cut.** For a chip that starts
    with at most c blocks and any policy of the model, cut into consecutive windows however one likes:
    the loads are at least the credit of the reads so cut. One execution of the policy; a statement in
    the model, whose premise is a hardware hypothesis. -/
theorem credit_le_loads (c : Nat) : ∀ (windows : List Steps) (chip : List Nat), chip.length ≤ c →
    Valid c windows.flatten →
    credit c (windows.map (·.map (·.1))) ≤ (loaded chip windows.flatten).length
  | [], _, _, _ => Nat.zero_le _
  | w :: rest, chip, le, valid => by
    have vw : Valid c w := fun s ms => valid s (by simp [ms])
    have vr : Valid c rest.flatten := fun s ms => valid s (by simp [List.flatten_cons,ms])
    have one := window c w chip vw
    have more := credit_le_loads c rest (after chip w) (after_le c w chip vw le) vr
    simp only [credit,List.map_cons,List.sum_cons,List.flatten_cons,loaded_append,List.length_append] at more ⊢
    omega

end Verity.ForcedReads
