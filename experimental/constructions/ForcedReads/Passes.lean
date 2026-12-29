import constructions.ForcedReads.Count

/-! Passes, counted. A run is a memory and a sequence of passes, each with its own coins (`Pass`). If, whatever
    came before a pass, an event of that pass holds on at most c of the (memory, pass) pairs, the runs
    of P passes on which it holds in some pass are at most P times that share (`passes_count`): fix
    what came before the pass, count the pass, sum. Every theorem is a COUNT over executions. -/
set_option autoImplicit false
namespace Constructions.ForcedReads
open Verity Common

/-- The event holds in some pass: `bad h a y` for a pass y that follows the passes h, on the memory a. -/
def somePass {A Y : Type} (bad : List Y → A → Y → Bool) (a : A) (l : List Y) : Bool :=
  (List.range l.length).any fun p => match l[p]? with
    | some y => bad (l.take p) a y
    | none => false

theorem somePass_snoc {A Y : Type} (bad : List Y → A → Y → Bool) (a : A) (l : List Y) (y : Y) :
    somePass bad a (l ++ [y]) = (somePass bad a l || bad l a y) := by
  have same : ∀ p, p < l.length → (match (l ++ [y])[p]? with
      | some y' => bad ((l ++ [y]).take p) a y'
      | none => false) = (match l[p]? with
      | some y' => bad (l.take p) a y'
      | none => false) := fun p lt => by
    rw [List.getElem?_append_left lt,List.take_append_of_le_length (Nat.le_of_lt lt)]
  have inner : ((List.range l.length).any fun p => match (l ++ [y])[p]? with
      | some y' => bad ((l ++ [y]).take p) a y'
      | none => false) = somePass bad a l := by
    unfold somePass
    rw [Bool.eq_iff_iff]
    simp only [List.any_eq_true,List.mem_range]
    exact ⟨fun ⟨p,lt,h⟩ => ⟨p,lt,(same p lt) ▸ h⟩,fun ⟨p,lt,h⟩ => ⟨p,lt,(same p lt).symm ▸ h⟩⟩
  unfold somePass at inner ⊢
  rw [List.length_append,List.length_singleton,List.range_succ,List.any_append,inner]
  simp

/-- **Passes, counted.** If, whatever fewer than P passes h came before, the event `bad h` holds on at
    most a share c/D of the (memory, pass) pairs, then it holds in some pass on at most P·#passes^(P−1)·c/D
    of the runs of P passes: a share at most P times the one pass's. A COUNT over executions; no assumption. -/
theorem passes_count {A Y : Type} (as : List A) (ys : List Y) (bad : List Y → A → Y → Bool) (c D : Nat) : ∀ P : Nat,
    (∀ h, h.length < P → (product as ys).countP (fun w => bad h w.1 w.2) * D ≤ c) →
    (product as (seqs ys P)).countP (fun w => somePass bad w.1 w.2) * D ≤ P * (ys.length^(P-1) * c)
  | 0, _ => by
    rw [List.countP_eq_zero.mpr (by simp [product,seqs,vectors,somePass]; intro _ _ _ _ _ e; simp [e]),Nat.zero_mul]
    exact Nat.zero_le _
  | P+1, each => by
    have ih := passes_count as ys bad c D P fun h lt => each h (by omega)
    let T : List (A × List Y × Y) := (product as (seqs ys P)).flatMap fun w => ys.map fun y => (w.1,w.2,y)
    have shape : (product as (seqs ys (P+1))).countP (fun w => somePass bad w.1 w.2) =
        T.countP fun t => somePass bad t.1 t.2.1 || bad t.2.1 t.1 t.2.2 := by
      simp only [T,product,List.flatMap_assoc,List.flatMap_map]
      rw [List.countP_flatMap,List.countP_flatMap]
      refine congrArg List.sum (List.map_congr_left fun a _ => ?_)
      simp only [Function.comp_apply]
      rw [List.countP_map,count_seqs_concat]
      simp only [List.countP_flatMap,List.countP_map,Function.comp_def,somePass_snoc]
    have first : T.countP (fun t => somePass bad t.1 t.2.1) =
        (product as (seqs ys P)).countP (fun w => somePass bad w.1 w.2) * ys.length := by
      rw [count_product _ _ (fun w => somePass bad w.1 w.2) (fun _ => true) ys (fun _ _ => by simp),List.countP_true]
    have second : T.countP (fun t => bad t.2.1 t.1 t.2.2) * D ≤ ys.length^P * c := by
      simp only [T,product,List.flatMap_assoc,List.flatMap_map]
      rw [count_swap (fun a l => ys.map fun y => (a,l,y)) _ as,← length_seqs ys P]
      refine share_flatMap _ _ _ fun l m => Nat.le_trans (Nat.le_of_eq ?_) (each l (by rw [((mem_seqs ys).mp m).1]; omega))
      simp only [product,List.countP_flatMap,List.countP_map,Function.comp_def]
    have carry : P * (ys.length^(P-1) * c) * ys.length = P * (ys.length^P * c) := by
      cases P
      · simp
      · rw [Nat.add_sub_cancel,Nat.pow_succ]; ac_rfl
    rw [shape,Nat.add_sub_cancel]
    refine Nat.le_trans (Nat.mul_le_mul_right D (count_or _ _ _)) ?_
    rw [first,Nat.add_mul,Nat.succ_mul P,Nat.mul_right_comm,← carry]
    exact Nat.add_le_add (Nat.mul_le_mul_right _ ih) second

/-! A pass's coins. -/

/-- A pass's coins: its reads' seeds, their digests, its sample coin. -/
abbrev Pass (R Z D : Nat) := (Fin R → Fin Z) × (Fin R → Fin D) × Nat

/-- Every pass: seeds among Z, digests among D, the sample coin below `coins`. -/
def passes (R Z D coins : Nat) : List (Pass R Z D) :=
  product (tables R Z) (product (tables R D) (List.range coins))

/-- A seed of the pass is the seed of a read of an earlier pass. -/
def reused {R Z D : Nat} (h : List (Pass R Z D)) (y : Pass R Z D) : Bool :=
  (List.finRange R).any fun i => (h.flatMap fun y' => (List.finRange R).map y'.1).contains (y.1 i)

/-- **Seeds among given ones are few**: at most a share R·#T/Z of the sequences of seeds. A COUNT. -/
theorem reused_rare {R Z : Nat} (T : List (Fin Z)) :
    (tables R Z).countP (fun z => (List.finRange R).any fun i => T.contains (z i)) * Z ≤ R * T.length * (tables R Z).length := by
  have := count_any (fun i z => T.contains (z i)) (tables R Z) (D := Z)
    (fun i => fiber _ i fun _ => ⟨T,Nat.le_refl _,fun v pv _ => by simpa using pv⟩) (List.finRange R)
  simpa [Nat.mul_assoc] using this

end Constructions.ForcedReads
