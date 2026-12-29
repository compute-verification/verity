import constructions.ForcedReads.Count

/-! Passes, counted. A run is a memory and a sequence of passes, each with its own coins (`Pass`). If, whatever
    came before a pass, an event of that pass holds on at most c of the (memory, pass) pairs, the runs
    of P passes on which it holds in some pass are at most P times that share (`passes_count`): fix
    what came before the pass, count the pass, sum. Every theorem is a COUNT over executions. -/
set_option autoImplicit false
namespace Constructions.ForcedReads
open Verity Common

theorem count_scale {A C C' : Type} (F : A → List C) (G : A → List C') (p : C → Bool) (p' : C' → Bool) (w : Nat)
    (each : ∀ a, (F a).countP p = (G a).countP p' * w) : ∀ xs : List A,
    (xs.flatMap F).countP p = (xs.flatMap G).countP p' * w
  | [] => by simp
  | a :: xs => by
    simp only [List.flatMap_cons,List.countP_append,each a,count_scale F G p p' w each xs,Nat.add_mul]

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
    most c of the (memory, pass) pairs, then it holds in some pass on at most P·#passes^(P−1)·c of the
    runs of P passes: a share at most P times the one pass's. A COUNT over executions; no assumption. -/
theorem passes_count {A Y : Type} (as : List A) (ys : List Y) (bad : List Y → A → Y → Bool) (c : Nat) : ∀ P : Nat,
    (∀ h, h.length < P → (as.flatMap fun a => ys.map (Prod.mk a)).countP (fun w => bad h w.1 w.2) ≤ c) →
    (as.flatMap fun a => (seqs ys P).map (Prod.mk a)).countP (fun w => somePass bad w.1 w.2) ≤
      P * (ys.length^(P-1) * c)
  | 0, _ => by
    rw [List.countP_eq_zero.mpr fun w m => by
      obtain ⟨a,_,m⟩ := List.mem_flatMap.mp m
      obtain ⟨l,ml,rfl⟩ := List.mem_map.mp m
      simp only [seqs,List.replicate_zero,vectors,List.mem_singleton] at ml
      subst ml
      simp [somePass]]
    exact Nat.zero_le _
  | P+1, each => by
    have ih := passes_count as ys bad c P fun h lt => each h (by omega)
    let T : List (A × List Y × Y) := as.flatMap fun a => (seqs ys P).flatMap fun l => ys.map fun y => (a,l,y)
    have shape : (as.flatMap fun a => (seqs ys (P+1)).map (Prod.mk a)).countP (fun w => somePass bad w.1 w.2) =
        T.countP fun t => somePass bad t.1 (t.2.1 ++ [t.2.2]) := by
      rw [List.countP_flatMap,List.countP_flatMap]
      refine congrArg List.sum (List.map_congr_left fun a _ => ?_)
      simp only [Function.comp_apply]
      rw [List.countP_map,count_seqs_concat]
      simp only [List.countP_flatMap,List.countP_map,Function.comp_def]
    have first : T.countP (fun t => somePass bad t.1 t.2.1) =
        (as.flatMap fun a => (seqs ys P).map (Prod.mk a)).countP (fun w => somePass bad w.1 w.2) * ys.length :=
      count_scale _ _ _ _ _ (fun a => by
        rw [List.countP_map,count_product (fun (l : List Y) (y : Y) => (a,l,y)) (fun t => somePass bad t.1 t.2.1)
          (fun l => somePass bad a l) (fun _ => true) ys (fun _ _ => by simp) (seqs ys P)]
        simp [Function.comp_def]) as
    have second : T.countP (fun t => bad t.2.1 t.1 t.2.2) ≤ ys.length^P * c := by
      rw [show T = as.flatMap fun a => (seqs ys P).flatMap fun l => ys.map fun y => (a,l,y) from rfl,
        count_swap (fun a l => ys.map fun y => (a,l,y)) _ as,← length_seqs ys P]
      refine count_flatMap _ _ _ _ fun l m => Nat.le_trans (Nat.le_of_eq ?_) (each l (by rw [((mem_seqs ys).mp m).1]; omega))
      have : (as.flatMap fun a => ys.map fun y => (a,l,y)) =
          (as.flatMap fun a => ys.map (Prod.mk a)).map fun w => (w.1,l,w.2) := by
        simp only [List.map_flatMap,List.map_map,Function.comp_def]
      rw [this,List.countP_map]; rfl
    rw [shape]
    refine Nat.le_trans (List.countP_mono_left (q := fun t => somePass bad t.1 t.2.1 || bad t.2.1 t.1 t.2.2)
      fun t _ h => by simpa [somePass_snoc] using h) (Nat.le_trans (count_or _ _ _) ?_)
    rw [first]
    rcases P with _ | P
    · have z : (as.flatMap fun a => (seqs ys 0).map (Prod.mk a)).countP (fun w => somePass bad w.1 w.2) = 0 :=
        Nat.le_zero.mp (by simpa using ih)
      rw [z]; simpa using second
    · have e : ys.length^P * ys.length = ys.length^(P+1) := (Nat.pow_succ ..).symm
      calc _ ≤ (P+1) * (ys.length^P * c) * ys.length + ys.length^(P+1) * c := Nat.add_le_add (Nat.mul_le_mul_right _ ih) second
        _ = (P+1) * (ys.length^(P+1) * c) + ys.length^(P+1) * c := by rw [← e]; congr 1; ac_rfl
        _ = _ := by rw [Nat.succ_mul (P+1)]; rfl

/-! A pass's coins. -/

/-- A pass's coins: its reads' seeds, their digests, its sample coin. -/
abbrev Pass (R Z D : Nat) := (Fin R → Fin Z) × (Fin R → Fin D) × Nat

/-- Every pass: seeds among Z, digests among D, the sample coin below `coins`. -/
def passes (R Z D coins : Nat) : List (Pass R Z D) :=
  (tables R Z).flatMap fun z => ((tables R D).flatMap fun v => (List.range coins).map (Prod.mk v)).map (Prod.mk z)

/-- A seed of the pass is the seed of a read of an earlier pass. -/
def reused {R Z D : Nat} (h : List (Pass R Z D)) (y : Pass R Z D) : Bool :=
  (List.finRange R).any fun i => (h.flatMap fun y' => (List.finRange R).map y'.1).contains (y.1 i)

/-- **Seeds among given ones are few**: at most a share R·#T/Z of the sequences of seeds. A COUNT. -/
theorem reused_rare {R Z : Nat} (T : List (Fin Z)) :
    (tables R Z).countP (fun z => (List.finRange R).any fun i => T.contains (z i)) * Z ≤ R * T.length * (tables R Z).length := by
  rcases Nat.eq_zero_or_pos Z with rfl | zpos
  · simp
  have each : ∀ i : Fin R, (tables R Z).countP (fun z => T.contains (z i)) ≤ T.length * (tables R Z).length / Z := fun i =>
    (Nat.le_div_iff_mul_le zpos).mpr (fiber_many _ i T.length fun _ => ⟨T,Nat.le_refl _,fun v pv _ => by simpa using pv⟩)
  have all := count_any (fun i z => T.contains (z i)) (tables R Z) _ each (List.finRange R)
  rw [List.length_finRange] at all
  calc _ ≤ R * (T.length * (tables R Z).length / Z) * Z := Nat.mul_le_mul_right Z all
    _ = R * (T.length * (tables R Z).length / Z * Z) := Nat.mul_assoc ..
    _ ≤ R * (T.length * (tables R Z).length) := Nat.mul_le_mul_left _ (Nat.div_mul_le_self ..)
    _ = _ := (Nat.mul_assoc ..).symm

end Constructions.ForcedReads
