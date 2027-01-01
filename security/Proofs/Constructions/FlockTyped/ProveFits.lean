module

public import Proofs.Constructions.FlockTyped.TableSchedule

public section
set_option autoImplicit false
namespace Constructions.FlockTyped.IOP

variable {E : Type} [Zero E] [Add E] [Mul E] [OfNat E 1] [Inv E] [Extension E]
    (packing : Packing E) (ω : Nat → E) (low : E → Nat)

omit [Extension E] in
/-- Encoding fixes every table dimension, independently of the input. -/
theorem encode_sized (lv : Level) (g : Nat → E) : Sized lv (encode packing ω lv g) := by
  refine ⟨by simp [encode],?_⟩
  intro r hr
  obtain ⟨p,_,rfl⟩ := List.mem_map.mp hr
  simp [codeRow]

private theorem generated {X Y Z : Type} (next : X → Nat × Y → X × Z) (P : Nat → Z → Prop)
    (each : ∀ x i y, P i (next x (i,y)).2) (x : X) (ys : List Y)
    (n : Nat) (count : ys.length = n) :
    let out := ((List.range n).zip ys).foldl (fun (x,os) y =>
      let (t,o) := next x y
      (t,os ++ [o])) (x,[])
    out.2.length = n ∧ ∀ i (hi : i < out.2.length), P i out.2[i] := by
  induction ys using List.reverseRecOn generalizing n with
  | nil => subst n; simp
  | append_singleton ys y ih =>
    subst n
    have h := ih ys.length rfl
    rw [List.length_append,List.length_singleton,List.range_succ,
      List.zip_append (by simp),List.foldl_append]
    dsimp only at h
    generalize ((List.range ys.length).zip ys).foldl _ _ = prev at *
    obtain ⟨state,zs⟩ := prev
    obtain ⟨l,good⟩ := h
    change zs.length = ys.length at l
    simp only [List.zip_cons_cons,List.zip_nil_left,List.foldl_cons,List.foldl_nil,List.length_append,
      List.length_singleton]
    refine ⟨by omega,fun i hi => ?_⟩
    by_cases lt : i < zs.length
    · rw [List.getElem_append_left lt]
      exact good i lt
    · have e : i = ys.length := by omega
      subst i
      simp [List.getElem_append_right (show zs.length ≤ ys.length by omega),l,each]


private theorem open_fits (sch : List Level) (pos : 0 < sch.length) (initial : Nat → E)
    (start : Front E) (value : E) (c : OpeningCoins E) (fit : c.folds.length = sch.length-1) :
    Fits sch (encode packing ω (sch.getD 0 noLevel) initial)
      (openFrom ω low (encode packing ω) sch start value c).folds := by
  let next := step (M := Id) ω low Front.halve Front.message sample (encode packing ω) sch
  let P (i : Nat) (y : Fold Row E) := Sized (sch.getD (i+1) noLevel) y.cap
  have each (f : Front E) (i : Nat) (c : FoldCoins E) : P i (next f (i,c)).2 :=
    encode_sized packing ω _ (f.rounds true c.rounds).1.table
  have h := generated next P each start c.folds _ fit
  rw [openFrom_eq]
  dsimp only [rounds] at *
  let fs : List (Fold Row E) :=
    (((List.range (sch.length-1)).zip c.folds).foldl (fun (s,ys) y =>
      let (t,o) := next s y
      (t,ys ++ [o])) (start,[])).2
  change Fits sch (encode packing ω (sch.getD 0 noLevel) initial) fs
  change fs.length = sch.length-1 ∧ ∀ i (hi : i < fs.length), P i fs[i] at h
  clear_value fs
  obtain ⟨len,good⟩ := h
  constructor
  · simp [len]; omega
  intro i hi
  cases i with
  | zero =>
    simpa [List.getD_eq_getElem?_getD,pos] using encode_sized packing ω (sch.getD 0 noLevel) initial
  | succ i =>
    have lt : i < fs.length := by omega
    simpa [P,List.getD_eq_getElem?_getD,hi,lt] using good i lt

variable (lagrange : E → Fin 64 → E) (skip : SkipDomain E) (pinned : Fin 7 → E)

theorem prove_fits (S : Constraints) (z : Table S) (c : SessionCoins E S)
    (sch : List Level) (pos : 0 < sch.length)
    (left : c.first.opening.folds.length = sch.length-1)
    (right : c.second.opening.folds.length = sch.length-1) :
    let m := prove lagrange skip pinned packing ω low S z c sch
    Fits sch m.initial m.first.opening.folds ∧ Fits sch m.initial m.second.opening.folds := by
  simp only [prove,respond,openTable]
  exact ⟨open_fits packing ω low sch pos _ _ _ _ left,open_fits packing ω low sch pos _ _ _ _ right⟩

end Constructions.FlockTyped.IOP
