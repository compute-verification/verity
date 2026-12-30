module

public import security.Proofs.Transfer.Sources
public import security.Proofs.Transfer.LimitedReuse

/-! Composition for two jointly checked vectors. Grant the first
    answer as an input to the second problem. Both must hold on the same
    family. No order or disjointness is assumed in the actual circuit. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Transfer
open Verity Program Classical
variable {W I J K : Type} {X : W → I → Bool} {T : W → J → Bool} {U : W → K → Bool}
  {E : W → Prop} {g h a b : Nat}

/-- Keep any finite selection of primary inputs alongside the outputs. -/
theorem retain (work : X ⟶[BitOp.eval,E,g] T) {n : Nat} (pick : Fin n → I) :
    X ⟶[BitOp.eval,E,g] Complexity.joint T (fun w => X w ∘ pick) := by
  let A : CircuitDescription BitOp :=
    {size := n, gate := fun _ => .input, outputCount := 0, output := Fin.elim0}
  have raw : X ⟶[BitOp.eval,E,0] (fun w => X w ∘ pick) := by
    refine ⟨A,by simp [A,CircuitDescription.computedGates,CircuitDescription.computed],
      pick,id,fun w _ => funext fun i => A.evaluate_input BitOp.eval (X w ∘ pick) i rfl⟩
  exact Complexity.together BitOp.eval E work raw

/-- The second circuit can use both the primary inputs and the first
    circuit's outputs. Keep both answers. -/
theorem follow [Nonempty I] (first : X ⟶[BitOp.eval,E,a] T)
    (second : Complexity.joint X T ⟶[BitOp.eval,E,b] U) :
    X ⟶[BitOp.eval,E,a+b] Complexity.joint T U := by
  obtain ⟨A,sz,f,out,ok⟩ := first
  obtain ⟨B,cost,p,q,good⟩ := second
  let raw (i : B.Gate) := (p i).elim id (fun _ => Classical.ofNonempty)
  let S := Complexity.joint (trace A f X) (fun w => X w ∘ raw)
  have start : X ⟶[BitOp.eval,E,a] S :=
    retain (T := trace A f X) ⟨A,sz,f,id,fun _ _ => rfl⟩ raw
  let read (i : B.Gate) : A.Gate ⊕ B.Gate :=
    (p i).elim (fun _ => .inr i) (Sum.inl ∘ out)
  have finish : S ⟶[BitOp.eval,E,b] U := by
    refine ⟨B,cost,read,q,?_⟩
    intro w hw
    have eq : S w ∘ read = Complexity.joint X T w ∘ p := by
      funext i
      cases e : p i with
      | inl => simp [S,read,raw,Complexity.joint,e]
      | inr j =>
        simpa [S,read,raw,Complexity.joint,e,trace] using congrFun (ok w hw) j
    rw [eq,good w hw]
  obtain ⟨C,c,feed,r,eq⟩ := Complexity.compose_direct BitOp.eval E start
    (retain finish (Sum.inl : A.Gate → A.Gate ⊕ B.Gate))
  refine ⟨C,c,feed,r ∘ Sum.elim (Sum.inr ∘ out) Sum.inl,?_⟩
  intro w hw
  apply (congrArg (· ∘ Sum.elim (Sum.inr ∘ out) Sum.inl) (eq w hw)).trans
  funext j
  cases j with
  | inl i => exact congrFun (ok w hw) i
  | inr i => rfl

/-- Split (T,U,y) first at T and then at U. Both splits keep the
    actual outputs y, regardless of sharing in the original circuit. -/
theorem LimitedReuse.compose [Nonempty I] {Δ₁ Δ₂ : Nat} (first : LimitedReuse X T Δ₁)
    (next : LimitedReuse (Complexity.joint X T) U Δ₂) :
    LimitedReuse X (Complexity.joint T U) (Δ₁+Δ₂) := by
  intro L y F G run
  have regroup : Size X (Complexity.joint T (Complexity.joint U y)) G F := by
    obtain ⟨C,c,f,p,ok⟩ := run
    let pick : J ⊕ (K ⊕ L) → (J ⊕ K) ⊕ L :=
      Sum.elim (Sum.inl ∘ Sum.inl) (Sum.elim (Sum.inl ∘ Sum.inr) Sum.inr)
    refine ⟨C,c,f,p ∘ pick,?_⟩
    intro w hw
    apply (congrArg (· ∘ pick) (ok w hw)).trans
    funext i
    rcases i with j|(k|l) <;> rfl
  obtain ⟨s,t,st,start,rest⟩ := first regroup
  obtain ⟨v,u,vu,finish,B,sz,feed,out,good⟩ := next rest
  let route : (I ⊕ J) ⊕ K → I ⊕ (J ⊕ K) :=
    Sum.elim (Sum.elim Sum.inl (Sum.inr ∘ Sum.inl)) (Sum.inr ∘ Sum.inr)
  refine ⟨s+v,u,by omega,follow start finish,B,sz,route ∘ feed,out,?_⟩
  intro w hw
  have same : Complexity.joint X (Complexity.joint T U) w ∘ route =
      Complexity.joint (Complexity.joint X T) U w := by
    funext i
    rcases i with (i|j)|k <;> rfl
  change B.evaluate BitOp.eval ((Complexity.joint X (Complexity.joint T U) w ∘ route) ∘ feed)
    ∘ out = _
  rw [same,good w hw]

variable {ws : List W} {num den : Nat}

/-- A source needed even with T supplied cannot coincide with a
    source counted for T. This remains true under arbitrary overlap
    of inputs, outputs and intermediate computations. -/
theorem SourceBound.compose (first : SourceBound ws X T a num den)
    (next : SourceBound ws (Complexity.joint X T) U b num den) :
    SourceBound ws X (Complexity.joint T U) (a+b) num den := by
  intro F C f p ok small
  apply Nat.le_of_not_gt
  intro large
  let left := p ∘ Sum.inl
  let right := p ∘ Sum.inr
  have lower := first.actual (C := C) (feed := f) (E := F) (pin := left)
    (fun w hw => congrArg (· ∘ Sum.inl) (ok w hw)) large
  let old := used C left
  let keep (i : C.Gate) := decide (i ∉ old)
  let D := cut C keep
  have src (i : C.Gate) (hi : i ∈ old) : ∃ j, left j = i :=
    of_decide_eq_true (List.mem_filter.mp hi).2
  let read (i : C.Gate) : I ⊕ J :=
    if hi : i ∈ old then .inr (src i hi).choose else .inl (f i)
  have same (w) (hw : F w) : trace D read (Complexity.joint X T) w = trace C f X w := by
    apply cut_eval C keep (trace C f X w) (C.evaluate_correct _ _) _
    intro i raw
    change Complexity.joint X T w (read i) = _
    by_cases hi : i ∈ old
    · simp only [read,dite_eq_left hi]
      have eq := congrFun (ok w hw) (.inl (src i hi).choose)
      change trace C f X w (left (src i hi).choose) = T w (src i hi).choose at eq
      rw [(src i hi).choose_spec] at eq
      exact eq.symm
    · have gate : C.computed i = false := by
        cases e : C.gate i <;> simp [CircuitDescription.computed,keep,hi,e] at raw ⊢
      simp only [read,dite_eq_right hi]
      exact (C.evaluate_input BitOp.eval (X w ∘ f) i gate).symm
  have later := next.actual (C := D) (feed := read) (E := F) (pin := right)
    (fun w hw => by rw [same w hw]; exact congrArg (· ∘ Sum.inr) (ok w hw)) large
  have once : C.computedGates.Nodup := (List.nodup_finRange _).filter _
  have early : old ⊆ used C p := by
    intro i hi
    obtain ⟨j,hj⟩ := src i hi
    exact List.mem_filter.mpr ⟨(List.mem_filter.mp hi).1,decide_eq_true ⟨.inl j,hj⟩⟩
  have apart : used D right ⊆ (used C p).filter keep := by
    intro i hi
    obtain ⟨mem,pin⟩ := List.mem_filter.mp hi
    change i ∈ (cut C keep).computedGates at mem
    rw [cut_gates] at mem
    obtain ⟨paid,fresh⟩ := List.mem_filter.mp mem
    obtain ⟨j,eq⟩ := of_decide_eq_true pin
    exact List.mem_filter.mpr ⟨List.mem_filter.mpr
      ⟨paid,decide_eq_true ⟨.inr j,eq⟩⟩,fresh⟩
  have unique : (used D right).Nodup := ((List.nodup_finRange _).filter _).filter _
  have upper := unique.length_le_of_subset apart
  have room : ((used C p).filter keep).length + old.length ≤ (used C p).length :=
    cut_size _ _ (once.filter _) (once.filter _) early
  change a ≤ old.length at lower
  omega

/-- Add the first source count to the conditional cost of the second
    answer. No split or source count for the second answer is needed. -/
theorem SourceBound.and_hardness [Nonempty I] (first : SourceBound ws X T a num den)
    (next : SizeLowerBound ws (Complexity.joint X T) U b num den) :
    SizeLowerBound ws X (Complexity.joint T U) (a+b) num den := by
  intro F G run small
  apply Nat.le_of_not_gt
  intro large
  have le : a ≤ G := by
    obtain ⟨C,size,f,p,ok⟩ := run
    exact first.hardness.lower large
      ⟨C,size,f,p ∘ Sum.inl,fun w hw => congrArg (· ∘ Sum.inl) (ok w hw)⟩
  have last := next.lower large (first.residual (B := G-a) run large (by omega))
  omega

end Verity.Transfer
