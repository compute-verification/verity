module

public import security.Proofs.Transfer.Marginal
public import security.Proofs.Examples.Transfer.NandChain

/-! One private bit can realize the entire marginal saving. Check the
    final bit of a NAND chain and ask for its penultimate bit. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Transfer.NandChain.OneBit
open Verity Program
open FullHash (nand parallel width select)
variable {d b h : Nat}

abbrev Draw (d : Nat) := Bits (d+1) × Bool
abbrev Port (d : Nat) := Fin (d+1) ⊕ Fin 1
def X (w : Draw d) : Port d → Bool := Sum.elim w.1 (fun _ => w.2)
def Y (w : Draw d) : Bits 1 := fun _ => state w.1 d
def T (w : Draw d) : Bits 1 := fun _ => nand (state w.1 d) w.2

private theorem initial : (@X d) ⟶[BitOp.eval,fun _ => True,d] Y := by
  let wire : Input 0 1 d → Port d := Sum.elim (fun _ => .inr 0) (Sum.inl ∘ Prod.snd)
  obtain ⟨C,c,f,p,eq⟩ := exact_cost (fun w => X w ∘ wire)
  exact ⟨C,by simpa using c,wire ∘ f,p,eq⟩

theorem joint : (@X d) ⟶[BitOp.eval,fun _ => True,d+1] Complexity.joint T Y := by
  have step : Complexity.joint (@X d) Y ⟶[BitOp.eval,fun _ => True,1] T := by
    have layer := select (parallel (Complexity.joint (@X d) Y) Sum.inr
      (Sum.inl ∘ Sum.inr)) Sum.inl
    rw [show width (Fin 1) = 1 from List.length_finRange] at layer
    exact layer
  have ans := select (follow initial step) (Sum.swap : Fin 1 ⊕ Fin 1 → _)
  have eq : (fun w : Draw d => Complexity.joint Y T w ∘ Sum.swap) =
      Complexity.joint T Y := by funext w i; cases i <;> rfl
  rwa [eq] at ans

private theorem lower {W I : Type} {A : W → I → Bool} {Z : W → Bits 1}
    (work : A ⟶[BitOp.eval,fun _ => True,b] Z) (js : List I) (nd : js.Nodup)
    (use : ∀ i ∈ js, ∃ w v, Z w 0 ≠ Z v 0 ∧ ∀ j, j ≠ i → A w j = A v j) :
    js.length ≤ b+1 := by
  obtain ⟨C,c,f,p,ok⟩ := work
  obtain ⟨l,len,dep⟩ := cone (C := C) f [p 0]
  have sub : js ⊆ l := by
    intro i mem
    obtain ⟨w,v,ne,agree⟩ := use i mem
    apply Classical.byContradiction
    intro no
    have eq := dep (A w) (A v) (fun j hj => agree j (fun e => no (e ▸ hj))) (p 0) (by simp)
    exact ne (((congrFun (ok w trivial) 0).symm.trans eq).trans (congrFun (ok v trivial) 0))
  have := nd.length_le_of_subset sub
  simp only [List.length_cons,List.length_nil] at len
  omega

private theorem differs (j : Fin (d+1)) :
    state (test j false) d ≠ state (test j true) d :=
  fun eq => Bool.false_ne_true (sensitive _ _ _ eq)

/-- With the final input high, the output needs all earlier inputs.
    Some prefix evaluates to one, so the last input matters too. -/
theorem cost (work : (@X d) ⟶[BitOp.eval,fun _ => True,b] T) : d+1 ≤ b := by
  let js : List (Port d) := .inr 0 :: (List.finRange (d+1)).map Sum.inl
  have nd : js.Nodup := by
    exact List.nodup_cons.mpr ⟨by simp,(List.nodup_finRange _).map _
      (fun _ _ ne eq => ne (Sum.inl.inj eq))⟩
  have use : ∀ i ∈ js, ∃ w v : Draw d, T w 0 ≠ T v 0 ∧
      ∀ j, j ≠ i → X w j = X v j := by
    intro i hi
    rcases List.mem_cons.mp hi with rfl|hi
    · have one : ∃ u : Bits (d+1), state u d = true := by
        have ne := differs (d := d) 0
        cases e : state (test 0 false) d with
        | true => exact ⟨_,e⟩
        | false => exact ⟨test 0 true, Bool.eq_true_of_ne_false (fun h => ne (e.trans h.symm))⟩
      obtain ⟨u,yes⟩ := one
      refine ⟨(u,false),(u,true),by simp [T,nand,yes],?_⟩
      rintro (j|j) ne
      · rfl
      · exact (ne (congrArg Sum.inr (show j = 0 by omega))).elim
    · obtain ⟨j,_,rfl⟩ := List.mem_map.mp hi
      refine ⟨(test j false,true),(test j true,true),?_,?_⟩
      · simpa [T,nand] using differs j
      · rintro (k|k) ne
        · exact stable j _ _ _ (fun e => ne (congrArg Sum.inl e))
        · rfl
  have bound := lower work js nd use
  simpa [js] using bound

/-- With the final input low, T is constant, so providing it cannot
    help with any of the d+1 inputs of the prefix. -/
theorem conditional (work : Complexity.joint (@X d) T ⟶[BitOp.eval,fun _ => True,b] Y) :
    d ≤ b := by
  let pick : Fin (d+1) → Port d ⊕ Fin 1 := Sum.inl ∘ Sum.inl
  have nd : ((List.finRange (d+1)).map pick).Nodup := (List.nodup_finRange (d+1)).map pick
    (fun _ _ ne eq => ne (Sum.inl.inj (Sum.inl.inj eq)))
  have bound := lower work _ nd (by
    intro i hi
    obtain ⟨j,_,rfl⟩ := List.mem_map.mp hi
    refine ⟨(test j false,false),(test j true,false),differs j,?_⟩
    rintro ((k|k)|k) ne
    · exact stable j _ _ _ (fun e => ne (congrArg pick e))
    · rfl
    · simp [Complexity.joint,T,nand])
  simpa using bound

theorem loss : LimitedReuse (@X d) T h ↔ d ≤ h := by
  have work : (@X d) ⟶[BitOp.eval,fun _ => True,d+1] T := select joint Sum.inl
  constructor
  · intro reuse
    obtain ⟨a,b,le,first,second⟩ := reuse.split joint
    have := cost first
    have := conditional second
    omega
  · intro enough
    apply (limited_iff work).mpr
    intro k bits
    have need : k ≠ 0 := by
      rintro rfl
      have := cost ((Complexity.no_message BitOp.eval _).mp bits)
      omega
    obtain ⟨C,c,rest⟩ := work
    exact ⟨C,by omega,rest⟩

end Verity.Transfer.NandChain.OneBit
