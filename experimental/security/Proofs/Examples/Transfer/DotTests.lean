module

public import security.Proofs.Transfer.Checkpoints

/-! Two binary products followed by an XOR. Four checkpoints and the
    final bit force six NANDs per cell even if the implementation shares
    gates. Every probe asks about at most four cells. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Transfer.DotCheckpoints
open Verity Program Parents Classical

def slot (a b : Bool) (r : Fin 4) : Bool :=
  let p := !a
  let q := !b
  let h := !(p && q)
  if r = 0 then p else if r = 1 then q else if r = 2 then h else !(p && h)

variable {W I J : Type} (X : W → I → Bool) (u : W → J → Bool → Bool) {E : W → Prop}

def first (w : W) (i : J × Fin 4) := slot (u w i.1 false) (u w i.1 true) i.2
def last (w : W) (i : J) := u w i false ^^ u w i true
def pulse (i : J) (w : W) := u w i false = true ∧ u w i true = false

/-- Set the two terms at i while zeroing at most three other cells. -/
def Isolates (E : W → Prop) :=
  ∀ (i : J) (l : List J), l.length ≤ 3 → ∀ a b : Bool, ∃ w, E w ∧
    u w i false = a ∧ u w i true = b ∧
    ∀ j ∈ l, j ≠ i → ∀ k, u w j k = false

/-- Zero the terms at two cells while preserving a single input bit. -/
def Clears (E : W → Prop) :=
  ∀ i j k w, E w → ∃ z, E z ∧ X z k = X w k ∧
    (∀ b, u z i b = false) ∧ (∀ b, u z j b = false)

private theorem active : ∀ r : Fin 4, ∃ a b, slot a b r ≠ slot false false r := by decide

variable (set : Isolates u E) (clear : Clears X u E)
include set

theorem distinct_first (i j : J × Fin 4) (ne : i ≠ j) :
    ∃ w, E w ∧ first u w i ≠ first u w j := by
  obtain ⟨s,r⟩ := i
  obtain ⟨t,k⟩ := j
  by_cases e : t = s
  · subst t
    have dif : ∀ r k : Fin 4, r ≠ k → ∃ a b, slot a b r ≠ slot a b k := by decide
    obtain ⟨a,b,h⟩ := dif r k (fun eq => ne (by rw [eq]))
    obtain ⟨w,hw,ha,hb,_⟩ := set s [] (by simp) a b
    exact ⟨w,hw,by simpa [first,ha,hb] using h⟩
  · obtain ⟨a,b,h⟩ := active r
    by_cases same : slot false false r = slot false false k
    · rw [same] at h
      obtain ⟨w,hw,ha,hb,off⟩ := set s [t] (by simp) a b
      exact ⟨w,hw,by simpa [first,ha,hb,off t (by simp) e] using h⟩
    · obtain ⟨w,hw,ha,hb,off⟩ := set s [t] (by simp) false false
      exact ⟨w,hw,by simpa [first,ha,hb,off t (by simp) e] using same⟩

/-- Without per-output pulses the raw-input test fails. The value
    before the final NAND can itself force a high output. -/
theorem unrestricted_fails (i : J) :
    ¬ Tests (Complexity.joint X (first u)) (last u) E := by
  intro test
  obtain ⟨w,hw,a,b,_⟩ := set i [] (by simp) false true
  obtain ⟨z,_,zero,low⟩ := test.raw i (.inr (i,3))
    ⟨w,hw,trivial,by simp [first,Complexity.joint,a,b,slot]⟩
  have impossible : ∀ x y : Bool, slot x y 3 = false → (x ^^ y) ≠ false := by decide
  exact impossible (u z i false) (u z i true) zero low

include clear

theorem fresh_first (i : J × Fin 4) (k : I) :
    ∃ w, E w ∧ first u w i ≠ X w k := by
  obtain ⟨s,r⟩ := i
  obtain ⟨a,b,h⟩ := active r
  obtain ⟨w,hw,ha,hb,_⟩ := set s [] (by simp) a b
  by_cases eq : first u w (s,r) = X w k
  · obtain ⟨z,hz,keep,off,_⟩ := clear s s k w hw
    exact ⟨z,hz,by simpa [first,keep,← eq,off,ha,hb] using Ne.symm h⟩
  · exact ⟨w,hw,eq⟩

/-- The first XOR arm can vanish only on the high pattern (false,true).
    Choose (true,false) to test the last NAND instead. Each cell can
    use different draws. -/
theorem local_probes :
    Probes (Complexity.joint X (first u)) (last u) E (pulse u) := by
  have light (i j k l : J) : ∃ w, E w ∧ pulse u i w ∧ last u w i = true ∧
      (j = i ∨ last u w j = false) ∧ (k = i ∨ last u w k = false) ∧
      (l = i ∨ last u w l = false) := by
    obtain ⟨w,hw,a,b,off⟩ := set i [j,k,l] (by simp) true false
    have aux (v) (hv : v ∈ [j,k,l]) : v = i ∨ last u w v = false :=
      or_iff_not_imp_left.mpr (fun ne => by simp [last,off v hv ne])
    exact ⟨w,hw,⟨a,b⟩,by simp [last,a,b],aux j (by simp),aux k (by simp),aux l (by simp)⟩
  have dark (i j k : J) : ∃ w, E w ∧ last u w i = false ∧
      last u w j = false ∧ last u w k = false := by
    obtain ⟨w,hw,a,b,off⟩ := set i [j,k] (by simp) false false
    have aux (v) (hv : v ∈ [j,k]) : last u w v = false := by
      by_cases e : v = i
      · simp [last,e,a,b]
      · simp [last,off v hv e]
    exact ⟨w,hw,by simp [last,a,b],aux j (by simp),aux k (by simp)⟩
  let bank := Complexity.joint X (first u)
  have high (i j : J) (k : I ⊕ J × Fin 4) (live : ∃ w, E w ∧ bank w k = true) :
      ∃ w, E w ∧ last u w i = false ∧ last u w j = false ∧ bank w k = true := by
    rcases k with k|⟨p,r⟩
    · obtain ⟨w,hw,one⟩ := live
      obtain ⟨z,hz,keep,a,b⟩ := clear i j k w hw
      exact ⟨z,hz,by simp [last,a],by simp [last,b],keep.trans one⟩
    · have diag : ∀ r : Fin 4, ∃ a, slot a a r = true := by decide
      obtain ⟨a,h⟩ := diag r
      obtain ⟨w,hw,h₁,h₂,off⟩ := set p [i,j] (by simp) a a
      have aux (v) (hv : v ∈ [i,j]) : last u w v = false := by
        by_cases e : v = p
        · simp [last,e,h₁,h₂]
        · simp [last,off v hv e]
      exact ⟨w,hw,aux i (by simp),aux j (by simp),by simpa [bank,Complexity.joint,first,h₁,h₂] using h⟩
  refine ⟨⟨?_,?_,?_,?_⟩,dark,light,high⟩
  · intro i k
    obtain ⟨w,hw,_,on,_⟩ := light i i i i
    by_cases eq : last u w i = bank w k
    · obtain ⟨z,hz,h,_,h'⟩ := high i i k ⟨w,hw,eq.symm.trans on⟩
      exact ⟨z,hz,by rw [h]; exact Bool.false_ne_true ∘ (·.trans h')⟩
    · exact ⟨w,hw,eq⟩
  · intro i j
    obtain ⟨w,hw,hi,hj,_⟩ := dark i j i
    exact ⟨w,hw,hi,hj⟩
  · intro i j k
    obtain ⟨w,hw,p,hi,hj,hk,_⟩ := light i j k i
    exact ⟨w,hw,p,hi,hj,hk⟩
  · rintro i (k|⟨p,r⟩) ⟨w,hw,on,zero⟩
    · obtain ⟨z,hz,keep,a,_⟩ := clear i i k w hw
      exact ⟨z,hz,keep.trans zero,by simp [last,a]⟩
    · change slot (u w p false) (u w p true) r = false at zero
      by_cases e : p = i
      · subst p
        rw [on.1,on.2] at zero
        have diag : ∀ r : Fin 4, slot true false r = false → ∃ a, slot a a r = false := by decide
        obtain ⟨a,h⟩ := diag r zero
        obtain ⟨z,hz,h₁,h₂,_⟩ := set i [] (by simp) a a
        exact ⟨z,hz,by simpa [Complexity.joint,first,h₁,h₂] using h,by simp [last,h₁,h₂]⟩
      · obtain ⟨z,hz,a,b,off⟩ := set p [i] (by simp) (u w p false) (u w p true)
        exact ⟨z,hz,by simpa [Complexity.joint,first,a,b] using zero,by simp [last,off i (by simp) (Ne.symm e)]⟩

/-- On any larger matching family, replay arbitrary selected wires.
    The omitted XOR arm need never have been sent to the verifier. -/
theorem six_gates [Nonempty I] {C : CircuitDescription BitOp}
    {M : W → Prop} (sub : ∀ w, E w → M w)
    (feed : C.Gate → I) (front : J × Fin 4 → C.Gate) (out : J → C.Gate)
    (ok : ∀ w, M w → trace C feed X w ∘ front = first u w)
    (endpoints : ∀ w, M w → trace C feed X w ∘ out = last u w)
    (js : List J) (nd : js.Nodup) (all : ∀ j, j ∈ js)
    : 6*js.length ≤ C.computedGates.length ∧
    ∀ {A D : Type} {c k g K s q : Nat}, C.computedGates.length ≤ 6*js.length+s →
    1 ≤ c → 2 ≤ k → ∀ (read : Fin q → C.Gate) (draw : A → W)
    (good : A → Prop) {data : A → D → Bool}, (∀ x, good x → M (draw x)) →
    Low c k data (Complexity.joint (Complexity.joint X (first u)) (last u) ∘ draw) g K →
    ∃ Y r, r ≤ 4*s+q ∧ Low c k data Y (g+r) (K+2*r) ∧
      ∀ x, good x → Y x = trace C feed X (draw x) ∘ read := by
  let slots := pairs js (List.finRange 4)
  have sz : slots.length+2*js.length = 6*js.length := by
    simp only [slots,pairs_length,List.length_finRange]
    omega
  have result := checkpoints (C := C) feed front out (first u) ok endpoints
    (fun i j ne => (distinct_first u set i j ne).imp (fun _ h => ⟨sub _ h.1,h.2⟩))
    (fun i k => (fresh_first X u set clear i k).imp (fun _ h => ⟨sub _ h.1,h.2⟩))
    sub (local_probes X u set clear) slots (pairs_unique nd (List.nodup_finRange _))
    js nd all
  rw [sz] at result
  exact result

end Verity.Transfer.DotCheckpoints
