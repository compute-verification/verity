import security.Proofs.Transfer.Bound

/-! Limited reuse is one way to obtain a cheap private answer. -/
set_option autoImplicit false
namespace Verity.Transfer
open Verity Program InputComplexity Classical
variable {W H Z I J A D Y : Type} {C : CircuitDescription BitOp}
  {ws : List W} {hs : List H} {xs : List A} {X : W → I → Bool} {T : W → J → Bool}
  {task : W → A} {data : A → D → Bool} {Q : A → (Y → Bool) → Prop}
  {g K L h B num den err scale : Nat} {b : Cost}

theorem matched {feed : C.Gate → I} {E : W → Prop}
    (matches' : Matches E (fun w => C.evaluate BitOp.eval (X w ∘ feed)) T
      (fun _ => True) (fun _ => True))
    (hard : ComputationalHardness ws X T L num den)
    (simple : InformationalSimplicity ws X T task xs data b.cLoc b.kLoc g K)
    (reuse : LimitedReuse X T h)
    (room : C.computedGates.length+h ≤ L+B)
    (hc : 1 ≤ b.cLoc) (hk : 2 ≤ b.kLoc) (work : g+B ≤ b.cTot) (bits : K+2*B ≤ b.kTot)
    (ban : Task.Hard xs (Within data · b) Q num den) (read : Y → C.Gate) :
    den * hits ws (fun w => E w ∧ Q (task w) (C.evaluate BitOp.eval (X w ∘ feed) ∘ read))
      ≤ num * ws.length := by
  have same : max num num = num := by omega
  rw [← same]
  refine on_matches (E := E) (out := fun w => C.evaluate BitOp.eval (X w ∘ feed) ∘ read)
    hard simple ban ?_
  intro _ floor draw low
  obtain ⟨a,r,price,first,R,size,f,o,eq⟩ := reuse C feed E matches'
  have lower := floor a first
  let U := Complexity.joint X T ∘ draw
  let V := fun x => R.evaluate BitOp.eval (U x ∘ f) ∘ (o ∘ read)
  have run : U ⟶[BitOp.eval,fun _ => True,B] V := ⟨R,by omega,f,o ∘ read,fun _ _ => rfl⟩
  exact ⟨V,⟨_,_,work,bits,low.seq (Low.of_gates hc hk run)⟩,
    fun x hx => congrArg (· ∘ read) (eq _ hx)⟩

theorem by_limited_reuse {accept : W → H → Prop} {view : W → H → Z} {E : Z → W → Prop}
    (feed : Z → C.Gate → I) (read : Z → Y → C.Gate)
    (corr : Correspondence (C := C) ws hs accept view E
      (fun z w => C.evaluate BitOp.eval (X w ∘ feed z)) T err scale)
    (hard : ComputationalHardness ws X T L num den)
    (simple : InformationalSimplicity ws X T task xs data b.cLoc b.kLoc g K)
    (reuse : LimitedReuse X T h)
    (room : C.computedGates.length+h ≤ L+B)
    (hc : 1 ≤ b.cLoc) (hk : 2 ≤ b.kLoc) (work : g+B ≤ b.cTot) (bits : K+2*B ≤ b.kTot)
    (ban : Task.Hard xs (Within data · b) Q num den) :
    Task.Joint (pairs ws hs) (fun p => task p.1) (fun p => accept p.1 p.2)
      (fun p => let z := view p.1 p.2
                C.evaluate BitOp.eval (X p.1 ∘ feed z) ∘ read z)
      Q (num*scale + err*den) (den*scale) := by
  exact corr.joint (num := num) (task := task) (Q := Q) read
    (fun z m => matched (feed := feed z) m hard simple reuse room hc hk work bits ban (read z))

end Verity.Transfer
