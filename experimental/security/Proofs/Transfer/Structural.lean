import security.Proofs.Transfer.Bound
import security.Proofs.Transfer.Projection

/-! Two transfers for NAND circuits. The same tests that imply the gate
lower bound also constrain how the prover could have used those gates.
Neither proof requires a bound on LimitedReuse. -/
set_option autoImplicit false
namespace Verity.Transfer.Parents
open Verity Program InputComplexity

variable {W H Z I J A D Y : Type} {C : CircuitDescription BitOp}
  {ws : List W} {hs : List H} {xs : List A} {X : W → I → Bool} {T : W → J → Bool}
  {task : W → A} {data : A → D → Bool} {accept : W → H → Prop}
  {view : W → H → Z} {E : Z → W → Prop} {b : Cost}
  {α δ den err scale g K q s : Nat}

/-- On every sufficiently large set we need one output gate and one
distinct parent per coordinate, even if other gates can be shared. -/
theorem hardness_of_tests (js : List J) (nd : js.Nodup)
    (tests : ∀ F, α * ws.length < den * hits ws F → Tests X T F) :
    ComputationalHardness ws X T (2*js.length) α den := by
  rintro F n ⟨R,size,feed,pin,ok⟩ lt
  apply Nat.le_of_not_lt
  intro large
  obtain ⟨a⟩ := allocate (C := R) (feed := feed) (pin := pin) (tests F large) ok
  have lower := (a.count js nd).1
  omega

/-- At the minimum size every computed wire is a target or its complement.
The comparison implementation must have both available within budget. -/
theorem by_exact_replay {Q : A → (Y → Bool) → Prop}
    (feed : Z → C.Gate → I) (read : Z → Y → C.Gate)
    (corr : Correspondence (C := C) ws hs accept view E
      (fun z => trace C (feed z) X) T err scale)
    (js : List J) (nd : js.Nodup)
    (tests : ∀ F, α * ws.length < den * hits ws F → Tests X T F)
    (simple : InformationalSimplicity ws X (fun w => Sum.elim (T w) (fun j => !T w j))
      task xs data b.cLoc b.kLoc b.cTot b.kTot)
    (cap : C.computedGates.length ≤ 2*js.length)
    (hard : Task.Hard xs (Within data · b) Q δ den) :
    Task.Joint (pairs ws hs) (fun p => task p.1) (fun p => accept p.1 p.2)
      (fun p => let z := view p.1 p.2
                trace C (feed z) X p.1 ∘ read z)
      Q (max α δ * scale + err * den) (den*scale) := by
  apply corr.joint (task := task) (Q := Q) (num := max α δ) read
  intro z m
  refine on_matches (E := E z) (out := fun w => trace C (feed z) X w ∘ read z)
    (hardness_of_tests js nd tests) simple hard ?_
  intro large _ draw low
  obtain ⟨pin,ok⟩ := pins (C := C) (feed := feed z) (X := X) m
  obtain ⟨a⟩ := allocate (C := C) (feed := feed z) (pin := pin) (tests _ large) ok
  obtain ⟨τ,cheap,eq⟩ := a.reproduce js nd cap ok draw low
  exact ⟨_,⟨_,_,Nat.le_refl _,Nat.le_refl _,cheap.select (read z)⟩,
    fun x hx => congrArg (· ∘ read z) (eq x hx)⟩

/-- With s additional gates we can reproduce q private output bits using
at most 4s+q additional gates. Only the targets need to be supplied. -/
theorem by_projection [Nonempty I] {Q : A → (Fin q → Bool) → Prop}
    (feed : Z → C.Gate → I) (read : Z → Fin q → C.Gate)
    (corr : Correspondence (C := C) ws hs accept view E
      (fun z => trace C (feed z) X) T err scale)
    (js : List J) (nd : js.Nodup) (all : ∀ j, j ∈ js)
    (tests : ∀ F, α * ws.length < den * hits ws F → Probes X T F)
    (simple : InformationalSimplicity ws X T task xs data b.cLoc b.kLoc g K)
    (cap : C.computedGates.length ≤ 2*js.length+s)
    (hc : 1 ≤ b.cLoc) (hk : 2 ≤ b.kLoc)
    (work : g+(4*s+q) ≤ b.cTot) (bits : K+2*(4*s+q) ≤ b.kTot)
    (hard : Task.Hard xs (Within data · b) Q δ den) :
    Task.Joint (pairs ws hs) (fun p => task p.1) (fun p => accept p.1 p.2)
      (fun p => let z := view p.1 p.2
                trace C (feed z) X p.1 ∘ read z)
      Q (max α δ * scale + err * den) (den*scale) := by
  apply corr.joint (task := task) (Q := Q) (num := max α δ) read
  refine fun z m => on_matches (E := E z) (out := fun w => trace C (feed z) X w ∘ read z)
    (hardness_of_tests js nd (fun F h => (tests F h).toTests)) simple hard ?_
  intro large _ draw low
  obtain ⟨pin,ok⟩ := pins (C := C) (feed := feed z) (X := X) m
  obtain ⟨a⟩ := allocate (C := C) (feed := feed z) (pin := pin) (tests _ large).toTests ok
  obtain ⟨answer,r,sz,cost,eq⟩ := a.private_output (tests _ large) ok js nd all cap hc hk
    (read z) draw (E z ∘ draw) low (fun _ => ok _)
  exact ⟨answer,⟨_,_,by omega,by omega,cost⟩,eq⟩

end Verity.Transfer.Parents
