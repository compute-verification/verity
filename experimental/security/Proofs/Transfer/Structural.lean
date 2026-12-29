module

public import security.Proofs.Transfer.Simplicity
public import security.Proofs.Transfer.Projection

/-! Two transfers for NAND circuits. The same tests that imply the gate
lower bound also constrain how the prover could have used those gates.
Neither proof requires a bound on LimitedReuse. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Transfer.Parents
open Verity Program InputComplexity

variable {W I J A D : Type} {C : CircuitDescription BitOp}
  {ws : List W} {xs : List A} {X : W → I → Bool} {T : W → J → Bool}
  {task : W → A} {data : A → D → Bool} {E : W → Prop} {feed : C.Gate → I}
  {b : Cost} {α den g K q s : Nat}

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

theorem attach_nd {js : List J} (nd : js.Nodup) : js.attach.Nodup := by
  apply List.Pairwise.of_map (S := (· ≠ ·)) Subtype.val (fun _ _ ne eq => ne (congrArg _ eq))
  change js.attach.unattach.Nodup
  rwa [List.unattach_attach]

/-- Tests on a subset of draws and outputs already give a lower bound
    for every implementation of the full vector on the larger family. -/
theorem hardness_of_subsets {L : Nat}
    (tests : ∀ E, α * ws.length < den * hits ws E →
      ∃ (js : List J) (F : W → Prop), js.Nodup ∧ L ≤ 2*js.length ∧
        (∀ w, F w → E w) ∧ Tests X (fun w (j : {j // j ∈ js}) => T w j.val) F) :
    ComputationalHardness ws X T L α den := by
  rintro E n ⟨C,sz,feed,pin,ok⟩ small
  apply Nat.le_of_not_lt
  intro large
  obtain ⟨js,F,nd,len,sub,probe⟩ := tests E large
  let pick (j : {j // j ∈ js}) := pin j.val
  obtain ⟨a⟩ := allocate (C := C) (feed := feed) (pin := pick) probe
    (fun w hw => funext fun j => congrFun (ok w (sub w hw)) j.val)
  have lower := (a.count js.attach (attach_nd nd)).1
  rw [List.length_attach] at lower
  omega

/-- At the minimum size the checked outputs and their complements,
    together with the inputs, suffice to reproduce the actual trace. -/
theorem Tests.transfer (tests : Tests X T E)
    (agree : Matches E (trace C feed X) T (fun _ => True) (fun _ => True))
    (js : List J) (nd : js.Nodup) (cap : C.computedGates.length ≤ 2*js.length)
    (simple : InformationalSimplicity ws task xs data b (fun _ => True) (both X T)) :
    InformationalSimplicity ws task xs data b E (trace C feed X) := by
  obtain ⟨pin,ok⟩ := pins (C := C) (feed := feed) (X := X) agree
  obtain ⟨a⟩ := allocate (C := C) (feed := feed) (pin := pin) tests ok
  apply simple.map
  intro draw available
  obtain ⟨u,v,work,bits,low⟩ := available.everywhere
  obtain ⟨τ,cheap,eq⟩ := a.reproduce js nd cap ok draw low
  exact ⟨τ,⟨u,v,work,bits,cheap⟩,eq⟩

/-- Probe a subset F to locate the required gates. Reproduce the selected
    wires on the entire family E, including draws outside F. -/
theorem Probes.transfer [Nonempty I] {F : W → Prop} (tests : Probes X T F)
    (sub : ∀ w, F w → E w)
    (agree : Matches E (trace C feed X) T (fun _ => True) (fun _ => True))
    (js : List J) (nd : js.Nodup) (all : ∀ j, j ∈ js)
    (cap : C.computedGates.length ≤ 2*js.length+s)
    (simple : InformationalSimplicity ws task xs data ⟨b.cLoc,b.kLoc,g,K⟩
      (fun _ => True) (Complexity.joint X T))
    (hc : 1 ≤ b.cLoc) (hk : 2 ≤ b.kLoc)
    (work : g+(4*s+q) ≤ b.cTot) (bits : K+2*(4*s+q) ≤ b.kTot)
    (read : Fin q → C.Gate) :
    InformationalSimplicity ws task xs data b E (fun w => trace C feed X w ∘ read) := by
  obtain ⟨pin,ok⟩ := pins (C := C) (feed := feed) (X := X) agree
  have probe := fun w h => ok w (sub w h)
  obtain ⟨a⟩ := allocate (C := C) (feed := feed) (pin := pin) tests.toTests probe
  apply simple.map
  intro draw available
  obtain ⟨u,v,wu,kv,low⟩ := available.everywhere
  change u ≤ g at wu
  change v ≤ K at kv
  obtain ⟨answer,r,sz,cost,eq⟩ := a.private_output tests probe js nd all cap hc hk
    read draw (E ∘ draw) low (fun _ => ok _)
  exact ⟨answer,⟨_,_,by omega,by omega,cost⟩,eq⟩

/-- Restrict the checked coordinates as well as the draws. Each omitted
    product counts as two more spare gates in the structural estimate. -/
theorem Probes.subset_transfer [Nonempty I] {F : W → Prop} {js : List J}
    (tests : Probes X (fun w (j : {j // j ∈ js}) => T w j.val) F)
    (sub : ∀ w, F w → E w) (nd : js.Nodup)
    (agree : Matches E (trace C feed X) T (fun _ => True) (fun j => j ∈ js))
    (cap : C.computedGates.length ≤ 2*js.length+s)
    (simple : InformationalSimplicity ws task xs data ⟨b.cLoc,b.kLoc,g,K⟩
      (fun _ => True) (Complexity.joint X T))
    (hc : 1 ≤ b.cLoc) (hk : 2 ≤ b.kLoc)
    (work : g+(4*s+q) ≤ b.cTot) (bits : K+2*(4*s+q) ≤ b.kTot)
    (read : Fin q → C.Gate) :
    InformationalSimplicity ws task xs data b E (fun w => trace C feed X w ∘ read) := by
  let pick : I ⊕ {j // j ∈ js} → I ⊕ J := Sum.map id Subtype.val
  have cheap := simple.select pick
  have eq : (fun w => Complexity.joint X T w ∘ pick) =
      Complexity.joint X (fun w (j : {j // j ∈ js}) => T w j.val) := by
    funext w i
    cases i <;> rfl
  rw [eq] at cheap
  exact tests.transfer (C := C) (feed := feed) (s := s) sub (fun j _ => agree j.val j.property)
    js.attach (attach_nd nd) (List.mem_attach js) (by simpa using cap) cheap hc hk work bits read

end Verity.Transfer.Parents
