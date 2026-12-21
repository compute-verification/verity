import verity.circuits.Evaluation
import security.Proofs.Accounting.Compute.Block
import verity.protocols.policy.Inference
import security.Proofs.Protocols.Registration

set_option autoImplicit false
namespace Verity.Accounting
variable {Op : Nat → Type} {W J : Type} {n c k r : Nat}

/-- One fixed registration. The same advice chooses the gate references
    and the positions to read. Repeated reads and new gate numbers cost
    no further choices. The bound counts the entire tuple at once. -/
theorem registered_choices {A I V : Type} {G : A → Type} (θ : I → V)
    {E : W → Prop} {advice : W → A} (budget : possibilities E advice n)
    (ref : ∀ a, G a → Option I) (values : ∀ w, G (advice w) → V)
    (read : ∀ a, J → G a) (named : ∀ a j, (ref a (read a j)).isSome)
    (ok : ∀ w, E w → Security.Registered θ (ref (advice w)) (values w)) :
    possibilities E (fun w j => values w (read (advice w) j)) n := by
  apply budget.map (fun a j => θ ((ref a (read a j)).get (named a j)))
  exact fun w hw => funext fun j => ok w hw _ _ (Option.some_get (named _ j)).symm

/-- Any fixed selection of operations in D is determined jointly by the
    registered inputs and at most k external bits per block. Their values
    can be arbitrarily correlated. This says nothing about C on its own. -/
theorem declared (D : CircuitDescription Op) (eval : ∀ {i}, Op i → Bits i → Bool)
    (E : W → Prop) (x : W → D.Trace) (reg : D.Gate → Bool) (blockOf : D.Gate → Fin n)
    (ok : D.policy reg blockOf c k = true)
    (prior : possibilities E (fun w => fun i : {g // D.computed g = false ∧ reg g = true} =>
      x w i.val) (2^r))
    (choose : J → D.Gate) (ops : ∀ i, D.computed (choose i) = true) :
    possibilities E (fun w => D.evaluate eval (x w) ∘ choose) (2^(r+k*n)) := by
  let sources := D.chargedSources reg blockOf
  let τ := fun w => D.evaluate eval (x w)
  let record := fun w j => (sources j).map (τ w)
  have bound : possibilities E record ((2^k)^n) := by
    apply patterns
    intro j
    have size : (sources j).length ≤ k := ((D.policy_iff ..).mp ok j).2
    have cap := bits E (fun w => τ w ∘ (sources j).get)
    have step : possibilities E (fun w => record w j) (2^(sources j).length) := by
      apply cap.map List.ofFn
      intro w _
      have same : List.ofFn (sources j).get = sources j := List.ofFn_getElem
      simp only [record,← List.map_ofFn,same]
    obtain ⟨values,len,mem⟩ := step
    exact ⟨values,Nat.le_trans len (Nat.pow_le_pow_right (by decide) size),mem⟩
  rw [Nat.pow_add,Nat.pow_mul]
  apply (prior.pair bound).determines
  intro u v hu hv eq
  funext i
  let inside := fun g => D.computed g = true
  let key := fun w => ((fun i : {g // D.computed g = false ∧ reg g = true} =>
    x w i.val),record w)
  have covered (g) (cross : D.enters inside g) :
      key ⟶[∞,0] (fun w => τ w g) := by
    rcases cross with ⟨yes,no⟩ | ⟨out,t,ht,source⟩
    · exact absurd yes (by simp [inside,no])
    have input : D.computed g = false := Bool.eq_false_iff.mpr out
    intro a b same
    obtain ⟨pinned,external⟩ := Prod.mk.inj same
    cases e : reg g with
    | true =>
      change D.evaluate eval (x a) g = D.evaluate eval (x b) g
      rw [D.evaluate_input eval _ _ input,D.evaluate_input eval _ _ input]
      exact congrFun pinned ⟨g,input,e⟩
    | false =>
      have mem : g ∈ sources (blockOf t) :=
        (D.mem_chargedSources ..).mpr ⟨⟨t,⟨ht,rfl⟩,source⟩,by simp [input,e]⟩
      exact List.map_inj_left.mp (congrFun external (blockOf t)) _ mem
  exact D.cut eval inside x key covered (choose i) (ops i) eq

/-- Advice selects the declaration, its grouping, registered references and
    the operations being read. Count that choice only once. The bound is on
    the correct evaluation, so using it for claims needs their correctness. -/
theorem declared_by_advice {A I : Type} {E : W → Prop} {advice : W → A}
    (budget : possibilities E advice (2^r)) (θ : I → Bool)
    (D : A → CircuitDescription Op) (eval : ∀ {i}, Op i → Bits i → Bool)
    (x : ∀ a, W → (D a).Trace) (ref : ∀ a, (D a).Gate → Option I)
    (blockOf : ∀ a, (D a).Gate → Fin n) (choose : ∀ a, J → (D a).Gate)
    (pinned : ∀ w, E w → Security.Registered θ (ref (advice w)) (x (advice w) w))
    (policy : ∀ w, E w → let a := advice w
      (D a).policy (fun g => (ref a g).isSome) (blockOf a) c k = true)
    (ops : ∀ w, E w → ∀ i, (D (advice w)).computed (choose (advice w) i) = true) :
    possibilities E (fun w => let a := advice w
      (D a).evaluate eval (x a w) ∘ choose a) (2^(r+k*n)) := by
  rw [Nat.pow_add]
  apply budget.by_choice
  intro a ⟨u,hu,ha⟩
  have ok := policy u hu
  have computed := ops u hu
  rw [ha] at ok computed
  let F := fun w => E w ∧ advice w = a
  let Input := {g // (D a).computed g = false ∧ (ref a g).isSome = true}
  have prior : possibilities F (fun w (g : Input) => x a w g.val) (2^0) := by
    refine ⟨[fun g => θ ((ref a g.val).get g.property.2)],by simp,?_⟩
    intro w hw
    have pin : Security.Registered θ (ref a) (x a w) := hw.2 ▸ pinned w hw.1
    exact List.mem_singleton.mpr (funext fun g => pin _ _ (Option.some_get g.property.2).symm)
  have localBound := declared (D a) eval F (x a) _ _ ok prior (choose a) computed
  rw [Nat.zero_add] at localBound
  exact localBound.map id (fun w hw => by dsimp; rw [hw.2])

open PoUW
variable {Op : Nat → Type} {C : CircuitDescription Op} {L : Type} {E : W → Prop}
    (p : Placement C L) (devices : L → Prop) (ticks : Std.Rco Nat)
    (eval : ∀ {i}, Op i → Bits i → Bool) (x : W → C.Trace)
    (D : CircuitDescription Op) (provided : W → D.Trace)
    (reg : D.Gate → Bool) (blockOf : D.Gate → Fin n)
    (ok : D.policy reg blockOf c k = true)
    (prior : possibilities E (fun w => fun i : {g // D.computed g = false ∧ reg g = true} =>
      provided w i.val) (2^r))
    (credit : List D.Gate) (ops : ∀ i ∈ credit, D.computed i = true)
    (supply : Matches E (fun w => C.evaluate eval (x w)) (fun w => D.evaluate eval (provided w))
      (p.block devices ticks) (· ∈ credit))
    (different : DistinctOn E (fun w => D.evaluate eval (provided w)) credit)

include ok prior ops supply different in
/-- A cut through the actual operations. The credited values may carry
    useful information. Their collective capacity follows from D. -/
theorem matched_bound :
    possibilities E (fun w => C.values (p.block devices ticks) (C.evaluate eval (x w)))
      (2^(C.work (p.block devices ticks) (fun _ => 1) - credit.length + (r+k*n))) := by
  have cap := declared D eval E provided reg blockOf ok prior
    (fun i : {g // g ∈ credit} => i.val) (fun i => ops i.val i.property)
  exact computed_capacity C (p.block devices ticks) (fun _ h => h.1) eval x E (fun w => D.evaluate eval (provided w)) credit
    supply different cap

end Verity.Accounting
