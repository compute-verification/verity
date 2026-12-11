module

public import Proofs.Properties.Spec.Accepted
public import Proofs.Properties.Spec.Walk
public import Proofs.Properties.Spec.Weaken

/-!
# A spec on another statement, and with a last round that also holds more

`OnSound`: `S` on another statement under its own id (`Spec.on`) is sound where `S` is, on the statement each gives,
at any error. `TakingSound`: so is `S` taking its parameters and its statement from others under its own id
(`Spec.taking`), at the parameters and the statement its function gives; and where the function refuses, `S` taking from
it is sound for every property at 0 (`TakingRefused`). `AlsoAccepted`: where the last move of `S` with more in its last round (`Spec.also`) accepts, the last
move of `S` accepts, on the same log; so `S.also` is sound at 0 for every property `Accepted` of `S` gives.

`S.on S.id each` is `S` at the statement `each` gives, in its game too (`onSound`); `S.taking S.id each` is `S` at
what `each` gives, where it gives them (`build_taking`), which is `takingSound`. Where `each` refuses, the order is the
verifier's last round, which refuses, so no log is accepted (`not_accepted_refused`): that is `takingRefused`. The verifier's walk of `O.also`
is that of `O` but at the last round, whose check accepts only where `O`'s does (`walk_also`); that is `alsoAccepted`.
-/

@[expose] public section

namespace Core.Spec

open Properties.Spec.Loop

/-- **`S` on another statement under its own id is sound where `S` is**, on the statement `each` gives. -/
def OnSound : Prop :=
  ∀ (S : Spec) {X : Type} (each : X → S.Statement) (pp : S.Params) (x : X) (device : Party → Nat → Capabilities)
    (fuel : Nat) (G : Run → Prop) (δ : ENNReal),
    S.SoundFor pp (each x) device fuel G δ → (S.on S.id each).SoundFor pp x device fuel G δ

/-- **An accepting last move of `S.also extra` is one of `S`**, on the same log. -/
def AlsoAccepted : Prop :=
  ∀ (S : Spec) (extra : S.Params → S.Statement → Held → Flock.V Unit) (pp : S.Params) (x : S.Statement) (log : Log),
    Accepted (S.also extra) pp x log → Accepted S pp x log

theorem onSound : OnSound := fun _ _ _ _ _ _ _ _ _ h => h

/-- **`S` taking its parameters and its statement from others under its own id is sound where `S` is**, at the
parameters and the statement `each` gives. -/
def TakingSound : Prop :=
  ∀ (S : Spec) {P X : Type} (each : P → X → Flock.V (S.Params × S.Statement)) (pp : P) (x : X) (pp' : S.Params)
    (x' : S.Statement) (device : Party → Nat → Capabilities) (fuel : Nat) (G : Run → Prop) (δ : ENNReal),
    each pp x = .ok (pp', x') → S.SoundFor pp' x' device fuel G δ → (S.taking S.id each).SoundFor pp x device fuel G δ

/-- **Where `each` refuses, `S` taking from it is sound for every property at 0.** -/
def TakingRefused : Prop :=
  ∀ (S : Spec) {P X : Type} (id : String) (each : P → X → Flock.V (S.Params × S.Statement)) (pp : P) (x : X)
    (why : String) (device : Party → Nat → Capabilities) (fuel : Nat) (G : Run → Prop),
    each pp x = .error why → (S.taking id each).SoundFor pp x device fuel G 0

theorem build_taking (S : Spec) {P X : Type} (each : P → X → Flock.V (S.Params × S.Statement)) (pp : P) (x : X)
    (pp' : S.Params) (x' : S.Statement) (h : each pp x = .ok (pp', x')) :
    (fun p given => build (S.taking S.id each) pp p x given) = fun p given => build S pp' p x' given := by
  funext p given
  unfold build
  dsimp only [Spec.taking]
  rw [h]

theorem takingSound : TakingSound := by
  intro S P X each pp x pp' x' device fuel G δ h hS
  unfold SoundFor Spec.game Spec.play at hS ⊢
  rw [build_taking S each pp x pp' x' h]
  exact hS

theorem not_accepted_refused (S : Spec) {P X : Type} (id : String) (each : P → X → Flock.V (S.Params × S.Statement))
    (pp : P) (x : X) (why : String) (h : each pp x = .error why) (log : Log) :
    ¬ Accepted (S.taking id each) pp x log := by
  rintro ⟨held, d, place, τ, -, hb⟩
  simp only [build, Spec.taking, h, walk_last, lastMove_verifier] at hb
  split at hb
  · cases hb
  · simp only [Move.output.injEq] at hb
    obtain ⟨-, -, hb⟩ := hb
    split at hb <;> cases hb

theorem takingRefused : TakingRefused := by
  intro S P X id each pp x why device fuel G h
  have h₀ := soundOfAccepted (S.taking id each) pp x (fun _ => False)
    (fun log hA => not_accepted_refused S id each pp x why h _ hA) device fuel
  exact soundForMono (S.taking id each) pp x device fuel _ G 0 0 (fun _ h => False.elim h) le_rfl h₀

/-- Where the verifier's walk of `O.also extra` accepts, its walk of `O` accepts at the same place. -/
theorem walk_also (d : Capabilities) (extra : View Unit → Flock.V Unit) {W : Type} (O : Order W) :
    ∀ (id : String) (parties : List Party) (M : Log) (h : Held) (w : Option Waits) (place : Nat),
      (O.also extra).walk .verifier d id parties () M h w = .output [] place (.ok ()) →
        O.walk .verifier d id parties () M h w = .output [] place (.ok ()) := by
  induction O with
  | round m next ih =>
    intro id parties M h w place hw
    rw [Order.also, walk_round] at hw
    rw [walk_round]
    by_cases hh : m.holds .verifier
    · simp only [hh, Bool.not_true, Bool.false_eq_true, ite_false] at hw ⊢
      rcases w with _ | ⟨wake, senders⟩
      · cases hs : m.step .verifier d id parties () M h with
        | move mv => simp only [hs] at hw ⊢; exact hw
        | on read L H => simp only [hs] at hw ⊢; exact ih read _ _ _ _ _ _ hw
      · exact hw
    · simp only [hh, Bool.not_false, ite_true] at hw ⊢
      exact ih none _ _ _ _ _ _ hw
  | run rid input rparties inner next _ ihn =>
    intro id parties M h w place hw
    rw [Order.also, walk_run] at hw
    rw [walk_run]
    cases hi : innerOf d rid rparties inner (M.inside h.size) <;> simp only [hi] at hw ⊢
    all_goals first | exact hw | exact ihn _ _ _ _ _ _ hw
  | last check =>
    intro id parties M h w place hw
    rw [Order.also, walk_last] at hw
    rw [walk_last]
    rcases w with _ | ⟨wake, senders⟩
    · simp only [lastMove_verifier] at hw ⊢
      split at hw
      · exact hw
      · simp only [Move.output.injEq, true_and] at hw ⊢
        obtain ⟨hp, hw⟩ := hw
        refine ⟨hp, ?_⟩
        split at hw
        · exact hw
        · cases hc : check { given := (), held := h, randomness := .empty, now := d.now, kept := d.kept id } with
          | error _ => rw [hc] at hw; cases hw
          | ok u => rfl
    · exact hw

theorem alsoAccepted : AlsoAccepted := by
  intro S extra pp x log ⟨held, d, place, τ, hheld, hb⟩
  exact ⟨held, d, place, τ, hheld, walk_also d _ (S.order pp x) _ _ _ _ _ _ hb⟩

end Core.Spec
