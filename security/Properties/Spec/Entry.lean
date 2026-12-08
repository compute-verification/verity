module

public import Properties.Spec.Accepted

/-!
# A spec on another statement, and with a last round that also holds more

`OnSound`: `S` on another statement under its own id (`Spec.on`) is sound where `S` is, on the statement each gives,
at any error. `AlsoAccepted`: where the last move of `S` with more in its last round (`Spec.also`) accepts, the last
move of `S` accepts, on the same log; so `S.also` is sound at 0 for every property `Accepted` of `S` gives.
-/

@[expose] public section

namespace Core.Spec

/-- **`S` on another statement under its own id is sound where `S` is**, on the statement `each` gives. -/
def OnSound : Prop :=
  ∀ (S : Spec) {X : Type} (each : X → S.Statement) (pp : S.Params) (x : X) (device : Party → Nat → Device)
    (fuel : Nat) (G : Run → Prop) (δ : ENNReal),
    S.SoundFor pp (each x) device fuel G δ → (S.on S.id each).SoundFor pp x device fuel G δ

/-- **An accepting last move of `S.also extra` is one of `S`**, on the same log. -/
def AlsoAccepted : Prop :=
  ∀ (S : Spec) (extra : S.Params → S.Statement → Held → Flock.V Unit) (pp : S.Params) (x : S.Statement) (log : Log),
    Accepted (S.also extra) pp x log → Accepted S pp x log

end Core.Spec
