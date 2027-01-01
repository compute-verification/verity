module

public import Proofs.Constructions.FlockTyped.Transmission
public import Proofs.Core.Game.StatClose

@[expose] public section
set_option autoImplicit false
namespace Verity.Endpoint
open Game
open scoped ENNReal

/-- A public observer may truncate the ordered transmission anywhere.
The simulator encodes the simulated transcript and applies the same cut.
This includes stopping rules based on symbols already seen. It assumes the
observer cannot change what the endpoints would send if allowed to continue. -/
theorem transmit_private {L V B Ω : Type} [DecidableEq L] {A : L → Type}
    {encode : V → List B} {read : L → Endpoint L B (Option V)}
    {p : Ω → ∀ l, Endpoint L V (A l)} {y : Ω → ∀ l, A l}
    {trace : Ω → List (Delivery L V)} {real : PMF Ω} {sim : PMF (List (Delivery L V))}
    {ε : ℝ≥0∞} (close : StatClose ε (real.map trace) sim)
    (runs : ∀ ω l, Follows l (p ω l) (trace ω) (y ω l))
    (codec : ReadsFrames encode read) (cut : List (Delivery L B) → Nat) :
    StatClose ε
      (real.map fun ω =>
        let u := (trace ω).flatMap (Delivery.expand encode)
        (executePrefix (fun l => (p ω l).transmit encode read)
          ((u.map Delivery.src).take (cut u))).1)
      (sim.map fun t =>
        let u := t.flatMap (Delivery.expand encode)
        u.take (cut u)) := by
  have h := close.map fun t =>
    let u := t.flatMap (Delivery.expand encode)
    u.take (cut u)
  rw [PMF.map_comp] at h
  simp only [transmit_take (runs _) codec]
  exact h

end Verity.Endpoint
