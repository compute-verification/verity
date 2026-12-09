module

public import Proofs.Properties.Spec.AlsoHeld

/-!
# The verifier's walk of a fold of rounds

An order whose `also` adds nothing is the order (`also_pure`), so a walk that accepts reaches its last round
(`walk_lastHeld`, by `Core.Spec.walk_also_last`). A round the verifier is no party to adds nothing to what it holds
(`lastHeld_skip`), nor does a fold of such rounds but its length (`lastHeld_foldr`). A fold of rounds names no run
inside but the ones its tail names (`names_foldr`).
-/

@[expose] public section

namespace Core.Spec

open Properties.Spec.Loop

theorem also_pure {W : Type} (O : Order W) : O.also (fun _ => pure ()) = O := by
  induction O with
  | round m next ih => rw [Order.also]; congr; funext r; exact ih r
  | run id input parties inner next _ ihn => rw [Order.also, ihn]
  | last check =>
    rw [Order.also]
    congr
    funext view
    cases check view <;> rfl

/-- **A walk that accepts reaches its last round.** -/
theorem walk_lastHeld (d : Device) {W : Type} {O : Order W} {id : String} {parties : List Party} {M : Log} {h : Held}
    {w : Option Waits} {place : Nat} (hw : O.walk .verifier d id parties () M h w = .output [] place (.ok ())) :
    ∃ h', LastHeld d O id parties M h w h' := by
  rw [← also_pure O] at hw
  obtain ⟨h', hl, -⟩ := walk_also_last d (fun _ => pure ()) O id parties M h w place hw
  exact ⟨h', hl⟩

/-- **A round the verifier is no party to**: it holds nothing there, and the log is as it was. -/
theorem lastHeld_skip {d : Device} {W : Type} {m : Message W} {next : Option ByteArray → Order W} {id : String}
    {parties : List Party} {M : Log} {h : Held} {w : Option Waits} {h' : Held}
    (hl : LastHeld d (.round m next) id parties M h w h') (hm : m.holds .verifier = false) :
    LastHeld d (next none) id parties M (h.push none) w h' := by
  rw [LastHeld, if_neg (by simp [hm])] at hl
  exact hl

/-- **A fold of rounds the verifier is no party to**: where each element's rounds add `n` entries to what it holds and
leave the log as it was, the fold adds `n` for each element. -/
theorem lastHeld_foldr {d : Device} {W : Type} {α : Type} {id : String} {parties : List Party}
    (f : α → Order W → Order W) (n : Nat)
    (hf : ∀ a O M h w h', LastHeld d (f a O) id parties M h w h' →
      ∃ h₀ : Held, h₀.size = h.size + n ∧ LastHeld d O id parties M h₀ w h')
    (next : Order W) :
    ∀ (L : List α) (M : Log) (h : Held) (w : Option Waits) (h' : Held),
      LastHeld d (L.foldr f next) id parties M h w h' →
        ∃ h₀ : Held, h₀.size = h.size + n * L.length ∧ LastHeld d next id parties M h₀ w h'
  | [], _, h, _, _, hl => ⟨h, by simp, hl⟩
  | a :: L, M, h, w, h', hl => by
    obtain ⟨h₁, hs₁, hl⟩ := hf a _ M h w h' hl
    obtain ⟨h₀, hs₀, hl⟩ := lastHeld_foldr f n hf next L M h₁ w h' hl
    refine ⟨h₀, ?_, hl⟩
    rw [hs₀, hs₁, List.length_cons, Nat.mul_succ, Nat.add_assoc, Nat.add_comm n (n * L.length)]

theorem bytes_push_size (h : Held) (b : Stamped) : Held.bytes (h.push (some b)) h.size = b.bytes := by
  simp [Held.bytes]

/-- **A fold of rounds names nothing its tail doesn't**, where each element names nothing its own tail doesn't. -/
theorem names_foldr {i : String} {W : Type} {α : Type} (f : α → Order W → Order W)
    (hf : ∀ a O, Names i (f a O) → Names i O) (next : Order W) :
    ∀ L : List α, Names i (L.foldr f next) → Names i next
  | [], h => h
  | a :: L, h => names_foldr f hf next L (hf a _ h)

/-- A round names nothing its next doesn't. -/
theorem names_round_next {i : String} {W : Type} {m : Message W} {next : Order W}
    (h : Names i (Order.round m fun _ => next)) : Names i next := by
  cases h
  assumption

end Core.Spec
