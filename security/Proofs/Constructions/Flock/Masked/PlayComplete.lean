module

public import Proofs.Constructions.Flock.Masked.Accepts
public import Proofs.Constructions.Flock.Complete.Play

/-!
# Masked Flock's completeness on Core's execution

The honest masked prover against Core's `play` of the masked session's graph, over the live coins. It stands apart from
`Masked/Play.lean`'s soundness so that a proof of an instance loads no knowledge-soundness proof.
-/

@[expose] public section

namespace FlockArgument.Masked

section Complete

open Verity Verity.Flock Verity.Flock.Argument FlockArgument
open FlockDeploy (sha512)
open Rounds (Message)

variable {s : Setting} {t : _root_.Flock.Stmt}

/-- The honest masked prover as a function of the messages delivered to its turn, whose number is the turn's
position. -/
noncomputable def honestArgsZk (H : Hash.Msg → Hash.Msg) (s : Setting) (t : _root_.Flock.Stmt)
    (w : Claims.Flock.Wit) (ρ : ByteArray × FlockComplete.TapeZk) (xs : List Message) : Option Message :=
  match honestReplyZkR H s t w ρ xs.length ⟨"prover", [], .none, fun _ _ => none, false⟩ xs with
  | .ok y => y
  | .error _ => none

/-- `honestArgsZk` sends what `honestReplyZkR` replies at the turn whose position is the number of messages. -/
theorem honestArgsZk_reply (H : Hash.Msg → Hash.Msg) (w : Claims.Flock.Wit) (ρ : ByteArray × FlockComplete.TapeZk)
    (r : Rounds.Round Ask) (xs : List Message) :
    honestReplyZkR H s t w ρ xs.length r xs = .ok (honestArgsZk H s t w ρ xs) := by
  unfold honestArgsZk honestReplyZkR
  split_ifs <;> rfl

/-- The numbered masked run against the honest prover read from its arguments is the run against `honestReplyZkR`. -/
theorem runAt_honestZk (H : Hash.Msg → Hash.Msg) (w : Claims.Flock.Wit) (ρ : ByteArray × FlockComplete.TapeZk)
    (first : Message) (ω : Live s) :
    runAtWith Verity.Flock.Masked.ops s first (numbered (honestArgsZk H s t w ρ)) ω =
      runAtWith Verity.Flock.Masked.ops s first (honestReplyZkR H s t w ρ) ω :=
  runAtWith_args _ s first ω (honestArgsZk_reply H w ρ)

/-- Completeness of masked Flock on Core's execution, within `δZk t` over the live coins, on every witness that
satisfies the statement and at every tape. -/
theorem complete_of_masked_fitted_play {p : Plain.Profile} {sample : Lean.Json} {s : Setting}
    (h : Verity.Flock.Masked.fitted p sample = .ok s) (hT : FlockTags s.profile.files.tags)
    (hc : s.profile.files.count ≤ 1) (hV : ServedZk s) :
    ∃ t, Verity.Flock.Masked.setup s.profile s.sample = .ok (s.spec, t) ∧
      ∀ first : Message, first.length = 8 * 320 - 1 →
        ∀ w : Claims.Flock.Wit, Traced t w → ∀ ρ : ByteArray × FlockComplete.TapeZk,
          1 - δZk t ≤ Claims.Pr (fun ω : Live s =>
            (playAtWith Verity.Flock.Masked.ops s first
              (Rounds.Execution.Strategy.last (honestArgsZk sha512 s t w ρ)) ω).1 () = some [true]) := by
  obtain ⟨t, hs, hC⟩ := complete_of_masked_fitted h hT hc hV
  exact ⟨t, hs, fun first hfirst => (hC first hfirst).play (honestArgsZk_reply sha512)⟩

end Complete

end FlockArgument.Masked
