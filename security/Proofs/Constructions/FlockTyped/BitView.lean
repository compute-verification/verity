module

public import Proofs.Constructions.FlockTyped.BitChannel
public import Proofs.Core.Game.StatClose

@[expose] public section
set_option autoImplicit false

namespace Verity.Endpoint
variable {L V A B C : Type} [DecidableEq L]

/-- The observable prefix survives a failed rendezvous. Only local
completion permits any transfers from the continuation. -/
theorem connect_bind_log (a b : L) (p : Endpoint L V A) (k : A → Endpoint L V B)
    (q : Endpoint L V C) :
    (connect a b (p >>= k) q).1 = (connect a b p q).1 ++
      match runAgainst a b p q with
      | some (x,r) => (connect a b (k x) r).1
      | none => [] := by
  change (connect a b (Endpoint.bind p k) q).1 = _
  induction p generalizing q with
  | done x => cases q <;> rfl
  | send l v p ih =>
    cases q <;> simp only [Endpoint.bind,connect,runAgainst,and_true,List.nil_append]
    split <;> simp [ih]
  | recv l f ih =>
    cases q <;> simp only [Endpoint.bind,connect,runAgainst,and_true,List.nil_append]
    split <;> simp [ih]

end Verity.Endpoint

namespace Constructions.FlockTyped.Phase
open Verity Endpoint Rounds Rounds.Execution Common
variable {A : Type}

/-- Run a bit auditor behind a whole-message interface. It sees each
reply one bit at a time. It releases a challenge to the message prover
only if it has supplied every bit. -/
def messageAuditor : List Move → Endpoint Party Bool A → Endpoint Party Message Unit
  | [], _ => .done ()
  | .send :: ts, q => .recv prover fun m =>
    match runAgainst prover verifier (sendAll verifier m) q with
    | some (_,r) => messageAuditor ts r
    | none => .done ()
  | .draw n :: ts, q =>
    match runAgainst prover verifier (receiveFixed verifier some n) q with
    | some (some d,r) => .send prover d (messageAuditor ts r)
    | _ => .done ()

/-- Replay the same auditor on the recorded replies. Even a challenge
that never reached the message prover may have transferred some bits. -/
def bitView : List Move → Endpoint Party Bool A → List (Party × Message) → List (Party × Bool)
  | [], _, _ => []
  | .send :: _, _, [] => []
  | .send :: ts, q, (_,m) :: log =>
    let p := sendAll verifier m
    (connect prover verifier p q).1 ++
      match runAgainst prover verifier p q with
      | some (_,r) => bitView ts r log
      | none => []
  | .draw n :: ts, q, log =>
    let p := receiveFixed verifier some n
    (connect prover verifier p q).1 ++
      match runAgainst prover verifier p q with
      | some (some _,r) => bitView ts r log.tail
      | _ => []

theorem bitView_eq (ts : List Move) (q : Endpoint Party Bool A)
    (f : Nat → List Message → Option Message) (k : Nat) (xs : List Message) :
    (connect prover verifier (sendFrames (serve f ts k xs) (drawWidths ts)) q).1 =
      bitView ts q (connect prover verifier (serve f ts k xs) (messageAuditor ts q)).1 := by
  induction ts generalizing q k xs with
  | nil => cases q <;> rfl
  | cons t ts ih =>
    cases t with
    | send =>
      rw [serve]
      cases h : f k xs with
      | none => cases q <;> rfl
      | some m =>
        rw [sendFrames, drawWidths, connect_bind_log, messageAuditor, connect, ite_eq_left (by decide), bitView]
        cases runAgainst prover verifier (sendAll verifier m) q with
        | none => rfl
        | some v => obtain ⟨_,r⟩ := v; exact congrArg (_ ++ ·) (ih r _ _)
    | draw n =>
      rw [serve, drawWidths, sendFrames, connect_bind_log, messageAuditor, bitView]
      cases runAgainst prover verifier (receiveFixed verifier some n) q with
      | none => rfl
      | some v =>
        obtain ⟨_|d,r⟩ := v
        · cases r <;> rfl
        exact congrArg (_ ++ ·) (ih r _ _)

open Game
open scoped ENNReal

/-- Any joint simulation of the message auditor's tape and transcript
gives the same statistical error for the adaptive bit auditor. The
postprocessing uses only the auditor and the public schedule. -/
theorem bit_private {Ω T : Type} {ts : List Move}
    (q : T → Endpoint Party Bool A) (tape : Ω → T)
    (f : Ω → Nat → List Message → Option Message)
    {real : PMF Ω} {sim : PMF (T × List (Party × Message))} {ε : ℝ≥0∞}
    (close : StatClose ε (real.map fun ω =>
      (tape ω, (connect prover verifier (serve (f ω) ts 0 [[]])
        (messageAuditor ts (q (tape ω)))).1)) sim) :
    StatClose ε (real.map fun ω =>
      (tape ω, (connect prover verifier (sendFrames (serve (f ω) ts 0 [[]]) (drawWidths ts))
        (q (tape ω))).1))
      (sim.map fun x => (x.1, bitView ts (q x.1) x.2)) := by
  have h := close.map fun x => (x.1, bitView ts (q x.1) x.2)
  rw [PMF.map_comp] at h
  simp only [bitView_eq]
  exact h

end Constructions.FlockTyped.Phase
