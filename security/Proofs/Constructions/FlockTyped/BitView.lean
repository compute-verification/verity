module

public import Proofs.Constructions.FlockTyped.BitChannel
public import Proofs.Core.Game.StatClose
public import security.Proofs.Transmission

@[expose] public section
set_option autoImplicit false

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

/-- A recorded answer can be longer than the part consumed by the bit auditor.
Running that auditor again determines precisely the delivered prefix. -/
def bitView (ts : List Move) (q : Endpoint Party Bool A) (log : List (Party × Message)) :=
  let answers := sentValues prover log
  (connect prover verifier (sendFrames (serve (fun i _ => answers[i]?) ts 0 [[]]) (drawWidths ts)) q).1

private theorem replay_log (ts : List Move) (q : Endpoint Party Bool A)
    (f : Nat → List Message → Option Message) (k : Nat) (xs : List Message)
    (g : Nat → List Message → Option Message) (j : Nat) (ys : List Message)
    (recorded : ∀ i zs, g (j+i) zs = (sentValues prover
      (connect prover verifier (serve f ts k xs) (messageAuditor ts q)).1)[i]?) :
    (connect prover verifier (sendFrames (serve f ts k xs) (drawWidths ts)) q).1 =
      (connect prover verifier (sendFrames (serve g ts j ys) (drawWidths ts)) q).1 := by
  induction ts generalizing q k xs j ys with
  | nil => rfl
  | cons t ts ih =>
    cases t with
    | send =>
      rw [serve,messageAuditor] at recorded
      rw [serve,serve]
      cases h : f k xs with
      | none =>
        have stop := recorded 0 ys
        rw [Nat.add_zero,h] at stop
        rw [stop]
        rfl
      | some m =>
        rw [h,connect,ite_eq_left (by decide)] at recorded
        simp only [sentValues,List.filterMap_cons,ite_true] at recorded
        have now := recorded 0 ys
        rw [Nat.add_zero,List.getElem?_cons_zero] at now
        rw [now,drawWidths,sendFrames,sendFrames,connect_bind_log,connect_bind_log]
        cases step : runAgainst prover verifier (sendAll verifier m) q with
        | none => rfl
        | some v =>
          obtain ⟨_,r⟩ := v
          refine congrArg (_ ++ ·) (ih r _ _ _ _ ?_)
          intro i zs
          have next := recorded (i+1) zs
          rw [step,List.getElem?_cons_succ] at next
          rw [Nat.add_assoc,Nat.add_comm 1]
          exact next
    | draw n =>
      rw [serve,messageAuditor] at recorded
      rw [serve,serve,drawWidths,sendFrames,sendFrames,connect_bind_log,connect_bind_log]
      cases step : runAgainst prover verifier (receiveFixed verifier some n) q with
      | none => rfl
      | some v =>
        obtain ⟨_|d,r⟩ := v
        · rfl
        rw [step] at recorded
        exact congrArg (_ ++ ·) (ih r _ _ _ _ recorded)

theorem bitView_eq (ts : List Move) (q : Endpoint Party Bool A)
    (f : Nat → List Message → Option Message) (k : Nat) (xs : List Message) :
    (connect prover verifier (sendFrames (serve f ts k xs) (drawWidths ts)) q).1 =
      bitView ts q (connect prover verifier (serve f ts k xs) (messageAuditor ts q)).1 := by
  unfold bitView
  exact replay_log ts q f k xs _ _ _ (fun i _ => by rw [Nat.zero_add])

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
