import verity.Semantics.Parties
import verity.Semantics.Laws

namespace Verity.Period
open Party Protocol Parties

variable {O Device : Inputs} {R W D : Type}

/-- The network attester observes the link. The verifier alone receives
    the declaration for comparison. Neither receives private storage inputs. -/
def Report (D : Type) : Inputs
  | verifier => D
  | _ => Unit

private def forReport : Local (Parties D W) (Report D)
  | verifier, d => d
  | prover, _ | attester _, _ => ()

variable (start : Protocol O (Parties R W) (Parties (Option D) W))
  (valid : D → Bool) (audit : Protocol O (Parties D W) Done)
  (storage bandwidth : Protocol O Device Done) (report : Protocol O (Report D) Done)

/-- The two memory checks share one attester and run in sequence.
    The audit, memory checks and network report have independent histories. -/
def period : Protocol O (Both (Parties R W) Device) (Parties (Option D) Unit) :=
  let memory := storage.keepInput.andThen bandwidth
  let checks := ((audit.requiring valid).parallel memory).parallel report
  let body := checks.requireInput (X := Both (Parties (Option D) W) Device)
    fun p (d,x) => (provided p d).map fun a => ((a,x),forReport p a)
  (start.carry Device).andThen <| body.mapWithInput fun p x _ =>
    privateInput (fun _ _ => ()) p x.1

/-- Only the composition knows how the five verifier transcripts are grouped. -/
structure Transcript (S A U B N : Type) where
  declaration : S
  audit : A
  storage : U
  bandwidth : B
  network : N

def messages {S A U B N : Type} (t : S × ((A × U × B) × N)) : Transcript S A U B N :=
  ⟨t.1,t.2.1.1,t.2.1.2.1,t.2.1.2.2,t.2.2⟩

local notation "whole" => period start valid audit storage bandwidth report

theorem checked (r : R) (x : Device verifier)
    (t : (whole).order.Seen verifier) :
    let m := messages t
    (whole).verify (r,x) t = true ↔
    start.verify r m.declaration = true ∧
    ∃ d, start.result verifier r m.declaration = some d ∧ valid d = true ∧
      audit.verify d m.audit = true ∧ storage.verify x m.storage = true ∧
      bandwidth.verify x m.bandwidth = true ∧ report.verify d m.network = true := by
  intro m
  change (start.verify r m.declaration &&
    ((start.result verifier r m.declaration).map fun d => ((d,x),d)).any (fun ((d,y),z) =>
      (((valid d && audit.verify d m.audit) &&
       (storage.verify y m.storage && bandwidth.verify y m.bandwidth)) &&
       report.verify z m.network))) = true ↔ _
  cases start.result verifier r m.declaration <;> simp [and_assoc]
  intro _
  exact ⟨fun yes => ⟨_,rfl,yes⟩,fun ⟨_,eq,yes⟩ => Option.some.inj eq ▸ yes⟩

theorem agreement (ok : Parties.agree start)
    (a : R) (w : W) (x : Device prover) (y : Device verifier) (m : (whole).order.Messages) :
    ((whole).result prover ((a,w),x) ((whole).order.visible prover m)).1 =
      (whole).result verifier (a,y) ((whole).order.visible verifier m) :=
  ok a w m.1

local notation "memory" => storage.keepInput.andThen bandwidth

/-- Each attester follows the same local checks in the composed period
    as it would in the individual device protocols. -/
theorem reports (id : Nat) (x : Device (attester id)) (t : (whole).order.Tape O)
    (h : (whole).order.Seen (attester id))
    (ok : (whole).order.sent (attester id) ((whole).sends (attester id) ((),x)) t h) :
    let m := messages h
    let obs := messages t
    (memory).order.sent (attester id) ((memory).sends (attester id) x)
        (obs.storage,obs.bandwidth) (m.storage,m.bandwidth) ∧
      report.order.sent (attester id) (report.sends (attester id) ()) obs.network m.network :=
  ⟨ok.2.1.2,ok.2.2⟩

end Verity.Period
