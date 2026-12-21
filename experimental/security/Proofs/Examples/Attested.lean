import security.Proofs.Examples.History
import security.Proofs.Examples.Measurements

namespace Verity.Example
open Party

variable {r k n : Nat} (commit : Commit r k) (child : ProductProof (Obs k) r k)
    (registered : Memory.Store)

local notation "one" => system commit child 2

/-- Each observation is local to its actual send. The memory attester
    inspects the responses and the network attester reports its frames. -/
def attested (a : Memory.Audit) (t : (one).order.Tape (Obs k)) (m : (one).order.Messages) : Prop :=
  let h := Period.messages m
  let obs := Period.messages t
  Memory.inspected registered a (obs.storage,obs.bandwidth) (h.storage,h.bandwidth) ∧
  h.declaration.2.get = obs.network

theorem attested_of_sent (a : Memory.Audit)
    (t : (one).order.Tape (Obs k)) (m : (one).order.Messages)
    (store : (one).order.sent (attester 0) ((one).sends (attester 0) ((),registered,a))
      t ((one).order.visible (attester 0) m))
    (net : (one).order.sent (attester 1) ((one).sends (attester 1) ((),()))
      t ((one).order.visible (attester 1) m))
    (reg : Option (Bits k))
    (ok : (one).verify (reg,()) ((one).order.visible verifier m) = true) :
    attested commit child registered a t m := by
  have reports := Period.reports (start commit) (validProducts paths) (audit commit child)
    (Memory.storage 2) Memory.bandwidth (network k)
  have mem := (reports 0 (registered,a) t _ store).1
  have frames := (reports 1 () t _ net).2 rfl
  obtain ⟨d,read,_,_,_,storage,bandwidth,traffic⟩ := outcome commit child 2 paths reg _ ok
  have announced := (declaration commit child read).2.2
  have same := (Traffic.accounted ..).mp traffic
  let obs := Period.messages t
  let h := Period.messages m
  exact ⟨(Memory.measurements registered a (obs.storage,obs.bandwidth) (h.storage,h.bandwidth) mem).mp
    (Bool.and_eq_true_iff.mpr ⟨storage,bandwidth⟩),
    announced.symm.trans (same.2.2.trans frames)⟩

namespace Chain
variable (requests : Nat → Memory.Audit)

/-- The first period and every extension use the same registered store.
    Each period has its own requests, messages and send-time observations. -/
def inspected : (links : List (Fin 4)) → (compose commit child links).order.Tape (Obs k) →
    (compose commit child links).order.Messages → Prop
  | [],t,m => attested commit child registered (requests 0) t m
  | _::past,t,m => inspected past t.1 m.1 ∧
      attested commit child registered (requests (past.length+1)) t.2 m.2

theorem inspections (links : List (Fin 4))
    (t : (compose commit child links).order.Tape (Obs k))
    (m : (compose commit child links).order.Messages)
    (reg : Option (Bits k)) :
    let p := compose commit child links
    p.order.sent (attester 0) (p.sends (attester 0) (registered,requests))
      t (p.order.visible (attester 0) m) →
    p.order.sent (attester 1) (p.sends (attester 1) ()) t (p.order.visible (attester 1) m) →
    p.verify reg (p.order.visible verifier m) = true →
    inspected commit child registered requests links t m := by
  induction links with
  | nil =>
    intro _ store net ok
    exact attested_of_sent commit child registered (requests 0) t m store net reg ok
  | cons j past ih =>
    intro _ store net ok
    obtain ⟨early,late⟩ := Bool.and_eq_true_iff.mp ok
    let p := compose commit child past
    let prior : Option (Declaration k) := p.result verifier reg (p.order.visible verifier m.1)
    exact ⟨ih t.1 m.1 store.1 net.1 early,
      attested_of_sent commit child registered (requests (past.length+1)) t.2 m.2 store.2 net.2
        (prior.map (fun d : Declaration k => resultCommitment d.sent j)) late⟩

/-- For an actual run, just the two attesters need to supply the
    specified functions. Their observations must be authentic. -/
theorem measured (links : List (Fin 4)) (group : (diagram links).Gate → Fin n) (c limit : Nat)
    (reg : Option (Bits k)) :
    let p := protocol commit child links group c limit
    ∀ (f : ∀ i, p.order.Sends (Obs k) i) (t : p.order.Tape (Obs k)),
    f (attester 0) = p.sends (attester 0) (registered,requests) →
    f (attester 1) = p.sends (attester 1) () →
    let m := p.order.play f t
    p.verify reg (p.order.visible verifier m) = true →
    inspected commit child registered requests links t m ∧
      ∃ history, seen commit child history links = p.order.visible verifier m ∧
        verify commit child reg history links group c limit = true := by
  intro p f t store net m ok
  have a := p.order.sent_play f t (attester 0)
  have b := p.order.sent_play f t (attester 1)
  rw [store] at a
  rw [net] at b
  obtain ⟨history,h⟩ := records commit child links (p.order.visible verifier m)
  refine ⟨inspections commit child registered requests links t m reg a b
    (Bool.and_eq_true_iff.mp ok).2,history,h,?_⟩
  rw [← protocol_eq, h]
  exact ok

section
open Salted
local notation "plain" => (Opening.encode (r := r))
variable (argument : ProductProof (Obs (r+1)) r (r+1))

/-- Specialize the initial opening to one registered value. With both
    attesters following the reference functions, a positive verdict
    gives a joint trace for the growing circuit. The prover may send
    arbitrary messages. The transparent encoding exposes the early
    bits. Each child proof supplies its own local implication. -/
theorem transparent (proof : ∀ claim h, establishes argument.verify (hasWitness (relation plain)) claim h)
    (links : List (Fin 4)) (group : (diagram links).Gate → Fin n) (c limit : Nat)
    (address : Bits 3) (blind : Bits r) :
    let input : Opening r := ⟨registered address,blind⟩
    let p := protocol plain argument links group c limit
    ∀ (f : ∀ i, p.order.Sends (Obs (r+1)) i) (t : p.order.Tape (Obs (r+1))),
    f (attester 0) = p.sends (attester 0) (registered,requests) →
    f (attester 1) = p.sends (attester 1) () →
    let m := p.order.play f t
    p.verify (some (plain input).get) (p.order.visible verifier m) = true →
    inspected plain argument registered requests links t m ∧
    (diagram links).policy (fun g => g.val == 0) group c limit = true ∧
    ∃ history ρ, seen plain argument history links = p.order.visible verifier m ∧
      ρ (atPeriod links 0 (0 : Fin 19)) = registered address ∧
      ∀ i : Fin (links.length+1),
        let h := (Period.messages (history i.val)).declaration
        let g := atPeriod links i
        ρ (g salt) = h.1 0 ∧ (∀ j, ρ (g (early j)) = word h.2 j 0) ∧
          onProduct ((diagram links).correctAt Binary.eval ρ ∘ g) (picked plain argument (history i.val)) := by
  intro input p f t mem net m ok
  obtain ⟨devices,h,visible,pass⟩ := measured plain argument registered requests links group c limit
    _ f t mem net ok
  obtain ⟨policy,checked⟩ := Bool.and_eq_true_iff.mp pass
  obtain ⟨d,read,_,joint⟩ := account plain argument _ h links checked
  let τ := fun i => (readable (d ⟨min i links.length,Nat.lt_succ_of_le (Nat.min_le_right ..)⟩)).choose
  have hold (i : Fin (links.length+1)) : fixed plain (d i) (τ i.val) := by
    simpa only [τ,Nat.min_eq_left (Nat.le_of_lt_succ i.isLt)] using (readable (d i)).choose_spec
  obtain ⟨ρ,restrict,initial,products⟩ :=
    joint τ fun i => ⟨hold i,proof _ _⟩
  refine ⟨devices,policy,h,ρ,visible,initial input rfl,fun i => ⟨?_,fun j => ?_,products i⟩⟩
  · have fixedSalt := (hold i).1.trans (declaration plain argument (read i).1).2.1
    exact (congrFun (restrict i) salt).trans ((complete_salt ..).trans fixedSalt)
  · have value := (Opening.fixes_encode ..).mp ((hold i).2.2 j)
    rw [(declaration plain argument (read i).1).2.2] at value
    exact (congrFun (restrict i) (early j)).trans ((complete_early ..).trans value.symm)

end
end Chain
end Verity.Example
