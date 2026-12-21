import evidence.Examples.Matrix.Run
import security.Proofs.Protocols.Registration

namespace Verity.Matrix
open Party Accounting
variable (child : Child)
local notation "p" => system child

def registeredValues (data : Store.Data) (j : Fin 4) := byte (data (Fin.natAdd 4 j))

/-- Frame equality implies value equality in the transparent encoding. -/
theorem values_agree {d : Declaration} {data : Store.Data} (pin : pinned (register data) d = true) :
    Security.Registered (registeredValues data) registeredAt (recover d) := by
  intro g j ref
  rw [(registeredAt_iff g j).mp ref]
  have eq : root d (registeredInput j) = register data j := by
    funext k
    exact eq_of_beq (List.all_eq_true.mp (List.all_eq_true.mp pin j (List.mem_finRange _))
      k (List.mem_finRange _))
  unfold recover registeredValues
  rw [eq,register,Rows.roundtrip]

/-- Use the same initial store for all periods of a setup. Checking the
    registered frames needs no soundness premise about the child proof. -/
theorem registration {W S : Type} (setup : W → S) (data : S → Store.Data)
    (t : W → Transcript child) :
    Security.RegisteredAtSetup (Gate := fun _ => Gate) setup
      (fun w => registeredValues (data (setup w)))
      (fun w => (system child).verify (register (data (setup w)),()) (t w) = true)
      (fun _ => registeredAt) (fun w => recover (request child (t w)).declaration) := by
  refine ⟨fun _ _ same => congrArg (registeredValues ∘ data) same, ?_⟩
  intro w one
  apply values_agree
  let reg := register (data (setup w))
  obtain ⟨_,d,read,_⟩ :=
    (Period.checked start valid (audit child) Store.storage Store.bandwidth report reg () (t w)).mp one
  let s := request child (t w)
  change (if pinned reg s.declaration then some s else none) = some d at read
  split at read
  · assumption
  · cases read

private def forLink (s : Request) : ∀ i, Period.Report Request i
  | verifier => s
  | prover | attester _ => ()

/-- Isolate the evidence used for the network. Only the network
    attester's sends and the period verifier's own checks enter here. -/
theorem grid (reg : Registration) (t : (p).order.Tape Obs) (m : (p).order.Messages)
    (net : (p).order.sent (attester 1) ((p).sends (attester 1) ((),()))
      t ((p).order.visible (attester 1) m))
    (ok : (p).verify (reg,()) ((p).order.visible verifier m) = true) :
    let s := request child ((p).order.visible verifier m)
    let w := Link.release 2 (some []) (Period.messages t).network
    pinned reg s.declaration = true ∧ w.carry.isSome = true ∧
      w.grid = Link.scheduled s.declaration.roots := by
  intro s w
  let obs := Period.messages t
  let h := Period.messages m
  have frames := (Period.reports start valid (audit child) Store.storage Store.bandwidth report
    1 () t _ net).2 rfl
  obtain ⟨_,d,read,_,_,_,_,traffic⟩ :=
    (Period.checked start valid (audit child) Store.storage Store.bandwidth report reg () _).mp ok
  change (if pinned reg s.declaration then some s else none) = some d at read
  split at read
  · rename_i pin
    obtain rfl := Option.some.inj read
    refine ⟨pin,?_⟩
    apply (Link.measured (k := 16) (O := Obs) (fun x : Request => x.declaration.roots)
      id (forLink s) obs.network).mp
    change report.verify s (Link.report obs.network).get = true
    change report.verify s h.network.get = true at traffic
    change h.network.get = (Link.report obs.network).get at frames
    rw [← frames]
    exact traffic
  · cases read

/-- The two memory checks require only their own authentic report.
    The memory attester carries the registration used for its comparisons. -/
theorem memory (reg : Registration) (a : Store.Audit)
    (t : (p).order.Tape Obs) (m : (p).order.Messages)
    (store : (p).order.sent (attester 0) ((p).sends (attester 0) ((),a))
      t ((p).order.visible (attester 0) m))
    (ok : (p).verify (reg,()) ((p).order.visible verifier m) = true) :
    let obs := Period.messages t
    let h := Period.messages m
    Store.inspected (Net := Net) a (obs.storage,obs.bandwidth) (h.storage,h.bandwidth) := by
  intro obs h
  have mem := (Period.reports start valid (audit child) Store.storage Store.bandwidth report
    0 a t _ store).1
  obtain ⟨_,_,_,_,_,space,bandwidth,_⟩ :=
    (Period.checked start valid (audit child) Store.storage Store.bandwidth report reg () _).mp ok
  exact (Store.measured (Net := Net) a (obs.storage,obs.bandwidth)
    (h.storage,h.bandwidth) mem).mp (Bool.and_eq_true_iff.mpr ⟨space,bandwidth⟩)

/-- The same setup supplies the registered B entries and the attester's
    comparison bytes. The same roots describe both the sampled computation
    and the released link frames. This theorem assumes the two attesters'
    messages are authentic. It imposes no honest send rule on the prover. -/
theorem measured (sound : proves child) (a : Store.Audit)
    (t : (p).order.Tape Obs) (m : (p).order.Messages)
    (store : (p).order.sent (attester 0) ((p).sends (attester 0) ((),a))
      t ((p).order.visible (attester 0) m))
    (net : (p).order.sent (attester 1) ((p).sends (attester 1) ((),()))
      t ((p).order.visible (attester 1) m))
    (ok : (p).verify (register a.registered,()) ((p).order.visible verifier m) = true) :
    let s := request child ((p).order.visible verifier m)
    let obs := Period.messages t
    let h := Period.messages m
    let w := Link.release 2 (some []) obs.network
    Security.Registered (registeredValues a.registered) registeredAt (recover s.declaration) ∧
    (∀ j, ¬M s.declaration (pair s.start j)) ∧
    Store.inspected (Net := Net) a (obs.storage,obs.bandwidth) (h.storage,h.bandwidth) ∧
    w.carry.isSome = true ∧ w.grid = Link.scheduled s.declaration.roots := by
  intro s obs h w
  obtain ⟨pin,_,tiles,_⟩ := checked child sound (register a.registered) _ ok
  exact ⟨values_agree pin,tiles,memory child (register a.registered) a t m store ok,
    (grid child (register a.registered) t m net ok).2⟩

end Verity.Matrix
