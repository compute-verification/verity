import constructions.Network.Headline
import constructions.Network.Count

/-! What is open, each item as a `Prop`, with what is proved toward it and the caller that needs it.
    By kind each is a `Prop` still to be proved. `Audited`: by the audits' own verifier. `Explained`: from
    `ingress`, with its trust and hardware, and the audits' soundness. `Counted`: the schedules, the lengths
    and the start from the registered schedule and circuit, each window from its audit's sample, on the runs
    outside `WindowError`'s. -/
set_option autoImplicit false
namespace Constructions.Network
open Verity.Accounting

variable {S : Scheme} {W : Type}

/-- **The answers are the audits' verdicts.** ONE execution. The check reads each answer's verdict
    and the digest of the registration it is for, and verifies neither: `audited` is acceptance by
    the audit's own verifier, a protocol of its own. The caller is every use of a window's terms in
    K: its sets of incorrect proof blocks are the audit's. Proved toward it: nothing; a composition
    that runs the audits supplies it. -/
def Audited (audited : S.Reg → Prop) (p : Params S) (d : Declaration S) (r : List (Phase S)) (a : Answers S) : Prop :=
  accepts p d r a = true → ∀ reg, reg ∈ d.windows ++ d.audits → audited reg

/-- **The secret is fixed by what K counts.** A statement about a family of executions E with one
    covert sender behind the link, whose client's view decodes `secret`: the secret is fixed by the
    schedule of cells, the connections' lengths, the state the period starts from and each window's
    observation. It rests on the attester's rows being the link's cells (`Device.Honest`,
    `Device.Observes`), on each window's audited circuit reading the rows its registration names
    (`ingress` gives the names), and on the audit's soundness for what the circuit computes from them. -/
def Explained {Z A B Q O : Type} (E : W → Prop) (secret : W → Z) (schedule : W → A) (lengths : W → B)
    (state : W → Q) (window : W → Nat → O) (windows : Nat) : Prop :=
  ∀ u v, E u → E v → schedule u = schedule v → lengths u = lengths v → state u = state v →
    (∀ i, i < windows → window u i = window v i) → secret u = secret v

/-- **The published terms are at least the run's.** Each view takes at most its term's count of
    values over E: the schedules and the lengths within the cells' caps, the starting state within
    its width, and each window's observation within its terms (free inputs, sets of incorrect proof
    blocks at the audit's δ, the bits those can set, jitter patterns). -/
structure Counted {A B Q O : Type} (E : W → Prop) (schedule : W → A) (lengths : W → B) (state : W → Q)
    (window : W → Nat → O) (cells : List Nat) (start : Nat) (units : List Terms) : Prop where
  schedules : possibilities E schedule (product (cells.map (· + 1)))
  lengths : possibilities E lengths (product (cells.map (· + 1)))
  starts : possibilities E state (2 ^ start)
  each : ∀ i (lt : i < units.length), possibilities E (fun w => window w i) units[i].count

/-- **The caller.** COUNT over E: under `Explained` and `Counted`, at most 2^K secrets. -/
theorem secrets {Z A B Q O : Type} [Nonempty Z] {E : W → Prop} {secret : W → Z} {schedule : W → A} {lengths : W → B}
    {state : W → Q} {window : W → Nat → O} {cells : List Nat} {start : Nat} {units : List Terms}
    (explained : Explained E secret schedule lengths state window units.length)
    (counted : Counted E schedule lengths state window cells start units) :
    possibilities E secret (2 ^ K cells start units) :=
  leak secret schedule lengths state window cells start units counted.schedules counted.lengths counted.starts
    counted.each explained

/-- **The error of one window.** COUNT over the audit's coins `runs`: the runs in which window i is
    accepted and its observation is outside its terms are at most the share num/den of all runs.
    The share is the sampled audit's: its δ and knowledge error, and the collisions of the
    extraction and of the attester's openings. The proof is `window_error`
    (`security/Proofs/Constructions/Network/Leak.lean`), a probability there; the caller is
    `Counted.each`, whose E is the runs outside this event. -/
def WindowError {R : Type} (runs : List R) (accepted outside : R → Prop) (num den : Nat) : Prop :=
  Verity.hits runs (fun w => accepted w ∧ outside w) * den ≤ num * runs.length

end Constructions.Network
