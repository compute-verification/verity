module

public import constructions.Network.Headline
public import constructions.Network.Count

/-! What is open, each item as a `Prop`, with what is proved toward it and the caller that needs it.
    By kind each is a `Prop` still to be proved. `Audited`: by the audits' own verifier. `Explained`: from
    `ingress`, with its trust and hardware, and the audits' soundness. `Counted`: the schedules, the lengths
    and the start from the registered schedule and circuit, each window from its audit's sample, on the runs
    outside `WindowError`'s. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.Network
open Verity.Accounting

variable {S : Scheme} {W : Type}

/-- **The answers are the audits' verdicts, to prove.** ONE execution. The check reads each answer's
    verdict and verifies nothing: `audited` is acceptance by the audit's own verifier. Its caller is every
    use of a window's terms in K. -/
def Audited (audited : S.Reg → Prop) (p : Params S) (d : Declaration S) (r : List (ExecutionPhase S)) (a : Answers S) : Prop :=
  accepts p d r a = true → ∀ reg, reg ∈ d.windows ++ d.audits → audited reg

/-- **The secret is fixed by what K counts, to prove.** Over a family E of executions with one covert
    sender behind the link. It rests on the attester's rows being the link's cells, on each window's
    audited circuit reading the rows its registration names, and on the audit's soundness. -/
def Explained {Z A B Q O : Type} (E : W → Prop) (secret : W → Z) (schedule : W → A) (lengths : W → B)
    (state : W → Q) (window : W → Nat → O) (windows : Nat) : Prop :=
  ∀ u v, E u → E v → schedule u = schedule v → lengths u = lengths v → state u = state v →
    (∀ i, i < windows → window u i = window v i) → secret u = secret v

/-- **The published terms are at least the run's, to prove.** Over E, each view takes at most its term's
    count of values: the schedules and the lengths within the caps, the starting state within its width,
    each window's observation within its terms. -/
structure Counted {A B Q O : Type} (E : W → Prop) (schedule : W → A) (lengths : W → B) (state : W → Q)
    (window : W → Nat → O) (cells : List Nat) (start : Nat) (units : List Terms) : Prop where
  schedules : possibilities E schedule (cells.map (· + 1)).prod
  lengths : possibilities E lengths (cells.map (· + 1)).prod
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

/-- **The error of one window, to prove.** COUNT over the audit's coins `runs`: window i is accepted and
    its observation is outside its terms in at most a share num/den of the runs, the sampled audit's own.
    Its caller is `Counted.each`, whose E is the runs outside this event. -/
def WindowError {R : Type} (runs : List R) (accepted outside : R → Prop) (num den : Nat) : Prop :=
  Verity.hits runs (fun w => accepted w ∧ outside w) * den ≤ num * runs.length

end Constructions.Network
