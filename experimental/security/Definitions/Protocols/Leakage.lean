module

public import security.Definitions.Goals

/-! Public behavior of an inner strategy with its private tape fixed.
    E describes the observable request for a challenge, C includes every
    possible response, and Z records the observable end of the exchange.
    A node can summarize many private operations. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Security.Leakage

inductive Dialogue (E C Z : Type) where
  | stop (last : Z)
  | ask (event : E) (next : C → Dialogue E C Z)

abbrev Trace (E Z : Type) := List E × Z
abbrev Policy (E C : Type) := List E → C

variable {E C Z X R A T V : Type}

def play (policy : Policy E C) : Dialogue E C Z → Trace E Z
  | .stop z => ([],z)
  | .ask e next =>
    let rest := play (fun es => policy (e :: es)) (next (policy [e]))
    (e :: rest.1,rest.2)

def mapEnd {B : Type} (f : Z → B) : Dialogue E C Z → Dialogue E C B
  | .stop z => .stop (f z)
  | .ask e next => .ask e fun c => mapEnd f (next c)

/-- A public envelope of d identical requests. The final result is
    private. A missing result means the envelope was too small. -/
def pad : Nat → Dialogue E C Z → Dialogue Unit C (Option (Trace E Z))
  | 0, .stop z => .stop (some ([],z))
  | 0, .ask .. => .stop none
  | d+1, .stop z => .ask () fun _ => pad d (.stop z)
  | d+1, .ask e next => .ask () fun c =>
    mapEnd (fun t => t.map fun h => (e :: h.1,h.2)) (pad d (next c))

/-- Index the first answer by one. The empty history never asks. -/
def fixed (cs : Nat → C) : Policy E C := fun es => cs es.length

/-- All experiments here use a common finite tape space. Permutation
    preserves multiplicity and disregards enumeration order. -/
def Invariant {B : Type} (supported : X → Prop) (law : X → List B) :=
  ∀ x, supported x → ∀ y, supported y → (law x).Perm (law y)

abbrev Inner (X R E C Z : Type) := X → R → Dialogue E C Z

def traces (inner : Inner X R E C Z) (rs : List R) (p : Policy E C) (x : X) :=
  rs.map fun r => play p (inner x r)

/-- An intrinsic test. No outer proof, commitments or adaptive auditors. -/
def ScriptPrivate (inner : Inner X R E C Z) (rs : List R) (supported : X → Prop) :=
  ∀ cs, Invariant supported (traces inner rs (fixed cs))

/-- The number of requests, tested separately for each script. -/
def RoundPrivate (inner : Inner X R E C Z) (rs : List R) (supported : X → Prop) :=
  ∀ cs, Invariant supported (fun x =>
    (traces inner rs (fixed cs) x).map (fun h => h.1.length))

/-- Control can retain internal choices too. It need only determine
    the visible trace once the external answers have been fixed. -/
abbrev Control (X R C B : Type) := (Nat → C) → X → R → B

variable {B : Type}

def Determines (control : Control X R C B) (inner : Inner X R E C Z)
    (rs : List R) (supported : X → Prop) :=
  ∀ cs, ∃ decode : B → Trace E Z, ∀ x, supported x → ∀ r ∈ rs,
    decode (control cs x r) = play (fixed cs) (inner x r)

def ControlPrivate (control : Control X R C B) (rs : List R) (supported : X → Prop) :=
  ∀ cs, Invariant supported fun x => rs.map (control cs x)

def Public (control : Control X R C B) (rs : List R) (supported : X → Prop) :=
  ∀ cs, ∃ b, ∀ x, supported x → ∀ r ∈ rs, control cs x r = b

def FixedSchedule (inner : Inner X R E C Z) (rs : List R) (supported : X → Prop) :=
  ∃ h, ∀ cs x, supported x → ∀ r ∈ rs, play (fixed cs) (inner x r) = h

/-- Simulated tokens and proof coins are independent of the inner tape.
    Once fixed, they induce a deterministic policy and a public rendering
    of the trace. Neither function receives a private input. -/
structure Interface (A T E C Z V : Type) where
  policy : A → T → Policy E C
  render : A → T → Trace E Z → V

def ideal (inner : Inner X R E C Z) (rs : List R)
    (ui : Interface A T E C Z V) (ts : List T) (a : A) (x : X) :=
  ts.flatMap fun t => (traces inner rs (ui.policy a t) x).map (ui.render a t)

/-- Necessity only charges information actually readable on the channel.
    The auditor for a script must be able to recover that trace, for every
    seed. It need not recover the seed or any private state. -/
def Observable (inner : Inner X R E C Z) (rs : List R) (supported : X → Prop)
    (ui : Interface A T E C Z V) (ts : List T) :=
  ∀ cs : Nat → C, ∃ a : A, ∃ read : V → Trace E Z,
    ∀ x, supported x → ∀ r ∈ rs, ∀ t ∈ ts,
      read (ui.render a t (play (ui.policy a t) (inner x r))) =
        play (fixed cs) (inner x r)

/-- A sampler for a single reference law, given only public data.
    The reference input is a specification of the law, never an argument
    to the simulator. A public supported representative is sufficient. -/
def Sampleable (experiment : A → X → List V) (efficient : List V → Prop) (x : X) :=
  ∀ a, ∃ sim, efficient sim ∧ (experiment a x).Perm sim

open Classical in
/-- Compare laws of full views conditional on the observed prefix.
    Cross multiplication avoids division. Zero-mass histories impose no
    condition. Private tapes reaching the same observation are pooled. -/
def Conditional {B : Type} (supported : X → Prop) (law : X → List V) (read : V → B) :=
  ∀ x, supported x → ∀ y, supported y → ∀ v : V,
    let mass := fun z => ((law z).map read).count (read v)
    0 < mass x → 0 < mass y →
    (law x).count v * mass y = (law y).count v * mass x

end Verity.Security.Leakage
