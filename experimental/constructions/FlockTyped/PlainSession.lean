module

public import constructions.FlockTyped.PlainFront
public import constructions.FlockTyped.Session
public import constructions.FlockTyped.OpeningVerifier

/-! Replay both repetitions against one cap. The sumchecks, lane updates
and final inner product all use the verifier's own serialized programs. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Plain
open Verity Verity.Security

variable {E Digest : Type} [Zero E] [Add E] [Mul E] [OfNat E 1] [Inv E] [Extension E]
  [DecidableEq E] [DecidableEq Digest]
  (lagrange : E → Fin 64 → E) (skip : SkipDomain E) (pinned : Fin 7 → E) (packing : Packing E)
  (ω : Nat → E) (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest)
  (saltBits : Nat) (low : E → Nat)

/-- Run the local program on the two responses, then check its remaining
obligations against the original cap, link claims, slices and opened rows. -/
def checkWith (S : Constraints) (program : Arithmetic.Circuit (Input S) Output)
    (step : Arithmetic.Circuit (Lanes.State.sum Lanes.State) (Lanes.State.sum Arithmetic.Scalar))
    (product : Arithmetic.Circuit (Arithmetic.Scalar.sum Arithmetic.Pair) Arithmetic.Pair)
    (cap : List Digest) (links : Fin (2 * S.regions.length) → Claim E E S)
    (m : RepetitionResponse Digest E E S) (c : RepetitionCoins E S) (o : Openings Digest)
    (sch : List Level := schedule S.m)
    (tables : CheckTables Digest) : List (Equation E) × Bool :=
  let row := coefficients S c.zerocheck c.lincheck (foldedRow lagrange S)
  let x := inputs lagrange skip pinned S m.zerocheck m.lincheck c.zerocheck c.lincheck row
  let y := Circuit.Program.runGates (M := Id) Arithmetic.eval (fun _ => false) program x
  let (b,es,p) := resume lagrange pinned packing S links m.ringSwitch c (basisTable packing S) y
  let (opens,paths) := checkOpeningWith ω packing.pack low S cap b.total b.sums m.opening c.opening o sch
    (Lanes.move step) (Lanes.finish product) tables
  (es ++ opens ++ [p], paths)

def check (S : Constraints) (program : Arithmetic.Circuit (Input S) Output)
    (step : Arithmetic.Circuit (Lanes.State.sum Lanes.State) (Lanes.State.sum Arithmetic.Scalar))
    (product : Arithmetic.Circuit (Arithmetic.Scalar.sum Arithmetic.Pair) Arithmetic.Pair)
    (cap : List Digest) (links : Fin (2 * S.regions.length) → Claim E E S)
    (m : RepetitionResponse Digest E E S) (c : RepetitionCoins E S) (o : Openings Digest)
    (sch : List Level := schedule S.m)
    (authenticate : CheckPath Digest := opens node leaf saltBits) : Bool :=
  let (es,ok) := checkWith lagrange skip pinned packing ω low S program step product cap links m c o sch
    fun levels => opened node leaf saltBits (fun _ lv => 2 ^ lv.lanes) levels o authenticate
  ok && es.all fun e => decide (e.1 = e.2)

local notation "trial" => check lagrange skip pinned packing ω node leaf saltBits low

theorem check_eq (S : Constraints) (cap : List Digest) (links : Fin (2 * S.regions.length) → Claim E E S)
    (m : RepetitionResponse Digest E E S) (c : RepetitionCoins E S) (o : Openings Digest) :
    trial S (sumchecks S) Lanes.step Lanes.accumulate cap links m c o =
      let (es,p,paths) := checkRepetition lagrange skip pinned packing ω node leaf saltBits low S cap links m c o
      paths && es.all (fun e => decide (e.1 = e.2)) && decide (p.claim = p.a * p.b) := by
  have h := front_eq lagrange skip pinned packing S links m.zerocheck m.lincheck m.ringSwitch c
    (foldedRow lagrange S) (basisTable packing S)
  dsimp only at h
  rw [Arithmetic.run, Circuit.Program.run_eq_evaluate] at h
  simp only [check,checkWith,Circuit.Program.evaluate] at *
  simp only [h,Lanes.move_eq,Lanes.finish_eq]
  rw [List.all_append, List.all_cons, List.all_nil, Bool.and_true, ← Bool.and_assoc]
  rfl

/-- Serialize once per shape and reuse the decoded programs for both
repetitions. Only our own compiler output is loaded. -/
def replayWith (S : Constraints) (m : SessionResponse Digest E E S) (c : SessionCoins E S)
    (sch : List Level := schedule S.m)
    (finish : Bool → Bool → List (Equation E) → Bool)
    (tables : Fin 2 → Openings Digest → CheckTables Digest) : Option Bool :=
  let links := fun i => (link S c.points i).lift (A := E)
  match Arithmetic.reload (sumchecks S), Arithmetic.reload Lanes.step, Arithmetic.reload Lanes.accumulate with
  | some p, some step, some product =>
    let verify := fun w m' c' o => checkWith lagrange skip pinned packing ω low S p step product
      m.root links m' c' o sch (tables w o)
    let (es₁,ok₁) := verify 0 m.first c.first m.openings.1
    let (es₂,ok₂) := verify 1 m.second c.second m.openings.2
    some (finish ok₁ ok₂ (es₁ ++ es₂))
  | _, _, _ => none

def replay (S : Constraints) (m : SessionResponse Digest E E S) (c : SessionCoins E S)
    (sch : List Level := schedule S.m)
    (authenticate : CheckPath Digest := opens node leaf saltBits) : Option Bool :=
  replayWith lagrange skip pinned packing ω low S m c sch sessionDecision fun _ o levels =>
    opened node leaf saltBits (fun _ lv => 2 ^ lv.lanes) levels o authenticate

/-- Changing the path checker preserves the entire replay, even on
malformed transcripts. Each level checks its cap size before using it. -/
theorem replay_authenticate (S : Constraints) (m : SessionResponse Digest E E S)
    (c : SessionCoins E S) (sch : List Level) {authenticate : CheckPath Digest}
    (h : CheckPath.Agrees node leaf saltBits authenticate) :
    replay lagrange skip pinned packing ω node leaf saltBits low S m c sch authenticate =
      replay lagrange skip pinned packing ω node leaf saltBits low S m c sch := by
  simp only [replay, replayWith, Arithmetic.reload, Circuit.Program.deserialize_serialize, checkWith,
    checkOpeningWith, opened_eq node leaf saltBits h]

theorem replay_checks (S : Constraints) (m : SessionResponse Digest E E S) (c : SessionCoins E S) :
    replay lagrange skip pinned packing ω node leaf saltBits low S m c =
      let links := fun i => (link S c.points i).lift (A := E)
      let verify := trial S (sumchecks S) Lanes.step Lanes.accumulate m.root links
      some (verify m.first c.first m.openings.1 &&
        verify m.second c.second m.openings.2) := by
  simp only [replay, replayWith, Arithmetic.reload, Circuit.Program.deserialize_serialize, check,
    sessionDecision, List.all_append, Option.some.injEq]
  ac_rfl

/-- The check of a decoded transcript only needs the constraints. It also
applies to a statement read from a file, before relating it to a circuit. -/
theorem replay_eq (S : Constraints) (m : SessionResponse Digest E E S) (c : SessionCoins E S) :
    replay lagrange skip pinned packing ω node leaf saltBits low S m c =
      let r := equations lagrange skip pinned packing ω node leaf saltBits low S m c
      some (r.2.2 && r.1.all (fun e => decide (e.1 = e.2)) &&
        r.2.1.all fun p => decide (p.claim = p.a * p.b)) := by
  rw [replay_checks]
  simp only [Option.some.injEq,
    equations,check_eq,List.all_cons,List.all_nil,List.all_append,Bool.and_true]
  ac_rfl

theorem replay_iff (S : Constraints) (m : SessionResponse Digest E E S) (c : SessionCoins E S) :
    replay lagrange skip pinned packing ω node leaf saltBits low S m c = some true ↔
      let r := equations lagrange skip pinned packing ω node leaf saltBits low S m c
      Hold r.1 ∧ (∀ p ∈ r.2.1, p.Holds) ∧ r.2.2 = true := by
  rw [replay_eq]
  simp only [Option.some.injEq, Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq,
    Hold, Product.Holds, and_assoc, and_left_comm, and_comm]

variable {Op : Nat → Type} {Blind : Type} {width : Nat} {D : CircuitDescription Op}
  {commit : Commitment Blind width} (constraints : DecidedStatement D commit → Constraints)

/-- Exact equality of the plain verifier's decision for any typed session.
No honest prover, valid opening or distribution of challenges is assumed. -/
theorem flock_eq (s : DecidedStatement D commit) (m : SessionResponse Digest E E (constraints s))
    (c : SessionCoins E (constraints s)) :
    replay lagrange skip pinned packing ω node leaf saltBits low (constraints s) m c =
      some (flock D commit constraints lagrange skip pinned packing ω node leaf saltBits low s m c) := by
  exact replay_eq lagrange skip pinned packing ω node leaf saltBits low (constraints s) m c

/-- Equality of decision functions lets the same completeness and extraction
games use the reloaded verifier. In particular, applying Option.any to
an interrupted response still rejects, and the extractor sees the same transcript. -/
theorem verifier_eq (s : DecidedStatement D commit) :
    (fun m c => (replay lagrange skip pinned packing ω node leaf saltBits low (constraints s) m c).getD false) =
      flock D commit constraints lagrange skip pinned packing ω node leaf saltBits low s := by
  funext m c
  rw [flock_eq]
  rfl

end Constructions.FlockTyped.Plain
