module

public import constructions.FlockTyped.PlainFront
public import constructions.FlockTyped.Session

/-! Repeat the same sumcheck program twice against the same commitment.
The rest of each verification uses Flock's ring switch and opening checks. -/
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
def check (S : Constraints) (program : Arithmetic.Circuit (Input S) Output)
    (cap : List Digest) (links : Fin (2 * S.regions.length) → Claim E E S)
    (m : RepetitionResponse Digest E E S) (c : RepetitionCoins E S) (o : Openings Digest)
    (sch : List Level := schedule S.m) : Bool :=
  let x := inputs lagrange skip pinned S m.zerocheck m.lincheck c.zerocheck c.lincheck (foldedRow lagrange S)
  let y := Arithmetic.run program x
  let (b,es,p) := resume lagrange pinned packing S links m.ringSwitch c (basisTable packing S) y
  let (opens,paths) := checkOpeningOn ω packing.pack low node leaf saltBits S cap b.total b.sums m.opening c.opening o sch
  paths && (es ++ opens).all (fun e => decide (e.1 = e.2)) && decide (p.1 = p.2)

local notation "trial" => check lagrange skip pinned packing ω node leaf saltBits low

theorem check_eq (S : Constraints) (cap : List Digest) (links : Fin (2 * S.regions.length) → Claim E E S)
    (m : RepetitionResponse Digest E E S) (c : RepetitionCoins E S) (o : Openings Digest) :
    trial S (sumchecks S) cap links m c o =
      let (es,p,paths) := checkRepetition lagrange skip pinned packing ω node leaf saltBits low S cap links m c o
      paths && es.all (fun e => decide (e.1 = e.2)) && decide (p.claim = p.a * p.b) := by
  have h := front_eq lagrange skip pinned packing S links m.zerocheck m.lincheck m.ringSwitch c
    (foldedRow lagrange S) (basisTable packing S)
  dsimp only at h
  simp only [check,h]
  rfl

/-- Serialize once per shape and reuse the decoded program for both
repetitions. Only our own compiler output is loaded. -/
def replay (S : Constraints) (m : SessionResponse Digest E E S) (c : SessionCoins E S)
    (sch : List Level := schedule S.m) : Option Bool :=
  let links := fun i => (link S c.points i).lift (A := E)
  match Circuit.Program.deserialize (Op := Arithmetic.Gate) (I := Input S) (O := Output)
      (sumchecks S).serialize with
  | none => none
  | some p => some (check lagrange skip pinned packing ω node leaf saltBits low S p m.root links m.first c.first m.openings.1 sch &&
      check lagrange skip pinned packing ω node leaf saltBits low S p m.root links m.second c.second m.openings.2 sch)

variable {Op : Nat → Type} {Blind : Type} {width : Nat} {D : CircuitDescription Op}
  {commit : Commitment Blind width} (constraints : DecidedStatement D commit → Constraints)

/-- Exact equality of the plain verifier's decision for any typed session.
No honest prover, valid opening or distribution of challenges is assumed. -/
theorem flock_eq (s : DecidedStatement D commit) (m : SessionResponse Digest E E (constraints s))
    (c : SessionCoins E (constraints s)) :
    replay lagrange skip pinned packing ω node leaf saltBits low (constraints s) m c =
      some (flock D commit constraints lagrange skip pinned packing ω node leaf saltBits low s m c) := by
  unfold replay
  rw [Circuit.Program.deserialize_serialize]
  simp only [Option.some.injEq,
    flock,equations,check_eq,List.all_cons,List.all_nil,List.all_append,Bool.and_true]
  ac_rfl

end Constructions.FlockTyped.Plain
