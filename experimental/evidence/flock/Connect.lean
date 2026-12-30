import evidence.legacy.Verity
import evidence.legacy.Constructions.Flock.Protocol
import evidence.Constructions.Flock.Plain
import evidence.legacy.Runtime
import evidence.Constructions.Subset

/- One SPOT stage over the fixed CPU profile. Rust owns the rounds inside
   the Flock session. Both recorded and fresh runs use Plain.check. -/
namespace Connect
open Verity Verity.Flock.Plain
open Lean (Json)

def population := 32
def count := 16
def bound : Nat := 2^20

abbrev Root := Bits 512
abbrev Coins := Bits (8 * SPOT.challengeBytes population count)
abbrev Proofs := Fin 2 → Bits (8 * bound)

def commitment (p : Profile) := _root_.Flock.Sha512.hash p.files.publicFile

/-- Derive the selection before the session starts. The profile stays fixed. -/
def derive (p : Profile) (root : Root) (coins : Coins) : Option Json := do
  guard (p.population = population)
  guard ((commitment p).data = (Bits.toBytes root).data)
  let ids ← SPOT.subset population count (Bits.toBytes coins)
  return subset population ids

theorem pinned (p : Profile) (root : Root) (coins : Coins) (sample : Json)
    (h : derive p root coins = some sample) :
    p.population = population ∧ commitment p = Bits.toBytes root ∧
    ∃ ids, SPOT.subset population count (Bits.toBytes coins) = some ids ∧
      sample = subset population ids := by
  unfold derive at h
  simp only [guard,bind,Option.bind_eq_some_iff] at h
  split at h <;> simp_all
  obtain ⟨hd,ids,selection,eq⟩ := h
  exact ⟨ByteArray.ext hd,ids,selection,eq.symm⟩

#print axioms pinned

abbrev Frames := Bits (8*bound) × Bits (8*bound)

structure Input where
  root : Root
  frames : Proofs

abbrev Roles := Exchange.roles Input Unit Unit Unit

def choose (p : Profile) : Exchange.Script Roles (Exchange.Expr (Option Json)) := do
  let root ← Exchange.publish (pure fun w => .pure w.root)
  let c ← Exchange.random (8*SPOT.challengeBytes population count)
  return derive p <$> root <*> c

def audit (p : Profile) (check : Json → Frames → Bool) : Exchange.Script Roles Unit := do
  let st ← choose p
  Exchange.flock Exchange.prover (fun i w => some (w.frames i)) (fun x a b => check x (a,b)) st

/-- Evaluate the projected verifier on four arbitrary, correctly routed
    messages. No hypothesis about the prover's computation is needed. -/
def verdict (check : Json → Frames → Bool) (x : Profile)
    (root : Root) (coins : Coins) (proofs : Proofs) : Option Bool :=
  let v := (Exchange.build (audit x check)).project Exchange.verifier
  let sent := fun (i : Nat) {n : Nat} (b : Bits n) =>
    (⟨⟨⟨i,n⟩,i,Exchange.prover,[Exchange.verifier]⟩,some b⟩ : Exchange.Packet)
  let t := v.receive 0 {} [] [sent 0 root]
  let c : Exchange.Packet :=
    ⟨⟨⟨1,_⟩,1,Exchange.verifier,[Exchange.prover]⟩,some coins⟩
  let t := v.receive 1 t [c] []
  let t := v.receive 2 t [] [sent 2 (proofs 0)]
  let t := v.receive 3 t [] [sent 3 (proofs 1)]
  (v.decide 4 () t).verdict

theorem checked (check : Json → Frames → Bool) (x : Profile)
    (root : Root) (coins : Coins) (proofs : Proofs) :
    verdict check x root coins proofs = some true ↔
      ∃ st, derive x root coins = some st ∧ check st (proofs 0,proofs 1) = true := by
  change some ((derive x root coins).any (fun st => check st (proofs 0,proofs 1))) = some true ↔ _
  cases derive x root coins <;> simp

/-- A successful replay invoked the reference verifier with both decoded
    frames and a table prepared for exactly the sample derived above. -/
theorem verified (p : Profile) (text : String)
    (root : Root) (coins : Coins) (proofs : Proofs)
    (ok : verdict (fun st h => (check p st text (n := bound) h).isOk)
      p root coins proofs = some true) :
    ∃ st payload spec t, derive p root coins = some st ∧
      decode p (n := bound) (proofs 0,proofs 1) = .ok payload ∧
      setup p st = .ok (spec,t) ∧
      _root_.Flock.verify spec #[_root_.Flock.Setup.ofCircuit t] text payload = .ok () := by
  obtain ⟨st,hs,h⟩ := (checked (fun st h => (check p st text (n := bound) h).isOk) p root coins proofs).mp ok
  change (check p st text (n := bound) (proofs 0,proofs 1)).isOk = true at h
  unfold check at h
  cases d : decode p (n := bound) (proofs 0,proofs 1) with
  | error => rw [d] at h; contradiction
  | ok payload =>
    rw [d] at h
    change (verify p st text payload).isOk = true at h
    unfold verify at h
    dsimp only at h
    split at h
    case isFalse => contradiction
    cases e : setup p st with
    | error => rw [e] at h; contradiction
    | ok pair =>
      obtain ⟨spec,t⟩ := pair
      refine ⟨st,payload,spec,t,hs,rfl,e,?_⟩
      rw [e] at h
      simp only [bind, Except.bind] at h
      cases v : _root_.Flock.verify spec #[_root_.Flock.Setup.ofCircuit t] text payload with
      | error => rw [v] at h; contradiction
      | ok => rfl

#print axioms verified

end Connect
