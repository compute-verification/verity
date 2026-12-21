import Constructions.Flock.Plain
import SPOT
import Constructions.Subset

/- One SPOT level over the fixed CPU profile. Rust owns the rounds inside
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
  guard ((commitment p).data = (bytesOfBits root).data)
  let ids ← SPOT.subset population count (bytesOfBits coins)
  return subset population ids

theorem pinned (p : Profile) (root : Root) (coins : Coins) (sample : Json)
    (h : derive p root coins = some sample) :
    p.population = population ∧ commitment p = bytesOfBits root ∧
    ∃ ids, SPOT.subset population count (bytesOfBits coins) = some ids ∧
      sample = subset population ids := by
  unfold derive at h
  simp only [guard,bind,Option.bind_eq_some_iff] at h
  split at h <;> simp_all
  obtain ⟨hd,ids,selection,eq⟩ := h
  exact ⟨ByteArray.ext hd,ids,selection,eq.symm⟩

#print axioms pinned

abbrev Frames := Bits (8*bound) × Bits (8*bound)

def child (check : Json → Frames → Bool) :=
  Verity.Flock.proofs (O := Done) (8*bound) check

def choose :=
  SPOT.level (O := Done) 512 (8*SPOT.challengeBytes population count)
    (fun _ (w : Root × Proofs) => .pure w.1) derive

def audit (check : Json → Frames → Bool) :=
  choose.andThen (Parties.prove (fun _ w => w.2) (child check))

theorem checked (check : Json → Frames → Bool) (x : Profile)
    (root : Root) (coins : Coins) (proofs : Proofs) :
    (audit check).verify x ((root,coins),proofs 0,proofs 1) = true ↔
      ∃ st, derive x root coins = some st ∧
        check st (proofs 0,proofs 1) = true := by
  exact Parties.valid (fun _ (w : Root × Proofs) => w.2) (child check) (derive x root coins)
    (proofs 0, proofs 1)

/-- A successful replay invoked the reference verifier with both decoded
    frames and a table prepared for exactly the sample derived above. -/
theorem verified (p : Profile) (text : String)
    (root : Root) (coins : Coins) (proofs : Proofs)
    (ok : (audit (fun st h => (check p st text (n := bound) h).isOk)).verify p
      ((root,coins),proofs 0,proofs 1) = true) :
    ∃ st payload spec t, derive p root coins = some st ∧
      decode p (n := bound) (proofs 0,proofs 1) = .ok payload ∧
      setup p st = .ok (spec,t) ∧
      _root_.Flock.verify spec #[_root_.Flock.Setup.ofCircuit t] text payload = .ok () := by
  obtain ⟨st,hs,h⟩ := (checked _ _ _ _ _).mp ok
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
