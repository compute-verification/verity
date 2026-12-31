module

public import Proofs.Constructions.FlockTyped.Example.Run
public import Proofs.Constructions.FlockTyped.MaskedCompleteness
public import Proofs.Constructions.FlockTyped.MaskedVerify

/-! The seven-gate statement, under a toy commitment with no security, through the library's `maskedSession` and
`maskedFlock` at the deployed field, domain and hashes. Its coins and the prover's tape are a fixed stream, for a run
only. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Example
open Verity Verity.Security Deployed
open _root_.Flock (F128)

/-- `count` bits of the fixed stream from its word `start`. -/
def streamBits (start count : ℕ) : List Bool := (List.range count).map fun i => stream (start + i) &&& 1 == 1

/-- A masked repetition's coins: `run`'s, the opening's at the masked schedule, the pair's and the inner argument's. -/
def maskedCoins (S : Constraints) (tag : ℕ) : MaskedCoins F128 S where
  plain := { Example.repetitionCoins S tag with opening := Example.openingCoins S (tag + 100) (hiddenSchedule S.m) }
  pair := (⟨coin (tag + 200) 0, coin (tag + 200) 1⟩, ⟨coin (tag + 200) 2, coin (tag + 200) 3⟩)
  inner := ⟨coin (tag + 201) 0, coins (tag + 202) 10, coin (tag + 203) 0, coins (tag + 204) innerQueries⟩

def maskedSessionCoins (S : Constraints) : MaskedSessionCoins F128 S :=
  ⟨fun p j => coin 0 (100 * p + j), maskedCoins S 1000, maskedCoins S 2000⟩

/-- A repetition's pads, every salt of `saltBits` bits. -/
def pads (k saltBits tag : ℕ) : Pads F128 k where
  h i := coin tag i
  hPad i := coin (tag + 1) i
  μ i := coin (tag + 2) i
  μPad i := coin (tag + 3) i
  salts j := streamBits ((tag + 4) * 2 ^ 32 + j * saltBits) saltBits
  tauSalt := streamBits ((tag + 5) * 2 ^ 32) saltBits

/-- What the masked prover draws: the leaves' salts for both repetitions, the mask slot's bits, level 0's blinds and
    each repetition's pads. -/
def maskedTape (S : Constraints) (saltBits : ℕ) : MaskedTape F128 S where
  salts := streamBits 0 (tapeBits saltBits S)
  slot i := stream (2 ^ 40 + i) &&& 1 == 1
  blinds := ⟨fun e c => coin (3000 + e) c, fun l i => coin (3100 + l) i⟩
  pads r := pads (padCount S) saltBits (4000 + 10 * r.val)

/-- The tape holds the salts, as the masked session's laws ask. -/
theorem maskedTape_salted (S : Constraints) (saltBits : ℕ) : (maskedTape S saltBits).Holds saltBits := by
  simp [MaskedTape.Holds, Pads.Salted, maskedTape, pads, streamBits]

/-- `runMasked`'s session, on the block computed once, is the masked session on `encode`. -/
theorem maskedSession_block (least saltBits : ℕ) (tape : MaskedTape F128 (constraints toy statement least))
    (c : MaskedSessionCoins F128 (constraints toy statement least)) :
    maskedSession circuit toyCommitment (constraints toy · least)
        (fun _ _ => readBlock _ (block toy statement opening)) (maskSlot toy) lagrange skip pinned packing omega
        _root_.Flock.Zk.PAD_C hmNode hmLeaf hmTau saltBits innerPoint low statement opening tape c =
      maskedSession circuit toyCommitment (constraints toy · least) (encode toy · least) (maskSlot toy) lagrange skip
        pinned packing omega _root_.Flock.Zk.PAD_C hmNode hmLeaf hmTau saltBits innerPoint low statement opening tape c := by
  unfold maskedSession maskedResponse maskedWitness
  beta_reduce
  rw [show readBlock _ (block toy statement opening) = encode toy statement least opening from rfl]

/-- One run at 2^`least` bits, 25 or more, and `saltBits` a leaf: what `maskedFlock` decides of the honest masked
    session, or none where the prover stops. The deployed leaf takes 1536: `#eval runMasked 25 1536`. -/
def runMasked (least saltBits : ℕ) : IO (Option Bool) := do
  let S := constraints toy statement least
  IO.println s!"m = {S.m}, kLog = {S.kLog}, regions = {S.regions.length}"
  let c := maskedSessionCoins S
  let bits ← timed "block" fun _ => block toy statement opening
  let tape ← timed "tape" fun _ => maskedTape S saltBits
  let sent ← timed "masked session" fun _ => maskedSession circuit toyCommitment (constraints toy · least)
    (fun _ _ => readBlock _ bits) (maskSlot toy) lagrange skip pinned packing omega _root_.Flock.Zk.PAD_C hmNode hmLeaf
    hmTau saltBits innerPoint low statement opening tape c
  let some response := sent | return none
  some <$> timed "maskedFlock" fun _ => maskedFlock circuit toyCommitment (constraints toy · least) lagrange skip pinned
    packing omega _root_.Flock.Zk.PAD_C hmNode hmLeaf hmTau saltBits innerPoint low statement response c

end Constructions.FlockTyped.Example
