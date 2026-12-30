import Proofs.Constructions.FlockTyped.DeployedOpeningConverse6

/-! The converse at the deployed scheme (`ligerito_of_typed_hm96`), and what the deployed opening's soundness
(`FlockSoundness.Refine.ligerito_refines`) says of a run on which the typed check accepts (`refines_of_typed`). -/
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed.Converse
open Constructions.FlockTyped Constructions.FlockTyped.Deployed
open _root_.Flock (F128 F256 LigeritoProof Round LState MerkleScheme)
open _root_.Flock.RecAlgebra (RunsT RunsL Fits)
open FlockSoundness.Refine (origE)

/-- **The deployed opening accepts where the typed check accepts**, at `hm96-sha512/v1`: its words, node and leaf
(`word`, `hmNode`, `hmLeaf`) and salts of 1536 bits. -/
theorem ligerito_of_typed_hm96 (S : Constraints) (low : 22 ≤ S.m) (high : S.m ≤ 35) (sch : _root_.Flock.Schedule)
    (hsch : sch ∈ _root_.Flock.fast100 S.m) (cap : Array ByteArray) (p : LigeritoProof)
    (basisAtD : Array F256 → ℕ → Array F256) (b : Batched F128 F128 S) (C : Array (Array F128)) (k : ℕ)
    (hans : Answered S.m C k) (hshape : Shape S.m cap p)
    (hwidth : (basisAtD (origE (wides (lanesOf S.m (roundsOf C) k 0)) (levelArrays (lanesAfter S.m (roundsOf C) k)))
      (lastCols S.m)).size = 2 ^ lastCols S.m)
    (hbasis : ∀ y < 2 ^ lastCols S.m, (basisAtD (origE (wides (lanesOf S.m (roundsOf C) k 0))
      (levelArrays (lanesAfter S.m (roundsOf C) k))) (lastCols S.m))[y]! =
        wide (Constructions.FlockTyped.basisAt (S.m - 7) (fun y => if h : y < 2 ^ (S.m - 7) then b.basis ⟨y, h⟩ else 0)
          (origT (lanesOf S.m (roundsOf C) k 0) (lanesAfter S.m (roundsOf C) k) ++ bitsT (lastCols S.m) y)))
    (hhold : Hold (checkOpening omega packing.pack (fun x : F128 => x.lo.toNat) hmNode hmLeaf 1536 S
      (cap.toList.map root) b (openingResponse S.m p) (openingCoins S.m (roundsOf C) k) (openingsOf S.m word p)).1)
    (hbit : (checkOpening omega packing.pack (fun x : F128 => x.lo.toNat) hmNode hmLeaf 1536 S (cap.toList.map root) b
      (openingResponse S.m p) (openingCoins S.m (roundsOf C) k) (openingsOf S.m word p)).2 = true) :
    RunsT C (_root_.Flock.ligerito MerkleScheme.hm96Sha512 sch b.total cap p basisAtD) k
      (startAt S.m k (levelsAt S.m - 1) + 7) () :=
  ligerito_of_typed hm96_hashes (by decide) packing.pack pack_word S low high sch hsch cap p basisAtD b C k hans
    hshape hwidth hbasis hhold hbit

end Constructions.FlockTyped.Deployed.Converse
