import Proofs.Constructions.FlockTyped.DeployedOpeningConverseRun
import Proofs.Flock.Soundness.Refine.LigeritoRun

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

open FlockSoundness FlockSoundness.Model FlockSoundness.Game FlockSoundness.Accounting FlockSoundness.Refine in
/-- **What the deployed opening's soundness says where the typed check accepts** (`ligerito_refines` on
`ligerito_of_typed`): at the openings the proof carries (its opened rows, any digests `ds`), on every well-formed
record whose rounds from k are the coins and retained the bytes the deployed opening frames, the model's compiled
opening, played with the proof's messages and those rounds, ends as `ligerito_refines` concludes. -/
theorem refines_of_typed {ms : MerkleScheme} {word : F128 → Word} {node : Root → Root → Root}
    {leaf : List Word → List Bool → Root} (hh : Hashes ms word node leaf) (salted : ms.saltBytes ≠ 0)
    (pack : Word → F128) (hpw : ∀ x, pack (word x) = x) (S : Constraints) (low : 22 ≤ S.m) (high : S.m ≤ 35)
    (sch : _root_.Flock.Schedule) (hsch : sch ∈ _root_.Flock.fast100 S.m) (cap : Array ByteArray)
    (p : LigeritoProof) (basisAtD : Array F256 → ℕ → Array F256) (b : Batched F128 F128 S)
    (C : Array (Array F128)) (k : ℕ) (hans : Answered S.m C k) (hshape : Shape S.m cap p)
    (hwidth : (basisAtD (origE (wides (lanesOf S.m (roundsOf C) k 0)) (levelArrays (lanesAfter S.m (roundsOf C) k)))
      (lastCols S.m)).size = 2 ^ lastCols S.m)
    (hbasis : ∀ y < 2 ^ lastCols S.m, (basisAtD (origE (wides (lanesOf S.m (roundsOf C) k 0))
      (levelArrays (lanesAfter S.m (roundsOf C) k))) (lastCols S.m))[y]! =
        wide (Constructions.FlockTyped.basisAt (S.m - 7)
          (fun y => if h : y < 2 ^ (S.m - 7) then b.basis ⟨y, h⟩ else 0)
          (origT (lanesOf S.m (roundsOf C) k 0) (lanesAfter S.m (roundsOf C) k) ++ bitsT (lastCols S.m) y)))
    (hhold : Hold (checkOpening omega pack (fun x : F128 => x.lo.toNat) node leaf (8 * ms.saltBytes) S
      (cap.toList.map root) b (openingResponse S.m p) (openingCoins S.m (roundsOf C) k) (openingsOf S.m word p)).1)
    (hbit : (checkOpening omega pack (fun x : F128 => x.lo.toNat) node leaf (8 * ms.saltBytes) S (cap.toList.map root)
      b (openingResponse S.m p) (openingCoins S.m (roundsOf C) k) (openingsOf S.m word p)).2 = true)
    {D : Type} (r : ℕ) (bM : ℕ → FlockLevel3.GF128) (capD : Array ByteArray → Cap D) (ds : ℕ → ℕ → List D)
    (P : ByteArray) :
    ∃ (P' : ByteArray) (F : ℕ → ByteArray), ∀ rs, Fits C F rs k (startAt S.m k (levelsAt S.m - 1) + 7) →
      RoundsWF rs →
      ∃ (pend : PendL FlockLevel3.GF128 D) (initCh : Array F256) (levels : Array (Array F256))
        (stF stF' : LState) (tF : _root_.Flock.Transcript),
        tF.rounds = rs ∧ k ≤ tF.k ∧
        Plays fOf (Model.ligeritoC execArith r (schedOf sch) (fOf b.total) bM) (ligMsgs p capD sch)
          (consumed rs k tF.k) pend ∧
        pend.caps = (List.range (sch.levels.size - 1)).map (fun j => capD p.recursiveCaps[j]!) ∧
        (∀ req ∈ pend.reqs, ReqOK ms sch cap p req) ∧
        initCh.size = sch.k0 ∧ levels.size = sch.levels.size - 1 ∧ (∀ l ∈ levels.toList, l.size = 4) ∧
        p.finalProof.yr.size = 2 ^ (sch.ext + 1) ∧ (∀ cs ∈ stF.conss.toList, cs.pos.size ≤ 2 ^ cs.alpha.size) ∧
        finalProg p basisAtD sch.n initCh levels sch.ext stF tF =
          .ok (((), stF'), ⟨rs, startAt S.m k (levelsAt S.m - 1) + 7, P'⟩) ∧
        pend.verdict (fun _ ℓ j => (((openAt p (sch.levels.size - 1) ℓ).1)[j]!.toList.map fOf, ds ℓ j)) =
          Model.finalCheck execArith (sch.m - 7) bM (initCh.toList.map gOf)
            (levels.toList.map fun l => l.toList.map gOf) (stF.oods.toList.map oodOf) (stF.conss.toList.map consOf)
            sch.ext (yrOf p sch.ext) (gOf stF.s) := by
  obtain ⟨-, hrun⟩ := ligerito_of_typed hh salted pack hpw S low high sch hsch cap p basisAtD b C k hans hshape hwidth
    hbasis hhold hbit
  obtain ⟨P', F, hF⟩ := hrun P
  obtain ⟨-, -, -, hsz, hdim, -, hlv⟩ := matches_of S.m low high sch hsch
  refine ⟨P', F, fun rs hfit hwf => ?_⟩
  exact FlockSoundness.Refine.ligerito_refines ms sch b.total cap p basisAtD r bM capD _ hdim
    (fun i hi => (hlv i (hsz ▸ hi)).1)
    (fun i hi => FlockSoundness.Refine.fast100_alpha S.m sch hsch _
      (by unfold Array.getD; rw [dite_eq_left hi]; exact Array.getElem_mem hi))
    (fun _ _ _ _ => rfl) (t := ⟨rs, k, P⟩) hwf (hF rs hfit)

end Constructions.FlockTyped.Deployed.Converse
