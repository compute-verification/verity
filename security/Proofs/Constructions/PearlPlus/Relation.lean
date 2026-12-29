module

public import Proofs.Constructions.Binding
public import Proofs.Pouw.PearlPlus.Cap
public import Definitions.Pouw.Assumptions.PearlC.TTOutRev1

/-!
# PoUW, the relation: good tiles, and the work the published number stands for

A run commits matrix products `C = A·Bᵀ` in 64 × 64 tiles. The verifier asks for a few tiles, drawn by their credited
work. A tile is good (`GoodCell`) when its committed words are the salted product's and its record's declaration is
consistent with it. The published number is a count of multiply-accumulates: at most the good tiles' (`CreditClaim`).
-/

@[expose] public section

namespace Verity.Constructions.PearlPlus

open PouwCommit _root_.Pouw.PearlC _root_.Pouw.PearlPlus.Bridge _root_.Pouw.PearlPlus.Sample
open PouwVerifier.PearlPlus Properties.Pouw.PearlPlus

variable {Q R S : Type}

/-- The tile check's two accepting outcomes: every check passes, or only the inert-work bound fails. An accepted run may
hold tiles of the second kind only under `over_cap` `uncredited`, and credits them nothing. -/
def Accepted (p : Pass) (tid : ℕ) (o : TileOpening) : Prop :=
  checkTile p (noiseOf p tid) tid o = .pass ∨ ∃ why, checkTile p (noiseOf p tid) tid o = .overInertBound why

/-! ## What checking a tile hashes -/

/-- The three kinds of rows a tile opens: its call's `A` rows, its fixed operand's `B` rows, and the leaf of its words. -/
inductive Side | a | b | leaf

/-- The rows a side opens. -/
def Side.openings (o : TileOpening) : Side → List LeafOpening
  | .a => o.a
  | .b => o.b
  | .leaf => [o.leaf]

/-- The tree they open in, for a tile of the call `u`. -/
def Side.tree (p : Pass) (u : Matmul) : Side → Except String RowsDomain
  | .a => rowsDomain (activationBinding p.salt u.index) u.index u.m HM96 false
  | .b => rowsDomain (weightBinding u.weight) (-2) u.n HM96 false
  | .leaf => transcriptDomain p.salt p.weightsRoot p.count HM96

/-- The messages SHA-512 hashes in checking one opening in the tree `d`. -/
def treeHashed (d : Except String RowsDomain) (o : LeafOpening) : List ByteArray :=
  match d with
  | .ok d => rowsHashed d o
  | .error _ => []

/-- The messages SHA-512 hashes in checking the opening `o` of tile `tid`: each side's paths, and the digest of its
words. -/
def tileHashed (p : Pass) (tid : ℕ) (o : TileOpening) : List ByteArray :=
  match p.tile? tid with
  | some (pos, _, _) =>
    ([.a, .b, .leaf] : List Side).flatMap (fun s => (s.openings o).flatMap (treeHashed (s.tree p p.records[pos]!.matmul))) ++
      leafHashed p tid o
  | none => []

/-- **A good tile**, at `semH3` and the inert-work share 1/400: its fixed rows pass the rules, its credited words are the salted
product's, its replayed inert work is within its bound (`TileGood`), and its declaration is consistent (`declOK`). -/
def GoodCell (saltOf : S → List ℕ) (rootOf : ℕ → List ℕ) (H : Q → R) (s : S) (passes : List Pass) (U : Workload)
    (τ : Trace) (c : Cell) : Prop :=
  gOf U.layout c ∈ goodDeclTiles (protocolH3 saltOf rootOf (1 / 400)) (tilesH3 saltOf rootOf (1 / 400)) U H s τ
    (decOf passes)

/-- The multiply-accumulates a tile's record credits: credited rows times credited columns times the kept width. -/
def cellMacs (c : Cell) : ℕ := (c.r.credited c.rows c.cols).1.length * (c.r.credited c.rows c.cols).2.length * c.r.kKept

/-- The inert-work share the credit takes off, the code's `Rule.INERT_BOUND_NUM / Rule.INERT_BOUND_DEN`. -/
def share : ℚ := mkRat Rule.INERT_BOUND_NUM Rule.INERT_BOUND_DEN

theorem share_eq : share = 1 / 400 := by
  rw [share, Rat.mkRat_eq_div]; norm_num [Rule.INERT_BOUND_NUM, Rule.INERT_BOUND_DEN]

open Classical in
/-- **The credit claim**: the published number is at most `1 − share` (1 − 1/400) of the multiply-accumulates of the good tiles, a
quantity of the declared computation. That the prover *spent* them is a statement about its machine. -/
def CreditClaim (saltOf : S → List ℕ) (rootOf : ℕ → List ℕ) (H : Q → R) (s : S) (passes : List Pass) (U : Workload)
    (τ : Trace) (credited : ℕ) : Prop :=
  (credited : ℚ) ≤ (1 - share) *
    (((cells passes).filter fun c => GoodCell saltOf rootOf H s passes U τ c).map fun c => (cellMacs c : ℚ)).sum

end Verity.Constructions.PearlPlus
