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

namespace Verity.Constructions.Pouw

open PouwCommit _root_.Pouw.PearlC _root_.Pouw.PearlPlus.Bridge _root_.Pouw.PearlPlus.Sample
open PouwVerifier.PearlPlus Properties.Pouw.PearlPlus

variable {Q R S : Type}

/-- The tile check's two accepting outcomes: every check passes, or only the inert-work bound fails. An accepted run may
hold tiles of the second kind only under `over_cap` `uncredited`, and credits them nothing. -/
def Accepted (p : Pass) (tid : ℕ) (o : TileOpening) : Prop :=
  checkTile p (noiseOf p tid) tid o = .pass ∨ ∃ why, checkTile p (noiseOf p tid) tid o = .overInertBound why

/-- Each record of the passes is a call of `U` that `τ` commits, with the record's shape and fixed operand: `RunLayout`'s
`unit`. Its other two fields, the 64 × 64 tiles and one record a call, a planned served run has (`Committed.layout`). -/
def Laid (passes : List Pass) (U : Workload) (τ : Trace) : Prop :=
  ∀ p ∈ passes, ∀ r ∈ p.records, r.matmul.index < U.layout.N ∧
    (U.layout.shape r.matmul.index).m = r.matmul.m ∧ (U.layout.shape r.matmul.index).k = r.matmul.k ∧
    (U.layout.shape r.matmul.index).n = r.matmul.n ∧ U.layout.fixedId r.matmul.index = r.matmul.weight ∧
    (τ r.matmul.index).isSome

/-- **What the commitments stand for.** The workload `U` (shapes and fixed operands `B`) and the trace `τ` (each call's
`A`, tickets and products) are the values behind the run's roots: the passes' records are `U`'s calls that `τ` commits,
the game's salt and roots are the passes', and every tile that can be opened at all has a reference opening `ref` to
`τ`'s values. A second opening to other values is a collision (`Break`), not an exception to this structure. -/
structure Committed (saltOf : S → List ℕ) (rootOf : ℕ → List ℕ) (s : S) (passes : List Pass) (U : Workload)
    (τ : Trace) (ref : ℕ → ℕ → TileOpening) : Prop where
  unit : Laid passes U τ
  salt : ∀ p ∈ passes, bytesNat p.salt = saltOf s
  root : ∀ p ∈ passes, ∀ r ∈ p.records,
    bytesNat ((p.weightRoots.lookup r.matmul.weight).getD ByteArray.empty) = rootOf r.matmul.weight
  opened : ∀ pi p tid o g c, passes[pi]? = some p → Accepted p tid o → TileOf p tid U g →
    τ ((auditTiling 64 64 U.layout).unit g) = some c →
      Accepted p tid (ref pi tid) ∧ OpensCommitted p tid (ref pi tid) U ((auditTiling 64 64 U.layout).unit g) c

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

/-- **An explicit collision**: a message hashed in checking the prover's opening of some tile collides with one hashed in
checking the reference opening, or in digesting the committed words. -/
def Break (passes : List Pass) (opener : ℕ → ℕ → Except String TileOpening) (U : Workload) (τ : Trace)
    (ref : ℕ → ℕ → TileOpening) : Prop :=
  ∃ pi p tid o g c, passes[pi]? = some p ∧ opener pi tid = .ok o ∧ TileOf p tid U g ∧
    τ ((auditTiling 64 64 U.layout).unit g) = some c ∧
    Collides (· ∈ tileHashed p tid o) (· ∈ tileHashed p tid (ref pi tid) ++ commitHashed p tid c)

/-- **A good tile** of the run, at the served semantics (`semH3`) and the inert-work share 1/400: every fixed-operand row
passes the rules, every ticket and product word on a credited row is the salted product's, the replayed inert work is
within its bound (`TileGood`), and the record's declaration is consistent with it (`declOK`). -/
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
quantity of the declared computation. That the prover *spent* them is a statement about its machine (`CostAssumption`). -/
def CreditClaim (saltOf : S → List ℕ) (rootOf : ℕ → List ℕ) (H : Q → R) (s : S) (passes : List Pass) (U : Workload)
    (τ : Trace) (credited : ℕ) : Prop :=
  (credited : ℚ) ≤ (1 - share) *
    (((cells passes).filter fun c => GoodCell saltOf rootOf H s passes U τ c).map fun c => (cellMacs c : ℚ)).sum

/-- **The cost assumption**, TT_OUT(1/400) per audit tile at the H100 record under rev1 and the served semantics: except
with probability `(q + N)/2^128`, a prover that spends `T` (one unit is one dense FP8 multiply-accumulate) and asks the
oracle at most `q` times commits good tiles whose credit is at most `T/(1 − 1/400)`.

**Reported refuted.** `security/lean-audit.json` holds it open and records beside it: "TT_OUT rev1 is refuted by the
proofs red team's rating". Whatever takes it as a hypothesis is conditional on a statement believed false as it stands. -/
def CostAssumption [Fintype Q] [DecidableEq Q] [Fintype R] [Fintype S] (CM : CostModel Q R S) (saltOf : S → List ℕ)
    (rootOf : ℕ → List ℕ) : Prop :=
  Assumptions.TTOutTilePearlCH100Rev1 CM (semH3 saltOf rootOf) (1 / 400)

end Verity.Constructions.Pouw
