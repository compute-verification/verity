module

public import Proofs.Constructions.PearlPlus.Sound

/-!
# PoUW, what is open of the honest prover

Completeness against the deployed check is not proved. The two statements it needs, each a `Prop` with no proof and read
by no theorem; `pearl-prove` evaluates runs of the honest prover the check accepts.

* `AdmissibleForms`: the one fact about the check's arithmetic that an honest prover needs and no theorem gives.
* `HonestRunAccepted`: an honest run of any servable workload is planned and accepted with openings of its honest values.
-/

@[expose] public section

namespace Verity.Constructions.PearlPlus

open PouwVerifier.PearlPlus Properties.Pouw.PearlPlus
open _root_.Pouw.PearlC _root_.Pouw.PearlPlus _root_.Pouw.PearlPlus.Bridge _root_.Pouw.PearlPlus.Sample _root_.Pouw.Fp8Atom

/-- A row of `k` finite words that passes the rules. -/
def AdmissibleRow (k : ℕ) (b : ByteArray) : Prop :=
  ∃ x s ρw αw βw, Words.parseRow b k = .ok x ∧ Words.s5Stats x = .ok (s, ρw, αw, βw) ∧ Rule.rowPasses ρw αw x = true

/-- **Open: admissible operands always form**: noise, encoding and FP32 chain return values, none non-finite, at every salt and root.
The chain's overflow bound and the peel's, at the rules' scale α, have no proof; without it `checkTile` fails an honest tile. -/
def AdmissibleForms : Prop :=
  ∀ (salt rootB : ByteArray) (index k : ℕ) (rows cols : List ℕ) (aRows bRows : List ByteArray),
    0 < k → k ≤ 2 ^ 16 → 128 ∣ k → aRows.length = rows.length → bRows.length = cols.length →
    (∀ b ∈ aRows ++ bRows, AdmissibleRow k b) →
    ∃ wn ops ch, Words.fixedNoise salt rootB k = .ok wn ∧
      Words.encode salt rootB wn index k rows aRows cols bRows = .ok ops ∧ Words.checked ops = .ok ch

variable {Q R S : Type}

/-- Each record of the passes is a call of `U` that `τ` commits, with the record's shape and fixed operand: `RunLayout`'s
`unit`. Its other two fields, the 64 × 64 tiles and one record a call, a planned served run has (`layout_of`). -/
def Laid (passes : List Pass) (U : Workload) (τ : Trace) : Prop :=
  ∀ p ∈ passes, ∀ r ∈ p.records, r.matmul.index < U.layout.N ∧
    (U.layout.shape r.matmul.index).m = r.matmul.m ∧ (U.layout.shape r.matmul.index).k = r.matmul.k ∧
    (U.layout.shape r.matmul.index).n = r.matmul.n ∧ U.layout.fixedId r.matmul.index = r.matmul.weight ∧
    (τ r.matmul.index).isSome

/-- An honest prover's openings: on every tile of `τ`'s units, accepted and of `τ`'s values. -/
def HonestOpens (passes : List Pass) (U : Workload) (τ : Trace) (hon : ℕ → ℕ → TileOpening) : Prop :=
  ∀ (pi : ℕ) (p : Pass) (tid g : ℕ) (c : Commit), passes[pi]? = some p → TileOf p tid U g → τ ((auditTiling 64 64 U.layout).unit g) = some c →
    Accepted p tid (hon pi tid) ∧ OpensCommitted p tid (hon pi tid) U ((auditTiling 64 64 U.layout).unit g) c

/-- A workload and activations a served run can carry. The check refuses a run that breaks any clause: a shape outside its
domain, two shapes for one fixed operand, an id over 64 bits, or a tile with a row that isn't admissible. -/
structure Servable (U : Workload) (act : ℕ → Codes) : Prop where
  domain : pearlCDomainDev devH100 U.layout
  calls : 0 < U.layout.N ∧ U.layout.N ≤ 2 ^ 32
  shapes : ∀ u < U.layout.N, ({} : Scheme).domainReason
    ⟨u, (U.layout.shape u).m, (U.layout.shape u).k, (U.layout.shape u).n, U.layout.fixedId u⟩ = none
  operand : ∀ u < U.layout.N, U.layout.fixedId u < 2 ^ 64 ∧ ∀ v < U.layout.N, U.layout.fixedId u = U.layout.fixedId v →
    (U.layout.shape u).n = (U.layout.shape v).n ∧ (U.layout.shape u).k = (U.layout.shape v).k
  codes : (∀ u i l, act u i l < 2 ^ 32) ∧ ∀ w j l, U.fixed w j l < 2 ^ 32
  rows : ∀ u < U.layout.N,
    (∀ i < (U.layout.shape u).m, AdmissibleRow (U.layout.shape u).k (rowBytesOf (act u) (U.layout.shape u).k i)) ∧
    ∀ j < (U.layout.shape u).n,
      AdmissibleRow (U.layout.shape u).k (rowBytesOf (U.fixed (U.layout.fixedId u)) (U.layout.shape u).k j)

/-- **Open: an honest run of every servable workload is accepted**, a record of every call, over a trace `τ` of its honest values.
It needs `AdmissibleForms`, that an honest tree's openings verify, that `load` reads its manifest, and `semH3`'s words. -/
def HonestRunAccepted : Prop :=
  ∀ (H : Q → R) (s : S) (U : Workload) (act : ℕ → Codes), Servable U act →
    ∃ (i : Input) (pl : Plan) (hon : ℕ → ℕ → TileOpening) (sl : List ℕ) (rt : ℕ → List ℕ) (τ : Trace),
      plan i = .ok pl ∧ i.testInstance = false ∧ (check i fun pi tid => .ok (hon pi tid)).accept = true ∧
      (∀ u < U.layout.N, (∃ p ∈ pl.passes, ∃ r ∈ p.records, r.matmul.index = u) ∧
        ∃ c, τ u = some c ∧ c.act = act u ∧ ∀ a b, c.ticket a b < 2 ^ 32 ∧ c.useful a b < 2 ^ 32 ∧
          wordQ (c.ticket a b) = (protocolH3 (fun _ : S => sl) rt (1 / 400)).ticket H s U u (act u) a b ∧
          wordQ (c.useful a b) = (protocolH3 (fun _ : S => sl) rt (1 / 400)).useful H s U u (act u) a b) ∧
      Laid pl.passes U τ ∧ (∀ p ∈ pl.passes, bytesNat p.salt = sl) ∧
      (∀ p ∈ pl.passes, ∀ r ∈ p.records,
        bytesNat ((p.weightRoots.lookup r.matmul.weight).getD ByteArray.empty) = rt r.matmul.weight) ∧
      HonestOpens pl.passes U τ hon

end Verity.Constructions.PearlPlus
