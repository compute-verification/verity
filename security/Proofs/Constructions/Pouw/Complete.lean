module

public import Proofs.Constructions.Pouw.Sound

/-!
# PoUW, completeness: an honest run is accepted

* `accept_of_tiles`: a planned run whose every requested tile passes is accepted. With `accept_checks` this makes the
  verdict exactly the tiles' verdicts, up to tiles over their inert-work bound.
* `Servable`: the workloads and activations a served run can carry.
-/

@[expose] public section

namespace Verity.Constructions.Pouw

open PouwVerifier.PearlPlus Properties.Pouw.PearlPlus
open _root_.Pouw.PearlC _root_.Pouw.PearlPlus _root_.Pouw.PearlPlus.Bridge _root_.Pouw.PearlPlus.Sample _root_.Pouw.Fp8Atom

/-- **A planned run is accepted when each requested tile passes**, or is over its inert-work bound where the run's rule
leaves such a tile uncredited. -/
theorem accept_of_tiles {i : Input} {opener : ℕ → ℕ → Except String TileOpening} {pl : Plan} (hpl : plan i = .ok pl)
    (h : ∀ pi tid, (pi, tid) ∈ pl.todo → ∃ p o, pl.passes[pi]? = some p ∧ opener pi tid = .ok o ∧
      (checkTile p (noiseOf p tid) tid o = .pass ∨
        i.overInertBound = .uncredited ∧ ∃ why, checkTile p (noiseOf p tid) tid o = .overInertBound why)) :
    (check i opener).accept = true := by
  have hv : ∀ v ∈ replay pl opener, v.ok i.overInertBound = true := by
    intro v hv
    rw [replay_eq pl opener (passes_kconsistent hpl)] at hv
    obtain ⟨⟨pi, tid⟩, hm, rfl⟩ := List.mem_map.1 hv
    obtain ⟨p, o, hp, ho, hpass⟩ := h pi tid hm
    rw [verdictOf_at hp ho (hpass.imp_right And.right)]
    rcases hpass with h | ⟨hr, why, h⟩
    · simp only [TileVerdict.ok, h]
    · simp only [TileVerdict.ok, h, hr]
      rfl
  unfold check
  rw [hpl]
  dsimp only
  rw [ite_eq_left]
  rw [List.isEmpty_iff, List.filterMap_eq_nil_iff]
  exact fun v hm => ite_eq_left (hv v hm)

/-- A row of `k` finite words that passes the rules. -/
def AdmissibleRow (k : ℕ) (b : ByteArray) : Prop :=
  ∃ x s ρw αw βw, Words.parseRow b k = .ok x ∧ Words.s5Stats x = .ok (s, ρw, αw, βw) ∧ Rule.rowPasses ρw αw x = true

/-! ## What a served run carries -/

variable {Q R S : Type}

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

end Verity.Constructions.Pouw
