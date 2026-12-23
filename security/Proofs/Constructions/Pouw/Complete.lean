module

public import Proofs.Constructions.Pouw.Sound

/-!
# PoUW, completeness: an honest run is accepted

* `accept_of_tiles`: a planned run whose every requested tile passes is accepted. With `accept_checks` this makes the
  verdict exactly the tiles' verdicts, up to tiles over their inert-work bound.
* `AdmissibleForms`: **open**, the one fact about the check's arithmetic that an honest prover needs and no theorem gives.
* `committed_of`: `Committed` needs no reference opening as data. Over a layout, salt and roots, it holds with `refOf`,
  an accepted opening of `τ`'s values chosen where one exists, as soon as one exists wherever any accepted opening does
  (`Behind`). An honest prover's own openings (`HonestOpens`) give that (`committed_honest`).
* `HonestRunAccepted`: **open**, an honest run of any in-domain workload is planned and accepted with openings of its
  honest values. `honest_committed`: from it, `Committed` holds jointly with an accepted run.
-/

@[expose] public section

namespace Verity.Constructions.Pouw

open PouwVerifier.PearlPlus Properties.Pouw.PearlPlus
open _root_.Pouw.PearlC _root_.Pouw.PearlPlus _root_.Pouw.PearlPlus.Bridge _root_.Pouw.PearlPlus.Sample _root_.Pouw.Fp8Atom

/-- **A planned run whose every requested tile passes is accepted.** -/
theorem accept_of_tiles {i : Input} {opener : ℕ → ℕ → Except String TileOpening} {pl : Plan} (hpl : plan i = .ok pl)
    (h : ∀ pi tid, (pi, tid) ∈ pl.todo → ∃ p o, pl.passes[pi]? = some p ∧ opener pi tid = .ok o ∧
      checkTile p (noiseOf p tid) tid o = .pass) : (check i opener).accept = true := by
  have hv : ∀ v ∈ replay pl opener, v.ok i.overInertBound = true := by
    intro v hv
    rw [replay_eq pl opener (passes_kconsistent hpl)] at hv
    obtain ⟨⟨pi, tid⟩, hm, rfl⟩ := List.mem_map.1 hv
    obtain ⟨p, o, hp, ho, hpass⟩ := h pi tid hm
    have hp! : pl.passes[pi]! = p := by
      obtain ⟨hl, he⟩ := List.getElem?_eq_some_iff.1 hp
      rw [getElem!_pos pl.passes pi hl, he]
    have ht : ∃ y, p.tile? tid = some y := by
      cases ht : p.tile? tid with
      | some y => exact ⟨y, rfl⟩
      | none => unfold checkTile at hpass; rw [ht] at hpass; cases hpass
    obtain ⟨y, ht⟩ := ht
    simp only [verdictOf, hp!, ht, ho, TileVerdict.ok, hpass]
  unfold check
  rw [hpl]
  dsimp only
  rw [ite_eq_left]
  rw [List.isEmpty_iff, List.filterMap_eq_nil_iff]
  exact fun v hm => ite_eq_left (hv v hm)

/-- **Open: admissible operands always form.** On rows of `k` finite words that pass the rules, the check's noise, encoding
and FP32 chain return values and no word is rejected as non-finite, whatever the salt and root. It is open because the
overflow bound of the chain and the peel at the rules' scale α has no proof. `accept_of_tiles` needs it: `checkTile` fails
a tile whose words don't form (`inadmissible inputs`), however honest its prover. -/
def AdmissibleForms : Prop :=
  ∀ (salt rootB : ByteArray) (index k : ℕ) (rows cols : List ℕ) (aRows bRows : List ByteArray),
    0 < k → k ≤ 2 ^ 16 → 128 ∣ k → aRows.length = rows.length → bRows.length = cols.length →
    (∀ b ∈ aRows ++ bRows, ∃ x s ρw αw βw, Words.parseRow b k = .ok x ∧ Words.s5Stats x = .ok (s, ρw, αw, βw) ∧
      Rule.rowPasses ρw αw x = true) →
    ∃ wn ops ch, Words.fixedNoise salt rootB k = .ok wn ∧
      Words.encode salt rootB wn index k rows aRows cols bRows = .ok ops ∧ Words.checked ops = .ok ch

/-! ## `Committed` from the values -/

variable {Q R S : Type}

/-- Every tile of `τ`'s units that the check accepts at all has an accepted opening of `τ`'s values. -/
def Behind (passes : List Pass) (U : Workload) (τ : Trace) : Prop :=
  ∀ (pi : ℕ) (p : Pass) (tid : ℕ) (o : TileOpening) (g : ℕ) (c : Commit), passes[pi]? = some p → Accepted p tid o →
    TileOf p tid U g →
    τ ((auditTiling 64 64 U.layout).unit g) = some c →
      ∃ o', Accepted p tid o' ∧ OpensCommitted p tid o' U ((auditTiling 64 64 U.layout).unit g) c

open Classical in
/-- The reference opening of tile `tid` of pass `pi`: an accepted opening of `τ`'s values, where one exists. -/
noncomputable def refOf (passes : List Pass) (U : Workload) (τ : Trace) (pi tid : ℕ) : TileOpening :=
  if h : ∃ o g c, Accepted passes[pi]! tid o ∧ TileOf passes[pi]! tid U g ∧
      τ ((auditTiling 64 64 U.layout).unit g) = some c ∧
      OpensCommitted passes[pi]! tid o U ((auditTiling 64 64 U.layout).unit g) c then h.choose else default

/-- A tile's audit unit is its record's call, whichever audit tile it is. -/
theorem tileOf_unit {p : Pass} {tid g g' : ℕ} {U : Workload} (h : TileOf p tid U g) (h' : TileOf p tid U g') :
    (auditTiling 64 64 U.layout).unit g = (auditTiling 64 64 U.layout).unit g' := by
  obtain ⟨pos, rows, cols, ht, -, hu, -⟩ := h
  obtain ⟨pos', rows', cols', ht', -, hu', -⟩ := h'
  rw [ht, Option.some.injEq, Prod.mk.injEq] at ht'
  rw [hu, hu', ht'.1]

/-- **`Committed` with the reference openings built from `τ`.** -/
theorem committed_of {saltOf : S → List ℕ} {rootOf : ℕ → List ℕ} {s : S} {passes : List Pass} {U : Workload}
    {τ : Trace} (hL : RunLayout passes U τ) (hs : ∀ p ∈ passes, bytesNat p.salt = saltOf s)
    (hr : ∀ p ∈ passes, ∀ r ∈ p.records,
      bytesNat ((p.weightRoots.lookup r.matmul.weight).getD ByteArray.empty) = rootOf r.matmul.weight)
    (hB : Behind passes U τ) : Committed saltOf rootOf s passes U τ (refOf passes U τ) := by
  refine ⟨hL, hs, hr, fun pi p tid o g c hp ho hof hc => ?_⟩
  have hp! : passes[pi]! = p := by rw [List.getElem!_eq_getElem?_getD, hp]; rfl
  subst hp!
  obtain ⟨o', ho', hoc⟩ := hB pi _ tid o g c hp ho hof hc
  have h : ∃ o g c, Accepted passes[pi]! tid o ∧ TileOf passes[pi]! tid U g ∧
      τ ((auditTiling 64 64 U.layout).unit g) = some c ∧
      OpensCommitted passes[pi]! tid o U ((auditTiling 64 64 U.layout).unit g) c := ⟨o', g, c, ho', hof, hc, hoc⟩
  obtain ⟨g', c', ha, hof', hc', hoc'⟩ := h.choose_spec
  rw [tileOf_unit hof' hof, hc] at hc'
  cases hc'
  unfold refOf
  rw [dite_eq_left h, ← tileOf_unit hof' hof]
  exact ⟨ha, hoc'⟩

/-- An honest prover's openings: on every tile of `τ`'s units, accepted and of `τ`'s values. -/
def HonestOpens (passes : List Pass) (U : Workload) (τ : Trace) (hon : ℕ → ℕ → TileOpening) : Prop :=
  ∀ (pi : ℕ) (p : Pass) (tid g : ℕ) (c : Commit), passes[pi]? = some p → TileOf p tid U g → τ ((auditTiling 64 64 U.layout).unit g) = some c →
    Accepted p tid (hon pi tid) ∧ OpensCommitted p tid (hon pi tid) U ((auditTiling 64 64 U.layout).unit g) c

/-- **An honest prover's openings make `Committed` hold**, with them as the reference. -/
theorem committed_honest {saltOf : S → List ℕ} {rootOf : ℕ → List ℕ} {s : S} {passes : List Pass} {U : Workload}
    {τ : Trace} {hon : ℕ → ℕ → TileOpening} (hL : RunLayout passes U τ) (hs : ∀ p ∈ passes, bytesNat p.salt = saltOf s)
    (hr : ∀ p ∈ passes, ∀ r ∈ p.records,
      bytesNat ((p.weightRoots.lookup r.matmul.weight).getD ByteArray.empty) = rootOf r.matmul.weight)
    (hh : HonestOpens passes U τ hon) : Committed saltOf rootOf s passes U τ hon :=
  ⟨hL, hs, hr, fun pi p tid _ g c hp _ hof hc => hh pi p tid g c hp hof hc⟩

/-- **Open: an honest run is accepted.** For every in-domain workload of at most `2^32` calls, with activation and
fixed-operand codes of 32 bits, there is a planned, served run, accepted on its prover's openings, laid out on the
workload, whose salt and fixed operands' roots are some `sl` and `rt`, over a trace `τ` of the honest values at that salt
and those roots (each committed word one of the value's 32-bit words), on which the openings are honest. It is open
because it needs `AdmissibleForms`, that frame-v3 openings of an honest tree verify, that `load` reads an honest
manifest, and that the check forms `semH3`'s words. -/
def HonestRunAccepted : Prop :=
  ∀ (H : Q → R) (s : S) (U : Workload) (act : ℕ → Codes), pearlCDomainDev devH100 U.layout → U.layout.N ≤ 2 ^ 32 →
    (∀ u i l, act u i l < 2 ^ 32) → (∀ w j l, U.fixed w j l < 2 ^ 32) →
    ∃ (i : Input) (pl : Plan) (hon : ℕ → ℕ → TileOpening) (sl : List ℕ) (rt : ℕ → List ℕ) (τ : Trace),
      plan i = .ok pl ∧ i.testInstance = false ∧ (check i fun pi tid => .ok (hon pi tid)).accept = true ∧
      (∀ u < U.layout.N, ∃ c, τ u = some c ∧ c.act = act u ∧ ∀ a b, c.ticket a b < 2 ^ 32 ∧ c.useful a b < 2 ^ 32 ∧
        wordQ (c.ticket a b) = (protocolH3 (fun _ : S => sl) rt (1 / 400)).ticket H s U u (act u) a b ∧
        wordQ (c.useful a b) = (protocolH3 (fun _ : S => sl) rt (1 / 400)).useful H s U u (act u) a b) ∧
      RunLayout pl.passes U τ ∧ (∀ p ∈ pl.passes, bytesNat p.salt = sl) ∧
      (∀ p ∈ pl.passes, ∀ r ∈ p.records,
        bytesNat ((p.weightRoots.lookup r.matmul.weight).getD ByteArray.empty) = rt r.matmul.weight) ∧
      HonestOpens pl.passes U τ hon

/-- **`Committed` jointly with an accepted run**, from `HonestRunAccepted`. -/
theorem honest_committed (h : HonestRunAccepted (Q := Q) (R := R) (S := S)) (H : Q → R) (s : S) (U : Workload)
    (act : ℕ → Codes) (hD : pearlCDomainDev devH100 U.layout) (hN : U.layout.N ≤ 2 ^ 32)
    (ha : ∀ u i l, act u i l < 2 ^ 32) (hf : ∀ w j l, U.fixed w j l < 2 ^ 32) :
    ∃ (i : Input) (pl : Plan) (hon : ℕ → ℕ → TileOpening) (sl : List ℕ) (rt : ℕ → List ℕ) (τ : Trace),
      plan i = .ok pl ∧ (check i fun pi tid => .ok (hon pi tid)).accept = true ∧
      Committed (fun _ : S => sl) rt s pl.passes U τ hon := by
  obtain ⟨i, pl, hon, sl, rt, τ, hpl, -, hacc, -, hL, hs, hr, hh⟩ := h H s U act hD hN ha hf
  exact ⟨i, pl, hon, sl, rt, τ, hpl, hacc, committed_honest hL hs hr hh⟩

end Verity.Constructions.Pouw
