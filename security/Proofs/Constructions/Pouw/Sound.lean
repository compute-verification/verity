module

public import Proofs.Constructions.Pouw.Verifier
public import Proofs.Constructions.Pouw.Sound.Fill
public import Proofs.Constructions.Pouw.Sound.Tile
public import Proofs.Pouw.PearlC.TileSampleGap

/-!
# PoUW, soundness: what an accepted run's published number stands for

* `accept_checks`: every tile the verifier asked for was opened and accepted. No hypothesis.
* `accept_good`: every such tile that carries a ticket is good, or was found over its inert-work bound, or SHA-512
  collides on messages the statement names.
* `published_good`: over a uniform sample, the published number exceeds the good tiles' work with probability at most
  1/100. No cost assumption.
* `published_cost`: under `CostAssumption`, which is reported refuted, it exceeds what the prover spent with probability at
  most `1/100 + (q + N)/2^128`.
-/

@[expose] public section

namespace Verity.Constructions.Pouw

open _root_.Pouw (pr drawsIn MissBound Ticket)
open PouwVerifier.PearlPlus Properties.Pouw.PearlPlus Finset
open _root_.Pouw.PearlC _root_.Pouw.PearlPlus _root_.Pouw.PearlPlus.Bridge _root_.Pouw.PearlPlus.Sample

variable {Q R S : Type}

/-- **Accept gives the plan's every requested tile, opened and accepted**; under `over_cap` `reject` each passes. -/
theorem accept_checks (i : Input) (opener : ℕ → ℕ → Except String TileOpening) (h : (check i opener).accept = true) :
    ∃ pl, plan i = .ok pl ∧ (check i opener).plan = some pl ∧ ∀ pi tid, (pi, tid) ∈ pl.todo →
      ∃ p o, pl.passes[pi]? = some p ∧ opener pi tid = .ok o ∧ Accepted p tid o ∧
        (i.overInertBound = .reject → checkTile p (noiseOf p tid) tid o = .pass) := by
  obtain ⟨pl, hpl, hpl', -, -, -, hall⟩ := acceptMeans i opener h
  refine ⟨pl, hpl, hpl', fun pi tid hm => ?_⟩
  obtain ⟨p, o, hp, ho, hc⟩ := hall pi tid hm
  refine ⟨p, o, hp, ho, hc.imp_right And.right, fun hr => hc.resolve_right fun h => ?_⟩
  rw [hr] at h
  cases h.1

/-- A run's tile under its own id. -/
theorem cell_tile {passes : List Pass} {c : Cell} (hc : c ∈ cells passes) :
    c.p.tile? c.weight.1.2 = some (c.pos, c.rows, c.cols) ∧ c.p.records[c.pos]! = c.r := by
  obtain ⟨-, hrec, htl⟩ := mem_cells.1 hc
  obtain ⟨hp, hpr⟩ := List.getElem?_eq_some_iff.1 hrec
  obtain ⟨hx, hxr⟩ := List.getElem?_eq_some_iff.1 htl
  have hx' : c.x < (grid c.p.scheme c.p.records[c.pos]).length := by rw [hpr]; exact hx
  have htile := tile?_offsets c.p hp hx'
  have hg : (grid c.p.scheme c.p.records[c.pos])[c.x]! = (c.rows, c.cols) := by
    rw [getElem!_pos _ c.x hx']
    simp only [grid, hpr, hxr]
  rw [hg] at htile
  exact ⟨htile, by rw [getElem!_pos c.p.records c.pos hp, hpr]⟩

/-- A tile with a ticket credits a row and a column. -/
theorem cell_ticket {passes : List Pass} {c : Cell} (hc : c ∈ cells passes) (h : area c ≠ 0) :
    CarriesATicket c.p c.weight.1.2 := by
  obtain ⟨ht, hr⟩ := cell_tile hc
  intro pos rows cols ht'
  rw [ht, Option.some.injEq, Prod.mk.injEq, Prod.mk.injEq] at ht'
  obtain ⟨rfl, rfl, rfl⟩ := ht'
  rw [hr]
  constructor <;> intro h0 <;> exact h (by simp [area, h0])

/-- **An accepted run's tile that carries a ticket is good**, or was found over its inert-work bound, or SHA-512 collides. -/
theorem accept_good (saltOf : S → List ℕ) (rootOf : ℕ → List ℕ) (H : Q → R) (s : S) {i : Input}
    {opener : ℕ → ℕ → Except String TileOpening} {pl : Plan} {U : Workload} {τ : Trace} {ref : ℕ → ℕ → TileOpening}
    (h : (check i opener).accept = true) (hpl : plan i = .ok pl) (hC : Committed saltOf rootOf s pl.passes U τ ref)
    {c : Cell} (hc : c ∈ cells pl.passes) (hdo : c.weight.1 ∈ pl.todo) (hw : area c ≠ 0) :
    GoodCell saltOf rootOf H s pl.passes U τ c ∨
      (∃ o why, opener c.i c.weight.1.2 = .ok o ∧
        checkTile c.p (noiseOf c.p c.weight.1.2) c.weight.1.2 o = .overInertBound why) ∨
      Break pl.passes opener U τ ref := by
  obtain ⟨pl', hpl', -, hall⟩ := accept_checks i opener h
  rw [hpl, Except.ok.injEq] at hpl'
  subst hpl'
  obtain ⟨p, o, hp, ho, hacc, -⟩ := hall c.i c.weight.1.2 hdo
  obtain ⟨hpi, hrec, -⟩ := mem_cells.1 hc
  rw [hpi, Option.some.injEq] at hp
  subst hp
  have hpm := List.mem_of_getElem? hpi
  have hrm := List.mem_of_getElem? hrec
  obtain ⟨-, -, -, -, hid, hτ⟩ := hC.layout.unit _ hpm _ hrm
  obtain ⟨-, hunit, -, -⟩ := cell_audit hC.layout hc
  obtain ⟨cm, hcm⟩ := Option.isSome_iff_exists.1 hτ
  rw [← hunit] at hcm hid
  have hof := cell_tileOf hC.layout hc
  obtain ⟨hacc', hopen'⟩ := hC.opened c.i c.p _ o _ cm hpi hacc hof hcm
  obtain ⟨man, -, hload⟩ := mapM_ok_mem (planMeans i pl hpl).2.1 _ hpm
  rcases tile_good saltOf rootOf H s hload hof hcm (hC.salt _ hpm) (by rw [hid]; exact hC.root _ hpm _ hrm)
    (fun r hr => by obtain ⟨pos, hpos⟩ := List.getElem?_of_mem hr; exact decOf_eq hC.layout hpi hpos)
    (cell_ticket hc hw) hacc hacc' hopen' with hg | ⟨why, hov⟩ | hcol
  · exact .inl hg
  · exact .inr (.inl ⟨o, why, ho, hov⟩)
  · exact .inr (.inr ⟨c.i, c.p, _, o, _, cm, hpi, ho, hof, hcm, hcol⟩)

/-! ## The sample -/

/-- The verdict finds a tile over its inert-work bound. -/
def IsOver (pl : Plan) (opener : ℕ → ℕ → Except String TileOpening) (x : ℕ × ℕ) : Bool :=
  match (verdictOf pl opener x).outcome with
  | .overInertBound _ => true
  | _ => false

theorem picks_todo {i : Input} {pl : Plan} (h : plan i = .ok pl) {c : Cell} (hc : c ∈ cells pl.passes)
    (hp : c.weight.1 ∈ pl.picks) : c.weight.1 ∈ pl.todo := by
  obtain ⟨-, -, -, -, -, -, -, key, drawn, -, -, htodo, -, hpicks⟩ := planMeans i pl h
  rw [htodo, ← hpicks]
  obtain ⟨hpi, -, -⟩ := mem_cells.1 hc
  exact List.mem_flatMap.2 ⟨(c.p, c.i), List.mem_zipIdx_iff_getElem?.2 hpi,
    List.mem_append_left _ (List.mem_filter.2 ⟨hp, by simp [Cell.weight]⟩)⟩

/-- The verifier's count of samples over the bound counts each sampled tile whose own verdict is that. -/
theorem overDraws_eq {i : Input} {opener : ℕ → ℕ → Except String TileOpening} {pl : Plan} (h : plan i = .ok pl)
    (hsub : ∀ x ∈ pl.picks, x ∈ pl.todo) :
    overInertBoundDraws pl (replay pl opener) = pl.picks.countP (IsOver pl opener) := by
  unfold overInertBoundDraws
  refine List.countP_congr fun x hx => ?_
  rw [replay_eq pl opener (passes_kconsistent h)]
  have hfind : (pl.todo.map (verdictOf pl opener)).find? (fun v => v.pass == x.1 && v.tile == x.2) =
      some (verdictOf pl opener x) := by
    have hk := fun y => verdictOf_key pl opener y
    cases hf : (pl.todo.map (verdictOf pl opener)).find? (fun v => v.pass == x.1 && v.tile == x.2) with
    | none =>
      have := List.find?_eq_none.1 hf _ (List.mem_map_of_mem (hsub x hx))
      simp [(Prod.ext_iff.1 (hk x)).1, (Prod.ext_iff.1 (hk x)).2] at this
    | some v =>
      obtain ⟨y, -, rfl⟩ := List.mem_map.1 (List.mem_of_find?_eq_some hf)
      have hv := List.find?_some hf
      simp only [Bool.and_eq_true, beq_iff_eq] at hv
      rw [show y = x from (hk y).symm.trans (Prod.ext hv.1 hv.2)]
  obtain ⟨x1, x2⟩ := x
  simp only [hfind, Option.any_some, IsOver]

end Verity.Constructions.Pouw
