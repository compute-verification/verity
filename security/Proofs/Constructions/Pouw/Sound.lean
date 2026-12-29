module

public import Proofs.Constructions.Lists
public import Proofs.Constructions.Pouw.Verifier
public import Proofs.Constructions.Pouw.Sound.Fill
public import Proofs.Constructions.Pouw.Sound.Placed
public import Proofs.Constructions.Pouw.Sound.Tile
public import Proofs.Pouw.PearlC.TileSampleGap

/-!
# PoUW, soundness: what an accepted run's published number stands for

* `accept_checks`: every tile the verifier asked for was opened and accepted. No hypothesis.
* `drawn_of_accept`: every accepted run with tickets is one the bound on the sample speaks of.
* `pr_drawn_le`: that bound, over a uniform sample.
-/

@[expose] public section

namespace Verity.Constructions.Pouw

open _root_.Pouw (drawsIn MissBound Ticket)
open PouwVerifier.PearlPlus
open Properties.Pouw.PearlPlus hiding Cell
open Finset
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
theorem cell_ticket {passes : List Pass} {c : Cell} (hc : c ∈ cells passes) (h : tileCells c ≠ 0) :
    CarriesATicket c.p c.weight.1.2 := by
  obtain ⟨ht, hr⟩ := cell_tile hc
  intro pos rows cols ht'
  rw [ht, Option.some.injEq, Prod.mk.injEq, Prod.mk.injEq] at ht'
  obtain ⟨rfl, rfl, rfl⟩ := ht'
  rw [hr]
  constructor <;> intro h0 <;> exact h (by simp [tileCells, h0])

/-- `RunLayout.tile64`, discharged: a run that isn't a test instance's has the served 64 × 64 tiles. -/
theorem served_tiles {i : Input} {pl : Plan} (h : plan i = .ok pl) (ht : i.testInstance = false) :
    ∀ p ∈ pl.passes, p.scheme.tileM = 64 ∧ p.scheme.tileN = 64 :=
  fun p hp => ((planMeans i pl h).2.2.2.1 ht p hp).2

/-- A requested tile with a ticket is good, or over its inert-work bound, or `B` holds, once a reference opening of
`τ`'s values is at hand whose collision with the prover's gives `B`. -/
theorem cell_good (saltOf : S → List ℕ) (rootOf : ℕ → List ℕ) (H : Q → R) (s : S) {B : Prop} {i : Input}
    {opener : ℕ → ℕ → Except String TileOpening} {pl : Plan} {U : Workload} {τ : Trace}
    (h : (check i opener).accept = true) (hpl : plan i = .ok pl) (hL : RunLayout pl.passes U τ)
    (hs : ∀ p ∈ pl.passes, bytesNat p.salt = saltOf s)
    (hr : ∀ p ∈ pl.passes, ∀ r ∈ p.records,
      bytesNat ((p.weightRoots.lookup r.matmul.weight).getD ByteArray.empty) = rootOf r.matmul.weight)
    {c : Cell} (hc : c ∈ cells pl.passes) (hdo : c.weight.1 ∈ pl.todo) (hw : tileCells c ≠ 0)
    (href : ∀ o cm, opener c.i c.weight.1.2 = .ok o → Accepted c.p c.weight.1.2 o →
      τ ((auditTiling 64 64 U.layout).unit (gOf U.layout c)) = some cm → ∃ o', Accepted c.p c.weight.1.2 o' ∧
        OpensCommitted c.p c.weight.1.2 o' U ((auditTiling 64 64 U.layout).unit (gOf U.layout c)) cm ∧
        (Collides (· ∈ tileHashed c.p c.weight.1.2 o)
          (· ∈ tileHashed c.p c.weight.1.2 o' ++ commitHashed c.p c.weight.1.2 cm) → B)) :
    GoodCell saltOf rootOf H s pl.passes U τ c ∨
      (∃ o why, opener c.i c.weight.1.2 = .ok o ∧
        checkTile c.p (noiseOf c.p c.weight.1.2) c.weight.1.2 o = .overInertBound why) ∨ B := by
  obtain ⟨pl', hpl', -, hall⟩ := accept_checks i opener h
  rw [hpl, Except.ok.injEq] at hpl'
  subst hpl'
  obtain ⟨p, o, hp, ho, hacc, -⟩ := hall c.i c.weight.1.2 hdo
  obtain ⟨hpi, hrec, -⟩ := mem_cells.1 hc
  rw [hpi, Option.some.injEq] at hp
  subst hp
  have hpm := List.mem_of_getElem? hpi
  have hrm := List.mem_of_getElem? hrec
  obtain ⟨-, -, -, -, hid, hτ⟩ := hL.unit _ hpm _ hrm
  obtain ⟨-, hunit, -, -⟩ := cell_audit hL hc
  obtain ⟨cm, hcm⟩ := Option.isSome_iff_exists.1 hτ
  rw [← hunit] at hcm hid
  obtain ⟨o', hacc', hopen', hB⟩ := href o cm ho hacc hcm
  obtain ⟨man, -, hload⟩ := mapM_ok_mem (planMeans i pl hpl).2.1 _ hpm
  rcases tile_good saltOf rootOf H s hload (cell_tileOf hL hc) hcm (hs _ hpm) (by rw [hid]; exact hr _ hpm _ hrm)
    (fun r hr => by obtain ⟨pos, hpos⟩ := List.getElem?_of_mem hr; exact decOf_eq hL hpi hpos)
    (cell_ticket hc hw) hacc hacc' hopen' with hg | ⟨why, hov⟩ | hcol
  · exact .inl hg
  · exact .inr (.inl ⟨o, why, ho, hov⟩)
  · exact .inr (.inr (hB hcol))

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

theorem check_verdicts {i : Input} {opener : ℕ → ℕ → Except String TileOpening} {pl : Plan} (h : plan i = .ok pl) :
    (check i opener).verdicts = replay pl opener := by
  unfold check
  rw [h]
  dsimp only
  split <;> rfl

/-- The verdict on an accepted tile is the tile check's. -/
theorem verdictOf_at {pl : Plan} {opener : ℕ → ℕ → Except String TileOpening} {pi tid : ℕ} {p : Pass} {o : TileOpening}
    (hp : pl.passes[pi]? = some p) (ho : opener pi tid = .ok o) (h : Accepted p tid o) :
    verdictOf pl opener (pi, tid) = ⟨pi, tid, checkTile p (noiseOf p tid) tid o⟩ := by
  have hp! : pl.passes[pi]! = p := by rw [List.getElem!_eq_getElem?_getD, hp]; rfl
  obtain ⟨y, ht⟩ : ∃ y, p.tile? tid = some y := by
    cases ht : p.tile? tid with
    | some y => exact ⟨y, rfl⟩
    | none => rcases h with h | ⟨_, h⟩ <;> (unfold checkTile at h; rw [ht] at h; cases h)
  simp only [verdictOf, hp!, ht, ho]

/-- The verifier counts as over the bound each sampled tile it opens whose own verdict is that. -/
theorem overDraws_eq {i : Input} {opener : ℕ → ℕ → Except String TileOpening} {pl : Plan} (h : plan i = .ok pl) :
    overInertBoundDraws pl (replay pl opener) = pl.picks.countP fun x => pl.todo.contains x && IsOver pl opener x := by
  refine List.countP_congr fun x _ => Bool.eq_iff_iff.1 ?_
  have hkey : (fun v : TileVerdict => v.pass == x.1 && v.tile == x.2) ∘ verdictOf pl opener = fun y => y == x := by
    funext y
    exact congrArg (· == x) (verdictOf_key pl opener y)
  obtain ⟨x1, x2⟩ := x
  dsimp only at hkey ⊢
  rw [replay_eq pl opener (passes_kconsistent h), List.find?_map, hkey]
  by_cases hx : (x1, x2) ∈ pl.todo
  · obtain ⟨y, hy⟩ := Option.isSome_iff_exists.1
      ((List.find?_isSome (p := (· == (x1, x2)))).2 ⟨_, hx, beq_self_eq_true _⟩)
    obtain rfl : y = (x1, x2) := by simpa using List.find?_some hy
    rw [hy, List.contains_iff_mem.2 hx, Bool.true_and]
    rfl
  · have hn : pl.todo.find? (· == (x1, x2)) = none :=
      List.find?_eq_none.2 fun y hy he => hx (beq_iff_eq.1 he ▸ hy)
    simp [hn, hx]

/-- A tile's tickets are its weight times one positive factor. -/
theorem weightsOf_cell {passes : List Pass} {u : ℕ} {c : Cell} (hc : (cells passes)[u]? = some c) :
    (weightsOf (tickets passes) u : ℝ) = ticketDen passes * (tileWeight c.r c.rows c.cols : ℚ) := by
  have h : weightsOf (tickets passes) u = tileTickets passes c := by
    simp [weightsOf, tickets_eq', List.getD_eq_getElem?_getD, hc]
  rw [h, tileTickets_real (List.mem_of_getElem? hc), tileWeight_cast]

theorem tickets_length (passes : List Pass) : (tickets passes).length = (cells passes).length := by
  rw [tickets_eq', List.length_map]

theorem sum_tickets {passes : List Pass} (q : Cell → Prop) [DecidablePred q] {V : Finset ℕ}
    (hV : V ⊆ range (tickets passes).length) (hq : ∀ u c, (cells passes)[u]? = some c → (u ∈ V ↔ q c)) :
    ∑ u ∈ V, (weightsOf (tickets passes) u : ℝ) =
      ticketDen passes * ((((cells passes).filter fun c => q c).map fun c => tileWeight c.r c.rows c.cols).sum : ℚ) := by
  rw [sum_filter_list, cast_sum_rat, ← sum_map_mul_left', ← Fin.sum_univ_fun_getElem, ← inter_eq_right.2 hV,
    ← sum_ite_mem, tickets_length, Finset.sum_range]
  refine sum_congr rfl fun i _ => ?_
  have hc := List.getElem?_eq_getElem i.2
  simp only [hq _ _ hc, weightsOf_cell hc]
  split_ifs <;> simp

/-! ## The published number -/

/-- `check` accepts the input `i` and the openings `opener`, on the passes `passes` and the tiles the tickets `c` name, and
publishes `n`. -/
def Drawn (passes : List Pass) {t : ℕ} (i : Input) (opener : ℕ → ℕ → Except String TileOpening) (c : Sample passes t)
    (n : ℕ) : Prop :=
  ∃ pl, plan i = .ok pl ∧ i.draws = t ∧ pl.passes = passes ∧ Publishes i opener pl n ∧
    pl.picks = List.ofFn (fun j => tileOf (tickets passes) (c j))

/-- **Every accepted run with tickets is drawn so**: its sample is the tickets numbered by the integers its key's SHA-512
streams give. That those integers are uniform is the model's: `coinBytesGiveUniformTickets` proves it of uniform streams. -/
theorem drawn_of_accept {i : Input} {opener : ℕ → ℕ → Except String TileOpening} {pl : Plan} (hpl : plan i = .ok pl)
    (h : (check i opener).accept = true) (hW : ticketTotal (tickets pl.passes) ≠ 0) :
    ∃ (key : ByteArray) (c : Sample pl.passes i.draws) (n : ℕ), PouwVerifier.PearlPlus.drawKey pl.source pl.root = .ok key ∧
      (∀ j, FlockSoundness.Randomness.uniformOn (ticketTotal (tickets pl.passes))
        (FlockSoundness.Randomness.stream key [.str "u", .int j.1] (sampleBytes (tickets pl.passes))) =
          some (finSigmaFinEquiv (c j)).val) ∧ Drawn pl.passes i opener c n := by
  obtain ⟨-, -, -, -, -, -, -, key, drawn, hkey, hdraw, -, -, hpicks⟩ := planMeans i pl hpl
  have hd := drawIsOnItsStreams pl.passes key i.draws
  rw [hdraw, ite_eq_right hW] at hd
  have hd := hd.symm
  obtain ⟨hlen, hall⟩ := mapM_eq_some_iff.1 hd
  rw [List.length_range] at hlen
  have hj : ∀ j : Fin i.draws, ∃ c : Ticket (weightsOf (tickets pl.passes)) (tickets pl.passes).length,
      FlockSoundness.Randomness.uniformOn (ticketTotal (tickets pl.passes))
        (FlockSoundness.Randomness.stream key [.str "u", .int j.1] (sampleBytes (tickets pl.passes))) =
          some (finSigmaFinEquiv c).val ∧ drawn[j.1]'(by rw [hlen]; exact j.2) = tileOf (tickets pl.passes) c := fun j => by
    have h := hall j.1 (by simp)
    rw [List.getElem_range] at h
    obtain ⟨r, hr, h⟩ := Option.bind_eq_some_iff.1 h
    split at h
    · rename_i hlt
      exact ⟨ticketAt _ ⟨r, hlt⟩, by rw [hr]; simp [ticketAt], (Option.some.inj h).symm⟩
    · cases h
  choose c hc hc' using hj
  obtain ⟨_, hpl', hp, -⟩ := accept_checks i opener h
  rw [hpl, Except.ok.injEq] at hpl'
  subst hpl'
  obtain ⟨_, -, hw⟩ := workIsTheCredit.1 i opener h
  refine ⟨key, c, _, hkey, hc, pl, hpl, rfl, rfl, ⟨h, hp, _, hw, rfl⟩, ?_⟩
  rw [hpicks]
  refine List.ext_getElem (by simp [hlen]) fun j h1 h2 => ?_
  simpa using hc' ⟨j, by rwa [← hlen]⟩

/-- A test instance's accepted run publishes nothing. -/
theorem test_credit {i : Input} {opener : ℕ → ℕ → Except String TileOpening} {w : Credit}
    (h : (check i opener).accept = true) (hw : (check i opener).work = some w) (ht : i.testInstance = true) :
    w.credited = 0 := by
  obtain ⟨_, -, hwork⟩ := workIsTheCredit.1 i opener h
  rw [hw, Option.some.injEq, ht] at hwork
  rw [hwork]
  rfl

theorem claim_zero {saltOf : S → List ℕ} {rootOf : ℕ → List ℕ} {H : Q → R} {s : S} {passes : List Pass}
    {U : Workload} {τ : Trace} {n : ℕ} (hn : n = 0) : CreditClaim saltOf rootOf H s passes U τ n := by
  rw [CreditClaim, hn, Nat.cast_zero, share_eq]
  exact mul_nonneg (by norm_num) (List.sum_nonneg (by simp only [List.mem_map]; rintro _ ⟨c, -, rfl⟩; positivity))

open Classical in
/-- The run's tiles that aren't good, by their positions among the tickets. -/
noncomputable def badTiles (saltOf : S → List ℕ) (rootOf : ℕ → List ℕ) (H : Q → R) (s : S) (passes : List Pass)
    (U : Workload) (τ : Trace) : Finset ℕ :=
  (range (tickets passes).length).filter fun u => ∃ c, (cells passes)[u]? = some c ∧
    ¬ GoodCell saltOf rootOf H s passes U τ c

/-- **Every sample on a tile that is not good is one the check found over its bound**, in an accepted run of a served
instance, at any values at which each requested tile that carries a ticket is good or over its bound. -/
theorem caught_le (saltOf : S → List ℕ) (rootOf : ℕ → List ℕ) (H : Q → R) (s : S) {passes : List Pass} {U : Workload}
    {τ : Trace} {t n : ℕ} {i : Input} {opener : ℕ → ℕ → Except String TileOpening} {c : Sample passes t}
    (hrun : Drawn passes i opener c n) (ht : i.testInstance = false)
    (good : ∀ pl, plan i = .ok pl → pl.passes = passes → (check i opener).accept = true → i.testInstance = false →
      ∀ c ∈ cells passes, c.weight.1 ∈ pl.todo → tileCells c ≠ 0 → GoodCell saltOf rootOf H s passes U τ c ∨
        ∃ o why, opener c.i c.weight.1.2 = .ok o ∧
          checkTile c.p (noiseOf c.p c.weight.1.2) c.weight.1.2 o = .overInertBound why) :
    ∃ pl, plan i = .ok pl ∧
      drawsIn (badTiles saltOf rootOf H s passes U τ) c ≤ overInertBoundDraws pl (replay pl opener) := by
  classical
  obtain ⟨pl, hpl, rfl, rfl, ⟨hacc, -, w, hw, rfl⟩, hpicks⟩ := hrun
  refine ⟨pl, hpl, ?_⟩
  have hid : ∀ j, ∃ c' ∈ cells pl.passes, (cells pl.passes)[(c j).1.1]? = some c' ∧
      tileOf (tickets pl.passes) (c j) = c'.weight.1 ∧ c'.weight.1 ∈ pl.todo ∧ tileCells c' ≠ 0 := fun j => by
    have hlt := (c j).1.2.trans_eq (tickets_length _)
    have hc' := List.getElem?_eq_getElem hlt
    have he : tileOf (tickets pl.passes) (c j) = (cells pl.passes)[(c j).1.1].weight.1 := by simp [tileOf, tickets_eq]
    refine ⟨_, List.getElem_mem hlt, hc', he, picks_todo hpl (List.getElem_mem hlt) ?_, fun h0 => ?_⟩
    · rw [← he, hpicks]; exact List.mem_ofFn.2 ⟨j, rfl⟩
    · have h := weightsOf_cell hc'
      rw [tileWeight_cast, h0, Nat.cast_zero, mul_zero, mul_zero, Nat.cast_eq_zero] at h
      exact absurd (c j).2.2 (by omega)
  rw [overDraws_eq hpl, List.countP_congr (q := IsOver pl opener) fun x hx => ?_]
  · rw [hpicks, List.ofFn_eq_map, List.countP_map, List.countP_eq_length_filter,
      ← List.toFinset_card_of_nodup ((List.nodup_finRange _).filter _)]
    refine card_le_card fun j hj => ?_
    obtain ⟨c', hc', hget, he, hdo, ha⟩ := hid j
    simp only [badTiles, mem_filter, mem_univ, true_and, mem_range] at hj
    obtain ⟨-, c'', hc'', hbad⟩ := hj
    obtain rfl := Option.some.inj (hget.symm.trans hc'')
    rcases good pl hpl rfl hacc ht c' hc' hdo ha with hg | ⟨o, why, ho, hov⟩
    · exact absurd hg hbad
    · have hp! : pl.passes[c'.weight.1.1]! = c'.p := by
        rw [List.getElem!_eq_getElem?_getD, show pl.passes[c'.weight.1.1]? = _ from (mem_cells.1 hc').1]; rfl
      simp only [List.mem_toFinset, List.mem_filter, List.mem_finRange, true_and, Function.comp, he, IsOver, verdictOf]
      rw [hp!, (cell_tile hc').1, show opener c'.weight.1.1 c'.weight.1.2 = .ok o from ho]
      simp only [hov]
  · rw [hpicks] at hx
    obtain ⟨j, rfl⟩ := List.mem_ofFn.1 hx
    obtain ⟨c', -, -, he, hdo, -⟩ := hid j
    simp [he, hdo]

/-- **The published number is the good tiles' work**, unless the sample caught too few of the bad ones for their share, at any
values `U`, `τ` at which each requested tile that carries a ticket is good or over its bound. -/
theorem drawn_credit (saltOf : S → List ℕ) (rootOf : ℕ → List ℕ) (H : Q → R) (s : S) {passes : List Pass} {U : Workload}
    {τ : Trace} {t n : ℕ} {i : Input} {opener : ℕ → ℕ → Except String TileOpening} {c : Sample passes t}
    (hrun : Drawn passes i opener c n)
    (good : ∀ pl, plan i = .ok pl → pl.passes = passes → (check i opener).accept = true → i.testInstance = false →
      ∀ c ∈ cells passes, c.weight.1 ∈ pl.todo → tileCells c ≠ 0 → GoodCell saltOf rootOf H s passes U τ c ∨
        ∃ o why, opener c.i c.weight.1.2 = .ok o ∧
          checkTile c.p (noiseOf c.p c.weight.1.2) c.weight.1.2 o = .overInertBound why)
    (hn : ¬ CreditClaim saltOf rootOf H s passes U τ n) :
    ((epsilon t (drawsIn (badTiles saltOf rootOf H s passes U τ) c) DELTA : ℚ) : ℝ) *
        ∑ u ∈ range (tickets passes).length, (weightsOf (tickets passes) u : ℝ) <
      ∑ u ∈ badTiles saltOf rootOf H s passes U τ, (weightsOf (tickets passes) u : ℝ) := by
  classical
  have hdrawn := hrun
  obtain ⟨pl, hpl, rfl, rfl, ⟨hacc, -, w, hw, rfl⟩, -⟩ := hrun
  cases ht : i.testInstance
  case true => exact absurd (claim_zero (test_credit hacc hw ht)) hn
  by_contra hle
  refine hn ?_
  rw [not_lt, sum_tickets (V := badTiles saltOf rootOf H s pl.passes U τ)
      (fun c => ¬ GoodCell saltOf rootOf H s pl.passes U τ c) (filter_subset _ _) (fun u c hc => by
      obtain ⟨hlt, rfl⟩ := List.getElem?_eq_some_iff.1 hc
      simp [badTiles, tickets_length, hlt]),
    sum_tickets (fun _ => True) (Subset.refl _) (fun u c hc => by
      simp [tickets_length, (List.getElem?_eq_some_iff.1 hc).1]), mul_left_comm] at hle
  have hle := le_of_mul_le_mul_left hle (by exact_mod_cast ticketDen_pos pl.passes)
  obtain ⟨_, hpl', hover⟩ := caught_le saltOf rootOf H s hdrawn ht good
  cases hpl.symm.trans hpl'
  obtain ⟨pl', hpl', hwork⟩ := workIsTheCredit.1 i opener hacc
  rw [hpl, Except.ok.injEq] at hpl'
  subst hpl'
  rw [hw, Option.some.injEq, check_verdicts hpl] at hwork
  have hcred := credited_le pl.passes i.draws (overInertBoundDraws pl (replay pl opener)) DELTA
    (fun c => ¬ GoodCell saltOf rootOf H s pl.passes U τ c) (by
      simp only [decide_true, List.filter_true] at hle
      refine le_trans (by exact_mod_cast hle) (mul_le_mul_of_nonneg_right (epsilon_mono i.draws DELTA hover)
        (List.sum_nonneg ?_))
      simp only [List.mem_map]
      rintro _ ⟨c, -, rfl⟩
      exact div_nonneg (Nat.cast_nonneg _) (Nat.cast_nonneg _))
  have hle : (w.credited : ℚ) ≤ _ := le_trans (by rw [hwork]; unfold testCredit; split_ifs <;> simp) hcred
  simpa only [CreditClaim, not_not] using hle

/-- Tiles good or over their bound at values fixed before the sample give `drawn_credit`'s event probability at most `DELTA`. -/
theorem pr_drawn_le (saltOf : S → List ℕ) (rootOf : ℕ → List ℕ) (H : Q → R) (s : S) {passes : List Pass} {U : Workload}
    {τ : Trace} {t : ℕ} {E : Sample passes t → Prop} (h : ∀ c, E c →
      ((epsilon t (drawsIn (badTiles saltOf rootOf H s passes U τ) c) DELTA : ℚ) : ℝ) *
          ∑ u ∈ range (tickets passes).length, (weightsOf (tickets passes) u : ℝ) <
        ∑ u ∈ badTiles saltOf rootOf H s passes U τ, (weightsOf (tickets passes) u : ℝ)) : Claims.Pr E ≤ (DELTA : ℝ) := by
  classical
  exact (_root_.Pouw.pr_mono h).trans (epsilon_missBound t DELTA (by decide) (tickets passes).length
    (weightsOf (tickets passes)) (badTiles saltOf rootOf H s passes U τ) (filter_subset _ _))

end Verity.Constructions.Pouw
