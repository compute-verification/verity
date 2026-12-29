module

public import Proofs.Constructions.Lists
public import Proofs.Constructions.PearlPlus.Verifier
public import Proofs.Constructions.PearlPlus.Sound.Fill
public import Proofs.Constructions.PearlPlus.Sound.Placed
public import Proofs.Constructions.PearlPlus.Sound.Tile
public import Proofs.Pouw.PearlC.TileSampleGap

/-!
# PoUW, soundness: what an accepted run's published number stands for

* `accept_checks`: every tile the verifier asked for was opened and accepted. No hypothesis.
* `accept_good`: every such tile that carries a ticket is good, or was found over its inert-work bound, or SHA-512
  collides on messages the statement names.
* `published_good`: over a uniform sample, the published number exceeds the good tiles' work with probability at most
  `DELTA` (1/100). No cost assumption. `published_good_coins`: the same over uniform stream bytes.
* `drawn_of_accept`: every accepted run with tickets is one the next two speak of.
* `published_cost`: under `CostAssumption`, which is reported refuted, it exceeds what the prover spent with probability at
  most `DELTA + δPearlC q N`, that is `1/100 + (q + N)/2^128`.
-/

@[expose] public section

namespace Verity.Constructions.PearlPlus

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

/-- **A planned, served run lies over `Committed`'s workload and trace**: its tiles are 64 × 64 (`served_tiles`) and no
call is in two records (`indicesPlaced`). -/
theorem Committed.layout {saltOf : S → List ℕ} {rootOf : ℕ → List ℕ} {s : S} {i : Input} {pl : Plan} {U : Workload}
    {τ : Trace} {ref : ℕ → ℕ → TileOpening} (hC : Committed saltOf rootOf s pl.passes U τ ref) (hpl : plan i = .ok pl)
    (ht : i.testInstance = false) : RunLayout pl.passes U τ :=
  ⟨served_tiles hpl ht, hC.unit, fun hp hr hp' hr' hi => indicesPlaced hpl hp hr hp' hr' hi⟩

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

/-- **An accepted run's tile that carries a ticket is good**, or was found over its inert-work bound, or SHA-512 collides. -/
theorem accept_good (saltOf : S → List ℕ) (rootOf : ℕ → List ℕ) (H : Q → R) (s : S) {i : Input}
    {opener : ℕ → ℕ → Except String TileOpening} {pl : Plan} {U : Workload} {τ : Trace} {ref : ℕ → ℕ → TileOpening}
    (h : (check i opener).accept = true) (hpl : plan i = .ok pl) (ht : i.testInstance = false)
    (hC : Committed saltOf rootOf s pl.passes U τ ref)
    {c : Cell} (hc : c ∈ cells pl.passes) (hdo : c.weight.1 ∈ pl.todo) (hw : tileCells c ≠ 0) :
    GoodCell saltOf rootOf H s pl.passes U τ c ∨
      (∃ o why, opener c.i c.weight.1.2 = .ok o ∧
        checkTile c.p (noiseOf c.p c.weight.1.2) c.weight.1.2 o = .overInertBound why) ∨
      Break pl.passes opener U τ ref :=
  cell_good saltOf rootOf H s h hpl (hC.layout hpl ht) hC.salt hC.root hc hdo hw fun o cm ho hacc hcm => by
    have hof := cell_tileOf (hC.layout hpl ht) hc
    obtain ⟨ha, hoc⟩ := hC.opened c.i c.p _ o _ cm (mem_cells.1 hc).1 hacc hof hcm
    exact ⟨_, ha, hoc, fun hcol => ⟨c.i, c.p, _, o, _, cm, (mem_cells.1 hc).1, ho, hof, hcm, hcol⟩⟩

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

/-- `n` is published by an accepted run on the passes `passes` and the sample `c`, and no collision is at hand. -/
def Ran (passes : List Pass) (U : Workload) (τ : Trace) (ref : ℕ → ℕ → TileOpening) {t : ℕ} (c : Sample passes t)
    (n : ℕ) : Prop :=
  ∃ i opener, Drawn passes i opener c n ∧ ¬ Break passes opener U τ ref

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

/-- **The published number stands for good work**: over a uniform sample, an accepted, collision-free run publishes more than
`1 − share` of its good tiles' multiply-accumulates with probability at most `DELTA`. No assumption on cost. -/
theorem published_good (saltOf : S → List ℕ) (rootOf : ℕ → List ℕ) (H : Q → R) (s : S) {passes : List Pass} {U : Workload}
    {τ : Trace} {ref : ℕ → ℕ → TileOpening} (hC : Committed saltOf rootOf s passes U τ ref) (t : ℕ) :
    Claims.Pr (fun c : Sample passes t => ∃ n, Ran passes U τ ref c n ∧ ¬ CreditClaim saltOf rootOf H s passes U τ n) ≤
      (DELTA : ℝ) := by
  refine pr_drawn_le (U := U) (τ := τ) saltOf rootOf H s fun c hc => ?_
  obtain ⟨n, ⟨i, opener, hrun, hbr⟩, hn⟩ := hc
  refine drawn_credit saltOf rootOf H s hrun (fun pl hpl hp hacc ht c hc hdo hw => ?_) hn
  subst hp
  exact (accept_good saltOf rootOf H s hacc hpl ht hC hc hdo hw).imp_right (·.resolve_right hbr)

/-! ## The cost -/

/-- In the scheme's domain a unit's credited work exceeds its multiply-accumulates by more than the inert-work share. -/
theorem macs_le_creditDev {m n k : ℕ} (hk : 128 ≤ k) :
    ((m : ℚ) * n * k) ≤ (1 - 1 / 400) * creditDevRev1 devH100 ⟨m, n, k⟩ := by
  have hk' : (128 : ℚ) ≤ k := by exact_mod_cast hk
  have hmk : (0 : ℚ) ≤ m * k := by positivity
  have h := mul_le_mul_of_nonneg_left hk' (show (0 : ℚ) ≤ m * n by positivity)
  norm_num [creditDevRev1, firstAddDev, creditDev, devH100, Prices.h100, Params.pi, Costs.adopted]
  nlinarith

/-- So do a tile's `a · b · k` multiply-accumulates, on at most its passing rows `P` and its columns `C`. -/
theorem macs_le_share {sh : Shape} (hm : 0 < sh.m) (hn : 0 < sh.n) (hk : 128 ≤ sh.k) {a b k : ℕ} {P C : Finset ℕ}
    (ha : a ≤ #P) (hb : b ≤ #C) (hk' : k ≤ sh.k) :
    ((a * b * k : ℕ) : ℚ) ≤ (1 - 1 / 400) * creditDevRev1 devH100 sh * tileShare sh P C := by
  have hmn : (0 : ℚ) < sh.m * sh.n := by positivity
  refine (Nat.cast_le.2 (Nat.mul_le_mul (Nat.mul_le_mul ha hb) hk')).trans ?_
  rw [tileShare, mul_div_assoc', le_div_iff₀ hmn]
  calc _ = (sh.m * sh.n * sh.k : ℚ) * (#P * #C) := by push_cast; ring
    _ ≤ _ := mul_le_mul_of_nonneg_right (macs_le_creditDev hk) (by positivity)

/-- A good tile's credited multiply-accumulates are at most the credit the cost assumption gives it. -/
theorem macs_le_credit {saltOf : S → List ℕ} {rootOf : ℕ → List ℕ} {H : Q → R} {s : S} {passes : List Pass}
    {U : Workload} {τ : Trace} (hL : RunLayout passes U τ) (hD : pearlCDomainDev devH100 U.layout) {c : Cell}
    (hc : c ∈ cells passes) (hg : GoodCell saltOf rootOf H s passes U τ c) :
    (cellMacs c : ℝ) ≤ (tilesH3 saltOf rootOf (1 / 400) : TileRules Q R S).credit H s U (gOf U.layout c)
      (actOf τ ((auditTiling 64 64 U.layout).unit (gOf U.layout c))) := by
  classical
  obtain ⟨-, hkept, hrows⟩ := Finset.mem_filter.1 hg
  obtain ⟨-, -, -, hbr, hbc⟩ := cell_facts hL hc
  obtain ⟨hpi, hrec, -⟩ := mem_cells.1 hc
  obtain ⟨hNT, hunit, hr, hcols⟩ := cell_audit hL hc
  obtain ⟨hm, ⟨hn, -⟩, hk0, hk128, -⟩ := hD _ (auditTiling_unit_lt 64 64 U.layout hNT)
  have hdec : decOf passes ((auditTiling 64 64 U.layout).unit (gOf U.layout c)) = declOf c.r := by
    rw [hunit]; exact decOf_eq hL hpi hrec
  refine Rat.cast_le.2 (macs_le_share hm (by omega) (Nat.le_of_dvd hk0 hk128) ?_ ?_
    ((congrArg Decl.kept hdec).symm.le.trans hkept)) |> (Rat.cast_natCast (α := ℝ) _).symm.le.trans
  · unfold UnitRecord.credited
    dsimp only
    rw [← List.toFinset_card_of_nodup ((show c.rows.Nodup by rw [hbr]; exact block_nodup _ _ _).filter _)]
    refine card_le_card fun i hi => ?_
    simp only [List.mem_toFinset, List.mem_filter] at hi
    have hir := (Finset.ext_iff.1 hr i).2 (List.mem_toFinset.2 hi.1)
    refine Finset.mem_filter.2 ⟨hir, hrows i hir ((Finset.ext_iff.1 (congrArg Decl.rows hdec) i).2
      (Finset.mem_filter.2 ⟨Finset.mem_range.2 ?_, hi.2⟩))⟩
    simp only [Bool.and_eq_true, decide_eq_true_eq] at hi
    exact hi.2.1.1
  · rw [hcols, List.toFinset_card_of_nodup (show c.cols.Nodup by rw [hbc]; exact block_nodup _ _ _)]
    exact List.length_filter_le _ _

/-- **The published number is what the prover spent**, but for `DELTA + δPearlC q N` = `1/100 + (q + N)/2^128`, over the oracle, the
salt and the sample. **A conditional, not a guarantee**: `CostAssumption` is reported refuted. -/
theorem published_cost [Fintype Q] [DecidableEq Q] [Fintype R] [Fintype S] (CM : CostModel Q R S) (saltOf : S → List ℕ)
    (rootOf : ℕ → List ℕ) (hTT : CostAssumption CM saltOf rootOf) {U : Workload} (hN : U.layout.N ≤ 2 ^ 64)
    (hD : pearlCDomainDev devH100 U.layout) {T : ℝ} (hT : 0 ≤ T) {q : ℕ} (hq : q ≤ 2 ^ 64) {A : Adversary CM}
    (hA : A.Bounded U T q) {passes : (Q → R) → S → List Pass} {ref : (Q → R) → S → ℕ → ℕ → TileOpening}
    (hC : ∀ H s, Committed saltOf rootOf s (passes H s) U (A.trace U H s) (ref H s)) (t : ℕ) :
    Claims.Ex (fun x : (Q → R) × S => Claims.Pr fun c : Sample (passes x.1 x.2) t =>
        ∃ n, Ran (passes x.1 x.2) U (A.trace U x.1 x.2) (ref x.1 x.2) c n ∧ T < n) ≤
      (DELTA : ℝ) + δPearlC q U.layout.N := by
  classical
  refine (ex_le_add_pr _ _ (DELTA : ℝ) (by norm_num [DELTA, Rat.mkRat_eq_div]) (fun x => (_root_.Pouw.pr_le_one _).trans (by norm_num [DELTA, Rat.mkRat_eq_div]))
    (fun x hx => ?_)).trans (add_le_add le_rfl (hTT.2 U ⟨hN, hD⟩ T hT q hq A hA))
  refine (_root_.Pouw.pr_mono fun c hc => ?_).trans (published_good saltOf rootOf x.1 x.2 (hC x.1 x.2) t)
  obtain ⟨n, hrun, hTn⟩ := hc
  refine ⟨n, hrun, fun hcl => hx ?_⟩
  obtain ⟨i, opener, ⟨pl, hpl, -, hpass, ⟨hacc, -, w, hw, hwn⟩, -⟩, -⟩ := hrun
  cases ht : i.testInstance
  case true => exact absurd hTn (not_lt.2 (by rw [← hwn, test_credit hacc hw ht, Nat.cast_zero]; exact hT))
  have hL := hpass ▸ (hpass ▸ hC x.1 x.2 : Committed saltOf rootOf x.2 pl.passes U _ _).layout hpl ht
  rw [div_lt_iff₀ (by norm_num)]
  have hcl' : (n : ℝ) ≤ (1 - 1 / 400) * (((cells (passes x.1 x.2)).filter fun c =>
      GoodCell saltOf rootOf x.1 x.2 (passes x.1 x.2) U (A.trace U x.1 x.2) c).map fun c => (cellMacs c : ℝ)).sum := by
    unfold CreditClaim at hcl
    rw [share_eq] at hcl
    have h := (Rat.cast_le (K := ℝ)).2 hcl
    push_cast [List.map_map, Function.comp_def] at h
    exact h
  refine hTn.trans_le (hcl'.trans ?_)
  rw [mul_comm]
  refine mul_le_mul_of_nonneg_right ?_ (by norm_num)
  rw [← List.sum_toFinset _ ((cells_nodup _).filter _)]
  have hmem : ∀ c ∈ ((cells (passes x.1 x.2)).filter fun c =>
      GoodCell saltOf rootOf x.1 x.2 (passes x.1 x.2) U (A.trace U x.1 x.2) c).toFinset,
      c ∈ cells (passes x.1 x.2) ∧ GoodCell saltOf rootOf x.1 x.2 (passes x.1 x.2) U (A.trace U x.1 x.2) c := fun c hc => by
    simpa using hc
  refine (sum_le_sum fun c hc => macs_le_credit hL hD (hmem c hc).1 (hmem c hc).2).trans ?_
  rw [← sum_image (f := fun g => (tilesH3 saltOf rootOf (1 / 400) : TileRules Q R S).credit x.1 x.2 U g
    (actOf (A.trace U x.1 x.2) ((auditTiling 64 64 U.layout).unit g))) (g := gOf U.layout)
    fun c hc c' hc' h => gOf_inj hL (hmem c hc).1 (hmem c' hc').1 h]
  refine sum_le_sum_of_subset_of_nonneg (fun g hg => ?_) fun g hg _ => ?_
  · obtain ⟨c, hc, rfl⟩ := mem_image.1 hg
    exact (Finset.mem_filter.1 (hmem c hc).2).1
  · have hu := auditTiling_unit_lt 64 64 U.layout (mem_range.1 (Finset.mem_filter.1 hg).1)
    obtain ⟨-, -, hk0, hk128, -⟩ := hD _ hu
    have h := (show (0 : ℚ) ≤ _ by positivity).trans (macs_le_creditDev
      (m := (U.layout.shape ((auditTiling 64 64 U.layout).unit g)).m)
      (n := (U.layout.shape ((auditTiling 64 64 U.layout).unit g)).n) (Nat.le_of_dvd hk0 hk128))
    exact Rat.cast_nonneg.2 (mul_nonneg h (tileShare_nonneg _ _ _))

/-! ## From uniform tickets to the run's coin streams -/

/-- The bytes the run's sample reads: stream `("u", j)` of its key. **The model** takes them as independent uniform bytes, the only
step from the run to the `_coins` theorems; nothing proves it of SHA-512. -/
def coinStreams (key : ByteArray) (tk : List ((ℕ × ℕ) × ℕ)) (t : ℕ) : Fin t → Fin (sampleBytes tk) → Fin 256 :=
  fun j b => ⟨(FlockSoundness.Randomness.stream key [.str "u", .int j.1] (sampleBytes tk))[b.1]!.toNat,
    UInt8.toNat_lt _⟩

/-- **`published_good` over uniform stream bytes**, which number the tickets as `drawn_of_accept` reads an accepted run's; the step
is `coinBytesGiveUniformTickets`, proved. -/
theorem published_good_coins (saltOf : S → List ℕ) (rootOf : ℕ → List ℕ) (H : Q → R) (s : S) {passes : List Pass}
    {U : Workload} {τ : Trace} {ref : ℕ → ℕ → TileOpening} (hC : Committed saltOf rootOf s passes U τ ref) (t : ℕ) :
    Claims.Pr (fun g : Fin t → Fin (sampleBytes (tickets passes)) → Fin 256 => ∃ c : Sample passes t,
        (∀ j, FlockSoundness.Randomness.uniformOn (ticketTotal (tickets passes)) (Properties.Spot.bytesOf (g j)) =
          some (finSigmaFinEquiv (c j)).val) ∧ ∃ n, Ran passes U τ ref c n ∧ ¬ CreditClaim saltOf rootOf H s passes U τ n) ≤
      (DELTA : ℝ) :=
  (coinBytesGiveUniformTickets (tickets passes) t _).trans (published_good saltOf rootOf H s hC t)

/-- **`published_cost` over uniform bytes of the run's streams**, by the same transfer as `published_good_coins`. -/
theorem published_cost_coins [Fintype Q] [DecidableEq Q] [Fintype R] [Fintype S] (CM : CostModel Q R S)
    (saltOf : S → List ℕ) (rootOf : ℕ → List ℕ) (hTT : CostAssumption CM saltOf rootOf) {U : Workload}
    (hN : U.layout.N ≤ 2 ^ 64) (hD : pearlCDomainDev devH100 U.layout) {T : ℝ} (hT : 0 ≤ T) {q : ℕ} (hq : q ≤ 2 ^ 64)
    {A : Adversary CM} (hA : A.Bounded U T q) {passes : (Q → R) → S → List Pass}
    {ref : (Q → R) → S → ℕ → ℕ → TileOpening}
    (hC : ∀ H s, Committed saltOf rootOf s (passes H s) U (A.trace U H s) (ref H s)) (t : ℕ) :
    Claims.Ex (fun x : (Q → R) × S =>
        Claims.Pr fun g : Fin t → Fin (sampleBytes (tickets (passes x.1 x.2))) → Fin 256 => ∃ c : Sample (passes x.1 x.2) t,
          (∀ j, FlockSoundness.Randomness.uniformOn (ticketTotal (tickets (passes x.1 x.2)))
            (Properties.Spot.bytesOf (g j)) = some (finSigmaFinEquiv (c j)).val) ∧
          ∃ n, Ran (passes x.1 x.2) U (A.trace U x.1 x.2) (ref x.1 x.2) c n ∧ T < n) ≤
      (DELTA : ℝ) + δPearlC q U.layout.N :=
  le_trans (Claims.Ex_mono fun x => coinBytesGiveUniformTickets (tickets (passes x.1 x.2)) t
      (fun c => ∃ n, Ran (passes x.1 x.2) U (A.trace U x.1 x.2) (ref x.1 x.2) c n ∧ T < n))
    (published_cost CM saltOf rootOf hTT hN hD hT hq hA hC t)

end Verity.Constructions.PearlPlus
