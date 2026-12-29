module

public import Proofs.Constructions.Lists
public import Proofs.Properties.Pouw.PearlPlus.Sample
public import Proofs.Constructions.Pouw.Sound.Fill
public import Proofs.Constructions.Pouw.Sound.Placed
public import Proofs.Constructions.Pouw.Sound.Tile
public import Proofs.Pouw.PearlC.TileSampleGap

/-!
# PoUW, soundness: what an accepted run's published number stands for

* `accept_checks`: every tile the verifier asked for was opened and accepted. No hypothesis.
* `drawn_of_accept`: every accepted run with tickets is one the bound on the sample speaks of (`Drawn`).
* `caught_le`, `credit_of_share`: its samples on tiles that are not good, and what it publishes where those tiles hold at
  most ε of the tickets.
-/

@[expose] public section

namespace Verity.Constructions.Pouw

open _root_.Pouw (drawsIn MissBound Ticket)
open PouwVerifier.PearlPlus
open Properties.Pouw.PearlPlus hiding Cell
open Finset
open _root_.Pouw.PearlC _root_.Pouw.PearlPlus _root_.Pouw.PearlPlus.Bridge _root_.Pouw.PearlPlus.Sample

variable {Q R S : Type}

/-! ## The verifier: the deployed check as a plain function -/

export PouwVerifier.PearlPlus (check)

/-- `check` accepts the run `i` with the plan `pl`, publishing `n` multiply-accumulates. -/
def Publishes (i : Input) (opener : ℕ → ℕ → Except String TileOpening) (pl : Plan) (n : ℕ) : Prop :=
  (check i opener).accept = true ∧ (check i opener).plan = some pl ∧
    ∃ w, (check i opener).work = some w ∧ w.credited = n

/-- `t` tickets of a run: each a tile, by its credited work, and one of that tile's tickets. -/
abbrev Sample (passes : List Pass) (t : ℕ) : Type := Fin t → Ticket (weightsOf (tickets passes)) (tickets passes).length

/-! ## An accepted run's tiles -/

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

/-! ## The sample -/

/-- The verdict finds a tile over its inert-work bound. -/
def IsOver (pl : Plan) (opener : ℕ → ℕ → Except String TileOpening) (x : ℕ × ℕ) : Bool :=
  match (verdictOf pl opener x).outcome with
  | .overInertBound _ => true
  | _ => false

/-- Every sampled tile is asked for. -/
theorem picks_todo {i : Input} {pl : Plan} (h : plan i = .ok pl) {x : ℕ × ℕ} (hi : x.1 < pl.passes.length)
    (hp : x ∈ pl.picks) : x ∈ pl.todo := by
  obtain ⟨-, -, -, -, -, -, -, key, drawn, -, -, htodo, -, hpicks⟩ := planMeans i pl h
  rw [htodo, ← hpicks]
  exact List.mem_flatMap.2 ⟨(_, x.1), List.mem_zipIdx_iff_getElem?.2 (List.getElem?_eq_getElem hi),
    List.mem_append_left _ (List.mem_filter.2 ⟨hp, by simp⟩)⟩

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
    (h : (check i opener).accept = true) (hheld : i.held = none) (hW : ticketTotal (tickets pl.passes) ≠ 0) :
    ∃ (key : ByteArray) (c : Sample pl.passes i.draws) (n : ℕ),
      (∀ src, i.source = some src → PouwVerifier.PearlPlus.drawKey src (runCommitment pl.passes) = .ok key) ∧
      (∀ j, FlockSoundness.Randomness.uniformOn (ticketTotal (tickets pl.passes))
        (FlockSoundness.Randomness.stream key [.str "u", .int j.1] (sampleBytes (tickets pl.passes))) =
          some (finSigmaFinEquiv (c j)).val) ∧ Drawn pl.passes i opener c n := by
  obtain ⟨-, -, -, -, hroot, -, hsrc, key, drawn, hkey, hdraw, -, -, hpicks⟩ := planMeans i pl hpl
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
  refine ⟨key, c, _, fun src e => hroot ▸ Option.some.inj ((hsrc hheld).symm.trans e) ▸ hkey, hc, pl, hpl, rfl, rfl, ⟨h, hp, _, hw, rfl⟩, ?_⟩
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

/-- The tiles at the positions `bad` hold at most the share `ε` of the tickets. -/
def TicketShare (passes : List Pass) (bad : Finset ℕ) (ε : ℚ) : Prop :=
  ∑ u ∈ bad, (weightsOf (tickets passes) u : ℝ) ≤
    (ε : ℝ) * ∑ u ∈ range (tickets passes).length, (weightsOf (tickets passes) u : ℝ)

/-- **Every sample on a tile that is not good is one the check found over its bound**, where each requested tile that
carries a ticket is good or over its bound. -/
theorem caught_le (saltOf : S → List ℕ) (rootOf : ℕ → List ℕ) (H : Q → R) (s : S) {U : Workload} {τ : Trace} {t : ℕ}
    {i : Input} {opener : ℕ → ℕ → Except String TileOpening} {pl : Plan} {c : Sample pl.passes t} (hpl : plan i = .ok pl)
    (hpicks : pl.picks = List.ofFn fun j => tileOf (tickets pl.passes) (c j))
    (good : ∀ k ∈ cells pl.passes, k.weight.1 ∈ pl.todo → tileCells k ≠ 0 → GoodCell saltOf rootOf H s pl.passes U τ k ∨
      ∃ o why, opener k.i k.weight.1.2 = .ok o ∧
        checkTile k.p (noiseOf k.p k.weight.1.2) k.weight.1.2 o = .overInertBound why) :
    drawsIn (badTiles saltOf rootOf H s pl.passes U τ) c ≤ overInertBoundDraws pl (replay pl opener) := by
  classical
  have hid : ∀ j, ∃ c' ∈ cells pl.passes, (cells pl.passes)[(c j).1.1]? = some c' ∧
      tileOf (tickets pl.passes) (c j) = c'.weight.1 ∧ c'.weight.1 ∈ pl.todo ∧ tileCells c' ≠ 0 := fun j => by
    have hlt := (c j).1.2.trans_eq (tickets_length _)
    have hc' := List.getElem?_eq_getElem hlt
    have he : tileOf (tickets pl.passes) (c j) = (cells pl.passes)[(c j).1.1].weight.1 := by simp [tileOf, tickets_eq]
    refine ⟨_, List.getElem_mem hlt, hc', he, picks_todo hpl
      (List.getElem?_eq_some_iff.1 (mem_cells.1 (List.getElem_mem hlt)).1).1 ?_, fun h0 => ?_⟩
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
    rcases good c' hc' hdo ha with hg | ⟨o, why, ho, hov⟩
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

/-- **The published number is at most the good tiles' work** where the others hold at most the published ε of the
tickets. -/
theorem credit_of_share (saltOf : S → List ℕ) (rootOf : ℕ → List ℕ) (H : Q → R) (s : S) {U : Workload} {τ : Trace}
    {i : Input} {opener : ℕ → ℕ → Except String TileOpening} {pl : Plan} {w : Credit} (hpl : plan i = .ok pl)
    (hacc : (check i opener).accept = true) (hw : (check i opener).work = some w)
    (share : TicketShare pl.passes (badTiles saltOf rootOf H s pl.passes U τ)
      (epsilon i.draws (overInertBoundDraws pl (replay pl opener)) DELTA)) :
    CreditClaim saltOf rootOf H s pl.passes U τ w.credited := by
  classical
  rw [TicketShare, sum_tickets (V := badTiles saltOf rootOf H s pl.passes U τ)
      (fun c => ¬ GoodCell saltOf rootOf H s pl.passes U τ c) (filter_subset _ _) (fun u c hc => by
      obtain ⟨hlt, rfl⟩ := List.getElem?_eq_some_iff.1 hc
      simp [badTiles, tickets_length, hlt]),
    sum_tickets (fun _ => True) (Subset.refl _) (fun u c hc => by
      simp [tickets_length, (List.getElem?_eq_some_iff.1 hc).1]), mul_left_comm] at share
  have share := le_of_mul_le_mul_left share (by exact_mod_cast ticketDen_pos pl.passes)
  obtain ⟨pl', hpl', hwork⟩ := workIsTheCredit.1 i opener hacc
  cases hpl.symm.trans hpl'
  rw [hw, Option.some.injEq, check_verdicts hpl] at hwork
  have hcred := credited_le pl.passes i.draws (overInertBoundDraws pl (replay pl opener)) DELTA
    (fun c => ¬ GoodCell saltOf rootOf H s pl.passes U τ c) (by
      simp only [decide_true, List.filter_true] at share
      exact_mod_cast share)
  have hle : (w.credited : ℚ) ≤ _ := le_trans (by rw [hwork]; unfold testCredit; split_ifs <;> simp) hcred
  simpa only [CreditClaim, not_not] using hle

end Verity.Constructions.Pouw
