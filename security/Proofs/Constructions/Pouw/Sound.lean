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
  `DELTA` (1/100). No cost assumption. `published_good_coins`: the same over uniform stream bytes.
* `ran_of_accept`: every accepted run with tickets is one the next two speak of.
* `published_cost`: under `CostAssumption`, which is reported refuted, it exceeds what the prover spent with probability at
  most `DELTA + δPearlC q N`, that is `1/100 + (q + N)/2^128`.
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

/-- `RunLayout.tile64`, discharged: a run that isn't a test instance's has the served 64 × 64 tiles. -/
theorem served_tiles {i : Input} {pl : Plan} (h : plan i = .ok pl) (ht : i.testInstance = false) :
    ∀ p ∈ pl.passes, p.scheme.tileM = 64 ∧ p.scheme.tileN = 64 :=
  fun p hp => ((planMeans i pl h).2.2.2.1 ht p hp).2

/-- `RunLayout.index_inj`, **open**: no call is in two records of a planned run. `plan` holds every manifest call to its
place (`passesPlaced`), one round a pass; what is missing is that loop's invariant and that `load` keeps the index.
`Committed.layout` takes it, so `accept_good` and what follows need it. -/
def IndicesPlaced : Prop :=
  ∀ (i : Input) (pl : Plan), plan i = .ok pl → ∀ (a a' pos pos' : ℕ) (p p' : Pass) (r r' : UnitRecord),
    pl.passes[a]? = some p → p.records[pos]? = some r → pl.passes[a']? = some p' → p'.records[pos']? = some r' →
      r.matmul.index = r'.matmul.index → a = a' ∧ pos = pos'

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
      rw [show (verdictOf pl opener x).pass = x.1 from congrArg Prod.fst (hk x),
        show (verdictOf pl opener x).tile = x.2 from congrArg Prod.snd (hk x)] at this
      simp at this
    | some v =>
      obtain ⟨y, -, rfl⟩ := List.mem_map.1 (List.mem_of_find?_eq_some hf)
      have hv := List.find?_some hf
      simp only [Bool.and_eq_true, beq_iff_eq] at hv
      rw [show y = x from (hk y).symm.trans (Prod.ext hv.1 hv.2)]
  obtain ⟨x1, x2⟩ := x
  simp only [hfind, Option.any_some, IsOver]
  cases (verdictOf pl opener (x1, x2)).outcome <;> rfl

theorem sum_range_list {α : Type} (f : α → ℝ) : ∀ l : List α, ∑ u ∈ range l.length, (l[u]?.elim 0 f) = (l.map f).sum
  | [] => rfl
  | a :: l => by
    rw [List.length_cons, sum_range_succ', List.map_cons, List.sum_cons, ← sum_range_list f l, add_comm]
    simp

/-- The tickets of any set of tiles are one positive factor times their weight. -/
theorem ticket_sums {passes : List Pass} (hn : ∀ c ∈ cells passes, 0 < c.r.matmul.n) : ∃ L : ℝ, 0 < L ∧
    (∀ u c, (cells passes)[u]? = some c → 0 < weightsOf (tickets passes) u → area c ≠ 0) ∧
    ∀ (q : Cell → Prop) [DecidablePred q] (V : Finset ℕ), V ⊆ range (tickets passes).length →
      (∀ u c, (cells passes)[u]? = some c → (u ∈ V ↔ q c)) →
      ∑ u ∈ V, (weightsOf (tickets passes) u : ℝ) =
        L * ((((cells passes).filter fun c => q c).map fun c => tileWeight c.r c.rows c.cols).sum : ℚ) := by
  classical
  set l := lcmOf ((cells passes).map Cell.weight) with hl
  have hlen : (tickets passes).length = (cells passes).length := by rw [tickets_eq, List.length_map, List.length_map]
  have hdvd : ∀ c ∈ cells passes, (tileWeight c.r c.rows c.cols).den ∣ l := fun c hc => by
    have h := dvd_lcmOf (List.mem_map_of_mem (f := Cell.weight) hc)
    rwa [Cell.weight, ticketWeight_eq _ _ _ (hn c hc)] at h
  have h0 : ∀ c : Cell, 0 ≤ tileWeight c.r c.rows c.cols := fun c => div_nonneg (Nat.cast_nonneg _) (Nat.cast_nonneg _)
  have hl0 : 0 < l := by
    refine Nat.pos_of_ne_zero fun h => ?_
    have hf : ∀ (ws : List ((ℕ × ℕ) × ℕ × ℕ)) (a : ℕ), 0 < a → (∀ e ∈ ws, 0 < e.2.2) →
        0 < ws.foldl (fun l (_, (_, d)) => Nat.lcm l d) a := fun ws => by
      induction ws with
      | nil => exact fun a ha _ => ha
      | cons e ws ih =>
        intro a ha he
        exact ih _ (Nat.lcm_pos ha (he e List.mem_cons_self)) fun e' h' => he e' (List.mem_cons_of_mem _ h')
    refine (hf ((cells passes).map Cell.weight) 1 Nat.one_pos fun e he => ?_).ne' h
    obtain ⟨c, hc, rfl⟩ := List.mem_map.1 he
    rw [Cell.weight, ticketWeight_eq _ _ _ (hn c hc)]
    exact Rat.den_pos _
  have hw : ∀ u c, (cells passes)[u]? = some c →
      (weightsOf (tickets passes) u : ℝ) = l * (tileWeight c.r c.rows c.cols : ℚ) := fun u c hc => by
    have hcm := List.mem_of_getElem? hc
    obtain ⟨m, hm⟩ := hdvd c hcm
    have hd : ((tileWeight c.r c.rows c.cols).den : ℝ) ≠ 0 := by exact_mod_cast (tileWeight c.r c.rows c.cols).den_nz
    unfold weightsOf
    rw [List.getD_eq_getElem?_getD, tickets_eq, List.getElem?_map, List.getElem?_map, hc]
    simp only [Option.map_some, Option.getD_some, Cell.weight, ticketWeight_eq _ _ _ (hn c hcm)]
    rw [← hl, hm, Nat.mul_div_cancel_left _ (Rat.den_pos _)]
    have hnum : (((tileWeight c.r c.rows c.cols).num.toNat : ℕ) : ℤ) = (tileWeight c.r c.rows c.cols).num :=
      Int.toNat_of_nonneg (Rat.num_nonneg.2 (h0 c))
    rw [Rat.cast_def]
    push_cast
    rw [show ((tileWeight c.r c.rows c.cols).num : ℝ) = ((tileWeight c.r c.rows c.cols).num.toNat : ℝ) by
      exact_mod_cast hnum.symm]
    field_simp
  refine ⟨l, by exact_mod_cast hl0, fun u c hc hpos ha => ?_, fun q _ V hV hq => ?_⟩
  · have h := hw u c hc
    have ht : tileWeight c.r c.rows c.cols = 0 := by
      have : tileWeight c.r c.rows c.cols = area c * tick c.r := by unfold tileWeight area tick; push_cast; ring
      rw [this, ha, Nat.cast_zero, zero_mul]
    rw [ht, Rat.cast_zero, mul_zero] at h
    exact hpos.ne' (by exact_mod_cast h)
  · have hsum : ∑ u ∈ V, (weightsOf (tickets passes) u : ℝ) = ∑ u ∈ range (cells passes).length,
        ((cells passes)[u]?.elim 0 fun c => if q c then (l : ℝ) * (tileWeight c.r c.rows c.cols : ℚ) else 0) := by
      rw [← hlen, ← sum_subset hV]
      · refine sum_congr rfl fun u hu => ?_
        have hu' := mem_range.1 (hV hu)
        have hc := List.getElem?_eq_getElem (hlen ▸ hu')
        rw [hc, Option.elim_some, ite_eq_left ((hq u _ hc).1 hu), hw u _ hc]
      · intro u hu hn
        have hc := List.getElem?_eq_getElem (hlen ▸ mem_range.1 hu)
        rw [hc, Option.elim_some, ite_eq_right fun h => hn ((hq u _ hc).2 h)]
    rw [hsum, sum_range_list]
    induction cells passes with
    | nil => simp
    | cons c C ih =>
      rw [List.filter_cons, List.map_cons, List.sum_cons, ih]
      by_cases h : q c <;> simp [h, mul_add]

/-! ## The published number -/

/-- `n` is published by an accepted run of `check` on the passes `passes`, whose sampled tiles are those the tickets `c`
name, and no collision is at hand. -/
def Ran (passes : List Pass) (U : Workload) (τ : Trace) (ref : ℕ → ℕ → TileOpening) {t : ℕ} (c : Sample passes t)
    (n : ℕ) : Prop :=
  ∃ i opener pl, plan i = .ok pl ∧ i.draws = t ∧ pl.passes = passes ∧ Publishes i opener pl n ∧
    pl.picks = List.ofFn (fun j => tileOf (tickets passes) (c j)) ∧ ¬ Break passes opener U τ ref

theorem mapM_get {α β : Type} (F : α → Option β) : ∀ (xs : List α) (l : List β), xs.mapM F = some l →
    l.length = xs.length ∧ ∀ j (hx : j < xs.length) (hj : j < l.length), F xs[j] = some l[j]
  | [], l, h => by cases h; exact ⟨rfl, fun _ hx => absurd hx (Nat.not_lt_zero _)⟩
  | a :: xs, l, h => by
    rw [List.mapM_cons] at h
    obtain ⟨b, hb, h⟩ := Option.bind_eq_some_iff.1 h
    obtain ⟨bs, hbs, h⟩ := Option.bind_eq_some_iff.1 h
    cases h
    obtain ⟨h1, h2⟩ := mapM_get F xs bs hbs
    refine ⟨congrArg (· + 1) h1, fun j hx hj => ?_⟩
    cases j with
    | zero => exact hb
    | succ j => exact h2 j (Nat.lt_of_succ_lt_succ hx) (Nat.lt_of_succ_lt_succ hj)

/-- **Every accepted run with tickets is such a run**: its sample is the tickets numbered by the integers its key's SHA-512
streams give. That those integers are uniform is the model's: `coinBytesGiveUniformTickets` proves it of uniform streams. -/
theorem ran_of_accept {i : Input} {opener : ℕ → ℕ → Except String TileOpening} {pl : Plan} (hpl : plan i = .ok pl)
    (h : (check i opener).accept = true) (hW : ticketTotal (tickets pl.passes) ≠ 0) {U : Workload} {τ : Trace}
    {ref : ℕ → ℕ → TileOpening} (hbr : ¬ Break pl.passes opener U τ ref) :
    ∃ (key : ByteArray) (c : Sample pl.passes i.draws) (n : ℕ), PouwVerifier.PearlPlus.drawKey pl.source pl.root = .ok key ∧
      (∀ j, FlockSoundness.Randomness.uniformOn (ticketTotal (tickets pl.passes))
        (FlockSoundness.Randomness.stream key [.str "u", .int j.1] (sampleBytes (tickets pl.passes))) =
          some (finSigmaFinEquiv (c j)).val) ∧ Ran pl.passes U τ ref c n := by
  obtain ⟨-, -, -, -, -, -, -, key, drawn, hkey, hdraw, -, -, hpicks⟩ := planMeans i pl hpl
  have hd := drawIsOnItsStreams pl.passes key i.draws
  rw [hdraw, ite_eq_right hW] at hd
  have hd := hd.symm
  obtain ⟨hlen, hall⟩ := mapM_get _ _ _ hd
  rw [List.length_range] at hlen
  have hj : ∀ j : Fin i.draws, ∃ c : Ticket (weightsOf (tickets pl.passes)) (tickets pl.passes).length,
      FlockSoundness.Randomness.uniformOn (ticketTotal (tickets pl.passes))
        (FlockSoundness.Randomness.stream key [.str "u", .int j.1] (sampleBytes (tickets pl.passes))) =
          some (finSigmaFinEquiv c).val ∧ drawn[j.1]'(by rw [hlen]; exact j.2) = tileOf (tickets pl.passes) c := fun j => by
    have h := hall j.1 (by simp) (by rw [hlen]; exact j.2)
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
  refine ⟨key, c, _, hkey, hc, i, opener, pl, hpl, rfl, rfl, ⟨h, hp, _, hw, rfl⟩, ?_, hbr⟩
  rw [hpicks]
  refine List.ext_getElem (by simp [hlen]) fun j h1 h2 => ?_
  simpa using hc' ⟨j, by rwa [← hlen]⟩

open Classical in
/-- The run's tiles that aren't good, by their positions among the tickets. -/
noncomputable def badTiles (saltOf : S → List ℕ) (rootOf : ℕ → List ℕ) (H : Q → R) (s : S) (passes : List Pass)
    (U : Workload) (τ : Trace) : Finset ℕ :=
  (range (tickets passes).length).filter fun u => ∃ c, (cells passes)[u]? = some c ∧
    ¬ GoodCell saltOf rootOf H s passes U τ c

/-- **The published number is the good tiles' work**, unless the sample caught too few of the bad ones for their share. -/
theorem ran_credit (saltOf : S → List ℕ) (rootOf : ℕ → List ℕ) (H : Q → R) (s : S) {passes : List Pass} {U : Workload}
    {τ : Trace} {ref : ℕ → ℕ → TileOpening} (hC : Committed saltOf rootOf s passes U τ ref) {t n : ℕ}
    {c : Sample passes t} (hrun : Ran passes U τ ref c n) (hn : ¬ CreditClaim saltOf rootOf H s passes U τ n) :
    ((epsilon t (drawsIn (badTiles saltOf rootOf H s passes U τ) c) DELTA : ℚ) : ℝ) *
        ∑ u ∈ range (tickets passes).length, (weightsOf (tickets passes) u : ℝ) <
      ∑ u ∈ badTiles saltOf rootOf H s passes U τ, (weightsOf (tickets passes) u : ℝ) := by
  classical
  obtain ⟨i, opener, pl, hpl, rfl, rfl, ⟨hacc, -, w, hw, rfl⟩, hpicks, hbr⟩ := hrun
  have hlen : (tickets pl.passes).length = (cells pl.passes).length := by
    rw [tickets_eq, List.length_map, List.length_map]
  have hnpos : ∀ c ∈ cells pl.passes, 0 < c.r.matmul.n := fun c hc => cell_n_pos hC.layout hc
  obtain ⟨L, hL, harea, hsums⟩ := ticket_sums hnpos
  by_contra hle
  refine hn ?_
  rw [not_lt, hsums (fun c => ¬ GoodCell saltOf rootOf H s pl.passes U τ c)
    (badTiles saltOf rootOf H s pl.passes U τ) (filter_subset _ _) (fun u c hc => by
      obtain ⟨this, rfl⟩ := List.getElem?_eq_some_iff.1 hc
      simp [badTiles, hlen, this]),
    hsums (fun _ => True) (range (tickets pl.passes).length) (Subset.refl _) (fun u c hc => by
      have := (List.getElem?_eq_some_iff.1 hc).1
      simp [hlen, this]), mul_left_comm] at hle
  have hle' := le_of_mul_le_mul_left hle hL
  -- each sample on a bad tile is one the verdict found over the bound
  have hid : ∀ j, ∃ c' ∈ cells pl.passes, (cells pl.passes)[(c j).1.1]? = some c' ∧
      tileOf (tickets pl.passes) (c j) = c'.weight.1 ∧ area c' ≠ 0 := fun j => by
    have hlt : (c j).1.1 < (cells pl.passes).length := by rw [← hlen]; exact (c j).1.2
    have hc' := List.getElem?_eq_getElem hlt
    refine ⟨_, List.getElem_mem _, hc', ?_, harea _ _ hc' (lt_of_le_of_lt (Nat.zero_le _) (c j).2.2)⟩
    simp [tileOf, tickets_eq]
  have hmem : ∀ j, tileOf (tickets pl.passes) (c j) ∈ pl.picks := fun j => by
    rw [hpicks]; exact List.mem_ofFn.2 ⟨j, rfl⟩
  have hsub : ∀ x ∈ pl.picks, x ∈ pl.todo := fun x hx => by
    rw [hpicks] at hx
    obtain ⟨j, rfl⟩ := List.mem_ofFn.1 hx
    obtain ⟨c', hc', -, he, -⟩ := hid j
    have hp := hmem j
    rw [he] at hp ⊢
    exact picks_todo hpl hc' hp
  have hover : drawsIn (badTiles saltOf rootOf H s pl.passes U τ) c ≤ overInertBoundDraws pl (replay pl opener) := by
    rw [overDraws_eq hpl hsub, hpicks, List.countP_eq_length_filter, ← List.countP_eq_length_filter, List.ofFn_eq_map,
      List.countP_map, List.countP_eq_length_filter]
    unfold drawsIn
    rw [← List.toFinset_card_of_nodup ((List.nodup_finRange _).filter _)]
    refine card_le_card fun j hj => ?_
    obtain ⟨c', hc', hget, he, ha⟩ := hid j
    simp only [badTiles, mem_filter, mem_univ, true_and, mem_range] at hj
    obtain ⟨-, c'', hc'', hbad⟩ := hj
    obtain rfl := Option.some.inj (hget.symm.trans hc'')
    have hdo := hsub _ (hmem j)
    rw [he] at hdo
    rcases accept_good saltOf rootOf H s hacc hpl hC hc' hdo ha with hg | ⟨o, why, ho, hov⟩ | hb
    · exact absurd hg hbad
    · simp only [List.mem_toFinset, List.mem_filter, List.mem_finRange, true_and, Function.comp, he, IsOver, verdictOf]
      obtain ⟨hpi, -, -⟩ := mem_cells.1 hc'
      have hp! : pl.passes[c'.weight.1.1]! = c'.p := by
        obtain ⟨hil, hip⟩ := List.getElem?_eq_some_iff.1 hpi
        rw [show c'.weight.1.1 = c'.i from rfl, getElem!_pos pl.passes c'.i hil, hip]
      rw [hp!, (cell_tile hc').1, show opener c'.weight.1.1 c'.weight.1.2 = .ok o from ho]
      simp only [hov]
    · exact absurd hb hbr
  obtain ⟨pl', hpl', hwork⟩ := workIsTheCredit.1 i opener hacc
  rw [hpl, Except.ok.injEq] at hpl'
  subst hpl'
  have hver : (check i opener).verdicts = replay pl opener := by
    unfold check at hacc ⊢
    rw [hpl] at hacc ⊢
    dsimp only at hacc ⊢
    split <;> rfl
  rw [hw, Option.some.injEq, hver] at hwork
  have hcred := credited_le pl.passes i.draws (overInertBoundDraws pl (replay pl opener)) DELTA
    (fun c => ¬ GoodCell saltOf rootOf H s pl.passes U τ c) hnpos (by
      have h0 : 0 ≤ ((cells pl.passes).map fun c => tileWeight c.r c.rows c.cols).sum := List.sum_nonneg (by
        simp only [List.mem_map]
        rintro _ ⟨c, -, rfl⟩
        exact div_nonneg (Nat.cast_nonneg _) (Nat.cast_nonneg _))
      refine le_trans ?_ (mul_le_mul_of_nonneg_right (epsilon_mono i.draws DELTA hover) h0)
      have h1 : ((cells pl.passes).filter fun _ => decide True) = cells pl.passes := by simp
      rw [h1] at hle'
      exact_mod_cast hle')
  have hle : (w.credited : ℚ) ≤ _ := le_trans (by
    rw [hwork]
    unfold testCredit
    split_ifs
    · exact Nat.cast_nonneg _
    · exact le_refl _) hcred
  simpa only [CreditClaim, not_not, share_eq] using hle

/-- **The published number stands for good work.** Over a uniform sample of any number of tickets, an accepted,
collision-free run publishes more than `1 − share` (1 − 1/400) of its good tiles' multiply-accumulates with
probability at most the code's `DELTA` (1/100). It takes no assumption on the prover's cost. -/
theorem published_good (saltOf : S → List ℕ) (rootOf : ℕ → List ℕ) (H : Q → R) (s : S) {passes : List Pass} {U : Workload}
    {τ : Trace} {ref : ℕ → ℕ → TileOpening} (hC : Committed saltOf rootOf s passes U τ ref) (t : ℕ) :
    pr (fun c : Sample passes t => ∃ n, Ran passes U τ ref c n ∧ ¬ CreditClaim saltOf rootOf H s passes U τ n) ≤
      (DELTA : ℝ) := by
  classical
  refine (_root_.Pouw.pr_mono fun c hc => ?_).trans (epsilon_missBound t DELTA (by decide)
    (tickets passes).length (weightsOf (tickets passes)) (badTiles saltOf rootOf H s passes U τ)
    (filter_subset _ _))
  obtain ⟨n, hrun, hn⟩ := hc
  exact ran_credit saltOf rootOf H s hC hrun hn

/-! ## The cost -/

/-- In the scheme's domain a unit's credited work exceeds its multiply-accumulates by more than the inert-work share. -/
theorem macs_le_creditDev {m n k : ℕ} (hk : 128 ≤ k) :
    ((m : ℚ) * n * k) ≤ (1 - 1 / 400) * creditDevRev1 devH100 ⟨m, n, k⟩ := by
  have hk' : (128 : ℚ) ≤ k := by exact_mod_cast hk
  have hmn : (0 : ℚ) ≤ m * n := by positivity
  have hmk : (0 : ℚ) ≤ m * k := by positivity
  have h := mul_le_mul_of_nonneg_left hk' hmn
  norm_num [creditDevRev1, firstAddDev, creditDev, devH100, Prices.h100, Params.pi, Costs.adopted]
  nlinarith

/-- A good tile's credited multiply-accumulates are at most the credit the cost assumption gives it. -/
theorem macs_le_credit {saltOf : S → List ℕ} {rootOf : ℕ → List ℕ} {H : Q → R} {s : S} {passes : List Pass}
    {U : Workload} {τ : Trace} (hL : RunLayout passes U τ) (hD : pearlCDomainDev devH100 U.layout) {c : Cell}
    (hc : c ∈ cells passes) (hg : GoodCell saltOf rootOf H s passes U τ c) :
    (cellMacs c : ℝ) ≤ (tilesH3 saltOf rootOf (1 / 400) : TileRules Q R S).credit H s U (gOf U.layout c)
      (actOf τ ((auditTiling 64 64 U.layout).unit (gOf U.layout c))) := by
  classical
  obtain ⟨-, hkept, hrows⟩ := Finset.mem_filter.1 hg
  obtain ⟨hpm, hrm, -, hbr, hbc⟩ := cell_facts hL hc
  obtain ⟨hpi, hrec, -⟩ := mem_cells.1 hc
  obtain ⟨hu, -, -, -, -⟩ := hL.unit _ hpm _ hrm
  obtain ⟨-, hunit, hr, hcols⟩ := cell_audit hL hc
  obtain ⟨hm, ⟨hn, -⟩, hk0, hk128, -⟩ := hD _ hu
  change (decOf passes ((auditTiling 64 64 U.layout).unit (gOf U.layout c))).kept ≤
    (U.layout.shape ((auditTiling 64 64 U.layout).unit (gOf U.layout c))).k at hkept
  change ∀ i ∈ (auditTiling 64 64 U.layout).rows (gOf U.layout c),
    i ∈ (decOf passes ((auditTiling 64 64 U.layout).unit (gOf U.layout c))).rows →
      (semH3 saltOf rootOf : PearlCSem Q R S).RowOK
        (U.layout.shape ((auditTiling 64 64 U.layout).unit (gOf U.layout c))).m
        (U.layout.shape ((auditTiling 64 64 U.layout).unit (gOf U.layout c))).k
        (actOf τ ((auditTiling 64 64 U.layout).unit (gOf U.layout c))) i at hrows
  change (cellMacs c : ℝ) ≤ (((1 - 1 / 400) * creditDevRev1 devH100
    (U.layout.shape ((auditTiling 64 64 U.layout).unit (gOf U.layout c))) *
      tileShare (U.layout.shape ((auditTiling 64 64 U.layout).unit (gOf U.layout c)))
        ((semH3 saltOf rootOf : PearlCSem Q R S).passRows
          (U.layout.shape ((auditTiling 64 64 U.layout).unit (gOf U.layout c)))
          (actOf τ ((auditTiling 64 64 U.layout).unit (gOf U.layout c)))
          ((auditTiling 64 64 U.layout).rows (gOf U.layout c)))
        ((auditTiling 64 64 U.layout).cols (gOf U.layout c)) : ℚ) : ℝ)
  rw [hunit, decOf_eq hL hpi hrec, hr] at hrows
  rw [hunit, decOf_eq hL hpi hrec] at hkept
  rw [hunit, hr, hcols]
  generalize U.layout.shape c.r.matmul.index = sh at *
  set P := (semH3 saltOf rootOf : PearlCSem Q R S).passRows sh (actOf τ c.r.matmul.index) c.rows.toFinset with hP
  have hcr : (c.r.credited c.rows c.cols).1.length ≤ #P := by
    unfold UnitRecord.credited
    dsimp only
    rw [← List.toFinset_card_of_nodup ((show c.rows.Nodup by rw [hbr]; exact block_nodup _ _ _).filter _)]
    refine card_le_card fun i hi => ?_
    simp only [List.mem_toFinset, List.mem_filter] at hi
    refine Finset.mem_filter.2 ⟨List.mem_toFinset.2 hi.1, hrows i (List.mem_toFinset.2 hi.1) ?_⟩
    refine Finset.mem_filter.2 ⟨Finset.mem_range.2 ?_, hi.2⟩
    have := hi.2
    simp only [Bool.and_eq_true, decide_eq_true_eq] at this
    exact this.1.1
  have hcc : (c.r.credited c.rows c.cols).2.length ≤ #c.cols.toFinset := by
    rw [List.toFinset_card_of_nodup (show c.cols.Nodup by rw [hbc]; exact block_nodup _ _ _)]
    exact List.length_filter_le _ _
  have h1 : (cellMacs c : ℚ) ≤ #P * #c.cols.toFinset * sh.k := by
    unfold cellMacs
    exact_mod_cast Nat.mul_le_mul (Nat.mul_le_mul hcr hcc) hkept
  have hmn : (0 : ℚ) < sh.m * sh.n := by
    have h1 : (0 : ℚ) < sh.m := by exact_mod_cast hm
    have h2 : (0 : ℚ) < sh.n := by exact_mod_cast (show 0 < sh.n by omega)
    positivity
  have h2 := macs_le_creditDev (m := sh.m) (n := sh.n) (Nat.le_of_dvd hk0 hk128)
  have h3 : (cellMacs c : ℚ) ≤ (1 - 1 / 400) * creditDevRev1 devH100 sh * tileShare sh P c.cols.toFinset := by
    refine h1.trans ?_
    unfold tileShare
    rw [mul_div_assoc', le_div_iff₀ hmn]
    calc _ = (sh.m * sh.n * sh.k : ℚ) * (#P * #c.cols.toFinset) := by ring
      _ ≤ _ := mul_le_mul_of_nonneg_right h2 (by positivity)
  exact_mod_cast h3

/-- **The published number is what the prover spent**, under `CostAssumption`, **which is reported refuted**. Over the
oracle, the epoch's salt and a uniform sample, a prover that spends at most `T` and asks the oracle at most `q` times has an
accepted, collision-free run that publishes more than `T` with probability at most `DELTA + δPearlC q N`, that is
`1/100 + (q + N)/2^128`, over the oracle and salt, then the sample. The premise is in doubt: the lock reports it
refuted, so this is a conditional, not a guarantee. Both
numbers are in dense FP8 multiply-accumulates, `N` is the number of the workload's matrix products, and the bound covers
the scheme's whole domain. -/
theorem published_cost [Fintype Q] [DecidableEq Q] [Fintype R] [Fintype S] (CM : CostModel Q R S) (saltOf : S → List ℕ)
    (rootOf : ℕ → List ℕ) (hTT : CostAssumption CM saltOf rootOf) {U : Workload} (hN : U.layout.N ≤ 2 ^ 64)
    (hD : pearlCDomainDev devH100 U.layout) {T : ℝ} (hT : 0 ≤ T) {q : ℕ} (hq : q ≤ 2 ^ 64) {A : Adversary CM}
    (hA : A.Bounded U T q) {passes : (Q → R) → S → List Pass} {ref : (Q → R) → S → ℕ → ℕ → TileOpening}
    (hC : ∀ H s, Committed saltOf rootOf s (passes H s) U (A.trace U H s) (ref H s)) (t : ℕ) :
    Claims.Ex (fun x : (Q → R) × S => pr fun c : Sample (passes x.1 x.2) t =>
        ∃ n, Ran (passes x.1 x.2) U (A.trace U x.1 x.2) (ref x.1 x.2) c n ∧ T < n) ≤
      (DELTA : ℝ) + δPearlC q U.layout.N := by
  classical
  refine (ex_le_add_pr _ _ (DELTA : ℝ) (by norm_num [DELTA, Rat.mkRat_eq_div]) (fun x => (_root_.Pouw.pr_le_one _).trans (by norm_num [DELTA, Rat.mkRat_eq_div]))
    (fun x hx => ?_)).trans (add_le_add le_rfl (hTT.2 U ⟨hN, hD⟩ T hT q hq A hA))
  refine (_root_.Pouw.pr_mono fun c hc => ?_).trans (published_good saltOf rootOf x.1 x.2 (hC x.1 x.2) t)
  obtain ⟨n, hrun, hTn⟩ := hc
  refine ⟨n, hrun, fun hcl => hx ?_⟩
  have hL := (hC x.1 x.2).layout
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

/-- The bytes the run's sample reads: stream `("u", j)` of its key, `sampleBytes` long (`drawIsOnItsStreams`). **The
model** reads these as independent uniform bytes, SHA-512 as a random oracle on a key fixed after the commitment. It is
the only step from the run to `published_good_coins`; nothing proves it of SHA-512. -/
def coinStreams (key : ByteArray) (tk : List ((ℕ × ℕ) × ℕ)) (t : ℕ) : Fin t → Fin (sampleBytes tk) → Fin 256 :=
  fun j b => ⟨(FlockSoundness.Randomness.stream key [.str "u", .int j.1] (sampleBytes tk))[b.1]!.toNat,
    UInt8.toNat_lt _⟩

/-- **`published_good` over uniform stream bytes**: the tickets the bytes number (as `ran_of_accept` reads an accepted
run's) fall where an accepted, collision-free run overstates its good work with probability at most `DELTA`. The step from
uniform tickets to uniform bytes is `coinBytesGiveUniformTickets`, proved. -/
theorem published_good_coins (saltOf : S → List ℕ) (rootOf : ℕ → List ℕ) (H : Q → R) (s : S) {passes : List Pass}
    {U : Workload} {τ : Trace} {ref : ℕ → ℕ → TileOpening} (hC : Committed saltOf rootOf s passes U τ ref) (t : ℕ) :
    pr (fun g : Fin t → Fin (sampleBytes (tickets passes)) → Fin 256 => ∃ c : Sample passes t,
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
        pr fun g : Fin t → Fin (sampleBytes (tickets (passes x.1 x.2))) → Fin 256 => ∃ c : Sample (passes x.1 x.2) t,
          (∀ j, FlockSoundness.Randomness.uniformOn (ticketTotal (tickets (passes x.1 x.2)))
            (Properties.Spot.bytesOf (g j)) = some (finSigmaFinEquiv (c j)).val) ∧
          ∃ n, Ran (passes x.1 x.2) U (A.trace U x.1 x.2) (ref x.1 x.2) c n ∧ T < n) ≤
      (DELTA : ℝ) + δPearlC q U.layout.N :=
  le_trans (Claims.Ex_mono fun x => coinBytesGiveUniformTickets (tickets (passes x.1 x.2)) t
      (fun c => ∃ n, Ran (passes x.1 x.2) U (A.trace U x.1 x.2) (ref x.1 x.2) c n ∧ T < n))
    (published_cost CM saltOf rootOf hTT hN hD hT hq hA hC t)

end Verity.Constructions.Pouw
