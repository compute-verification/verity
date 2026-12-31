module

public import Proofs.Constructions.FlockTyped.OpeningLanesRun
public import Proofs.Constructions.FlockTyped.OpeningLanesCount
public import Proofs.Constructions.FlockTyped.OpeningCarried
public import Proofs.Constructions.FlockTyped.OpeningQueries

/-! `LanesSum` at any prover's run of the conversation (`lanesSum`): with level l's lane coins a block beside the rest
(`Splits`, `setLanes`), the claim before the lanes, the word and the weight are fixed by the rest (`carried_fixed`,
`weight_fixed`), each lane message by the lane coins before it (`laneMsg_causal`), and the tables near the word are a
list of at most `L l` (`near_list`, from `ListSize`); so the lane rounds' count (`lanes_count`) bounds it, a table at a
time. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Verity.Security Rounds Rounds.Execution Common
open Constructions.Common (seqs)

/-! ## The draws, the fits and the near tables -/

theorem seqs_draws {A : Type} (xs : List A) : ∀ n, seqs xs n = (draws xs n).map List.ofFn
  | 0 => rfl
  | n + 1 => by
    rw [Constructions.Common.seqs_succ, seqs_draws xs n, draws, List.map_flatMap]
    congr 1
    funext a
    simp [List.ofFn_succ, Function.comp_def]

section lanes
variable {E : Type} [OfNat E 0]

/-- Level l's lane coins have the schedule's lengths at q if they do at any q' as long. -/
theorem fit_setLanes (S : Constraints) (l : Nat) (rc : RepetitionCoins E S) (q q' : List (Wide E))
    (len : q'.length = q.length) (fit : (setLanes S l rc q).opening.Fit S) : (setLanes S l rc q').opening.Fit S := by
  by_cases h : l < lastIndex S.m
  · have e : ∀ x : List (Wide E), (setLanes S l rc x).opening =
        { rc.opening with folds := rc.opening.folds.set l { foldCoinsAt rc.opening l with rounds := x } } := fun x => by
      simp [setLanes, h]
    rw [e] at fit ⊢
    obtain ⟨a, b, c, d, e⟩ := fit
    refine ⟨a, by simpa using b, fun i hi => ?_, d, e⟩
    have := c i (by simpa using hi)
    by_cases hil : l = i
    · subst hil
      simp only [List.get_eq_getElem, List.getElem_set_self] at this ⊢
      exact ⟨by rw [len]; exact this.1, this.2⟩
    · simp only [List.get_eq_getElem, List.getElem_set_ne hil] at this ⊢
      exact this
  · have e : ∀ x : List (Wide E), (setLanes S l rc x).opening = { rc.opening with rounds := x } := fun x => by
      simp [setLanes, h]
    rw [e] at fit ⊢
    obtain ⟨a, b, c, d, e⟩ := fit
    exact ⟨a, b, c, by rw [len]; exact d, e⟩

end lanes

section near
variable {E : Type} [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [Inv E] (packing : Packing E) (ω : Nat → E)

/-- **The near tables as a list**: where pairwise distinct tables near a word number at most L, some L of them stand
    for all, each near table agreeing with one of them on the first N entries. -/
theorem near_list (lv : Level) (rad : Nat) (word : Nat → List Word) (L N : Nat)
    (bound : ∀ gs : List (Nat → E), gs.Pairwise (fun g g' => ∃ i < N, g i ≠ g' i) →
      (∀ g ∈ gs, Near packing ω lv rad word g) → gs.length ≤ L) :
    ∃ G : List (Nat → E), G.length ≤ L ∧ (∀ g ∈ G, Near packing ω lv rad word g) ∧
      ∀ g, Near packing ω lv rad word g → ∃ g' ∈ G, ∀ i < N, g i = g' i := by
  classical
  let P := fun k => ∃ gs : List (Nat → E), gs.length = k ∧ gs.Pairwise (fun g g' => ∃ i < N, g i ≠ g' i) ∧
    ∀ g ∈ gs, Near packing ω lv rad word g
  have p0 : P 0 := ⟨[], rfl, List.Pairwise.nil, fun _ h => absurd h List.not_mem_nil⟩
  obtain ⟨gs, len, pw, near⟩ := Nat.findGreatest_spec (P := P) (Nat.zero_le L) p0
  refine ⟨gs, len ▸ Nat.findGreatest_le L, near, fun g hg => ?_⟩
  by_contra none
  push Not at none
  have more : P (Nat.findGreatest P L + 1) := ⟨g :: gs, by simp [len], List.pairwise_cons.mpr
    ⟨fun g' h => by obtain ⟨i, hi, ne⟩ := none g' h; exact ⟨i, hi, ne⟩, pw⟩,
    fun g' h => by rcases List.mem_cons.mp h with rfl | h; exacts [hg, near g' h]⟩
  have le : Nat.findGreatest P L + 1 ≤ L := by
    have := bound _ more.choose_spec.2.1 more.choose_spec.2.2
    rw [more.choose_spec.1] at this
    exact this
  exact Nat.findGreatest_is_greatest (Nat.lt_succ_self _) le more

end near

/-! ## The claim before the lanes at any prover's run -/

section run
variable {E Digest : Type} [Field E] [Extension E] [DecidableEq Digest]
  (coin : Codec E) (numberBits : Nat) (digest : Codec Digest) (digestBits : Nat)
  {Op : Nat → Type} {Blind : Type} {width : Nat} (D : CircuitDescription Op) (commit : Commitment Blind width)
  (constraints : DecidedStatement D commit → Constraints) (s : DecidedStatement D commit) (σ : Strategy)
  (lagrange : E → Fin 64 → E) (skip : SkipDomain E) (pinned : Fin 7 → E) (packing : Packing E)
  (ω : Nat → E) (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest) (saltBits : Nat)
  (low : E → Nat)

theorem lanesMove_mono (S : Constraints) (w : Fin 2) {j l : Nat} (le : j ≤ l) :
    lanesMove S numberBits w j ≤ lanesMove S numberBits w l := by
  obtain ⟨k, rfl⟩ := Nat.exists_eq_add_of_le le
  simp only [lanesMove, lanesBefore, List.range_add, List.flatMap_append, List.length_append]
  omega

/-- **The check's state before level l's lanes is fixed by the coins before them**, for any prover: at two coins that
    agree as `lanes_coinsBefore` asks, with openings the bit accepts on rows that are the words' (each level's word a
    function of the coins before its cap), the states are the same. Of the draws: repetition w's opening coins, and at
    w = 1 the first repetition's, have the schedule's lengths. -/
theorem carried_fixed (w : Fin 2) (l : Nat) (hl : l ≤ lastIndex (constraints s).m) (c c' : SessionCoins E (constraints s))
    (links : Fin (2 * (constraints s).regions.length) → Claim E E (constraints s))
    (pts : c.points = c'.points) (first : w = 1 → c.first = c'.first) (fit : w = 1 → c.first.opening.Fit (constraints s))
    (fitW : (c.rep w).opening.Fit (constraints s)) (fitW' : (c'.rep w).opening.Fit (constraints s))
    (hz : (c.rep w).zerocheck = (c'.rep w).zerocheck) (hlc : (c.rep w).lincheck = (c'.rep w).lincheck)
    (hr : (c.rep w).ringSwitch = (c'.rep w).ringSwitch) (point : (c.rep w).opening.point = (c'.rep w).opening.point)
    (batch : (c.rep w).opening.batch = (c'.rep w).opening.batch)
    (folds : (c.rep w).opening.folds.take l = (c'.rep w).opening.folds.take l)
    (m m' : SessionResponse Digest E E (constraints s))
    (hm : response coin numberBits digest digestBits D commit constraints s σ c = some m)
    (hm' : response coin numberBits digest digestBits D commit constraints s σ c' = some m')
    (w₀ : Nat → List Word) (words : Nat → List Message → Nat → List Word) (o o' : Openings Digest)
    (bit : (checkOpening ω packing.pack low node leaf saltBits (constraints s) m.root
      (front lagrange skip pinned packing (constraints s) (fun i => (links i).lift) (m.rep w) (c.rep w)).1
        (m.rep w).opening (c.rep w).opening o).2 = true)
    (bit' : (checkOpening ω packing.pack low node leaf saltBits (constraints s) m'.root
      (front lagrange skip pinned packing (constraints s) (fun i => (links i).lift) (m'.rep w) (c'.rep w)).1
        (m'.rep w).opening (c'.rep w).opening o').2 = true)
    (rows : RowsOn w₀ (fun l => words l (coinsBefore coin numberBits c (closeMove (constraints s) numberBits w (l - 1))))
      (entries (levelsOf packing ω low (constraints s) m.root
        (front lagrange skip pinned packing (constraints s) (fun i => (links i).lift) (m.rep w) (c.rep w)).1
          (m.rep w).opening (c.rep w).opening o) o))
    (rows' : RowsOn w₀ (fun l => words l (coinsBefore coin numberBits c' (closeMove (constraints s) numberBits w (l - 1))))
      (entries (levelsOf packing ω low (constraints s) m'.root
        (front lagrange skip pinned packing (constraints s) (fun i => (links i).lift) (m'.rep w) (c'.rep w)).1
          (m'.rep w).opening (c'.rep w).opening o') o')) :
    carriedAt packing low (constraints s)
        (front lagrange skip pinned packing (constraints s) (fun i => (links i).lift) (m.rep w) (c.rep w)).1
        (m.rep w).opening (c.rep w).opening o l =
      carriedAt packing low (constraints s)
        (front lagrange skip pinned packing (constraints s) (fun i => (links i).lift) (m'.rep w) (c'.rep w)).1
        (m'.rep w).opening (c'.rep w).opening o' l := by
  obtain ⟨fz, fl, fr⟩ := front_fixed coin numberBits digest digestBits D commit constraints s σ w c c' pts first fit hz hlc
    hr m m' hm hm'
  rw [front_congr lagrange skip pinned packing _ (m.rep w) (m'.rep w) (c.rep w) (c'.rep w) fz fl fr hz hlc hr]
  obtain ⟨hv, hf, hfo⟩ := head_fixed coin numberBits digest digestBits D commit constraints s σ w l hl c c' pts first fit
    fitW fitW' hz hlc hr point batch folds m m' hm hm'
  have cb := lanes_coinsBefore coin numberBits _ w l hl c c' pts first fit fitW fitW' hz hlc hr point batch folds
  have cf : ∀ cc : OpeningCoins E, cc.Fit (constraints s) → cc.folds.length = lastIndex (constraints s).m :=
    fun cc h => h.2.1
  refine carriedAt_congr packing low _ _ _ _ _ _ _ _ l hv hf hfo point batch folds fun j hj => ?_
  have p₁ := rows_pinned packing ω node leaf saltBits low (constraints s) m.root _ (m.rep w).opening (c.rep w).opening o
    w₀ _ bit rows (cf _ fitW) j (by omega)
  have p₂ := rows_pinned packing ω node leaf saltBits low (constraints s) m'.root _ (m'.rep w).opening (c'.rep w).opening
    o' w₀ _ bit' rows' (cf _ fitW') j (by omega)
  rw [p₁, p₂]
  have fj : foldCoinsAt (c.rep w).opening j = foldCoinsAt (c'.rep w).opening j := by
    have := congrArg (·[j]?) folds
    simp only [List.getElem?_take_of_lt hj] at this
    simp [foldCoinsAt, List.getD_eq_getElem?_getD, this]
  rw [fj]
  refine congrArg (fun f => List.map f (positions low (levelOf (constraints s).m j)
    (foldCoinsAt (c'.rep w).opening j).query.queries)) ?_
  by_cases h0 : j = 0
  · simp only [wordAt, h0, ↓reduceIte]
  · simp only [wordAt, h0, ↓reduceIte]
    rw [word_coinsBefore coin numberBits _ w j (Nat.one_le_iff_ne_zero.mpr h0) c c' (by
      rw [coinsBefore_mono coin numberBits c (lanesMove_mono numberBits _ w hj.le),
        coinsBefore_mono coin numberBits c' (lanesMove_mono numberBits _ w hj.le), cb])]

/-- **The check's lanes are sent**: where its bit holds at coins of the schedule's lengths, each level's lane messages
    number at least its lane coins (`lanes_sent`). -/
def LanesSent (S : Constraints) : Prop :=
  ∀ (cap : List Digest) (b : Batched E E S) (r : OpeningResponse Digest E) (c : OpeningCoins E) (o : Openings Digest),
    c.Fit S → (checkOpening ω packing.pack low node leaf saltBits S cap b r c o).2 = true →
      ∀ l ≤ lastIndex S.m, (laneCoins S c l).length ≤ (laneMessages S r l).length

/-- **The check's lanes are sent** (`LanesSent`): where the bit holds, each fold sends its level's lane messages and the
    last level its four, which are the lane coins' counts at coins of the schedule's lengths. -/
theorem lanes_sent (S : Constraints) : LanesSent packing ω node leaf saltBits low S := by
  intro cap b r c o fit bit l hl
  obtain ⟨rf, -, -, rl⟩ := checkFrom_shapes ω low packing.pack _ _ _ _ _ _ _ _ _ _
    (by rw [checkOpening_levels, Bool.and_eq_true, Bool.and_eq_true] at bit; exact bit.1.1)
  simp only [laneCoins, laneMessages]
  split_ifs with hl'
  · have hr : l < r.folds.length := by rw [rf]; exact hl'
    have hc : l < c.folds.length := by rw [fit.2.1]; exact hl'
    simp only [foldCoinsAt, foldMessagesAt, List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hr,
      List.getElem?_eq_getElem hc, Option.getD_some]
    rw [checkOpening_sends packing ω node leaf saltBits low S cap b r c o bit l hr]
    exact (fit.2.2.1 l hc).1.le
  · rw [rl, fit.2.2.2.1]

/-- **LanesSum at any prover's run of the conversation**, its words the coins' before each level's cap: where
    the coins are, up to order, each choice of the rest joined to each draw of level l's lane coins from `elements`
    (`split`), the coins on which level l is entered doomed and a near table is on the claim after the lanes number at
    most `L l`·lanes·2·|elements|^(lanes − 1) times the choices of the rest. Hypotheses by kind. Checks on the
    parameters: `h1`, `h2`; on the draws: `nodup`, `fit`, `split`. A `Prop` still to be proved: `size`
    (`ListSize`). No assumption on the prover. -/
theorem lanesSum [CharP E 2] [IsDomain (Wide E)] (rad L : Nat → Nat) (elements : List (Wide E))
    (nodup : elements.Nodup) (outer : Nat → List (RepetitionCoins E (constraints s)))
    (coins : List (RepetitionCoins E (constraints s))) (h1 : 22 ≤ (constraints s).m) (h2 : (constraints s).m ≤ 35)
    (fit : ∀ rc ∈ coins, rc.opening.Fit (constraints s))
    (split : ∀ l ≤ lastIndex (constraints s).m, Splits coins (outer l)
      (seqs elements (levelOf (constraints s).m l).lanes) (setLanes (constraints s) l))
    (size : ListSize packing ω (constraints s) rad L) :
    LanesSum lagrange skip pinned packing ω node leaf saltBits low (constraints s)
      (response coin numberBits digest digestBits D commit constraints s σ)
      (fun w l c => coinsBefore coin numberBits c (closeMove (constraints s) numberBits w (l - 1))) rad coins
      fun l => (outer l).length * (L l * ((levelOf (constraints s).m l).lanes *
        (2 * elements.length ^ ((levelOf (constraints s).m l).lanes - 1)))) := by
  intro l hl w c₀ fit₀ w₀ words
  have hl' : l < levelsAt (constraints s).m := by
    have : 3 ≤ levelsAt (constraints s).m := by unfold levelsAt; split_ifs <;> omega
    simp only [lastIndex, length_schedule] at hl; omega
  have nl : (levelOf (constraints s).m l).lanes = lanesAt (constraints s).m l := by
    rw [levelOf, schedule_getD _ _ hl']; rfl
  refine hits_splits coins (outer l) _ (setLanes (constraints s) l) (split l hl) _ _ fun p hp => ?_
  have fitq : ∀ q ∈ seqs elements (levelOf (constraints s).m l).lanes,
      (setLanes (constraints s) l p q).opening.Fit (constraints s) := fun q hq =>
    fit _ ((split l hl).mem_iff.mpr (List.mem_map.mpr ⟨(p, q), mem_pairs.mpr ⟨hp, hq⟩, rfl⟩))
  refine hits_le_of_one _ _ _ fun q₁ hq₁ ev₁ => ?_
  obtain ⟨c₁, ag₁, m₁, hm₁, o₁, bit₁, rows₁, -, -⟩ := ev₁
  generalize hn : (levelOf (constraints s).m l).lanes = n at nl fitq hq₁ ⊢
  have lq₁ : q₁.length = n := ((Constructions.Common.mem_seqs elements).1 hq₁).1
  have fitR : ∀ r : Fin n → Wide E, (setLanes (constraints s) l p (List.ofFn r)).opening.Fit (constraints s) :=
    fun r => fit_setLanes _ l p q₁ _ (by simp [lq₁]) (fitq q₁ hq₁)
  obtain ⟨pts₁, first₁, rep₁⟩ := agree_rep ag₁
  have fc₁ : (c₁.rep w).opening.Fit (constraints s) := by rw [rep₁]; exact fitq q₁ hq₁
  let links := link (constraints s) c₀.points
  let b₁ := (front lagrange skip pinned packing (constraints s) (fun i => (links i).lift) (m₁.rep w) (c₁.rep w)).1
  let W := weightAt ω low (constraints s) b₁ (c₁.rep w).opening l
  let word := wordAt w₀ (fun l => words l (coinsBefore coin numberBits c₁ (closeMove (constraints s) numberBits w
    (l - 1)))) l
  let car := carriedAt packing low (constraints s) b₁ (m₁.rep w).opening (c₁.rep w).opening o₁ l
  obtain ⟨G, hG, nearG, cover⟩ := near_list packing ω (levelOf (constraints s).m l) (rad l) word (L l)
    (2 ^ ((levelOf (constraints s).m l).cols + (levelOf (constraints s).m l).lanes))
    fun gs pw near => size l hl word gs pw near
  let M : (Fin n → Wide E) → Nat → Said E := fun r j =>
    if j = 0 then car.claim.2 else if j < n then
      laneMsg coin numberBits digest digestBits D commit constraints s σ w c₀ l p (List.ofFn r) (j - 1) else (0, 0)
  have causal : ∀ k r r', (∀ j : Fin n, j.val < k → r j = r' j) → M r k = M r' k := by
    intro k r r' agree
    simp only [M]
    split_ifs with h0 hk
    · rfl
    · refine laneMsg_causal coin numberBits digest digestBits D commit constraints s σ w c₀ l p hl (k - 1) (by omega) fit₀ _ _
        (fitR r) (fitR r') (List.ext_getElem (by simp) fun j h₁ h₂ => ?_)
      simp only [List.length_take, List.length_ofFn] at h₁
      simp only [List.getElem_take, List.getElem_ofFn]
      exact agree ⟨j, by omega⟩ (by simp only; omega)
    · rfl
  have hsize : 2 ^ n ∣ W.size := by
    rw [weightAt_size ω low _ _ _ h1 h2 fc₁ l hl, hn]
    exact pow_dvd_pow 2 (by omega)
  rw [seqs_draws, hits_map]
  refine (hits.mono_mem _ fun r _ ev => ?_).trans ((hits.union _ G (fun g r => car.claim.1 ≠ (W.withTable g).inner ∧
      lanesAfter car.claim.1 (M r) (List.ofFn r) n = (halveAll (List.ofFn r) (W.withTable g)).inner)
    (fun _ => n * (2 * elements.length ^ (n - 1))) fun g _ =>
      lanes_count elements nodup n (W.withTable g) hsize car.claim.1 M causal).trans ?_)
  · obtain ⟨c, ag, m, hm, o, bit, rows, entered, g, near, eq⟩ := ev
    obtain ⟨pts, first, rep⟩ := agree_rep ag
    obtain ⟨z, li, rr, pt, bt, fo⟩ := setLanes_before (constraints s) l p (List.ofFn r)
    obtain ⟨z₁, li₁, r₁, pt₁, bt₁, fo₁⟩ := setLanes_before (constraints s) l p q₁
    have P : c.points = c₁.points := pts.trans pts₁.symm
    have F : w = 1 → c.first = c₁.first := fun h => (first h).trans (first₁ h).symm
    have Ffit : w = 1 → c.first.opening.Fit (constraints s) := fun h => by rw [first h]; exact fit₀ h
    have hz : (c.rep w).zerocheck = (c₁.rep w).zerocheck := by rw [rep, rep₁, z, z₁]
    have hli : (c.rep w).lincheck = (c₁.rep w).lincheck := by rw [rep, rep₁, li, li₁]
    have hr : (c.rep w).ringSwitch = (c₁.rep w).ringSwitch := by rw [rep, rep₁, rr, r₁]
    have hpt : (c.rep w).opening.point = (c₁.rep w).opening.point := by rw [rep, rep₁, pt, pt₁]
    have hbt : (c.rep w).opening.batch = (c₁.rep w).opening.batch := by rw [rep, rep₁, bt, bt₁]
    have hfo : (c.rep w).opening.folds.take l = (c₁.rep w).opening.folds.take l := by rw [rep, rep₁, fo, fo₁]
    have fc : (c.rep w).opening.Fit (constraints s) := by rw [rep]; exact fitR r
    have Wf := weight_fixed coin numberBits digest digestBits D commit constraints s σ lagrange skip pinned packing ω low
      w l c c₁ (fun i => (links i).lift) P F Ffit hz hli hr hpt hbt hfo m m₁ hm hm₁
    have Cf := carried_fixed coin numberBits digest digestBits D commit constraints s σ lagrange skip pinned packing ω
      node leaf saltBits low w l hl c c₁ links P F Ffit fc fc₁ hz hli hr hpt hbt hfo m m₁ hm hm₁ w₀ words o o₁ bit bit₁
      rows rows₁
    have wd : wordAt w₀ (fun l => words l (coinsBefore coin numberBits c
        (closeMove (constraints s) numberBits w (l - 1)))) l = wordAt w₀ (fun l => words l (coinsBefore coin numberBits c₁
          (closeMove (constraints s) numberBits w (l - 1)))) l := by
      unfold wordAt
      split_ifs with h0
      · rfl
      · beta_reduce
        rw [word_coinsBefore coin numberBits _ w l (Nat.one_le_iff_ne_zero.mpr h0) c c₁
          (lanes_coinsBefore coin numberBits _ w l hl c c₁ P F Ffit fc fc₁ hz hli hr hpt hbt hfo)]
    have lc : laneCoins (constraints s) (c.rep w).opening l = List.ofFn r := by
      rw [rep]; exact laneCoins_setLanes _ l p _ (fitR r)
    unfold Entered Doomed at entered
    rw [wd, Wf, Cf] at entered
    rw [wd] at near
    obtain ⟨g', hg', agr⟩ := cover g near
    refine ⟨g', hg', entered g' (nearG g' hg'), ?_⟩
    unfold claimLanes at eq
    have len := lanes_sent packing ω node leaf saltBits low (constraints s) _ _ _ _ _ fc bit l hl
    rw [lanes_eq_after _ _ _ len, Cf, lc, Wf] at eq
    rw [List.length_ofFn] at eq
    rw [lanesAfter_congr _ (M r) _ _ n fun j hj => ?_, eq]
    · rw [foldedAt, (rounds_halves _ _).1]
      refine halveAll_inner_congr _ _ _ rfl (fun i hi => ?_) rfl
      simp only [Front.withTable, Function.comp_apply]
      have hi' : i < W.size := hi
      rw [weightAt_size ω low _ _ _ h1 h2 fc₁ l hl, Nat.add_comm] at hi'
      rw [agr i hi']
    · simp only [M]
      split_ifs with h0
      · rfl
      · rw [laneMsg_response coin numberBits digest digestBits D commit constraints s σ w c₀ l p hl (j - 1) (by omega)
          fit₀ (List.ofFn r) (fitR r) c ag m hm]
  · rw [List.map_const', List.sum_replicate, smul_eq_mul]
    exact Nat.mul_le_mul_right _ hG

end run

end Constructions.FlockTyped
