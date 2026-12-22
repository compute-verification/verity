import Proofs.Flock.Argument.TwoStage.Fibre
import Proofs.Flock.Argument.Numbers
import Proofs.Flock.Claims.Sampling.Wait

/-!
# The registered protocol's run over its own uniform coins

* `glue_bijective`, `runCoins_bijective`: the run's coins are a block, the unread bits, a child, Flock's first
  message and the selected instance's live coins, each once.
* `pr_coord`, `pr_and_const`, `pr_glue`, `hits_joint`: the probabilities that takes.
* `BoundOn.rate_coord`, `BoundOn.unexplained_coord`, `fibre_rate`: a fibre's count as a probability over the
  selected instance's own coins.
* `run_average`: the run's coins are the fibres' trials, each once.
* `two_stage_run`, `two_stage_run_25`, `two_stage_run_unexplained`: the headlines.
-/

set_option autoImplicit false

namespace FlockArgument

open Verity Verity.Flock.Argument Verity.Security Verity.Security.Sampled FlockSoundness FlockSoundness.Refine
open Rounds (Message History Protocol)

variable {r : Registered} {R : Child} (H : Fits R r) (reply : Rounds.Reply Ask) (ρ : Bits (8 * 82 - 4))
  (φ : Bits (8 * 320 - 1)) {L : PortLayout (R.table.chain.circuit (2 * (R.table.population / 2)))}

/-! ## The glued coins are all of the schedule's coins, each once -/

theorem message_inj : ∀ (L : List (Fin 2 × ℕ)) (ω ω' : RoundCoins L),
    (∀ j, j < L.length → RoundCoins.message L ω j = RoundCoins.message L ω' j) → ω = ω'
  | [], _, _, _ => rfl
  | _ :: L, ω, ω', h => by
    have head := Option.some.inj (h 0 (by simp))
    have tail := message_inj L ω.2 ω'.2 fun j hj => h (j + 1) (by simpa using hj)
    exact Prod.ext (List.ofFn_injective head) tail

/-- The widths of a schedule's coin turns, in order. -/
def widths (ts : List Turn) : List ℕ := ts.filterMap fun
  | .coins b => some b
  | .reply => none

theorem coinTurns_widths (sch : Schedule) : sch.coinTurns.map (·.2) = widths sch.turns := by
  have gen : ∀ (ts : List Turn) (k : ℕ), ((ts.zipIdx k).filterMap fun
      | (Turn.coins bits, i) => some (i, bits)
      | _ => none).map (·.2) = widths ts := by
    intro ts
    induction ts with
    | nil => intro k; rfl
    | cons t ts ih =>
      intro k
      cases t with
      | reply => simpa [widths, List.zipIdx_cons] using ih (k + 1)
      | coins b => simpa [widths, List.zipIdx_cons] using ih (k + 1)
  exact gen _ 0

theorem widths_rounds (L : List (Fin 2 × ℕ)) :
    widths (L.flatMap fun r => [Turn.reply, .coins (128 * r.2)]) = L.map fun r => 128 * r.2 := by
  induction L with
  | nil => rfl
  | cons r L ih => simpa [widths, List.flatMap_cons] using ih

theorem card_coinBits : ∀ L : List ℕ, Fintype.card (CoinBits L) = 2 ^ (L.map (128 * ·)).sum
  | [] => by show Fintype.card Unit = _; simp
  | n :: L => by
    show Fintype.card ((Fin (128 * n) → Bool) × CoinBits L) = _
    rw [Fintype.card_prod, card_coinBits L]
    simp [pow_add]

theorem card_coins (sch : Schedule) : Fintype.card (Coins sch) = 2 ^ (widths sch.turns).sum := by
  rw [← coinTurns_widths]
  show Fintype.card ((k : Fin sch.coinTurns.length) → Fin (sch.coinTurns.get k).2 → Bool) = _
  rw [Fintype.card_pi]
  simp only [Fintype.card_pi, Fintype.card_bool, Finset.prod_const, Finset.card_univ, Fintype.card_fin]
  have pows : ∀ l : List (ℕ × ℕ), ((l.map fun x => 2 ^ x.2).prod : ℕ) = 2 ^ (l.map (·.2)).sum := by
    intro l
    induction l with
    | nil => rfl
    | cons x l ih => simp [ih, pow_add]
  rw [← pows]
  exact Fin.prod_univ_fun_getElem sch.coinTurns fun x => 2 ^ x.2

/-- **A first message and the live coins are the schedule's coins, each once.** -/
theorem glue_bijective {s : Setting} (hp : s.schedule.points = 2) (hw : s.schedule.mPts = s.spec.mPts) :
    Function.Bijective fun x : Bits (8 * 320 - 1) × Live s => glue s.schedule s (List.ofFn x.1) x.2 := by
  refine (Fintype.bijective_iff_injective_and_card _).mpr ⟨?_, ?_⟩
  · rintro ⟨φ, w₁⟩ ⟨φ', w₂⟩ e
    have same : ∀ i bits, s.schedule.turns[i]? = some (.coins bits) →
        coinAt s (List.ofFn φ) w₁ i = coinAt s (List.ofFn φ') w₂ i := by
      intro i bits ht
      obtain ⟨m₁, a₁, l₁⟩ := coin_length hp hw (φ := List.ofFn φ) List.length_ofFn w₁ ht
      obtain ⟨m₂, a₂, l₂⟩ := coin_length hp hw (φ := List.ofFn φ') List.length_ofFn w₂ ht
      rw [← glue_at ht a₁ l₁, ← glue_at ht a₂ l₂]
      exact congrArg (fun c => Coins.at c i) e
    have turns := turns_eq hp hw
    have one := same 1 _ (by rw [turns]; rfl)
    have three := same 3 _ (by rw [turns]; rfl)
    have c1 : ∀ (f : Message) (w : Live s), coinAt s f w 1 = some f := fun _ _ => by simp [coinAt]
    have c3 : ∀ (f : Message) (w : Live s), coinAt s f w 3 = some (List.ofFn w.1) := fun _ _ => by simp [coinAt]
    rw [c1, c1] at one
    rw [c3, c3] at three
    obtain rfl : φ = φ' := List.ofFn_injective (Option.some.inj one)
    have link : w₁.1 = w₂.1 := List.ofFn_injective (Option.some.inj three)
    have rest : w₁.2 = w₂.2 := message_inj (rounds s) _ _ fun j hj => by
      have := same (6 + 2 * j) _ (turns_round hp hw hj).2
      unfold coinAt at this
      rw [ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_left (by omega),
        ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_left (by omega),
        show (6 + 2 * j - 6) / 2 = j by omega] at this
      exact this
    exact Prod.ext rfl (Prod.ext link rest)
  · rw [card_coins, turns_eq hp hw, Fintype.card_prod, Fintype.card_prod]
    have rounds_card : Fintype.card (RoundCoins (rounds s)) = 2 ^ ((rounds s).map fun r => 128 * r.2).sum := by
      show Fintype.card (CoinBits ((rounds s).map (·.2))) = _
      rw [card_coinBits, List.map_map]
      rfl
    rw [rounds_card]
    have := widths_rounds (rounds s)
    simp only [widths] at this
    simp only [widths, List.filterMap_append, this]
    simp only [Fintype.card_pi, Fintype.card_bool, Finset.prod_const, Finset.card_univ, Fintype.card_fin,
      List.filterMap_cons, List.filterMap_nil, List.cons_append, List.nil_append, List.sum_cons, List.sum_append,
      List.sum_nil, pow_add, Nat.add_zero]

/-! ## Probabilities over the run's coins -/

section Pr

open Classical

/-- An event that reads one coordinate of a product has the probability it has over that coordinate. -/
theorem pr_coord {Q : Type} [Fintype Q] {Ω : Q → Type} [∀ q, Fintype (Ω q)] [∀ q, Nonempty (Ω q)]
    {S : Type} [Fintype S] [Nonempty S] (q : Q) (ev : Ω q → Prop) :
    Claims.Pr (fun t : ((q : Q) → Ω q) × S => ev (t.1 q)) = Claims.Pr ev := by
  let e : Ω q × (((j : {j // j ≠ q}) → Ω j) × S) ≃ ((q : Q) → Ω q) × S :=
    (Equiv.prodAssoc _ _ _).symm.trans ((Equiv.piSplitAt q Ω).symm.prodCongr (Equiv.refl S))
  rw [← FlockComplete.Pr_equiv e]
  have : (fun a : Ω q × (((j : {j // j ≠ q}) → Ω j) × S) => ev ((e a).1 q)) = fun a => ev a.1 := by
    funext a
    simp [e, Equiv.piSplitAt]
  rw [this]
  exact Claims.Pr_fst ev

theorem pr_and_const {α : Type} [Fintype α] (p : α → Prop) (c : Prop) :
    Claims.Pr (fun a => p a ∧ c) = if c then Claims.Pr p else 0 := by
  by_cases h : c
  · simp [h]
  · simp [h, Claims.Pr, Claims.prUniform]

end Pr

section Coins

variable {blocks : ℕ} (h16 : blocks = 16) (size : r.blocks = blocks)

/-- The unread bits of a run's first challenge. -/
def residueOf (c : r.Coins) : Bits (8 * 82 - 4) :=
  (Challenge.split fun i => c.1 (Fin.cast (by rw [size, h16, SPOT.challengeBytes_sixteen]) i)).2

/-- Flock's first message in a run: the verifier's coins at Flock's turn 1. -/
def firstOf (c : r.Coins) : Bits (8 * 320 - 1) := bitsOf (c.2.2.at 1)

theorem residueOf_runCoins (ρ : Bits (8 * 82 - 4)) (a : Fin blocks) (k : Fin 2) (flock : Coins r.schedule) :
    residueOf h16 size (runCoins r h16 ρ size a k flock) = ρ := by
  show (Challenge.split fun i => Challenge.join (Fin.cast h16 a, ρ) (Fin.cast _ (Fin.cast _ i))).2 = ρ
  simp only [Fin.cast_cast, Fin.cast_eq_self]
  exact congrArg Prod.snd (Challenge.split_join (Fin.cast h16 a, ρ))

/-- The block a run's first challenge selects. -/
def blockOf (c : r.Coins) : Fin blocks :=
  Fin.cast h16.symm (Challenge.split fun i => c.1 (Fin.cast (by rw [size, h16, SPOT.challengeBytes_sixteen]) i)).1

/-- The child a run's second challenge selects. -/
def childOf (c : r.Coins) : Fin 2 := if c.2.1 then 1 else 0

theorem blockOf_runCoins (ρ : Bits (8 * 82 - 4)) (a : Fin blocks) (k : Fin 2) (flock : Coins r.schedule) :
    blockOf h16 size (runCoins r h16 ρ size a k flock) = a := by
  show Fin.cast h16.symm (Challenge.split fun i =>
    Challenge.join (Fin.cast h16 a, ρ) (Fin.cast _ (Fin.cast _ i))).1 = a
  simp only [Fin.cast_cast, Fin.cast_eq_self]
  rw [show (Challenge.split (Challenge.join (Fin.cast h16 a, ρ))).1 = Fin.cast h16 a from
    congrArg Prod.fst (Challenge.split_join (Fin.cast h16 a, ρ))]
  simp

theorem childOf_runCoins (ρ : Bits (8 * 82 - 4)) (a : Fin blocks) (k : Fin 2) (flock : Coins r.schedule) :
    childOf (runCoins r h16 ρ size a k flock) = k := by
  show (if decide (k.val = 1) = true then (1 : Fin 2) else 0) = k
  fin_cases k <;> rfl

/-- **The run's coins are a block, the unread bits, a child and Flock's coins, each once.** -/
theorem runCoins_bijective : Function.Bijective fun x : (Fin blocks × Bits (8 * 82 - 4)) × Fin 2 × Coins r.schedule =>
    runCoins r h16 x.1.2 size x.1.1 x.2.1 x.2.2 := by
  have e : 8 * 82 = 8 * SPOT.challengeBytes r.blocks 1 := by rw [size, h16, SPOT.challengeBytes_sixteen]
  refine Function.bijective_iff_has_inverse.mpr ⟨fun c =>
    ((Fin.cast h16.symm (Challenge.split fun i => c.1 (Fin.cast e i)).1,
      (Challenge.split fun i => c.1 (Fin.cast e i)).2), if c.2.1 then 1 else 0, c.2.2), ?_, ?_⟩
  · rintro ⟨⟨a, ρ⟩, k, flock⟩
    have back : (fun i => (runCoins r h16 ρ size a k flock).1 (Fin.cast e i)) = Challenge.join (Fin.cast h16 a, ρ) := by
      funext i
      show Challenge.join (Fin.cast h16 a, ρ) (Fin.cast _ (Fin.cast e i)) = _
      simp only [Fin.cast_cast, Fin.cast_eq_self]
    simp only [back, Challenge.split_join]
    refine Prod.ext (Prod.ext (by simp) rfl) (Prod.ext ?_ rfl)
    show (if decide (k.val = 1) = true then (1 : Fin 2) else 0) = k
    fin_cases k <;> rfl
  · rintro ⟨bits, b, flock⟩
    refine Prod.ext ?_ (Prod.ext ?_ rfl)
    · funext i
      show Challenge.join (Fin.cast h16 (Fin.cast h16.symm _), _) (Fin.cast _ i) = bits i
      have := congrFun (Challenge.join_split fun i => bits (Fin.cast e i)) (Fin.cast e.symm i)
      simpa using this
    · show decide ((if b = true then (1 : Fin 2) else 0).val = 1) = b
      cases b <;> rfl

open Classical in
/-- **A probability over a schedule's coins is the average over the first message of the probability over a
setting's live coins**, for a setting of that schedule with the session's two points and width. -/
theorem pr_glue {s : Setting} {sch : Schedule} (hs : s.schedule = sch) (hp : s.schedule.points = 2)
    (hw : s.schedule.mPts = s.spec.mPts) (ev : Coins sch → Prop) :
    Claims.Pr ev = (∑ φ : Bits (8 * 320 - 1), Claims.Pr fun w : Live s => ev (glue sch s (List.ofFn φ) w)) /
      Fintype.card (Bits (8 * 320 - 1)) := by
  subst hs
  rw [← FlockComplete.Pr_equiv (Equiv.ofBijective _ (glue_bijective hp hw)) ev, Claims.Sampling.Pr_prod_eq_Ex]
  rfl

/-- The glued coins hold the first message they were glued from. -/
theorem firstOf_glue {s : Setting} {sch : Schedule} (hs : s.schedule = sch) (hp : s.schedule.points = 2)
    (hw : s.schedule.mPts = s.spec.mPts) (φ : Bits (8 * 320 - 1)) (w : Live s) :
    bitsOf ((glue sch s (List.ofFn φ) w).at 1) = φ := by
  subst hs
  have turn : s.schedule.turns[1]? = some (.coins (8 * 320 - 1)) := by rw [turns_eq hp hw]; rfl
  have at_ : ∀ f : Message, coinAt s f w 1 = some f := fun _ => by simp [coinAt]
  rw [glue_at turn (at_ _) List.length_ofFn, at_]
  exact bitsOf_ofFn φ

end Coins

/-! ## A fibre's count as a rate -/

section Rate

open Classical

/-- **The count of an event over a layout's joint experiment is the sum over blocks and children of its
probability over the trials**, as a rate. -/
theorem hits_joint {Op' : ℕ → Type} {D : CircuitDescription Op'} (Lr : PortLayout D) {T : Type} [Fintype T]
    [Nonempty T] (pos : 0 < Lr.blocks * Lr.children) (acc : (Fin Lr.blocks × Fin Lr.children) × T → Prop) :
    (hits (Lr.design.joint (trials (id : T → T))) acc : ℝ) / (Lr.design.joint (trials (id : T → T))).length =
      (∑ a, ∑ k, Claims.Pr fun t : T => acc ((a, k), t)) / (Lr.blocks * Lr.children : ℕ) := by
  have card : (0 : ℝ) < Fintype.card T := by exact_mod_cast Fintype.card_pos
  have each : ∀ w : Fin Lr.blocks × Fin Lr.children,
      (hits (trials (id : T → T)) (fun t => acc (w, t)) : ℝ) = Fintype.card T * Claims.Pr fun t : T => acc (w, t) := by
    intro w
    rw [hits_trials, Claims.Pr_eq_sum]
    field_simp
    rfl
  have len : (Lr.design.joint (trials (id : T → T))).length = Lr.blocks * Lr.children * Fintype.card T := by
    rw [SPOT.SamplingDesign.joint_length, trials_length]
    simp [SPOT.SamplingDesign.pairs, PortLayout.design, List.length_flatMap]
  have count : (hits (Lr.design.joint (trials (id : T → T))) acc : ℝ) =
      Fintype.card T * ∑ a, ∑ k, Claims.Pr fun t : T => acc ((a, k), t) := by
    unfold SPOT.SamplingDesign.joint
    rw [hits.rows]
    have flat : ∀ (l : List (Fin Lr.blocks)) (m : Fin Lr.blocks → List ℝ),
        (l.flatMap m).sum = (l.map fun a => (m a).sum).sum := by
      intro l m
      induction l with
      | nil => rfl
      | cons a l ih => simp [List.flatMap_cons, ih]
    simp only [SPOT.SamplingDesign.pairs, PortLayout.design, List.map_flatMap, List.map_map,
      Function.comp_def, Nat.cast_list_sum, each, Fin.sum_univ_def]
    rw [flat]
    simp only [List.sum_map_mul_left]
  have posr : (0 : ℝ) < (Lr.blocks * Lr.children : ℕ) := by exact_mod_cast pos
  rw [count, len]
  push_cast
  field_simp

variable {c : Chain} {blocks : ℕ} {r₁ : List ℕ} {Q : Type} {F : Q → Instance}
  {key : CircuitStatement (c.circuit (2 * blocks)) rowCommitment → Q}
  {p : Prover ByteArray (Fin blocks) ByteArray (Fin 2) (layout c blocks r₁).design.Child (Rounds.Reply Ask)}
  {read : Reading (layout c blocks r₁).design (c.circuit (2 * blocks)) rowCommitment Op.eval
      (fun st => Instance.Related F (key st))
      (fun w j => (design (layout c blocks r₁)).statement () p.first w.1 (p.second w.1) w.2 j)}
  [Fintype Q] {reruns : ℕ}
  {acc : (Fin blocks × Fin 2) × (Instance.Coins F × Instance.Seed F reruns) → Prop}

/-- **The rate, where the event reads one instance's coins.** If the event at a block and a child is an event
of the live coins of one instance, the instance `sel` names, then where the harm holds the average over blocks
and children of that event's probability over those coins is at most `31/32` and the slack. -/
theorem BoundOn.rate_coord (h : BoundOn p read reruns acc) (harm : h.harm) (sixteen : blocks = 16)
    (sel : Fin blocks → Fin 2 → Q) (ev : ∀ a k, Live (F (sel a k)).setting → Prop)
    (reads : ∀ a k (t : Instance.Coins F × Instance.Seed F reruns), acc ((a, k), t) ↔ ev a k (t.1 (sel a k))) :
    (∑ a, ∑ k, Claims.Pr (ev a k)) / (blocks * 2 : ℕ) ≤ 31 / 32 + h.slack := by
  have rate := h.rate sixteen harm
  have joint := hits_joint (layout c blocks r₁) (T := Instance.Coins F × Instance.Seed F reruns)
    (show 0 < blocks * 2 from by omega) acc
  have len : (((layout c blocks r₁).design.joint
      (trials (id : Instance.Coins F × Instance.Seed F reruns → _))).length : ℝ) =
      32 * Fintype.card (Instance.Coins F × Instance.Seed F reruns) := by
    rw [SPOT.SamplingDesign.joint_length, trials_length]
    have pairs : (layout c blocks r₁).design.pairs.length = blocks * 2 := by
      simp [SPOT.SamplingDesign.pairs, PortLayout.design, List.length_flatMap]
      rfl
    rw [pairs, sixteen]
    push_cast
    norm_num
  rw [len] at joint
  rw [joint] at rate
  have same : (∑ a : Fin blocks, ∑ k : Fin 2, Claims.Pr fun t : Instance.Coins F × Instance.Seed F reruns =>
      acc ((a, k), t)) = ∑ a, ∑ k, Claims.Pr (ev a k) :=
    Finset.sum_congr rfl fun a _ => Finset.sum_congr rfl fun k _ => by
      rw [← pr_coord (Ω := fun q => Live (F q).setting) (S := Instance.Seed F reruns) (sel a k) (ev a k)]
      exact congrArg Claims.Pr (funext fun t => propext (reads a k t))
  rw [← same]
  exact rate

/-- **The rate of failed extraction, where the event reads one instance's coins**: the average over blocks
and children of the event's probability over the selected instance's coins, counted where a needed block is
unexplained, is at most the slack. -/
theorem BoundOn.unexplained_coord (h : BoundOn p read reruns acc) (sixteen : blocks = 16)
    (sel : Fin blocks → Fin 2 → Q) (ev : ∀ a k, Live (F (sel a k)).setting → Prop)
    (reads : ∀ a k (t : Instance.Coins F × Instance.Seed F reruns), acc ((a, k), t) ↔ ev a k (t.1 (sel a k))) :
    (∑ a, ∑ k, if h.unexplainedAt (a, k) then Claims.Pr (ev a k) else 0) / (blocks * 2 : ℕ) ≤ h.slack := by
  have rate := h.unexplained_rate sixteen
  have joint := hits_joint (layout c blocks r₁) (T := Instance.Coins F × Instance.Seed F reruns)
    (show 0 < blocks * 2 from by omega) (fun u => acc u ∧ h.unexplainedAt u.1)
  have len : (((layout c blocks r₁).design.joint
      (trials (id : Instance.Coins F × Instance.Seed F reruns → _))).length : ℝ) =
      32 * Fintype.card (Instance.Coins F × Instance.Seed F reruns) := by
    rw [SPOT.SamplingDesign.joint_length, trials_length]
    have pairs : (layout c blocks r₁).design.pairs.length = blocks * 2 := by
      simp [SPOT.SamplingDesign.pairs, PortLayout.design, List.length_flatMap]
      rfl
    rw [pairs, sixteen]
    push_cast
    norm_num
  rw [len] at joint
  rw [joint] at rate
  have same : (∑ a : Fin blocks, ∑ k : Fin 2, Claims.Pr fun t : Instance.Coins F × Instance.Seed F reruns =>
      acc ((a, k), t) ∧ h.unexplainedAt (a, k)) =
      ∑ a, ∑ k, if h.unexplainedAt (a, k) then Claims.Pr (ev a k) else 0 :=
    Finset.sum_congr rfl fun a _ => Finset.sum_congr rfl fun k _ => by
      rw [pr_and_const, ← pr_coord (Ω := fun q => Live (F q).setting) (S := Instance.Seed F reruns) (sel a k) (ev a k)]
      congr 1
      exact congrArg Claims.Pr (funext fun t => propext (reads a k t))
  rw [← same]
  exact rate

end Rate

/-! ## The registered protocol's run -/

section Headline

variable (accepted : R.table.layout = .ok L) (ok : L.check = true) (reruns : ℕ) (positive : 1 ≤ reruns)

/-- The setting of the instance a block and its child select in a fibre. -/
noncomputable abbrev fibreSetting (a : Fin (R.table.population / 2)) (k : Fin 2) : Setting :=
  (fibreChild H reply ρ φ (fibreKey H reply ρ (selected (layoutOf R) (fibreOf H reply ρ).first
    ((fibreOf H reply ρ).second a) a k))).setting

/-- **The probability, over the selected instance's live coins, that the registered run is accepted** at a
block, a child, the unread bits `ρ` and Flock's first message `φ`. -/
noncomputable def fibreProb (a : Fin (R.table.population / 2)) (k : Fin 2) : ℝ :=
  Claims.Pr fun w : Live (fibreSetting H reply ρ φ a k) =>
    RunAccepted r reply (runCoins r H.sixteen ρ H.size a k
      (glue r.schedule (fibreSetting H reply ρ φ a k) (List.ofFn φ) w))

/-- **In a fibre where the harm holds, the run is accepted with probability at most `31/32` and the slack**,
over a uniform block, child and live coins. -/
theorem fibre_rate (harm : BoundOn.harm (two_stage_fibre H reply ρ φ accepted ok reruns positive)) :
    (∑ a, ∑ k, fibreProb H reply ρ φ a k) / (R.table.population / 2 * 2 : ℕ) ≤
      31 / 32 + BoundOn.slack (two_stage_fibre H reply ρ φ accepted ok reruns positive) :=
  BoundOn.rate_coord (two_stage_fibre H reply ρ φ accepted ok reruns positive) harm H.sixteen
    (fun a k => fibreKey H reply ρ (selected (layoutOf R) (fibreOf H reply ρ).first
      ((fibreOf H reply ρ).second a) a k))
    (fun a k w => RunAccepted r reply (runCoins r H.sixteen ρ H.size a k
      (glue r.schedule (fibreSetting H reply ρ φ a k) (List.ofFn φ) w)))
    fun _ _ _ => Iff.rfl

theorem pr_setting {s s' : Setting} (e : s = s') (G : (s : Setting) → Live s → Prop) :
    Claims.Pr (G s) = Claims.Pr (G s') := by
  subst e
  rfl

include accepted in
open Classical in
/-- **Over Flock's coins, at a block, a child and the unread bits**: the run is accepted and an event of
Flock's first message holds with the average over the first message of the fibre's probability, where the event
holds. -/
theorem flock_pr (a : Fin (R.table.population / 2)) (k : Fin 2) (W : Bits (8 * 320 - 1) → Prop) :
    Claims.Pr (fun flock : Coins r.schedule => RunAccepted r reply (runCoins r H.sixteen ρ H.size a k flock) ∧
        W (bitsOf (flock.at 1))) =
      (∑ φ : Bits (8 * 320 - 1), if W φ then fibreProb H reply ρ φ a k else 0) /
        Fintype.card (Bits (8 * 320 - 1)) := by
  have set0 := fibreKey_setting H reply ρ (fun _ => false) accepted a a k
  obtain ⟨_, _, _, _, _, ⟨P⟩⟩ := (fibreChild H reply ρ (fun _ => false) (fibreKey H reply ρ (selected (layoutOf R)
    (fibreOf H reply ρ).first ((fibreOf H reply ρ).second a) a k))).premises
  have hs := setting_schedule_eq r set0
  rw [pr_glue hs P.points P.width]
  refine congrArg (fun x : ℝ => x / (Fintype.card (Bits (8 * 320 - 1)) : ℝ)) ?_
  refine Finset.sum_congr rfl fun φ _ => ?_
  have ev : ∀ w : Live (fibreSetting H reply ρ (fun _ => false) a k),
      W (bitsOf ((glue r.schedule (fibreSetting H reply ρ (fun _ => false) a k) (List.ofFn φ) w).at 1)) = W φ :=
    fun w => congrArg W (firstOf_glue hs P.points P.width φ w)
  simp only [ev]
  rw [pr_and_const]
  have same : fibreSetting H reply ρ φ a k = fibreSetting H reply ρ (fun _ => false) a k :=
    Except.ok.inj ((fibreKey_setting H reply ρ φ accepted a a k).symm.trans set0)
  unfold fibreProb
  rw [pr_setting same fun s w => RunAccepted r reply (runCoins r H.sixteen ρ H.size a k
    (glue r.schedule s (List.ofFn φ) w))]

/-- The average of a constant and a function is the constant and the function's average. -/
theorem avg_const_add {α β : Type} [Fintype α] [Fintype β] [Nonempty α] [Nonempty β] (C : ℝ) (f : α → β → ℝ) :
    (∑ a, ∑ b, (C + f a b)) / ((Fintype.card α : ℝ) * Fintype.card β) =
      C + (∑ a, ∑ b, f a b) / ((Fintype.card α : ℝ) * Fintype.card β) := by
  have pa : (0 : ℝ) < Fintype.card α := by exact_mod_cast Fintype.card_pos
  have pb : (0 : ℝ) < Fintype.card β := by exact_mod_cast Fintype.card_pos
  simp only [Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
  generalize (∑ a, ∑ b, f a b) = S
  generalize (Fintype.card α : ℝ) = x at pa ⊢
  generalize (Fintype.card β : ℝ) = y at pb ⊢
  field_simp

include accepted in
open Classical in
/-- **The run's coins are the fibres' trials, each once.** For an event `W` of the unread bits, Flock's first
message, the block and the child: if in every fibre the average over blocks and children of the fibre's
probability, counted where `W` holds, is at most `e`, then over the uniform coins of the run the registered
protocol is accepted while `W` holds with probability at most the average of `e` over the fibres. Nothing is
lost: the run's coins are a block, the unread bits, a child, Flock's first message and the selected instance's
live coins, each once (`runCoins_bijective`, `glue_bijective`). -/
theorem run_average (W : Bits (8 * 82 - 4) → Bits (8 * 320 - 1) → Fin (R.table.population / 2) → Fin 2 → Prop)
    (e : Bits (8 * 82 - 4) → Bits (8 * 320 - 1) → ℝ)
    (he : ∀ ρ φ, (∑ a, ∑ k, if W ρ φ a k then fibreProb H reply ρ φ a k else 0) /
      (R.table.population / 2 * 2 : ℕ) ≤ e ρ φ) :
    Claims.Pr (fun c : r.Coins => RunAccepted r reply c ∧
        W (residueOf H.sixteen H.size c) (firstOf c) (blockOf H.sixteen H.size c) (childOf c)) ≤
      (∑ ρ, ∑ φ, e ρ φ) / ((Fintype.card (Bits (8 * 82 - 4)) : ℝ) * Fintype.card (Bits (8 * 320 - 1))) := by
  rw [← FlockComplete.Pr_equiv (Equiv.ofBijective _ (runCoins_bijective H.sixteen H.size))]
  have event : (fun x : (Fin (R.table.population / 2) × Bits (8 * 82 - 4)) × Fin 2 × Coins r.schedule =>
      RunAccepted r reply ((Equiv.ofBijective _ (runCoins_bijective H.sixteen H.size)) x) ∧
        W (residueOf H.sixteen H.size ((Equiv.ofBijective _ (runCoins_bijective H.sixteen H.size)) x))
          (firstOf ((Equiv.ofBijective _ (runCoins_bijective H.sixteen H.size)) x))
          (blockOf H.sixteen H.size ((Equiv.ofBijective _ (runCoins_bijective H.sixteen H.size)) x))
          (childOf ((Equiv.ofBijective _ (runCoins_bijective H.sixteen H.size)) x))) =
      fun x => RunAccepted r reply (runCoins r H.sixteen x.1.2 H.size x.1.1 x.2.1 x.2.2) ∧
        W x.1.2 (bitsOf (x.2.2.at 1)) x.1.1 x.2.1 := by
    funext x
    show (RunAccepted r reply (runCoins r H.sixteen x.1.2 H.size x.1.1 x.2.1 x.2.2) ∧
      W (residueOf H.sixteen H.size (runCoins r H.sixteen x.1.2 H.size x.1.1 x.2.1 x.2.2))
        (bitsOf (x.2.2.at 1))
        (blockOf H.sixteen H.size (runCoins r H.sixteen x.1.2 H.size x.1.1 x.2.1 x.2.2))
        (childOf (runCoins r H.sixteen x.1.2 H.size x.1.1 x.2.1 x.2.2))) = _
    rw [residueOf_runCoins, blockOf_runCoins, childOf_runCoins]
  have inner : ∀ (x : Fin (R.table.population / 2) × Bits (8 * 82 - 4)) (k : Fin 2),
      Claims.Pr (fun flock : Coins r.schedule =>
        RunAccepted r reply (runCoins r H.sixteen x.2 H.size x.1 k flock) ∧ W x.2 (bitsOf (flock.at 1)) x.1 k) =
      (∑ φ : Bits (8 * 320 - 1), if W x.2 φ x.1 k then fibreProb H reply x.2 φ x.1 k else 0) /
        Fintype.card (Bits (8 * 320 - 1)) :=
    fun x k => flock_pr H reply x.2 accepted x.1 k fun φ => W x.2 φ x.1 k
  rw [event, Claims.Sampling.Pr_prod_eq_Ex]
  simp only [Claims.Sampling.Pr_prod_eq_Ex (α := Fin 2), Claims.Ex, inner]
  have n16 : R.table.population / 2 = 16 := H.sixteen
  let g : Fin (R.table.population / 2) → Bits (8 * 82 - 4) → Fin 2 → Bits (8 * 320 - 1) → ℝ := fun a ρ k φ =>
    if W ρ φ a k then fibreProb H reply ρ φ a k else 0
  have key : ∀ ρ φ, ∑ a, ∑ k, g a ρ k φ ≤ 32 * e ρ φ := by
    intro ρ φ
    have pos : (0 : ℝ) < ((R.table.population / 2 * 2 : ℕ) : ℝ) := by rw [n16]; norm_num
    have := (div_le_iff₀ pos).mp (he ρ φ)
    have N : ((R.table.population / 2 * 2 : ℕ) : ℝ) = 32 := by rw [n16]; norm_num
    rw [N] at this
    rw [mul_comm]
    exact this
  have regroup : ∑ x : Fin (R.table.population / 2) × Bits (8 * 82 - 4), ∑ k, ∑ φ, g x.1 x.2 k φ =
      ∑ ρ, ∑ φ, ∑ a, ∑ k, g a ρ k φ := by
    rw [Fintype.sum_prod_type, Finset.sum_comm]
    refine Finset.sum_congr rfl fun ρ _ => ?_
    calc ∑ a, ∑ k, ∑ φ, g a ρ k φ = ∑ a, ∑ φ, ∑ k, g a ρ k φ :=
          Finset.sum_congr rfl fun a _ => Finset.sum_comm
      _ = ∑ φ, ∑ a, ∑ k, g a ρ k φ := Finset.sum_comm
  have le : ∑ ρ, ∑ φ, ∑ a, ∑ k, g a ρ k φ ≤ 32 * ∑ ρ, ∑ φ, e ρ φ := by
    simp only [Finset.mul_sum]
    exact Finset.sum_le_sum fun ρ _ => Finset.sum_le_sum fun φ _ => key ρ φ
  show (∑ x : Fin (R.table.population / 2) × Bits (8 * 82 - 4),
      (∑ k, (∑ φ, g x.1 x.2 k φ) / (Fintype.card (Bits (8 * 320 - 1)) : ℝ)) / (Fintype.card (Fin 2) : ℝ)) /
        (Fintype.card (Fin (R.table.population / 2) × Bits (8 * 82 - 4)) : ℝ) ≤ _
  simp only [← Finset.sum_div, div_div]
  rw [regroup]
  have pR : (0 : ℝ) < Fintype.card (Bits (8 * 82 - 4)) := by exact_mod_cast Fintype.card_pos
  have pΦ : (0 : ℝ) < Fintype.card (Bits (8 * 320 - 1)) := by exact_mod_cast Fintype.card_pos
  have cX : (Fintype.card (Fin (R.table.population / 2) × Bits (8 * 82 - 4)) : ℝ) =
      16 * Fintype.card (Bits (8 * 82 - 4)) := by
    rw [Fintype.card_prod, Fintype.card_fin, Nat.cast_mul, n16, Nat.cast_ofNat]
  have c2 : (Fintype.card (Fin 2) : ℝ) = 2 := by rw [Fintype.card_fin]; norm_num
  rw [cX, c2]
  refine (div_le_div_of_nonneg_right le (by positivity)).trans_eq ?_
  generalize (∑ ρ, ∑ φ, e ρ φ) = S
  generalize (Fintype.card (Bits (8 * 82 - 4)) : ℝ) = cR at pR ⊢
  generalize (Fintype.card (Bits (8 * 320 - 1)) : ℝ) = cΦ at pΦ ⊢
  field_simp
  ring

open Classical in
/-- **Two-stage SPOT over Flock at the registered protocol's run.** For a registration that fits the registered
table (`Fits`), whose layout the verifier accepts and checks, and ANY reply function of the registered protocol:
over the uniform coins of the run (`Registered.Coins`: the first challenge, the second, Flock's coins), the run
of `Registered.protocol` ends with the verdict one while the harm holds of what the extractor returns with
probability at most `31/32` plus the average, over the first challenge's unread bits `ρ` and Flock's first
message `φ`, of the fibre's slack (`BoundOn.slack`: its knowledge errors and its pair term).

The unread challenge bits and Flock's first message are the abstract prover's randomness: at each `(ρ, φ)` the
reply is one two-stage prover (`fibre`), `two_stage_fibre` bounds it, and the bound is the average of the
fibres' bounds (`run_average`), nothing lost. The extractor is one function of `ρ`, `φ`, the statement and the
seed: `BoundOn.extractor (two_stage_fibre H reply ρ φ accepted ok reruns positive)`; the harm is one incorrect
block or more at the stage-one trace it extracts in the run's fibre. A run that throws, omits a message, sends
a malformed one or selects no block is in the same space and is not accepted.

Hypotheses about the prover: none. About sampling: none. About the registration: `Fits` (`size`, `sixteen`,
`Registers`, one decidable `PlanAgrees`, and the unproved `Total` and `Unshared`), `accepted` and `ok`. -/
theorem two_stage_run :
    Claims.Pr (fun c : r.Coins => RunAccepted r reply c ∧
        BoundOn.harm (two_stage_fibre H reply (residueOf H.sixteen H.size c) (firstOf c) accepted ok reruns
          positive)) ≤
      31 / 32 + (∑ ρ : Bits (8 * 82 - 4), ∑ φ : Bits (8 * 320 - 1),
          BoundOn.slack (two_stage_fibre H reply ρ φ accepted ok reruns positive)) /
        ((Fintype.card (Bits (8 * 82 - 4)) : ℝ) * Fintype.card (Bits (8 * 320 - 1))) := by
  refine (run_average H reply accepted
    (fun ρ φ _ _ => BoundOn.harm (two_stage_fibre H reply ρ φ accepted ok reruns positive))
    (fun ρ φ => 31 / 32 + BoundOn.slack (two_stage_fibre H reply ρ φ accepted ok reruns positive))
    fun ρ φ => ?_).trans_eq (avg_const_add _ _)
  by_cases hh : BoundOn.harm (two_stage_fibre H reply ρ φ accepted ok reruns positive)
  · simp only [hh, ite_true]
    exact fibre_rate H reply ρ φ accepted ok reruns positive hh
  · simp only [hh, ite_false, Finset.sum_const_zero, zero_div]
    exact add_nonneg (by norm_num) (BoundOn.slack_nonneg _)

open Classical in
/-- **Two-stage SPOT over Flock at the registered protocol's run, at `m = 25`.** `two_stage_run` with the
knowledge errors as numbers. The instances are, for each fibre `(ρ, φ)`, `fibreChild H reply ρ φ q` for `q` a
block that selected, a block and a child (`Index R`): what the registration sets up for the fibre's commitments,
with Flock's first message `φ`. If every instance's statement is `At25`, its finders are below `κ` at every
prover, and `reruns = 2^(13+b)`, the probability of the verdict one with the harm is at most
`31/32 + (2^-205 + κ + 1478·√κ + 2^(13+b)·κ + 2^-b)` plus the average over the fibres of the pair term
`√(80·pairs)/(32·|Ω|)`. No finder reduction bounds the pair term yet. -/
theorem two_stage_run_25 {b : ℕ} (hre : reruns = 2 ^ (13 + b))
    (h25 : ∀ ρ φ q, At25 ((fibreChild H reply ρ φ q).instance).stmt) {κ : ℝ}
    (hκ : ∀ ρ φ q prover, ((fibreChild H reply ρ φ q).instance).scope.table.FindersBelow H512 enc512 leaf512
      (((fibreChild H reply ρ φ q).instance).simulates.strategy prover) κ) :
    Claims.Pr (fun c : r.Coins => RunAccepted r reply c ∧
        BoundOn.harm (two_stage_fibre H reply (residueOf H.sixteen H.size c) (firstOf c) accepted ok reruns
          positive)) ≤
      31 / 32 + ((2 : ℝ) ^ (-(205 : ℝ)) + κ + 1478 * Real.sqrt κ + (2 ^ (13 + b) * κ + (1 / 2) ^ b)) +
        (∑ ρ : Bits (8 * 82 - 4), ∑ φ : Bits (8 * 320 - 1),
          BoundOn.pairTerm (two_stage_fibre H reply ρ φ accepted ok reruns positive)) /
        ((Fintype.card (Bits (8 * 82 - 4)) : ℝ) * Fintype.card (Bits (8 * 320 - 1))) := by
  refine (run_average H reply accepted
    (fun ρ φ _ _ => BoundOn.harm (two_stage_fibre H reply ρ φ accepted ok reruns positive))
    (fun ρ φ => 31 / 32 + ((2 : ℝ) ^ (-(205 : ℝ)) + κ + 1478 * Real.sqrt κ + (2 ^ (13 + b) * κ + (1 / 2) ^ b)) +
      BoundOn.pairTerm (two_stage_fibre H reply ρ φ accepted ok reruns positive))
    fun ρ φ => ?_).trans_eq (avg_const_add _ _)
  have know := BoundOn.knowledge_25 hre H.sixteen (two_stage_fibre H reply ρ φ accepted ok reruns positive)
    (h25 ρ φ) (hκ ρ φ)
  by_cases hh : BoundOn.harm (two_stage_fibre H reply ρ φ accepted ok reruns positive)
  · simp only [hh, ite_true]
    have := fibre_rate H reply ρ φ accepted ok reruns positive hh
    unfold BoundOn.slack at this
    linarith
  · simp only [hh, ite_false, Finset.sum_const_zero, zero_div]
    have := BoundOn.knowledge_nonneg (two_stage_fibre H reply ρ φ accepted ok reruns positive)
    have := BoundOn.pairTerm_nonneg (two_stage_fibre H reply ρ φ accepted ok reruns positive)
    linarith

open Classical in
/-- **Failed extraction at the registered protocol's run.** Under `two_stage_run`'s hypotheses, over the
uniform coins of the run: the registered protocol ends with the verdict one while the block and child the run's
challenges select have a needed block that what the extractor returns does not explain
(`BoundOn.unexplainedAt`, in the run's fibre) with probability at most the average over the fibres of the
slack. There is no `31/32` here: this half is charged to the argument alone. -/
theorem two_stage_run_unexplained :
    Claims.Pr (fun c : r.Coins => RunAccepted r reply c ∧
        BoundOn.unexplainedAt (two_stage_fibre H reply (residueOf H.sixteen H.size c) (firstOf c) accepted ok
          reruns positive) (blockOf H.sixteen H.size c, childOf c)) ≤
      (∑ ρ : Bits (8 * 82 - 4), ∑ φ : Bits (8 * 320 - 1),
          BoundOn.slack (two_stage_fibre H reply ρ φ accepted ok reruns positive)) /
        ((Fintype.card (Bits (8 * 82 - 4)) : ℝ) * Fintype.card (Bits (8 * 320 - 1))) :=
  run_average H reply accepted
    (fun ρ φ a k => BoundOn.unexplainedAt (two_stage_fibre H reply ρ φ accepted ok reruns positive) (a, k))
    (fun ρ φ => BoundOn.slack (two_stage_fibre H reply ρ φ accepted ok reruns positive))
    fun ρ φ => BoundOn.unexplained_coord (two_stage_fibre H reply ρ φ accepted ok reruns positive) H.sixteen
      (fun a k => fibreKey H reply ρ (selected (layoutOf R) (fibreOf H reply ρ).first
        ((fibreOf H reply ρ).second a) a k))
      (fun a k w => RunAccepted r reply (runCoins r H.sixteen ρ H.size a k
        (glue r.schedule (fibreSetting H reply ρ φ a k) (List.ofFn φ) w)))
      fun _ _ _ => Iff.rfl

end Headline

end FlockArgument
