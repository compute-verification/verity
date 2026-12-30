import Proofs.Constructions.FlockTyped.OpeningOutOfDomain

/-! `FirstSample` at any prover's run of the conversation (`firstSample`): with level 0's batching coin a block
beside the rest (`Splits`, `setBatch`), the batched claim, level 0's value and the weight's parts are fixed by the
rest; a table near level 0's word is a packed table (`unpackTable`, where `pack` inverts `bit`), so listed, so off the
batched claim; and the start's difference from its sum is affine in the batching coin with a nonzero constant, so
zero at one coin a table of the near list (`near_list`, from `ListSize`). -/
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Verity.Security Rounds Rounds.Execution Common Finset

/-! ## A table of elements as a table of bits -/

section tables
variable {E : Type} [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [Inv E] (packing : Packing E) (ω : Nat → E)

/-- The table of bits whose word y, of 128 bits, is the bits of g's entry y. -/
def unpackTable (S : Constraints) (g : Nat → E) : Table S := fun i j =>
  packing.bit (g ((i.val * 2 ^ S.kLog + j.val) / 128)) ⟨(i.val * 2 ^ S.kLog + j.val) % 128, Nat.mod_lt _ (by norm_num)⟩

omit [Mul E] [OfNat E 1] [Inv E] in
/-- **A table of elements is a packed one**: where `pack` inverts `bit`, the table packed from `unpackTable g` is g on
    its 2^(m−7) entries. -/
theorem packed_unpackTable (S : Constraints) (h7 : 7 ≤ S.m) (pack_bit : ∀ e, packing.pack (packing.bit e) = e)
    (g : Nat → E) (y : Nat) (hy : y < 2 ^ (S.m - 7)) :
    packed packing.pack (⟨unpackTable packing S g, []⟩ : Witness S) y = g y := by
  conv_rhs => rw [← pack_bit (g y)]
  unfold packed
  congr 1
  funext v
  have hm : 2 ^ S.m = 2 ^ (S.m - 7) * 128 := by
    rw [show (128 : Nat) = 2 ^ 7 by norm_num, ← pow_add, Nat.sub_add_cancel h7]
  have ha : 128 * y + v.val < 2 ^ S.blocksLog * 2 ^ S.kLog := by
    rw [← pow_add, show S.blocksLog + S.kLog = S.m from rfl, hm]; omega
  unfold bit
  have hd : (y * 128 + v.val) / 2 ^ S.kLog < 2 ^ S.blocksLog :=
    Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm (2 ^ S.kLog), Nat.mul_comm y]; exact ha)
  simp only [Nat.mul_comm 128 y] at ha ⊢
  simp only [hd, ↓reduceDIte, unpackTable, Nat.div_add_mod']
  congr 2
  · omega
  · omega

/-- A level's codeword reads a table only at its first 2^(cols + lanes) entries. -/
theorem codeRow_congr {α : Type} (unpack : E → α) (lv : Level) (g g' : Nat → E)
    (h : ∀ i < 2 ^ (lv.cols + lv.lanes), g i = g' i) (p : Nat) :
    codeRow ω unpack lv g p = codeRow ω unpack lv g' p := by
  unfold codeRow
  refine List.map_congr_left fun l hl => ?_
  congr 1
  refine List.foldl_ext _ _ _ fun acc c hc => ?_
  rw [h _ ?_]
  have hc := List.mem_range.mp hc
  have hl := List.mem_range.mp hl
  rw [pow_add]
  nlinarith

end tables

/-! ## Level 0's start -/

section start
variable {E : Type} [Field E] [CharP E 2] [Extension E] (packing : Packing E) (ω : Nat → E) (low : E → Nat)
  {Digest : Type}

omit [CharP E 2] in
/-- The check's claim before level 0's lanes: the batched claim with level 0's value at its batching coin. -/
theorem carriedAt_zero (S : Constraints) (b : Batched E E S) (r : OpeningResponse Digest E) (c : OpeningCoins E)
    (o : Openings Digest) : (carriedAt packing low S b r c o 0).claim.1 =
      (⟨b.total, Sent.zero E⟩ : Wide E) + (⟨r.value, Sent.zero E⟩ : Wide E) * c.batch := rfl

/-- **A table's sum against level 0's weight**: its sum against the basis, with its sum against eq at the point at
    the batching coin. -/
theorem first_inner (S : Constraints) (b : Batched E E S) (c : OpeningCoins E) (g : Nat → E) :
    ((weightAt ω low S b c 0).withTable g).inner =
      (∑ y ∈ range (2 ^ (S.m - 7)), Wide.ofE (g y) * Wide.ofE (if h : y < 2 ^ (S.m - 7) then b.basis[y] else 0)) +
        (∑ y ∈ range (2 ^ (S.m - 7)), Wide.ofE (g y) * Wide.ofE (eqList c.point y)) * c.batch := by
  show ((firstFront S (fun _ => 0) b c).1.withTable g).inner = _
  rw [firstFront_eq, inner_eq, sample_eq, smul_ofE, Finset.sum_mul, ← Finset.sum_add_distrib]
  exact Finset.sum_congr rfl fun y _ => by simp only [Front.withTable, Function.comp_apply, smul_ofE]; ring

omit [CharP E 2] [Extension E] in
/-- **The batched claim on a table of elements**: where `pack` inverts `bit`, the claim holds of `unpackTable g` exactly
    where g's sum against the basis is the claimed total. -/
theorem holds_unpackTable (S : Constraints) (h7 : 7 ≤ S.m) (pack_bit : ∀ e, packing.pack (packing.bit e) = e)
    (b : Batched E E S) (g : Nat → E) (off : ¬ b.Holds packing.pack (unpackTable packing S g)) :
    (∑ y ∈ range (2 ^ (S.m - 7)), g y * (if h : y < 2 ^ (S.m - 7) then b.basis[y] else 0)) ≠ b.total := by
  intro h
  apply off
  unfold Batched.Holds
  rw [finRange_foldl, zero_add, ← h, ← Fin.sum_univ_eq_sum_range]
  refine Finset.sum_congr rfl fun y _ => ?_
  have := packed_unpackTable packing S h7 pack_bit g y.val y.isLt
  simp only [packed] at this
  simp only [this, y.isLt, ↓reduceDIte]
  rfl

end start

/-! ## Level 0's batching coin at any prover's run -/

section batch
variable {E Digest : Type} [Field E] [Extension E] [DecidableEq Digest]
  (coin : Codec E) (numberBits : Nat) (digest : Codec Digest) (digestBits : Nat)
  {Op : Nat → Type} {Blind : Type} {width : Nat} (D : CircuitDescription Op) (commit : Commitment Blind width)
  (constraints : DecidedStatement D commit → Constraints) (s : DecidedStatement D commit) (σ : Strategy)
  (lagrange : E → Fin 64 → E) (skip : SkipDomain E) (pinned : Fin 7 → E) (packing : Packing E)
  (ω : Nat → E) (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest) (saltBits : Nat)
  (low : E → Nat)
local notation "run" c => chainMessages (sessionTurns (constraints s) numberBits) σ (sessionDraws coin numberBits c)

/-- **Repetition coins with level 0's batching coin β.** -/
def setBatch (S : Constraints) (rc : RepetitionCoins E S) (β : E) : RepetitionCoins E S :=
  { rc with opening := { rc.opening with batch := β } }

omit [Field E] [Extension E] [DecidableEq Digest] in
/-- **Level 0's value is fixed by the coins before its batching coin**, for any prover: at coins c, c' whose
    repetition w is p's but for level 0's batching coin, agreeing on the link points and, at w = 1, on the first
    repetition, the responses, where they read, have the same value. Of the draws: the coins have the schedule's
    lengths. -/
theorem value_fixed (w : Fin 2) (p : RepetitionCoins E (constraints s)) (c c' : SessionCoins E (constraints s))
    (pts : c.points = c'.points) (first : w = 1 → c.first = c'.first)
    (fit : w = 1 → c.first.opening.Fit (constraints s)) (β β' : E)
    (rep : c.rep w = setBatch (constraints s) p β) (rep' : c'.rep w = setBatch (constraints s) p β')
    (fs : (setBatch (constraints s) p β).opening.Fit (constraints s))
    (fs' : (setBatch (constraints s) p β').opening.Fit (constraints s))
    (m m' : SessionResponse Digest E E (constraints s))
    (hm : response coin numberBits digest digestBits D commit constraints s σ c = some m)
    (hm' : response coin numberBits digest digestBits D commit constraints s σ c' = some m') :
    (m.rep w).opening.value = (m'.rep w).opening.value := by
  have shape : openingTurns (constraints s).m numberBits =
      [Move.draw (((constraints s).m - 7) * numberBits), Move.send] ++
      ([Move.draw numberBits, Move.send] ++ ((List.range (levelsAt (constraints s).m - 1)).flatMap fun l =>
        laneTurns (constraints s).m l numberBits ++ foldTurns (constraints s).m l numberBits) ++
          laneTurns (constraints s).m (levelsAt (constraints s).m - 1) numberBits ++
            lastTurns (constraints s).m numberBits) := by
    simp [openingTurns]
  have cb := opening_coinsBefore coin numberBits _ w _ _ shape c c' pts first fit (by rw [rep]; exact fs)
    (by rw [rep']; exact fs') (by rw [rep, rep']; rfl) (by
      rw [rep, rep']; simp [openingDraws, setBatch, drawCount, List.countP_cons, Move.isDraw])
  have msgs := messages_of_coinsBefore coin numberBits _ σ c c' _ cb
  obtain ⟨sends, hall, len, hs⟩ := response_reads coin numberBits digest digestBits D commit constraints s σ c m hm
  obtain ⟨sends', hall', len', hs'⟩ := response_reads coin numberBits digest digestBits D commit constraints s σ c' m'
    hm'
  have take := sends_take _ _ _ sends sends' _ msgs hs hs'
  rw [opening_sends numberBits _ w _ _ shape] at take
  obtain ⟨rest, ho⟩ := readSession_opening coin numberBits digest digestBits _ sends m hall len w
  obtain ⟨rest', ho'⟩ := readSession_opening coin numberBits digest digestBits _ sends' m' hall' len' w
  unfold readOpening at ho ho'
  obtain ⟨v, ms, e₁, h₁⟩ := bind_reads ho
  obtain ⟨v', ms', e₁', h₁'⟩ := bind_reads ho'
  have val : ∀ {ms rest : List Message} {o : OpeningResponse Digest E} {v : E} {ms₁ : List Message},
      Replies.next (Format.number coin numberBits) ms = some (v, ms₁) →
        (do let first ← Replies.next (Format.number coin numberBits).said
            let folds ← (List.range (levelsAt (constraints s).m - 1)).mapM
              (readFold coin numberBits digest digestBits (constraints s).m)
            let head ← listM (Replies.next (Format.number coin numberBits).said)
              (lanesAt (constraints s).m (levelsAt (constraints s).m - 1) - 1)
            let tw ← Replies.next ((Format.list (Format.number coin numberBits).said).pair
              (Format.list (Format.number coin numberBits)))
            pure (⟨v, first, folds, head ++ tw.1, tw.2⟩ : OpeningResponse Digest E)) ms₁ = some (o, rest) →
          o.value = v := fun {ms rest o v ms₁} _ h => by
    obtain ⟨_, _, _, h₂⟩ := bind_reads h
    obtain ⟨_, _, _, h₃⟩ := bind_reads h₂
    obtain ⟨_, _, _, h₄⟩ := bind_reads h₃
    obtain ⟨_, _, _, h₅⟩ := bind_reads h₄
    exact (pure_reads h₅).1 ▸ rfl
  rw [val e₁ h₁, val e₁' h₁']
  obtain ⟨-, d⟩ := next_drop e₁
  obtain ⟨-, d'⟩ := next_drop e₁'
  have sx : sendsIn [Move.draw (((constraints s).m - 7) * numberBits), Move.send] 2 = 1 := by
    simp [sendsIn, Move.isDraw]
  simp only [List.length_cons, List.length_nil, Nat.reduceAdd, sx] at take
  have T := congrArg (·[1 + w.val * sendsIn (repetitionTurns (constraints s) numberBits)
    (repetitionTurns (constraints s) numberBits).length + sendsIn (frontTurns (constraints s) numberBits)
      (frontTurns (constraints s) numberBits).length]?) take
  simp only [List.getElem?_take_of_lt (Nat.lt_succ_self _)] at T
  rw [T] at d
  rw [d] at d'
  exact Option.some.inj d'

/-- **FirstSample at any prover's run of the conversation**, its words the coins' before each level's cap: where the
    coins are, up to order, each choice of the rest joined to each draw of level 0's batching coin from `elements`
    (`split`), the coins on which no listed table holds the batched claim but level 0 is not entered doomed number at
    most `L 0` times the choices of the rest. Hypotheses by kind. Checks on the parameters: `h1`, `h2`, `pack_bit`;
    on the draws: `nodup`, `fit`, `split`. A `Prop` still to be proved: `size` (`ListSize`). No assumption on the
    prover. -/
theorem firstSample [CharP E 2] (rad L : Nat → Nat) (elements : List E) (nodup : elements.Nodup)
    (outer : List (RepetitionCoins E (constraints s))) (coins : List (RepetitionCoins E (constraints s)))
    (h1 : 22 ≤ (constraints s).m) (h2 : (constraints s).m ≤ 35) (pack_bit : ∀ e, packing.pack (packing.bit e) = e)
    (fit : ∀ rc ∈ coins, rc.opening.Fit (constraints s))
    (split : Splits coins outer elements (setBatch (constraints s)))
    (size : ListSize packing ω (constraints s) rad L) :
    FirstSample lagrange skip pinned packing ω node leaf saltBits low (constraints s)
      (response coin numberBits digest digestBits D commit constraints s σ)
      (fun w l c => coinsBefore coin numberBits c (closeMove (constraints s) numberBits w (l - 1))) rad coins
      (outer.length * L 0) := by
  intro decodeList complete w c₀ fit₀ w₀ words
  have hs := schedule_shape (constraints s).m h1 h2
  have l0 : levelOf (constraints s).m 0 = levelAt (constraints s).m 0 := schedule_getD _ 0 (by omega)
  have hN : (levelOf (constraints s).m 0).cols + (levelOf (constraints s).m 0).lanes = (constraints s).m - 7 := by
    rw [l0]; simp only [levelAt, ↓reduceIte]; omega
  refine hits_splits coins outer _ (setBatch (constraints s)) split _ _ fun p hp => ?_
  have fitq : ∀ β ∈ elements, (setBatch (constraints s) p β).opening.Fit (constraints s) :=
    fun β hβ => fit _ (split.mem_iff.mpr (List.mem_map.mpr ⟨(p, β), mem_pairs.mpr ⟨hp, hβ⟩, rfl⟩))
  refine hits_le_of_one _ _ _ fun β₁ hβ₁ ev₁ => ?_
  obtain ⟨c₁, ag₁, m₁, hm₁, o₁, bit₁, rows₁, offList, -⟩ := ev₁
  obtain ⟨pts₁, first₁, rep₁⟩ := agree_rep ag₁
  let links := link (constraints s) c₀.points
  let b₁ := (front lagrange skip pinned packing (constraints s) (fun i => (links i).lift) (m₁.rep w) (c₁.rep w)).1
  let basis := fun y => if h : y < 2 ^ ((constraints s).m - 7) then b₁.basis[y] else 0
  let A : Wide E := ⟨b₁.total, Sent.zero E⟩
  let u : Wide E := ⟨(m₁.rep w).opening.value, Sent.zero E⟩
  let B := fun g : Nat → E => ∑ y ∈ range (2 ^ ((constraints s).m - 7)), Wide.ofE (g y) * Wide.ofE (basis y)
  let v := fun g : Nat → E => ∑ y ∈ range (2 ^ ((constraints s).m - 7)), Wide.ofE (g y) *
    Wide.ofE (eqList p.opening.point y)
  obtain ⟨G, hG, nearG, cover⟩ := near_list packing ω (levelOf (constraints s).m 0) (rad 0) w₀ (L 0)
    (2 ^ ((levelOf (constraints s).m 0).cols + (levelOf (constraints s).m 0).lanes))
    fun gs pw near => size 0 (Nat.zero_le _) w₀ gs pw near
  have off : ∀ g ∈ G, B g ≠ A := fun g hg h => by
    have listed : unpackTable packing (constraints s) g ∈ decodeList w₀ := by
      refine complete w₀ _ ((hits.mono _ fun q hq => ?_).trans (nearG g hg))
      rwa [codeword, codeRow_congr ω packing.bit _ _ g (fun i hi => packed_unpackTable packing _ (by omega) pack_bit g i
        (by rw [← hN]; exact hi))] at hq
    refine holds_unpackTable packing (constraints s) (by omega) pack_bit b₁ g (offList _ listed) ?_
    have := congrArg Wide.c0 h
    simp only [B, A, sum_c0, wide_mul, wide_ofE, mul_zero, add_zero] at this
    simpa [basis, sent_zero] using this
  refine (hits.mono_mem _ fun β hβ ev => ?_).trans ((hits.union elements G (fun g β => A + u * β = B g + v g * β)
    (fun _ => 1) fun g hg => hits_batch_off elements nodup A (B g) u (v g) (off g hg)).trans
      (by rw [Verity.sum_const, Nat.mul_one]; exact hG))
  obtain ⟨c, ag, m, hm, o, bit, rows, -, notE⟩ := ev
  obtain ⟨pts, first, rep⟩ := agree_rep ag
  have P : c.points = c₁.points := pts.trans pts₁.symm
  have F : w = 1 → c.first = c₁.first := fun h => (first h).trans (first₁ h).symm
  have Ffit : w = 1 → c.first.opening.Fit (constraints s) := fun h => by rw [first h]; exact fit₀ h
  have hz : (c.rep w).zerocheck = (c₁.rep w).zerocheck := by rw [rep, rep₁]; rfl
  have hli : (c.rep w).lincheck = (c₁.rep w).lincheck := by rw [rep, rep₁]; rfl
  have hr : (c.rep w).ringSwitch = (c₁.rep w).ringSwitch := by rw [rep, rep₁]; rfl
  obtain ⟨fz, fl, fr⟩ := front_fixed coin numberBits digest digestBits D commit constraints s σ w c c₁ P F Ffit hz hli
    hr m m₁ hm hm₁
  have bf := front_congr lagrange skip pinned packing (fun i => (links i).lift) (m.rep w) (m₁.rep w) (c.rep w)
    (c₁.rep w) fz fl fr hz hli hr
  have vf := value_fixed coin numberBits digest digestBits D commit constraints s σ w p c c₁ P F Ffit β β₁ rep rep₁
    (fitq β hβ) (fitq β₁ hβ₁) m m₁ hm hm₁
  obtain ⟨g, ng, eq⟩ : ∃ g, Near packing ω (levelOf (constraints s).m 0) (rad 0) w₀ g ∧
      (carriedAt packing low (constraints s)
        (front lagrange skip pinned packing (constraints s) (fun i => (links i).lift) (m.rep w) (c.rep w)).1
        (m.rep w).opening (c.rep w).opening o 0).claim.1 = ((weightAt ω low (constraints s)
          (front lagrange skip pinned packing (constraints s) (fun i => (links i).lift) (m.rep w) (c.rep w)).1
          (c.rep w).opening 0).withTable g).inner := by
    by_contra hc
    exact notE fun g ng e => hc ⟨g, ng, e⟩
  rw [carriedAt_zero, first_inner, bf, vf] at eq
  have hb : (c.rep w).opening.batch = β := by rw [rep]; rfl
  have hp' : (c.rep w).opening.point = p.opening.point := by rw [rep]; rfl
  rw [hb, hp'] at eq
  obtain ⟨g', hg', agr⟩ := cover g ng
  refine ⟨g', hg', ?_⟩
  have same : ∀ y ∈ range (2 ^ ((constraints s).m - 7)), g y = g' y := fun y hy =>
    agr y (by rw [hN]; exact mem_range.mp hy)
  have Bg : B g = B g' := Finset.sum_congr rfl fun y hy => by rw [same y hy]
  have vg : v g = v g' := Finset.sum_congr rfl fun y hy => by rw [same y hy]
  rw [← Bg, ← vg]
  exact eq

end batch

end Constructions.FlockTyped
