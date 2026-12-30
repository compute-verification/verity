import Proofs.Constructions.FlockTyped.OpeningSamplesRun

/-! `OutOfDomain` at any prover's run of the conversation (`outOfDomain`): with level l's sample coins a block beside
the rest (`Splits`, `setSamples`), the claim after the lanes, the lanes' weight and the words of level l and the next
are fixed by the rest, each sample value by the sample coins before it (`sampleMsg_causal`), and the tables near either
word are lists of at most `L l` and `L (l + 1)` (`near_list`, from `ListSize`); so the samples' count
(`samples_count`) bounds it. -/
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Verity.Security Rounds Rounds.Execution Common

/-! ## Folded tables -/

section fold
variable {F : Type} [Field F] [CharP F 2] [Extension F]

omit [CharP F 2] in
/-- A fold at the coins rs reads a table only at its first 2^|rs|·M entries, below M. -/
theorem foldList_congr : ∀ (rs : List (Wide F)) (v v' : ℕ → Wide F) (M : ℕ),
    (∀ i < 2 ^ rs.length * M, v i = v' i) → ∀ y < M, foldList rs v y = foldList rs v' y
  | [], _, _, M, h, y, hy => h y (by simpa using hy)
  | r :: rs, v, v', M, h, y, hy => foldList_congr rs (halveLow r v) (halveLow r v') M (fun i hi => by
      have h₁ := h (2 * i) (by rw [List.length_cons, pow_succ]; nlinarith)
      have h₂ := h (2 * i + 1) (by rw [List.length_cons, pow_succ]; nlinarith)
      simp only [halveLow, h₁, h₂]) y hy

/-- **A table folded at the lanes, against the split weight**: the table its fold splits into has, against the
    lanes' weight with the last lane splitting, the fold's sum. -/
theorem folded_split_inner (W : Front F) (rs : List (Wide F)) (hrs : rs ≠ []) (g : ℕ → F) :
    (((W.rounds true rs).1).withTable (splitOf (foldedAt W rs g).word)).inner = (foldedAt W rs g).inner := by
  rw [(rounds_halves rs W).2 hrs, foldedAt, (rounds_halves rs _).1]
  show ({ halveAll rs W with word := (halveAll rs (W.withTable g)).word } : Front F).split.inner = _
  rw [split_inner, inner_eq, inner_eq]
  have hs : (halveAll rs (W.withTable g)).size = (halveAll rs W).size := by
    rw [halveAll_size, halveAll_size]; rfl
  have hw : (halveAll rs (W.withTable g)).weight = (halveAll rs W).weight := by
    rw [← (rounds_halves rs _).1, ← (rounds_halves rs W).1, rounds_weight, rounds_weight]; rfl
  rw [hs, hw]

end fold

/-! ## The count at any prover's run -/

section run
variable {E Digest : Type} [Field E] [Extension E] [DecidableEq Digest]
  (coin : Codec E) (numberBits : Nat) (digest : Codec Digest) (digestBits : Nat)
  {Op : Nat → Type} {Blind : Type} {width : Nat} (D : CircuitDescription Op) (commit : Commitment Blind width)
  (constraints : DecidedStatement D commit → Constraints) (s : DecidedStatement D commit) (σ : Strategy)
  (lagrange : E → Fin 64 → E) (skip : SkipDomain E) (pinned : Fin 7 → E) (packing : Packing E)
  (ω : Nat → E) (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest) (saltBits : Nat)
  (low : E → Nat)

/-- The bound `outOfDomain` gives at level l, at the list sizes L and |elements| = e: per choice of the other coins,
    L l·2·e^(2n+1) + L (l+1)²·(e^(2n+1) + e·(e^n + e·n·e^(n−1))·n·e^(n−1)), n the next table's point's length. -/
def samplesBound (m : Nat) (L : Nat → Nat) (e l : Nat) : Nat :=
  let n := (levelOf m (l + 1)).cols + 4
  L l * (2 * e ^ (2 * n + 1)) + L (l + 1) * L (l + 1) * (e ^ (2 * n + 1) + e * ((e ^ n + e * (n * e ^ (n - 1))) *
    (n * e ^ (n - 1))))

/-- **OutOfDomain at any prover's run of the conversation**, its words the coins' before each level's cap: where the
    coins are, up to order, each choice of the rest joined to each draw of level l's sample coins from `elements`
    (`split`), the coins on which level l's lanes leave it doomed but its samples leave it not `Sampled` number at
    most `samplesBound` times the choices of the rest. Hypotheses by kind. Checks on the parameters: `h1`, `h2`; on the
    draws: `nodup`, `fit`, `split`. A `Prop` still to be proved: `size` (`ListSize`). No assumption on the prover. -/
theorem outOfDomain [CharP E 2] (rad L : Nat → Nat) (elements : List E) (nodup : elements.Nodup)
    (outer : Nat → List (RepetitionCoins E (constraints s))) (coins : List (RepetitionCoins E (constraints s)))
    (h1 : 22 ≤ (constraints s).m) (h2 : (constraints s).m ≤ 35)
    (fit : ∀ rc ∈ coins, rc.opening.Fit (constraints s))
    (split : ∀ l < lastIndex (constraints s).m, Splits coins (outer l)
      (sampleDraws elements ((levelOf (constraints s).m (l + 1)).cols + 4)) (setSamples (constraints s) l))
    (size : ListSize packing ω (constraints s) rad L) :
    OutOfDomain lagrange skip pinned packing ω node leaf saltBits low (constraints s)
      (response coin numberBits digest digestBits D commit constraints s σ)
      (fun w l c => coinsBefore coin numberBits c (closeMove (constraints s) numberBits w (l - 1))) rad coins
      fun l => (outer l).length * samplesBound (constraints s).m L elements.length l := by
  intro l hl w c₀ fit₀ w₀ words
  have hs := schedule_shape (constraints s).m h1 h2
  have hR : lastIndex (constraints s).m = levelsAt (constraints s).m - 1 := by simp [lastIndex, schedule]
  have lv : ∀ j < levelsAt (constraints s).m, levelOf (constraints s).m j = levelAt (constraints s).m j :=
    fun j hj => schedule_getD _ j hj
  have spl := split l hl
  generalize hn : (levelOf (constraints s).m (l + 1)).cols + 4 = n at spl
  have hcols : (levelOf (constraints s).m l).cols + 1 = n := by
    rw [← hn, lv l (by omega), lv (l + 1) (by omega)]; simp only [levelAt]; omega
  have hN : 2 ^ ((levelOf (constraints s).m (l + 1)).cols + (levelOf (constraints s).m (l + 1)).lanes) = 2 ^ n := by
    rw [← hn, lv (l + 1) (by omega)]; simp [levelAt]
  refine hits_splits coins (outer l) _ (setSamples (constraints s) l) spl _ _ fun p hp => ?_
  have fitq : ∀ ss ∈ sampleDraws elements n, (setSamples (constraints s) l p ss).opening.Fit (constraints s) :=
    fun ss hss => fit _ (spl.mem_iff.mpr (List.mem_map.mpr ⟨(p, ss), mem_pairs.mpr ⟨hp, hss⟩, rfl⟩))
  refine hits_le_of_one _ _ _ fun ss₁ hss₁ ev₁ => ?_
  obtain ⟨c₁, ag₁, m₁, hm₁, o₁, bit₁, rows₁, lanes₁, -⟩ := ev₁
  obtain ⟨pts₁, first₁, rep₁⟩ := agree_rep ag₁
  have fc₁ : (c₁.rep w).opening.Fit (constraints s) := by rw [rep₁]; exact fitq ss₁ hss₁
  let links := link (constraints s) c₀.points
  let b₁ := (front lagrange skip pinned packing (constraints s) (fun i => (links i).lift) (m₁.rep w) (c₁.rep w)).1
  let W := weightAt ω low (constraints s) b₁ (c₁.rep w).opening l
  let q := laneCoins (constraints s) (c₁.rep w).opening l
  let ws₁ := fun l => words l (coinsBefore coin numberBits c₁ (closeMove (constraints s) numberBits w (l - 1)))
  let A := (claimLanes packing low (constraints s) b₁ (m₁.rep w).opening (c₁.rep w).opening o₁ l).1
  obtain ⟨G, hG, nearG, cover⟩ := near_list packing ω (levelOf (constraints s).m l) (rad l) (wordAt w₀ ws₁ l) (L l)
    (2 ^ ((levelOf (constraints s).m l).cols + (levelOf (constraints s).m l).lanes))
    fun gs pw near => size l hl.le _ gs pw near
  obtain ⟨H, hH, nearH, coverH⟩ := near_list packing ω (levelOf (constraints s).m (l + 1)) (rad (l + 1)) (ws₁ (l + 1))
    (L (l + 1)) (2 ^ n) fun gs pw near => size (l + 1) hl _ gs (by rw [hN]; exact pw) near
  have hlt₁ := (setSamples_lengths coin numberBits _ l hl p ss₁ (fitq ss₁ hss₁)).1
  have hq : q = (foldCoinsAt p.opening l).rounds := by
    simp only [q, laneCoins, hl, ↓reduceIte, rep₁, foldCoinsAt_setSamples _ l p _ hlt₁]
  have qne : q ≠ [] := by
    intro h
    have h0 := (setSamples_lengths coin numberBits _ l hl p ss₁ (fitq ss₁ hss₁)).2.2
    rw [← hq, h, List.length_nil] at h0
    have := lanesAt_pos (constraints s).m l
    omega
  have hV : (W.rounds true q).1.size = 2 ^ n := by
    have h := sampledFront_size ω low _ b₁ _ h1 h2 fc₁ l hl
    rw [sampled_size] at h
    simp only [q, laneCoins, hl, ↓reduceIte]
    rw [h, ← hcols]
  let e := elements.headD 0
  let pk := fun (z₀ : Fin n → E) (β₀ : E) (z₁ : Fin n → E) (β₁ : E) => [(List.ofFn z₀, β₀), (List.ofFn z₁, β₁)]
  let Y₀ := fun z₀ => (⟨(sampleMsg coin numberBits D commit constraints s σ w c₀ l p (pk z₀ e z₀ e) 0).1,
    Sent.zero E⟩ : Wide E)
  let Y₁ := fun z₀ β₀ z₁ => (⟨(sampleMsg coin numberBits D commit constraints s σ w c₀ l p (pk z₀ β₀ z₁ e) 1).1,
    Sent.zero E⟩ : Wide E)
  refine (samples_count elements nodup n (W.rounds true q).1 hV A Y₀ Y₁
    (G.map fun g => splitOf (foldedAt W q g).word) H (fun g' hg' => ?_) _ (fun z₀ β₀ z₁ β₁ hmem ev => ?_)).trans ?_
  · obtain ⟨g, hg, rfl⟩ := List.mem_map.mp hg'
    rw [folded_split_inner W q qne g]
    exact lanes₁.2 g (nearG g hg)
  · obtain ⟨c, ag, m, hm, o, bit, rows, lanesD, notS⟩ := ev
    obtain ⟨pts, first, rep⟩ := agree_rep ag
    obtain ⟨mz₀, mβ₀, mz₁, -⟩ := (mem_sampleDraws elements n z₀ z₁ β₀ β₁).mp hmem
    have me : e ∈ elements := by
      rcases elements with _ | ⟨a, t⟩
      · exact absurd mβ₀ List.not_mem_nil
      · exact List.mem_cons_self
    have fs := fitq _ hmem
    have fs₀ := fitq _ ((mem_sampleDraws elements n z₀ z₀ e e).mpr ⟨mz₀, me, mz₀, me⟩)
    have fs₁ := fitq _ ((mem_sampleDraws elements n z₀ z₁ β₀ e).mpr ⟨mz₀, mβ₀, mz₁, me⟩)
    have fc : (c.rep w).opening.Fit (constraints s) := by rw [rep]; exact fs
    obtain ⟨z, li, rr, pt, bt, fo⟩ := setSamples_before (constraints s) l p (pk z₀ β₀ z₁ β₁)
    obtain ⟨z', li', r', pt', bt', fo'⟩ := setSamples_before (constraints s) l p ss₁
    have P : c.points = c₁.points := pts.trans pts₁.symm
    have F : w = 1 → c.first = c₁.first := fun h => (first h).trans (first₁ h).symm
    have Ffit : w = 1 → c.first.opening.Fit (constraints s) := fun h => by rw [first h]; exact fit₀ h
    have hz : (c.rep w).zerocheck = (c₁.rep w).zerocheck := by rw [rep, rep₁, z, z']
    have hli : (c.rep w).lincheck = (c₁.rep w).lincheck := by rw [rep, rep₁, li, li']
    have hr : (c.rep w).ringSwitch = (c₁.rep w).ringSwitch := by rw [rep, rep₁, rr, r']
    have hpt : (c.rep w).opening.point = (c₁.rep w).opening.point := by rw [rep, rep₁, pt, pt']
    have hbt : (c.rep w).opening.batch = (c₁.rep w).opening.batch := by rw [rep, rep₁, bt, bt']
    have hfo : (c.rep w).opening.folds.take l = (c₁.rep w).opening.folds.take l := by rw [rep, rep₁, fo, fo']
    have Wf := weight_fixed coin numberBits digest digestBits D commit constraints s σ lagrange skip pinned packing ω
      low w l c c₁ (fun i => (links i).lift) P F Ffit hz hli hr hpt hbt hfo m m₁ hm hm₁
    have Cf := carried_fixed coin numberBits digest digestBits D commit constraints s σ lagrange skip pinned packing ω
      node leaf saltBits low w l hl.le c c₁ links P F Ffit fc fc₁ hz hli hr hpt hbt hfo m m₁ hm hm₁ w₀ words o o₁ bit
      bit₁ rows rows₁
    have Lf := lanes_fixed coin numberBits digest digestBits D commit constraints s σ w l p hl c c₁ P F Ffit _ _ rep
      rep₁ fs (fitq ss₁ hss₁) m m₁ hm hm₁
    have hlt := (setSamples_lengths coin numberBits _ l hl p _ fs).1
    have qr : (foldCoinsAt (c.rep w).opening l).rounds = q := by
      rw [hq, rep, foldCoinsAt_setSamples _ l p _ hlt]
    have qf : laneCoins (constraints s) (c.rep w).opening l = q := by
      simp only [laneCoins, hl, ↓reduceIte, qr]
    have cl : (claimLanes packing low (constraints s)
        (front lagrange skip pinned packing (constraints s) (fun i => (links i).lift) (m.rep w) (c.rep w)).1
        (m.rep w).opening (c.rep w).opening o l).1 = A := by
      simp only [A, claimLanes, laneMessages, hl, ↓reduceIte]
      rw [Cf, Lf, qf]
    have cb := samples_coinsBefore coin numberBits D commit constraints s w l p hl c c₁ P F Ffit _ _ rep rep₁ fs
      (fitq ss₁ hss₁)
    have wsn : words (l + 1) (coinsBefore coin numberBits c (closeMove (constraints s) numberBits w (l + 1 - 1))) =
        ws₁ (l + 1) := by
      simp only [ws₁, Nat.add_sub_cancel]
      rw [coinsBefore_mono coin numberBits c (Nat.le_succ _), coinsBefore_mono coin numberBits c₁ (Nat.le_succ _), cb]
    have wd : wordAt w₀ (fun l => words l (coinsBefore coin numberBits c
        (closeMove (constraints s) numberBits w (l - 1)))) l = wordAt w₀ ws₁ l := by
      unfold wordAt
      split_ifs with h0
      · rfl
      · beta_reduce
        rw [word_coinsBefore coin numberBits _ w l (Nat.one_le_iff_ne_zero.mpr h0) c c₁
          (lanes_coinsBefore coin numberBits _ w l hl.le c c₁ P F Ffit fc fc₁ hz hli hr hpt hbt hfo)]
    have dr : ∀ (a b : Fin n → E) (x y : E), sampleDrawsOf coin numberBits (pk a x b y) =
        [(Format.count (Format.number coin numberBits) n).write (List.ofFn a), (Format.number coin numberBits).write x,
          (Format.count (Format.number coin numberBits) n).write (List.ofFn b),
          (Format.number coin numberBits).write y] :=
      fun a b x y => by simp [sampleDrawsOf, pk]
    have causal : ∀ k (hk : k < 2) (ss ss' : List (List E × E)) (f : (setSamples (constraints s) l p ss).opening.Fit
        (constraints s)) (f' : (setSamples (constraints s) l p ss').opening.Fit (constraints s))
        (ls : 1 + 2 * k ≤ (sampleDrawsOf coin numberBits ss).length)
        (ls' : 1 + 2 * k ≤ (sampleDrawsOf coin numberBits ss').length)
        (same : (sampleDrawsOf coin numberBits ss).take (1 + 2 * k) =
          (sampleDrawsOf coin numberBits ss').take (1 + 2 * k)),
        sampleMsg coin numberBits D commit constraints s σ w c₀ l p ss k =
          sampleMsg coin numberBits D commit constraints s σ w c₀ l p ss' k :=
      fun k hk ss ss' f f' ls ls' same => sampleMsg_order coin numberBits D commit constraints s σ w l p hl k hk _ _
        ((put_points _ _ _).trans (put_points _ _ _).symm)
        (fun h => (put_first _ _ _ h).trans (put_first _ _ _ h).symm)
        (fun h => by rw [samplesCoins, put_first _ _ _ h]; exact fit₀ h) ss ss' (put_rep _ _ _) (put_rep _ _ _) f f'
        ls ls' same
    have y₀ := causal 0 (by omega) (pk z₀ β₀ z₁ β₁) (pk z₀ e z₀ e) fs fs₀ (by simp [dr]) (by simp [dr])
      (by simp [dr])
    have y₁ := causal 1 (by omega) (pk z₀ β₀ z₁ β₁) (pk z₀ β₀ z₁ e) fs fs₁ (by simp [dr]) (by simp [dr])
      (by simp [dr])
    obtain ⟨r₀, len₂⟩ := sampleMsg_response coin numberBits digest digestBits D commit constraints s σ w c₀ l p hl 0
      (by omega) fit₀ _ fs (by simp [sampleDrawsOf]) c ag m hm
    obtain ⟨r₁, -⟩ := sampleMsg_response coin numberBits digest digestBits D commit constraints s σ w c₀ l p hl 1
      (by omega) fit₀ _ fs (by simp [sampleDrawsOf]) c ag m hm
    have sm : (foldMessagesAt (m.rep w).opening l).samples =
        [sampleMsg coin numberBits D commit constraints s σ w c₀ l p (pk z₀ e z₀ e) 0,
          sampleMsg coin numberBits D commit constraints s σ w c₀ l p (pk z₀ β₀ z₁ e) 1] := by
      rw [← y₀, ← y₁, r₀, r₁]
      rcases h : (foldMessagesAt (m.rep w).opening l).samples with _ | ⟨a, _ | ⟨b, _ | ⟨_, _⟩⟩⟩ <;>
        simp_all
    have sc : (foldCoinsAt (c.rep w).opening l).samples = pk z₀ β₀ z₁ β₁ := by
      rw [rep, foldCoinsAt_setSamples _ l p _ hlt]
    have cs : claimSampled packing low (constraints s)
        (front lagrange skip pinned packing (constraints s) (fun i => (links i).lift) (m.rep w) (c.rep w)).1
        (m.rep w).opening (c.rep w).opening o l = A + Y₀ z₀ * β₀ + Y₁ z₀ β₀ z₁ * β₁ := by
      unfold claimSampled
      rw [sm, sc]
      simp only [pk, List.zip_cons_cons, List.zip_nil_left, List.foldl_cons, List.foldl_nil, join]
      rw [cl]
    have hVc : ((weightAt ω low (constraints s)
        (front lagrange skip pinned packing (constraints s) (fun i => (links i).lift) (m.rep w) (c.rep w)).1
          (c.rep w).opening l).rounds true (foldCoinsAt (c.rep w).opening l).rounds).1.sampled
            (foldCoinsAt (c.rep w).opening l).samples = (W.rounds true q).1.sampled (pk z₀ β₀ z₁ β₁) := by
      rw [Wf, qr, sc]
    have hql : q.length = (levelOf (constraints s).m l).lanes := by
      rw [hq, (setSamples_lengths coin numberBits _ l hl p ss₁ (fitq ss₁ hss₁)).2.2, lanesAt, lv l (by omega)]
    unfold Sampled at notS
    simp only at notS
    rw [cs, hVc, wsn, wd, Wf, qf] at notS
    by_contra hc
    refine notS ⟨lanes₁.1, fun u nu cu => ⟨fun fo => hc (.inl ?_),
      fun u' nu' cu' i hi => by_contra fun ne => hc (.inr ?_)⟩⟩
    · obtain ⟨g, ng, hg⟩ := fo
      obtain ⟨g', hg', agr⟩ := cover g ng
      refine ⟨_, List.mem_map.mpr ⟨g', hg', rfl⟩, cu.trans (withTable_inner _ _ _ fun i hi => ?_)⟩
      rw [sampled_size, hV, ← hcols, pow_succ] at hi
      have hy : i / 2 < 2 ^ (levelOf (constraints s).m l).cols := by omega
      have fw : (foldedAt W q g').word (i / 2) = (foldedAt W q g).word (i / 2) := by
        simp only [foldedAt, (rounds_halves _ _).1, halveAll_word]
        refine foldList_congr q _ _ _ (fun j hj => ?_) _ hy
        rw [hql, ← pow_add, Nat.add_comm] at hj
        simp only [Front.withTable, Function.comp_apply, agr j hj]
      have hu := hg (i / 2) hy
      unfold splitOf
      rw [fw, hu]
      simp only [unsplit]
      split_ifs with h
      · exact congrArg u (by omega)
      · exact congrArg u (by omega)
    · obtain ⟨h, hh, ah⟩ := coverH u nu
      obtain ⟨h', hh', ah'⟩ := coverH u' nu'
      have hs : ∀ j, j < ((W.rounds true q).1.sampled (pk z₀ β₀ z₁ β₁)).size → j < 2 ^ n := fun j hj => by
        rwa [sampled_size, hV] at hj
      refine ⟨h, hh, h', hh', ⟨i, hi, fun eq => ne ?_⟩, ?_⟩
      · rw [ah' i (hs i hi), ah i (hs i hi), eq]
      · rw [← withTable_inner _ u h fun j hj => ah j (hs j hj), ← withTable_inner _ u' h' fun j hj => ah' j (hs j hj),
          ← cu, ← cu']
  · simp only [samplesBound, hn, List.length_map]
    exact Nat.add_le_add (Nat.mul_le_mul_right _ hG) (Nat.mul_le_mul_right _ (Nat.mul_le_mul hH hH))

end run

end Constructions.FlockTyped
