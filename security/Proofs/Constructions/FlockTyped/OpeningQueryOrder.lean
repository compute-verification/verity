module

public import Proofs.Constructions.FlockTyped.OpeningQueriesRun
public import Proofs.Constructions.FlockTyped.OpeningSamplesRun

/-! The claim after sampling depends on the state entering this level
and on the lane and sample messages before the query. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Verity.Security Rounds Rounds.Execution Common

section claim
variable {E : Type} [Field E] [Extension E] (packing : Packing E)
  {Digest : Type} (low : E → Nat)

/-- **The claim after level l's samples reads only** the check's state before level l and level l's lane and sample
    messages and coins. -/
theorem claimSampled_congr (S : Constraints) (b b' : Batched E E S) (r r' : OpeningResponse Digest E)
    (c c' : OpeningCoins E) (o o' : Openings Digest) (l : Nat) (hl : l < lastIndex S.m)
    (carried : carriedAt packing low S b r c o l = carriedAt packing low S b' r' c' o' l)
    (rounds : (foldMessagesAt r l).rounds = (foldMessagesAt r' l).rounds)
    (samples : (foldMessagesAt r l).samples = (foldMessagesAt r' l).samples)
    (crounds : (foldCoinsAt c l).rounds = (foldCoinsAt c' l).rounds)
    (csamples : (foldCoinsAt c l).samples = (foldCoinsAt c' l).samples) :
    claimSampled packing low S b r c o l = claimSampled packing low S b' r' c' o' l := by
  simp only [claimSampled, claimLanes, laneMessages, laneCoins, hl, ↓reduceIte, carried, rounds, samples, crounds,
    csamples]

end claim

section order
variable {F : Type} [Field F] [Extension F] (lagrange : F → Fin 64 → F) (skip : SkipDomain F)
  (pinned : Fin 7 → F) (packing : Packing F) (ω : ℕ → F) {Digest : Type} [DecidableEq Digest]
  (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest) (saltBits : ℕ) (low : F → ℕ)
  (coin : Codec F) (numberBits : Nat) (digest : Codec Digest) (digestBits : Nat) {Op : Nat → Type} {Blind : Type}
  {width : Nat} (D : CircuitDescription Op) (commit : Commitment Blind width)
  (constraints : DecidedStatement D commit → Constraints) (s : DecidedStatement D commit) (σ : Strategy)

/-- **QueryOrder at any prover's run of the conversation** (`QueryOrder`), with the words above level 0 functions of
    the coins drawn before their level's cap is sent. Of the draws: at w = 1 the
    first repetition's opening coins, and repetition w's at each query block, have the schedule's lengths. -/
theorem query_order (elements : List F) (l : ℕ)
    (hl : l < lastIndex (constraints s).m) (w : Fin 2) (c₀ : SessionCoins F (constraints s))
    (fit₀ : w = 1 → c₀.first.opening.Fit (constraints s)) (w₀ : ℕ → List Word)
    (words : ℕ → List Message → ℕ → List Word) (p : RepetitionCoins F (constraints s))
    (fitP : ∀ r ∈ draws elements (slotCount (constraints s) l + alphaCount (constraints s) l + 1),
      (setQuery l p (toQueryCoins _ _ r)).opening.Fit (constraints s)) :
    QueryOrder lagrange skip pinned packing ω node leaf saltBits low (constraints s)
      (response coin numberBits digest digestBits D commit constraints s σ)
      (fun w l c => coinsBefore coin numberBits c (closeMove (constraints s) numberBits w (l - 1))) elements l w c₀ w₀
      words p := by
  classical
  by_cases ex : ∃ r ∈ draws elements (slotCount (constraints s) l + alphaCount (constraints s) l + 1), ∃ c m o,
      Agree w (c₀.put w (setQuery l p (toQueryCoins _ _ r))) c ∧
      response coin numberBits digest digestBits D commit constraints s σ c = some m ∧
      (checkOpening ω packing.pack low node leaf saltBits (constraints s) m.root
        (front lagrange skip pinned packing (constraints s) (fun i => (link (constraints s) c₀.points i).lift)
            (m.rep w) (c.rep w)).1
        (m.rep w).opening (c.rep w).opening o).2 = true ∧
      RowsOn w₀ (fun l => words l (coinsBefore coin numberBits c (closeMove (constraints s) numberBits w (l - 1))))
        (entries (levelsOf packing ω low (constraints s) m.root
          (front lagrange skip pinned packing (constraints s) (fun i => (link (constraints s) c₀.points i).lift)
              (m.rep w) (c.rep w)).1
          (m.rep w).opening (c.rep w).opening o) o)
  swap
  · exact ⟨0, ⟨0, fun _ => 0, fun _ => 0⟩, fun _ => [], fun _ => [], fun r hr c m o ag hm bit rows =>
      absurd ⟨r, hr, c, m, o, ag, hm, bit, rows⟩ ex⟩
  obtain ⟨r₁, hr₁, c₁, m₁, o₁, ag₁, hm₁, bit₁, rows₁⟩ := ex
  let links : Fin (2 * (constraints s).regions.length) → Claim F F (constraints s) :=
    fun i => (link (constraints s) c₀.points i).lift
  refine ⟨claimSampled packing low (constraints s) (front lagrange skip pinned packing (constraints s) links
      (m₁.rep w) (c₁.rep w)).1
      (m₁.rep w).opening (c₁.rep w).opening o₁ l,
    weightAt ω low (constraints s) (front lagrange skip pinned packing (constraints s) links (m₁.rep w) (c₁.rep
        w)).1 (c₁.rep w).opening l,
    wordAt w₀ (fun l => words l (coinsBefore coin numberBits c₁ (closeMove (constraints s) numberBits w (l - 1)))) l,
    words (l + 1) (coinsBefore coin numberBits c₁ (closeMove (constraints s) numberBits w (l + 1 - 1))),
    fun r hr c m o ag hm bit rows => ?_⟩
  have rep := rep_of_agree w c₀ c _ ag
  have rep₁ := rep_of_agree w c₀ c₁ _ ag₁
  have pts : c.points = c₁.points := by rw [ag.1, ag₁.1, put_points, put_points]
  have first : w = 1 → c.first = c₁.first := fun h => by rw [ag.2.1, ag₁.2.1, put_first _ _ _ h, put_first _ _ _ h]
  have fit : w = 1 → c.first.opening.Fit (constraints s) := fun h => by rw [ag.2.1, put_first _ _ _ h]; exact fit₀ h
  have fitW : (c.rep w).opening.Fit (constraints s) := by rw [rep]; exact fitP r hr
  have fitW₁ : (c₁.rep w).opening.Fit (constraints s) := by rw [rep₁]; exact fitP r₁ hr₁
  have hlen : l < p.opening.folds.length := by
    have := (fitP r hr).2.1
    simp only [setQuery, List.length_set] at this
    rw [this]; exact hl
  have fc := foldCoinsAt_set l p (toQueryCoins _ _ r) hlen
  have fc₁ := foldCoinsAt_set l p (toQueryCoins _ _ r₁) hlen
  have take : (c.rep w).opening.folds.take l = (c₁.rep w).opening.folds.take l := by
    rw [rep, rep₁]; simp [setQuery, List.take_set_of_le]
  have hz : (c.rep w).zerocheck = (c₁.rep w).zerocheck := by rw [rep, rep₁]; rfl
  have hlc : (c.rep w).lincheck = (c₁.rep w).lincheck := by rw [rep, rep₁]; rfl
  have hrs : (c.rep w).ringSwitch = (c₁.rep w).ringSwitch := by rw [rep, rep₁]; rfl
  have point : (c.rep w).opening.point = (c₁.rep w).opening.point := by rw [rep, rep₁]; rfl
  have batch : (c.rep w).opening.batch = (c₁.rep w).opening.batch := by rw [rep, rep₁]; rfl
  have crounds : (foldCoinsAt (c.rep w).opening l).rounds = (foldCoinsAt (c₁.rep w).opening l).rounds := by
    rw [rep, rep₁, fc, fc₁]
  have csamples : (foldCoinsAt (c.rep w).opening l).samples = (foldCoinsAt (c₁.rep w).opening l).samples := by
    rw [rep, rep₁, fc, fc₁]
  have hl' : l < levelsAt (constraints s).m - 1 := by simpa [lastIndex, length_schedule] using hl
  have bef := close_coinsBefore coin numberBits (constraints s) w l hl' c c₁ pts first fit fitW fitW₁ hz hlc hrs
    (by simp only [headDraws, point, batch, take]) crounds (Nat.le_succ _)
  obtain ⟨F, sh, sh₁⟩ := responses_follow coin numberBits digest digestBits D commit constraints s σ w c c₁ pts first fit
    fitW fitW₁ hz hlc hrs m m₁ hm hm₁
  obtain ⟨sr, ss⟩ := (fold_cut coin numberBits digest digestBits (level_follows coin numberBits digest digestBits F fitW
    fitW₁ point batch sh sh₁ take hl') (foldFits_at fitW hl') (foldFits_at fitW₁ hl') (foldShaped_at sh hl')
    (foldShaped_at sh₁ hl')).2 crounds
  obtain ⟨hcar, hW, word⟩ := level_fixed coin numberBits digest digestBits D commit constraints s σ
    lagrange skip pinned packing ω node leaf saltBits low w l hl.le c c₁ (link (constraints s) c₀.points)
    pts first fit fitW fitW₁ hz hlc hrs point batch take m m₁ hm hm₁ w₀ words o o₁ bit bit₁ rows rows₁
  refine ⟨?_, hW, word, by dsimp only; rw [Nat.add_sub_cancel, bef]⟩
  exact claimSampled_congr packing low (constraints s) _ _ _ _ _ _ _ _ l hl hcar sr
    (List.ext_getElem ((foldShaped_at sh hl').2.trans (foldShaped_at sh₁ hl').2.symm) fun k lt lt' => by
      have := ss k (by rw [(foldShaped_at sh hl').2] at lt; exact lt) ([], 0) (0, (0, 0)) (by rw [csamples]) (by rw [csamples])
      simpa [List.getD_eq_getElem?_getD, lt, lt'] using this) crounds csamples

end order

section conversation
variable {F : Type} [Field F] [CharP F 2] [Extension F] (lagrange : F → Fin 64 → F) (skip : SkipDomain F)
  (pinned : Fin 7 → F) (packing : Packing F) (ω : ℕ → F) {Digest : Type} [DecidableEq Digest]
  (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest) (saltBits : ℕ) (low : F → ℕ)
  (coin : Codec F) (numberBits : Nat) (digest : Codec Digest) (digestBits : Nat) {Op : Nat → Type} {Blind : Type}
  {width : Nat} (D : CircuitDescription Op) (commit : Commitment Blind width)
  (constraints : DecidedStatement D commit → Constraints) (s : DecidedStatement D commit) (σ : Strategy)

/-- **Queries at any prover's run of the conversation**: `queries_sound` with its order instances `query_order`'s, the
    words above level 0 functions of the coins drawn before their level's cap is sent. Hypotheses by kind. No
    assumption on the prover. Checks on the parameters: 22 ≤ m ≤ 35; `elements` without repeats, their low bits
    uniform below 2^d (`uniform`); the coins of the schedule's lengths (`fit`); `split`. A `Prop` still to be proved:
    the near tables of a word at each level at most L of it (`size`, `ListSize`). -/
theorem queries_sound_conversation (rad : ℕ → ℕ) (coins : List (RepetitionCoins F (constraints s)))
    (elements : List F) (nodup : elements.Nodup) (h1 : 22 ≤ (constraints s).m) (h2 : (constraints s).m ≤ 35)
    (uniform : ∀ l, ∀ t ≤ (levelOf (constraints s).m l).d, ∀ v < 2 ^ t,
      hits elements (fun x => low x % 2 ^ t = v) * 2 ^ t = elements.length)
    (fit : ∀ rc ∈ coins, rc.opening.Fit (constraints s)) (outer : ℕ → List (RepetitionCoins F (constraints s)))
    (split : ∀ l < lastIndex (constraints s).m, Splits coins (outer l)
      (draws elements (slotCount (constraints s) l + alphaCount (constraints s) l + 1))
      fun p r => setQuery l p (toQueryCoins _ _ r))
    (L : ℕ → ℕ) (size : ListSize packing ω (constraints s) rad L) :
    Queries lagrange skip pinned packing ω node leaf saltBits low (constraints s)
      (response coin numberBits digest digestBits D commit constraints s σ)
      (fun w l c => coinsBefore coin numberBits c (closeMove (constraints s) numberBits w (l - 1))) rad coins
      fun l => (outer l).length * queriesBound (constraints s) rad elements.length (L (l + 1)) l :=
  queries_sound lagrange skip pinned packing ω node leaf saltBits low (constraints s) _ _ rad coins elements nodup h1
    h2 uniform fit outer split L size fun l hl w c₀ fit₀ w₀ words p hp =>
      query_order lagrange skip pinned packing ω node leaf saltBits low coin numberBits digest digestBits D commit
        constraints s σ elements l hl w c₀ fit₀ w₀ words p fun r hr => fit _ ((split l hl).mem_iff.mpr
          (List.mem_map.mpr ⟨(p, r), by unfold Transfer.pairs; simpa [hp] using hr, rfl⟩))

end conversation

end Constructions.FlockTyped
