module

public import Proofs.Constructions.FlockTyped.Hidden
public import Proofs.Constructions.FlockTyped.MaskedRepetitionLaw
public import constructions.FlockTyped.MaskedSession

/-! The masked session's law, at a field of characteristic 2: masked Flock accepts every session the honest masked
prover sends (`masked_session_correct`, the library's `MaskedSessionCorrect`), and the prover answers at coins that pass
the rank test, are not degenerate and have neither β zero (`masked_session_answers`, `MaskedSessionAnswers`). -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Verity.Security

/-! ## The staged rank stop -/

section staged
variable {E : Type} [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [DecidableEq E]

/-- Eliminating a column below k reads only the rows' first k bits. -/
theorem eliminate_take {k j : ℕ} (hj : j < k) (rows : List (List Bool)) :
    eliminate j (rows.map (·.take k)) = (eliminate j rows).map (List.map (·.take k)) := by
  have g : ∀ r : List Bool, (r.take k).getD j false = r.getD j false := fun r => by
    simp only [List.getD_eq_getElem?_getD, List.getElem?_take, hj, ite_true]
  have f₁ : (rows.map (·.take k)).filter (·.getD j false) = (rows.filter (·.getD j false)).map (·.take k) := by
    rw [List.filter_map]
    congr 2
    funext r
    simp only [Function.comp, g]
  have f₂ : (rows.map (·.take k)).filter (!·.getD j false) = (rows.filter (!·.getD j false)).map (·.take k) := by
    rw [List.filter_map]
    congr 2
    funext r
    simp only [Function.comp, g]
  unfold eliminate
  rw [f₁, f₂]
  generalize rows.filter (·.getD j false) = l
  rcases l with _ | ⟨p, ps⟩
  · rfl
  · simp only [List.map_cons, Option.map_some, List.map_append, List.map_map, Function.comp_def, List.take_zipWith]

/-- Columns below k are independent in the rows exactly where they are in the rows' first k bits. -/
theorem columnsIndependent_take (k : ℕ) : ∀ (n j : ℕ) (rows : List (List Bool)), j + n ≤ k →
    columnsIndependent j n (rows.map (·.take k)) = columnsIndependent j n rows
  | 0, _, _, _ => rfl
  | n + 1, j, rows, h => by
    rw [columnsIndependent, columnsIndependent, eliminate_take (by omega : j < k)]
    rcases eliminate j rows with _ | rest
    · rfl
    · exact columnsIndependent_take k n (j + 1) rest (by omega)

/-- Independent columns stay independent with fewer of them. -/
theorem columnsIndependent_prefix : ∀ (a b j : ℕ) (rows : List (List Bool)),
    columnsIndependent j (a + b) rows = true → columnsIndependent j a rows = true
  | 0, _, _, _, _ => rfl
  | a + 1, b, j, rows, h => by
    rw [show a + 1 + b = (a + b) + 1 by omega, columnsIndependent] at h
    rw [columnsIndependent]
    rcases e : eliminate j rows with _ | rest
    · simp only [e, Bool.false_eq_true] at h
    · simp only [e] at h ⊢
      exact columnsIndependent_prefix a b (j + 1) rest h

omit [OfNat E 0] [DecidableEq E] in
/-- **The joint rank test implies the first repetition's**: full rank on both repetitions' points has full rank on the
    first's, the first 256 of the vectors' bits. -/
theorem maskRanked_prefix (packing : Packing E) (pinned : Fin 7 → E) (S : Constraints) (sl : MaskSlot)
    (c₁ c₂ : MaskedCoins E S) (h : maskRanked packing pinned S sl [c₁, c₂] = true) :
    maskRanked packing pinned S sl [c₁] = true := by
  let A := fun (P : List (Fin (S.m - 7) → E)) x => P.flatMap fun p => List.ofFn (packing.bit (eqAt p x))
  have len : ∀ x, (A (c₁.maskPoints pinned) x).length = 128 * (c₁.maskPoints pinned).length := fun x => by
    simp only [A, MaskedCoins.maskPoints, List.flatMap_cons, List.flatMap_nil, List.length_append, List.length_ofFn,
      List.length_cons, List.length_nil]
  have rows : ((sl.words S).map fun x => A (c₁.maskPoints pinned) x ++ A (c₂.maskPoints pinned) x).map
      (·.take (128 * (c₁.maskPoints pinned).length)) = (sl.words S).map (A (c₁.maskPoints pinned)) := by
    rw [List.map_map]
    exact List.map_congr_left fun x _ => List.take_left' (len x)
  simp only [maskRanked, independentColumns_eq, List.flatMap_cons, List.flatMap_nil, List.append_nil,
    List.flatMap_append, List.length_append, Nat.mul_add] at h ⊢
  have hk := columnsIndependent_prefix _ _ 0 _ h
  rw [← columnsIndependent_take (128 * (c₁.maskPoints pinned).length) _ 0 _ (by omega)] at hk
  exact (congrArg (fun r => columnsIndependent 0 (128 * (c₁.maskPoints pinned).length) r = true) rows).mp hk

/-- **The session's stop is the repetitions' stops in turn** (`MaskedCoins.stopsAfter`): each repetition's rank test
    reads only the coins drawn by then. -/
theorem stops_staged (packing : Packing E) (pinned : Fin 7 → E) {S : Constraints} (sl : MaskSlot)
    (c : MaskedSessionCoins E S) :
    c.stops packing pinned sl =
      (c.first.stopsAfter packing pinned sl [] || c.second.stopsAfter packing pinned sl [c.first]) := by
  have := maskRanked_prefix packing pinned S sl c.first c.second
  simp only [MaskedSessionCoins.stops, MaskedCoins.stopsAfter, List.nil_append, List.singleton_append]
  revert this
  generalize maskRanked packing pinned S sl [c.first, c.second] = a
  generalize maskRanked packing pinned S sl [c.first] = b
  cases a <;> cases b <;> simp

end staged

variable {F : Type} [Field F] [CharP F 2] [Extension F] [DecidableEq F] (lagrange : F → Fin 64 → F) (skip : SkipDomain F)
  (pinned : Fin 7 → F) (facts : ∀ z, SkipFacts lagrange skip.nodes z (skip.vanishing z) (skip.other z))
  (fixed : ∀ i, pinned i ≠ 1) (packing : Packing F) (pf : PackingFacts packing) (ω : ℕ → F) (padding : F)
  {Digest : Type} [Inhabited Digest] [DecidableEq Digest] (node : Digest → Digest → Digest)
  (leaf : List Word → List Bool → Digest) (tauLeaf : Word → List Bool → Digest) (saltBits : ℕ) (point : ℕ → F) (low : F → ℕ)

omit [CharP F 2] [DecidableEq F] [Extension F] [DecidableEq Digest] in
/-- A repetition's tape keeps level 0's salts, so its hidden commitment is the table's. -/
theorem hiddenCommit_repetition (pack : Word → F) (unpack : F → Word) (S : Constraints) (w : Witness S)
    (bl : Blinds F) (r : ℕ) (_hs : (w.repetition saltBits r).Salted saltBits) :
    hiddenCommit ω padding node leaf saltBits pack unpack S (w.repetition saltBits r) bl =
      hiddenCommit ω padding node leaf saltBits pack unpack S w bl := by
  have plain : ∀ tape, saltsAt saltBits (hiddenSchedule S.m) tape 0 = saltsAt saltBits (schedule S.m) tape 0 := fun tape => by
    have d : ((hiddenSchedule S.m).getD 0 noLevel).d = ((schedule S.m).getD 0 noLevel).d := by
      unfold hiddenSchedule
      cases schedule S.m <;> rfl
    simp only [saltsAt_eq, d, List.take_zero]
  simp only [hiddenCommit_eq, plain, firstSalts]
  rfl

section session
variable {Op : ℕ → Type} {Blind : Type} {width : ℕ} (D : CircuitDescription Op) (commit : Commitment Blind width)
  (constraints : DecidedStatement D commit → Constraints)
  (encode : (s : DecidedStatement D commit) → Opening D (Blind := Blind) → Table (constraints s))
  (slot : DecidedStatement D commit → MaskSlot)

include facts fixed pf in
/-- Repetition r of the masked session, with its answer, at the session's cap. -/
theorem masked_session_repetition (s : DecidedStatement D commit) (a : Opening D (Blind := Blind)) (tape : MaskedTape F (constraints s))
    (points : LinkPoints F (constraints s)) (c : MaskedCoins F (constraints s)) (r : Fin 2)
    (hz : Satisfies (constraints s) (encode s a)) (hu : (slot s).Unread (constraints s)) (h1 : 25 ≤ (constraints s).m)
    (h2 : (constraints s).m ≤ 35) (hc : c.Fit)
    (hs : ((maskedWitness D commit constraints encode slot s a tape).repetition saltBits r).Salted saltBits)
    (hd : c.degenerate = false) (hβ : c.inner.β ≠ 0) (hp : (tape.pads r).Salted saltBits) :
    let w := maskedWitness D commit constraints encode slot s a tape
    ∃ o m, maskedRepetition lagrange skip pinned packing ω node leaf tauLeaf saltBits point low (constraints s)
        (w.repetition saltBits r) (hiddenCommit ω padding node leaf saltBits packing.pack packing.bit _ w tape.blinds).1
        tape.blinds r (link (constraints s) points) (tape.pads r) c = some (o, m) ∧
      let v := checkMaskedRepetition lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low (constraints s) r
        (hiddenCommitment ω padding node leaf saltBits packing.pack packing.bit _ w tape.blinds)
        (link (constraints s) points) m c o
      Hold v.1 ∧ v.2 = true := by
  intro w
  rw [hiddenCommitment, ← hiddenCommit_repetition ω padding node leaf saltBits packing.pack packing.bit _ w tape.blinds r
    hs]
  exact maskedRepetition_answers lagrange skip pinned facts fixed packing pf ω padding node leaf tauLeaf saltBits point low
    (w.repetition saltBits r) tape.blinds r r.isLt points (tape.pads r) c
    (fill_correct _ _ _ _ hu hz).1 h1 h2 hc.1 hc.2.1 hc.2.2 hs hd hβ hp

omit [CharP F 2] [DecidableEq Digest] in
/-- A repetition's answer where it does not stop. -/
theorem maskedRepetition_of_stops (S : Constraints) (w : Witness S) (cm : Committed Digest) (bl : Blinds F) (rep : ℕ)
    (links : Fin (2 * S.regions.length) → Claim F F S) (drawn : Pads F (padCount S)) (c : MaskedCoins F S)
    (hc : c.stops = false)
    (hf : (maskedRepetitionResponse (Digest := Digest) lagrange skip pinned packing ω node leaf tauLeaf saltBits
      point low S w cm bl rep links drawn c).2 = false) :
    maskedRepetition lagrange skip pinned packing ω node leaf tauLeaf saltBits point low S w cm bl rep links drawn c =
      some (maskedRepetitionResponse lagrange skip pinned packing ω node leaf tauLeaf saltBits point low S w cm bl rep
        links drawn c).1 := by
  simp only [maskedRepetition, hc, hf, Bool.or_false, Bool.false_eq_true, ite_false]

omit [CharP F 2] [DecidableEq Digest] in
/-- **The masked session from its repetitions**: where it answers, both repetitions answer, and it sends the hidden
    commitment and their answers. -/
theorem maskedSession_some (s : DecidedStatement D commit) (a : Opening D (Blind := Blind))
    (tape : MaskedTape F (constraints s)) (c : MaskedSessionCoins F (constraints s))
    {m : MaskedSessionResponse Digest F (constraints s)}
    (sent : maskedSession D commit constraints encode slot lagrange skip pinned packing ω padding node leaf tauLeaf saltBits
      point low s a tape c = some m) :
    let w := maskedWitness D commit constraints encode slot s a tape
    let run := fun (r : Fin 2) => maskedRepetition lagrange skip pinned packing ω node leaf tauLeaf saltBits point low
      (constraints s) (w.repetition saltBits r)
      (hiddenCommit ω padding node leaf saltBits packing.pack packing.bit _ w tape.blinds).1 tape.blinds r
      (link (constraints s) c.points) (tape.pads r)
    ∃ o₁ m₁ o₂ m₂, run 0 c.first = some (o₁, m₁) ∧ run 1 c.second = some (o₂, m₂) ∧
      m = ⟨hiddenCommitment ω padding node leaf saltBits packing.pack packing.bit _ w tape.blinds, m₁, m₂, (o₁, o₂)⟩ := by
  intro w run
  unfold maskedSession at sent
  split at sent
  · cases sent
  next hst =>
  dsimp only at sent
  split at sent
  · cases sent
  next rows =>
  simp only [Bool.not_eq_true, MaskedSessionCoins.stops, maskedResponse, Bool.or_eq_false_iff] at hst rows
  obtain ⟨⟨-, s₁⟩, s₂⟩ := hst
  obtain ⟨f₁, f₂⟩ := rows
  exact ⟨_, _, _, _, maskedRepetition_of_stops _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ s₁ f₁,
    maskedRepetition_of_stops _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ s₂ f₂, (Option.some.inj sent).symm⟩

include facts fixed pf in
/-- **The masked session's law** (`MaskedSessionCorrect`). -/
theorem masked_session_correct :
    MaskedSessionCorrect D commit constraints encode slot lagrange skip pinned packing ω padding node leaf tauLeaf saltBits
      point low := by
  intro s a tape c m hz hu h1 h2 hc₁ hc₂ hs hp sent
  obtain ⟨o₁, m₁, o₂, m₂, run₁, run₂, rfl⟩ := maskedSession_some lagrange skip pinned packing ω padding node leaf tauLeaf
    saltBits point low D commit constraints encode slot s a tape c sent
  let w := maskedWitness D commit constraints encode slot s a tape
  have R : ∀ (r : Fin 2) (c' : MaskedCoins F (constraints s)) o m, c'.Fit →
      maskedRepetition lagrange skip pinned packing ω node leaf tauLeaf saltBits point low (constraints s)
        (w.repetition saltBits r) (hiddenCommit ω padding node leaf saltBits packing.pack packing.bit _ w tape.blinds).1
        tape.blinds r (link (constraints s) c.points) (tape.pads r) c' = some (o, m) →
      let v := checkMaskedRepetition lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low (constraints s) r
        (hiddenCommitment ω padding node leaf saltBits packing.pack packing.bit _ w tape.blinds)
        (link (constraints s) c.points) m c' o
      Hold v.1 ∧ v.2 = true := fun r c' o m hc run => by
    obtain ⟨hd, hβ⟩ := maskedRepetition_some lagrange skip pinned packing ω node leaf tauLeaf saltBits point low run
    obtain ⟨o', m', run', good⟩ := masked_session_repetition lagrange skip pinned facts fixed packing pf ω padding node leaf
      tauLeaf saltBits point low D commit constraints encode slot s a tape c.points c' r hz hu h1 h2 hc
      (hs r r.isLt) hd hβ (hp r)
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Option.some.inj (run.symm.trans run'))
    exact good
  obtain ⟨a₁, b₁⟩ := R 0 c.first o₁ m₁ hc₁ run₁
  obtain ⟨a₂, b₂⟩ := R 1 c.second o₂ m₂ hc₂ run₂
  simp only [maskedFlock, maskedChecks, sessionDecision, Wide.tabulate_id, Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq, List.mem_append]
  exact ⟨⟨b₁, b₂⟩, fun e he => he.elim (a₁ e) (a₂ e)⟩

include facts fixed pf in
/-- **Where the honest masked prover answers** (`MaskedSessionAnswers`). -/
theorem masked_session_answers :
    MaskedSessionAnswers D commit constraints encode slot lagrange skip pinned packing ω padding node leaf tauLeaf saltBits
      point low := by
  intro s a tape c hz hu h1 h2 hc₁ hc₂ hs hp hst
  have hst' := hst
  simp only [MaskedSessionCoins.stops, MaskedCoins.stops, Bool.or_eq_false_iff, decide_eq_false_iff_not] at hst'
  obtain ⟨⟨-, hd₁, hβ₁⟩, hd₂, hβ₂⟩ := hst'
  have R := fun (r : Fin 2) c' hc hd hβ => masked_session_repetition lagrange skip pinned facts fixed packing pf ω padding node
    leaf tauLeaf saltBits point low D commit constraints encode slot s a tape c.points c' r hz hu h1 h2 hc
    (hs r r.isLt) hd hβ (hp r)
  obtain ⟨o₁, m₁, run₁, -⟩ := R 0 c.first hc₁ hd₁ hβ₁
  obtain ⟨o₂, m₂, run₂, -⟩ := R 1 c.second hc₂ hd₂ hβ₂
  have g : ∀ {S w cm bl rep links drawn} {x : MaskedCoins F S} {o},
      maskedRepetition (Digest := Digest) lagrange skip pinned packing ω node leaf tauLeaf saltBits point low S w cm bl
        rep links drawn x = some o →
      (maskedRepetitionResponse (Digest := Digest) lagrange skip pinned packing ω node leaf tauLeaf saltBits point
        low S w cm bl rep links drawn x).2 = false := fun h => by
    unfold maskedRepetition at h
    dsimp only at h
    split at h
    · cases h
    · next ok => simp only [Bool.or_eq_true, not_or, Bool.not_eq_true] at ok; exact ok.2
  unfold maskedSession
  simp only [maskedResponse, hst, g run₁, g run₂, Bool.or_false, Bool.false_eq_true, ite_false, Option.isSome_some]

include facts fixed pf in
/-- **The masked session is sent exactly where the coins do not stop it**, under `MaskedSessionAnswers`' hypotheses:
    a satisfying table, an unread slot, the deployed sizes and lengths, the salts and the pads' salts. -/
theorem maskedSession_isSome_iff (s : DecidedStatement D commit) (a : Opening D (Blind := Blind))
    (tape : MaskedTape F (constraints s)) (c : MaskedSessionCoins F (constraints s))
    (hz : Satisfies (constraints s) (encode s a)) (hu : (slot s).Unread (constraints s)) (h1 : 25 ≤ (constraints s).m)
    (h2 : (constraints s).m ≤ 35) (hc₁ : c.first.Fit) (hc₂ : c.second.Fit)
    (hs : ∀ r < 2, ((maskedWitness D commit constraints encode slot s a tape).repetition saltBits r).Salted saltBits)
    (hp : ∀ r, (tape.pads r).Salted saltBits) :
    (maskedSession (Digest := Digest) D commit constraints encode slot lagrange skip pinned packing ω padding node leaf
      tauLeaf saltBits point low s a tape c).isSome = true ↔ c.stops packing pinned (slot s) = false := by
  refine ⟨fun h => ?_, masked_session_answers lagrange skip pinned facts fixed packing pf ω padding node leaf tauLeaf
    saltBits point low D commit constraints encode slot s a tape c hz hu h1 h2 hc₁ hc₂ hs hp⟩
  unfold maskedSession at h
  split at h
  · cases h
  next free => simpa using free

end session

end Constructions.FlockTyped
