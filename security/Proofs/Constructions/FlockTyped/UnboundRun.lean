import Proofs.Constructions.FlockTyped.UnboundCount
import Proofs.Constructions.FlockTyped.OpeningSamplesRun
import Proofs.Constructions.FlockTyped.DeployedOpeningPaths
import Proofs.Constructions.FlockTyped.ExtractionSound
import Proofs.Constructions.FlockTyped.ConversationRoot

/-! The unbound count at any prover's run of the conversation. Level j + 1's cap is read from level j's close, so two
coins that agree before that move give it one cap (`cap_fixed`); an entry's level, parameters and cap are the check's
(`rep_entry`), and its positions at a level at most the level's queries (`rep_placed`). So on coins of the schedule's
lengths `unbound_share` holds there (`conversation_unbound_share`), and Flock's knowledge soundness in shares takes no
unbound hypothesis (`conversation_knowledge_sound_bounded`). -/
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Verity.Security Rounds Rounds.Execution Common

section turns
variable (numberBits : Nat)

theorem closeMove_eq (S : Constraints) (w : Fin 2) (j : Nat) :
    closeMove S numberBits w j =
      repetitionMove S numberBits w + (frontTurns S numberBits).length + (closeBefore numberBits S.m j).length := by
  simp [closeMove, closeInOpening, closeBefore, lanesBefore, List.length_flatMap, Nat.add_assoc]
  omega

theorem shape_closeSend (m j : Nat) (hj : j < levelsAt m - 1) :
    ∃ Ys, openingTurns m numberBits = closeBefore numberBits m j ++ .send :: Ys := by
  obtain ⟨rest, shape⟩ := shape_close numberBits m j hj
  exact ⟨(foldTurns m j numberBits).tail ++ rest, by rw [shape]; simp [foldTurns, closeTurns]⟩

theorem sends_closeBefore (m j : Nat) :
    sendsIn (closeBefore numberBits m j) (closeBefore numberBits m j).length = foldAt m j + (lanesAt m j - 1) := by
  have sl := sends_lanesBefore numberBits m j
  have st := sends_laneTurns numberBits m j
  simp only [sendsIn, List.take_length, sendCount] at sl st ⊢
  rw [closeBefore, List.countP_append, sl, st]

end turns

section entries
variable {E : Type} [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [Inv E] [Extension E] {A : Type} [Sent E A]
  (ω : Nat → E) (pack : Word → E) (low : E → Nat) {Digest : Type}

/-- A fold whose every step appends one entry to each of its two lists appends their maps. -/
theorem foldl_lists {α γ δ ε : Type} (F : α × List δ × List ε → γ → α × List δ × List ε) (g : γ → δ) (h : γ → ε)
    (step : ∀ acc z, (F acc z).2 = (acc.2.1 ++ [g z], acc.2.2 ++ [h z])) :
    ∀ (l : List γ) (acc : α × List δ × List ε),
      (l.foldl F acc).2.1 = acc.2.1 ++ l.map g ∧ (l.foldl F acc).2.2 = acc.2.2 ++ l.map h
  | [], acc => by simp
  | z :: l, acc => by
    obtain ⟨h₁, h₂⟩ := foldl_lists F g h step l (F acc z)
    rw [List.foldl_cons, h₁, h₂, step]; simp

/-- **The levels the opening's check reads**: the schedule's, under the cap given and then each fold's, at each level
    below the last its fold coins' queries' positions and at the last the last queries'. -/
theorem checkFrom_levels (sch : List Level) (S : Constraints) (cap : List Digest) (basis : BasisSums E)
    (folds : List (Fold Digest A)) (last : List (Said A)) (word : List A) (c : OpeningCoins E) (o : Openings Digest)
    (start : Carried E A) :
    (checkFrom ω pack low sch S cap basis folds last word c o start).2.2 =
      sch.zip ((cap :: ((List.range (sch.length - 1)).zip (folds.zip c.folds)).map fun z => z.2.1.cap).zip
        ((((List.range (sch.length - 1)).zip (folds.zip c.folds)).map fun z =>
          positions low (sch.getD z.1 noLevel) z.2.2.query.queries) ++
          [positions low (sch.getD (sch.length - 1) noLevel) c.query.queries])) := by
  unfold checkFrom
  dsimp only
  rw [(foldl_lists _ (fun z => z.2.1.cap) (fun z => positions low (sch.getD z.1 noLevel) z.2.2.query.queries) ?_ _ _).1,
    (foldl_lists _ (fun z => z.2.1.cap) (fun z => positions low (sch.getD z.1 noLevel) z.2.2.query.queries) ?_ _ _).2]
  · rfl
  all_goals intro acc z; obtain ⟨st, caps, pos⟩ := acc; obtain ⟨l, f, fc⟩ := z; rfl

/-- An entry is of the level its index names, with that level's parameters and cap, at one of its positions. -/
theorem mem_entries_pos {levels : List (Level × List Digest × List Nat)} {o : Openings Digest} {e : Entry Digest}
    (h : e ∈ entries levels o) : ∃ pos, levels[e.level]? = some (e.lv, e.cap, pos) ∧ e.pos ∈ pos := by
  unfold entries at h
  obtain ⟨⟨⟨lv, cap, pos⟩, l⟩, hz, he⟩ := List.mem_flatMap.mp h
  obtain ⟨⟨p, row, salt, path⟩, hp, rfl⟩ := List.mem_map.mp he
  exact ⟨pos, List.mem_zipIdx_iff_getElem?.mp hz, (List.of_mem_zip hp).1⟩

omit [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [Inv E] [Extension E] in
/-- A level's positions are at most its queries. -/
theorem positions_le_queries (lv : Level) (coins : List E) : (positions low lv coins).length ≤ lv.queries := by
  have : (lv.strata.flatMap fun c => (List.range (2 ^ c)).map fun s => (c, s)).length = lv.queries := by
    rw [List.length_flatMap]
    simpa [Level.strata] using Deployed.strataOf_sum lv.d lv.queries lv.queries le_rfl
  simp only [positions, List.length_map, List.length_zip]
  omega

end entries

section transcript
variable {E : Type} [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [Inv E] [Extension E]
  (lagrange : E → Fin 64 → E) (skip : SkipDomain E) (pinned : Fin 7 → E) (packing : Packing E)
  (ω : Nat → E) {Digest : Type} (low : E → Nat)
local notation "repOf" => repEntries lagrange skip pinned packing ω low

/-- **A transcript's entry**: of a level of the schedule, with its parameters, and above level 0 under the cap of the
    fold below it. -/
theorem rep_entry {S : Constraints} {c : SessionCoins E S} {m : SessionResponse Digest E E S} {w : Fin 2}
    {e : Entry Digest} (he : e ∈ repOf S (c, some m) w) :
    e.level < (schedule S.m).length ∧ e.lv = (schedule S.m).getD e.level noLevel ∧
      (e.level ≠ 0 → e.cap = ((m.rep w).opening.folds.getD (e.level - 1) ⟨[], [], [], (0, 0)⟩).cap) := by
  obtain ⟨pos, hl, -⟩ := mem_entries_pos he
  rw [levelsOf, checkFrom_levels] at hl
  obtain ⟨hs, hc⟩ := List.getElem?_zip_eq_some.mp hl
  obtain ⟨hcap, -⟩ := List.getElem?_zip_eq_some.mp hc
  refine ⟨(List.getElem?_eq_some_iff.mp hs).1, by simp [List.getD_eq_getElem?_getD, hs], fun ne => ?_⟩
  obtain ⟨j, hj⟩ : ∃ j, e.level = j + 1 := ⟨e.level - 1, by omega⟩
  rw [hj, List.getElem?_cons_succ, List.getElem?_map] at hcap
  obtain ⟨z, hz, hzc⟩ := Option.map_eq_some_iff.mp hcap
  obtain ⟨-, hf⟩ := List.getElem?_zip_eq_some.mp hz
  obtain ⟨hf1, -⟩ := List.getElem?_zip_eq_some.mp hf
  simp [hj, List.getD_eq_getElem?_getD, hf1, hzc]

/-- **A transcript's positions at a level**: where its folds and its fold coins number the schedule's levels below the
    last, every entry of level l is at a position of one list of at most level l's queries, each below 2^d. -/
theorem rep_placed {S : Constraints} (c : SessionCoins E S) (m : SessionResponse Digest E E S) (w : Fin 2) (l : Nat)
    (fc : (c.rep w).opening.folds.length = (schedule S.m).length - 1)
    (fm : (m.rep w).opening.folds.length = (schedule S.m).length - 1) :
    ∃ P : List Nat, P.length ≤ ((schedule S.m).getD l noLevel).queries ∧
      (∀ q ∈ P, q < 2 ^ ((schedule S.m).getD l noLevel).d) ∧ ∀ e ∈ repOf S (c, some m) w, e.level = l → e.pos ∈ P := by
  set levels := levelsOf packing ω low S m.root
    (front lagrange skip pinned packing S (fun i => (link S c.points i).lift) (m.rep w) (c.rep w)).1
    (m.rep w).opening (c.rep w).opening (m.opened w)
  have mem : ∀ e ∈ repOf S (c, some m) w, ∃ pos, levels[e.level]? = some (e.lv, e.cap, pos) ∧ e.pos ∈ pos :=
    fun e he => mem_entries_pos he
  cases h : levels[l]? with
  | none =>
    refine ⟨[], by simp, by simp, fun e he hl => ?_⟩
    obtain ⟨pos, hp, -⟩ := mem e he
    rw [hl, h] at hp; cases hp
  | some x =>
    have hx := h
    simp only [levels, levelsOf] at hx
    rw [checkFrom_levels] at hx
    obtain ⟨hs, hc⟩ := List.getElem?_zip_eq_some.mp hx
    obtain ⟨-, hp⟩ := List.getElem?_zip_eq_some.mp hc
    have lt : l < (schedule S.m).length := (List.getElem?_eq_some_iff.mp hs).1
    obtain ⟨qs, hq⟩ : ∃ qs, x.2.2 = positions low ((schedule S.m).getD l noLevel) qs := by
      set R := (schedule S.m).length - 1
      have xslen : ((List.range R).zip ((m.rep w).opening.folds.zip (c.rep w).opening.folds)).length = R := by
        simp [fm, fc, R]
      by_cases hl : l < R
      · rw [List.getElem?_append_left (by simpa [xslen] using hl), List.getElem?_map] at hp
        obtain ⟨z, hz, hzp⟩ := Option.map_eq_some_iff.mp hp
        obtain ⟨hr, -⟩ := List.getElem?_zip_eq_some.mp hz
        rw [List.getElem?_range hl] at hr
        exact ⟨z.2.2.query.queries, by rw [← hzp, ← Option.some.inj hr]⟩
      · have hR : l = R := by omega
        rw [List.getElem?_append_right (by simp [xslen]; omega)] at hp
        simp only [List.length_map, xslen, hR, Nat.sub_self, List.getElem?_singleton, ite_true,
          Option.some.injEq] at hp
        exact ⟨(c.rep w).opening.query.queries, by rw [← hp, hR]⟩
    refine ⟨x.2.2, hq ▸ positions_le_queries low _ _, fun q hm => positions_lt low _ qs q (hq ▸ hm), fun e he hl => ?_⟩
    obtain ⟨pos, hp, hmem⟩ := mem e he
    rw [hl, h] at hp
    obtain rfl := Option.some.inj hp
    exact hmem

end transcript

section cap
variable {E Digest : Type} [OfNat E 0] (coin : Codec E) (numberBits : Nat) (digest : Codec Digest) (digestBits : Nat)
local notation "num" => Format.number coin numberBits
local notation "closeFormat" => Format.pair (Format.list (Format.said (Format.number coin numberBits)))
  (Format.list (Format.fixed digest digestBits))

omit [OfNat E 0] in
/-- **A level's cap is read from its close**, the message after its first `lanesAt − 1`. -/
theorem readFold_cap (m l : Nat) (ms rest : List Message) (f : Fold Digest E)
    (h : readFold coin numberBits digest digestBits m l ms = some (f, rest)) :
    ∃ tail, (ms[lanesAt m l - 1]?).bind (closeFormat).codec.decode = some (tail, f.cap) := by
  unfold readFold at h
  obtain ⟨head, ms₁, e₁, h₁⟩ := bind_reads h
  obtain ⟨tc, ms₂, e₂, h₂⟩ := bind_reads h₁
  obtain ⟨_, ms₃, -, h₃⟩ := bind_reads h₂
  obtain ⟨_, ms₄, -, h₄⟩ := bind_reads h₃
  obtain ⟨_, ms₅, -, h₅⟩ := bind_reads h₄
  obtain ⟨rfl, -⟩ := pure_reads h₅
  obtain ⟨rfl, -⟩ := listM_drop (num).said ms _ 0 head ms₁ (by simpa using e₁)
  obtain ⟨-, d⟩ := next_drop (p := 0 + (lanesAt m l - 1)) e₂
  exact ⟨tc.1, by simpa using d⟩

end cap

section capRun
variable {E Digest : Type} [OfNat E 0] (coin : Codec E) (numberBits : Nat) (digest : Codec Digest) (digestBits : Nat)
  {Op : Nat → Type} {Blind : Type} {width : Nat} (D : CircuitDescription Op) (commit : Commitment Blind width)
  (constraints : DecidedStatement D commit → Constraints) (s : DecidedStatement D commit) (σ : Strategy)
local notation "num" => Format.number coin numberBits
local notation "closeFormat" => Format.pair (Format.list (Format.said (Format.number coin numberBits)))
  (Format.list (Format.fixed digest digestBits))
local notation "run" c => chainMessages (sessionTurns (constraints s) numberBits) σ (sessionDraws coin numberBits c)

/-- **Level j + 1's cap is the message at level j's close**: where the run reads, the close read at its move carries
    repetition w's fold j's cap. -/
theorem cap_read (w : Fin 2) (j : Nat) (hj : j < levelsAt (constraints s).m - 1) (c : SessionCoins E (constraints s))
    (m : SessionResponse Digest E E (constraints s))
    (hm : response coin numberBits digest digestBits D commit constraints s σ c = some m) :
    (readAt (closeFormat) ([], []) (closeMove (constraints s) numberBits w j) (run c)).2 =
      ((m.rep w).opening.folds.getD j ⟨[], [], [], (0, 0)⟩).cap := by
  obtain ⟨sends, hall, len, hs⟩ := response_reads coin numberBits digest digestBits D commit constraints s σ c m hm
  obtain ⟨Ys, shape⟩ := shape_closeSend numberBits _ j hj
  obtain ⟨slot, hj'⟩ := opening_move numberBits (constraints s) w _ Ys shape
  obtain ⟨rest, ho⟩ := readSession_opening coin numberBits digest digestBits _ sends m hall len w
  obtain ⟨folds, -⟩ := readOpening_lanes coin numberBits digest digestBits _ _ _ _ ho
  obtain ⟨rest', ef⟩ := folds j hj
  obtain ⟨tail, hc⟩ := readFold_cap coin numberBits digest digestBits _ j _ _ _ ef
  rw [closeMove_eq]
  unfold readAt
  rw [hs _ slot, hj', sends_closeBefore]
  simp only [List.drop_drop, List.getElem?_drop, Nat.add_assoc] at hc ⊢
  rw [hc]
  rfl

/-- **Level j + 1's cap is fixed by the coins before level j's close**, for any prover: at two coins that agree
    there, the responses, where they read, have repetition w's fold j with one cap. -/
theorem cap_fixed (w : Fin 2) (j : Nat) (hj : j < levelsAt (constraints s).m - 1) (c c' : SessionCoins E (constraints s))
    (same : coinsBefore coin numberBits c (closeMove (constraints s) numberBits w j) =
      coinsBefore coin numberBits c' (closeMove (constraints s) numberBits w j))
    (m m' : SessionResponse Digest E E (constraints s))
    (hm : response coin numberBits digest digestBits D commit constraints s σ c = some m)
    (hm' : response coin numberBits digest digestBits D commit constraints s σ c' = some m') :
    ((m.rep w).opening.folds.getD j ⟨[], [], [], (0, 0)⟩).cap = ((m'.rep w).opening.folds.getD j ⟨[], [], [], (0, 0)⟩).cap := by
  obtain ⟨Ys, shape⟩ := shape_closeSend numberBits _ j hj
  obtain ⟨slot, -⟩ := opening_move numberBits (constraints s) w _ Ys shape
  rw [← closeMove_eq] at slot
  set T := closeMove (constraints s) numberBits w j
  have send : drawsIn (sessionTurns (constraints s) numberBits) (T + 1) = drawsIn (sessionTurns (constraints s) numberBits) T := by
    unfold drawsIn
    rw [List.take_add_one, slot]
    simp [Move.isDraw]
  have same' : coinsBefore coin numberBits c (T + 1) = coinsBefore coin numberBits c' (T + 1) := by
    unfold coinsBefore at same ⊢
    rw [send]; exact same
  have := part_of_coinsBefore coin numberBits _ σ (fun l => some (readAt (closeFormat) ([], []) T l)) c c' (T + 1) same'
  simp only [readAt_take, Option.some.injEq] at this
  rw [← cap_read coin numberBits digest digestBits D commit constraints s σ w j hj c m hm,
    ← cap_read coin numberBits digest digestBits D commit constraints s σ w j hj c' m' hm', this]

end capRun

section conversation
variable {E Digest : Type} (coin : Codec E) (numberBits : Nat) (digest : Codec Digest) (digestBits : Nat)
  {Op : Nat → Type} {Blind : Type} {width : Nat} (D : CircuitDescription Op) (eval : ∀ {n}, Op n → Bits n → Bool)
  (commit : Commitment Blind width) (constraints : DecidedStatement D commit → Constraints)
  [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [Inv E] [Extension E] [DecidableEq E] [DecidableEq Digest]
  (lagrange : E → Fin 64 → E) (skip : SkipDomain E) (pinned : Fin 7 → E) (packing : Packing E)
  (ω : Nat → E) (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest) (saltBits : Nat)
  (low : E → Nat) (s : DecidedStatement D commit)
local notation "repOf" => repEntries lagrange skip pinned packing ω low (constraints s)
local notation "respond" => response coin numberBits digest digestBits D commit constraints s
local notation "beforeCap" => fun (w : Fin 2) (l : Nat) (c : SessionCoins E (constraints s)) =>
  coinsBefore coin numberBits c (closeMove (constraints s) numberBits w (l - 1))

omit [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [Inv E] [Extension E] [DecidableEq E] [DecidableEq Digest] in
/-- A response read has the schedule's many folds below the last. -/
theorem response_folds (σ : Strategy) (c : SessionCoins E (constraints s)) (m : SessionResponse Digest E E (constraints s))
    (hm : response coin numberBits digest digestBits D commit constraints s σ c = some m) (w : Fin 2) :
    (m.rep w).opening.folds.length = (schedule (constraints s).m).length - 1 := by
  obtain ⟨sends, hall, len, -⟩ := response_reads coin numberBits digest digestBits D commit constraints s σ c m hm
  obtain ⟨rest, ho⟩ := readSession_opening coin numberBits digest digestBits _ sends m hall len w
  have := (readOpening_head coin numberBits digest digestBits _ 0 (by have := levelsAt_ge (constraints s).m; omega)
    _ _ _ ho).2
  rw [this, length_schedule]

omit [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [Inv E] [Extension E] [DecidableEq E] in
/-- A session's repetitions are of the coins it pairs. -/
theorem sessions_rep {S : Constraints} {points : List (LinkPoints E S)} {coins : List (RepetitionCoins E S)}
    {c : SessionCoins E S} (h : c ∈ sessions points coins) (w : Fin 2) : c.rep w ∈ coins := by
  unfold sessions at h
  obtain ⟨⟨p, r₁, r₂⟩, hm, rfl⟩ := List.mem_map.mp h
  obtain ⟨-, h₂⟩ := (mem_pairs (xs := points) (ys := Transfer.pairs coins coins)).mp hm
  obtain ⟨h₁, h₂⟩ := (mem_pairs (xs := coins) (ys := coins)).mp h₂
  rcases fin2 w with rfl | rfl
  · simpa [SessionCoins.rep] using h₁
  · simpa [SessionCoins.rep] using h₂

omit [DecidableEq E] in
/-- **Unbound, at the conversation**: for any prover's run of the conversation, on coins of the schedule's lengths
    (`fit`), at the plurality words of the coins before each cap, the unbound draws are at most the seeds' number times
    `unboundBound`. Its caps are fixed by the coins before them (`cap_fixed`), by the conversation's order law; no
    other hypothesis. -/
theorem conversation_unbound_share (points : List (LinkPoints E (constraints s)))
    (coins : List (RepetitionCoins E (constraints s))) (seeds : List (List (SessionCoins E (constraints s))))
    (fit : ∀ rc ∈ coins, rc.opening.Fit (constraints s)) :
    UnboundShare lagrange skip pinned packing ω node leaf saltBits low (constraints s) (Prover := Strategy) respond
      beforeCap points coins seeds (fun σ => pluralityWords lagrange skip pinned packing ω node leaf saltBits low
        (constraints s) (respond σ) beforeCap (sessions points coins)) := by
  intro σ
  rw [seededDraws_pairs]
  refine unbound_share lagrange skip pinned packing ω node leaf saltBits low (constraints s) (respond σ) beforeCap
    (sessions points coins) seeds ?_ ?_ ?_
  · intro w l _ c hc
    cases hm : respond σ c with
    | none => exact ⟨[], by simp, by simp, fun e he => by simp [repEntries] at he⟩
    | some m =>
      exact rep_placed lagrange skip pinned packing ω low c m w l ((fit _ (sessions_rep hc w)).2.1)
        (response_folds coin numberBits digest digestBits D commit constraints s σ c m hm w)
  · intro w l above c _ c' _ same e he e' he' hl hl'
    cases hm : respond σ c with
    | none => simp [repEntries, hm] at he
    | some m =>
    cases hm' : respond σ c' with
    | none => simp [repEntries, hm'] at he'
    | some m' =>
    rw [hm] at he; rw [hm'] at he'
    obtain ⟨lt, lv, cap⟩ := rep_entry lagrange skip pinned packing ω low he
    obtain ⟨-, lv', cap'⟩ := rep_entry lagrange skip pinned packing ω low he'
    refine ⟨?_, by rw [lv, lv', hl, hl']⟩
    rw [cap (hl ▸ above), cap' (hl' ▸ above), hl, hl']
    refine cap_fixed coin numberBits digest digestBits D commit constraints s σ w (l - 1) ?_ c c' same m m' hm hm'
    rw [length_schedule] at lt
    omega
  · intro c _ w e he
    cases hm : respond σ c with
    | none => simp [repEntries, hm] at he
    | some m => rw [hm] at he; exact (rep_entry lagrange skip pinned packing ω low he).1

/-- **Flock's knowledge soundness in shares at the conversation**: `knowledge_sound_bounded` at any prover's run of the
    conversation, its words the plurality words, with Merkle binding (`broken_pairs`), extraction (`extraction`) and the
    unbound count (`conversation_unbound_share`) proved and the root one on every coins (`response_rooted`). Hypotheses
    by kind. Of the run: `counts`, the conversation's knowledge soundness. Of the draws: `fit`, the repetitions' opening
    coins of the schedule's lengths; `some`, at least one rerun. Of the statement: `from15`, m at least 15. Of the
    numbers: `numbers`. -/
theorem conversation_knowledge_sound_bounded (points : List (LinkPoints E (constraints s)))
    (coins : List (RepetitionCoins E (constraints s))) (reruns list : Nat)
    (efficient : (Unit → List (SessionCoins E (constraints s)) → Extractor (SessionCoins E (constraints s))
      (RunTranscript (E := E) (Digest := Digest) (constraints s)) (Opening D (Blind := Blind))) → Prop)
    (e : Errors) (fit : ∀ rc ∈ coins, rc.opening.Fit (constraints s)) (some : 0 < reruns)
    (from15 : 15 ≤ (constraints s).m)
    (counts : ConversationKnowledgeSoundness coin numberBits digest digestBits D eval commit constraints lagrange skip
      pinned packing ω node leaf saltBits low s points coins (seqs (sessions points coins) reruns) efficient e list)
    (numbers : Numbers e points.length coins.length (seqs (sessions points coins) reruns).length list) :
    let S := constraints s
    let draws := seededDraws points coins (seqs (sessions points coins) reruns)
    KnowledgeSound (Statement := Unit) (Prover := Strategy) (fun _ a => Relation D eval commit s.toCircuitStatement a) id
      (fun σ c _ => ((c, respond σ c) : RunTranscript (E := E) (Digest := Digest) S))
      (fun _ t => t.2.any fun m => flock (lagrange := lagrange) (skip := skip) (pinned := pinned) (packing := packing)
        (ω := ω) (node := node) (leaf := leaf) (saltBits := saltBits) (low := low) (D := D) (commit := commit)
        (constraints := constraints) s m t.1) efficient
      (fun σ _ event => (hits draws event : ℝ) ≤
        (2 : ℝ) ^ (-205 : ℤ) * (points.length * coins.length ^ 2 * (seqs (sessions points coins) reruns).length) +
        reruns * (sessions points coins).length ^ (reruns - 1) *
          (hits (Transfer.pairs (sessions points coins) (sessions points coins))
            (fun w => (collide lagrange skip pinned packing ω node leaf saltBits low S false (w.1, respond σ w.1)
              (w.2, respond σ w.2)).isSome) : ℝ) +
        (2 : ℝ) ^ ((schedule S.m).getD 0 noLevel).d / (Real.exp 1 * reruns) * draws.length +
        (seqs (sessions points coins) reruns).length *
          unboundBound lagrange skip pinned packing ω node leaf saltBits low S (respond σ) beforeCap
            (sessions points coins)) :=
  knowledge_sound_bounded lagrange skip pinned packing ω node leaf saltBits low D eval commit constraints s respond
    beforeCap points coins reruns list efficient e
    (fun σ => pluralityWords lagrange skip pinned packing ω node leaf saltBits low (constraints s) (respond σ) beforeCap
      (sessions points coins))
    (fun σ c c' m m' => response_rooted coin numberBits digest digestBits D commit constraints s σ c c' m m') counts
    (broken_pairs lagrange skip pinned packing ω node leaf saltBits low (constraints s) respond points coins reruns)
    (extraction lagrange skip pinned packing ω node leaf saltBits low (constraints s) respond points coins reruns some
      from15)
    (conversation_unbound_share coin numberBits digest digestBits D commit constraints lagrange skip pinned packing ω
      node leaf saltBits low s points coins _ fit) numbers

end conversation

end Constructions.FlockTyped
