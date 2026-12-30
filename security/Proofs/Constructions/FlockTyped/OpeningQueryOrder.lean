import Proofs.Constructions.FlockTyped.OpeningQueriesRun
import Proofs.Constructions.FlockTyped.OpeningOrder
import Proofs.Constructions.FlockTyped.FrontSound

/-! The opening's order at the query block (`query_order`, the `QueryOrder` of `queries_sound`): any prover's
messages before level l's queries are read by readers that look only at them (`ReadsBy`, `readsBy_readOpening`), so
they are fixed by the coins before the queries (`opening_head`, `query_coinsBefore`); the claim after level l's samples
reads only those messages, the coins below the queries and the rows below l (`carried_congr`, `claimSampled_congr`),
which are the words at fixed positions (`rows_words`). -/
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Rounds

section readers
variable {α β γ δ : Type}

/-- Two readers whose values agree under P wherever their messages agree on the first k. -/
def ReadsFrom (r r' : Replies α) (k : Nat) (P : α → β) : Prop :=
  ∀ ms ms' x x' rest rest', ms.take k = ms'.take k → r ms = some (x, rest) → r' ms' = some (x', rest') → P x = P x'

/-- **A reader whose value's P is fixed by its first k messages.** -/
abbrev ReadsBy (r : Replies α) (k : Nat) (P : α → β) : Prop := ReadsFrom r r k P

theorem readsFrom_mono {r r' : Replies α} {k k' : Nat} {P : α → β} (le : k ≤ k') (h : ReadsFrom r r' k P) :
    ReadsFrom r r' k' P := fun ms ms' x x' rest rest' same e e' => by
  refine h ms ms' x x' rest rest' ?_ e e'
  have := congrArg (List.take k) same
  rwa [List.take_take, List.take_take, Nat.min_eq_left le] at this

theorem readsBy_next (f : Format α) : ReadsBy (Replies.next f) 1 id := fun ms ms' x x' rest rest' same e e' => by
  obtain ⟨m, rfl, d⟩ := next_reads e
  obtain ⟨m', rfl, d'⟩ := next_reads e'
  simp only [List.take_succ_cons, List.take_zero, List.cons.injEq, and_true] at same
  subst same
  simpa [d] using d'

/-- A reader pair whose values' P is the same constant, whatever they read. -/
theorem readsFrom_const {r r' : Replies α} {P : α → β} (v : β) (h : ∀ ms x rest, r ms = some (x, rest) → P x = v)
    (h' : ∀ ms x rest, r' ms = some (x, rest) → P x = v) : ReadsFrom r r' 0 P :=
  fun _ _ _ _ _ _ _ e e' => (h _ _ _ e).trans (h' _ _ _ e').symm

/-- **A bind's value**, where the first reader's Q is fixed by its a messages and the continuations' P, at values of the
    same Q, by their next b. -/
theorem readsFrom_bind {r r' : Replies α} {g g' : α → Replies γ} {a b : Nat} {Q : α → δ} {P : γ → β}
    (tr : Takes r a) (tr' : Takes r' a) (hr : ReadsFrom r r' a Q)
    (hg : ∀ x x', Q x = Q x' → ReadsFrom (g x) (g' x') b P) : ReadsFrom (r >>= g) (r' >>= g') (a + b) P := by
  intro ms ms' z z' rest rest' same e e'
  obtain ⟨x, ms₁, e₁, e₂⟩ := bind_reads e
  obtain ⟨x', ms₁', e₁', e₂'⟩ := bind_reads e'
  obtain ⟨-, rfl⟩ := tr _ _ _ e₁
  obtain ⟨-, rfl⟩ := tr' _ _ _ e₁'
  have sa : ms.take a = ms'.take a := by
    have := congrArg (List.take a) same
    rwa [List.take_take, List.take_take, Nat.min_eq_left (Nat.le_add_right a b)] at this
  refine hg x x' (hr _ _ _ _ _ _ sa e₁ e₁') _ _ _ _ _ _ ?_ e₂ e₂'
  have := congrArg (List.drop a) same
  rwa [List.drop_take, List.drop_take, Nat.add_sub_cancel_left] at this

/-- A bind whose continuations' P reads only the first reader's Q. -/
theorem readsFrom_bind_zero {r r' : Replies α} {g g' : α → Replies γ} {a : Nat} {Q : α → δ} {P : γ → β}
    (hr : ReadsFrom r r' a Q)
    (hg : ∀ x x', Q x = Q x' → ∀ ms ms' z z' rest rest', g x ms = some (z, rest) → g' x' ms' = some (z', rest') →
      P z = P z') : ReadsFrom (r >>= g) (r' >>= g') a P := by
  intro ms ms' z z' rest rest' same e e'
  obtain ⟨x, ms₁, e₁, e₂⟩ := bind_reads e
  obtain ⟨x', ms₁', e₁', e₂'⟩ := bind_reads e'
  exact hg x x' (hr _ _ _ _ _ _ same e₁ e₁') _ _ _ _ _ _ e₂ e₂'

theorem readsBy_listM {r : Replies α} (tr : Takes r 1) (hr : ReadsBy r 1 id) :
    ∀ n, ReadsBy (listM r n) n id
  | 0 => readsFrom_const [] (fun _ _ _ e => (pure_reads e).1.symm) (fun _ _ _ e => (pure_reads e).1.symm)
  | n + 1 => by
    rw [listM, show n + 1 = 1 + n by omega]
    refine readsFrom_bind tr tr hr fun x x' hx => ?_
    simp only [id] at hx; subst hx
    have := readsFrom_bind_zero (g := fun xs => (pure (x :: xs) : Replies (List α)))
      (g' := fun xs => (pure (x :: xs) : Replies (List α))) (P := id) (readsBy_listM tr hr n)
      fun xs xs' h _ _ _ _ _ _ e e' => by
        obtain ⟨rfl, -⟩ := pure_reads e; obtain ⟨rfl, -⟩ := pure_reads e'; simp only [id] at h ⊢; rw [h]
    exact this

end readers

end Constructions.FlockTyped

namespace Constructions.FlockTyped
open Verity Rounds

section mapM
variable {A α β : Type}

/-- **A list's readers read in turn**: the values before l whole, and value l's P, are fixed by the messages of the
    readers before l and value l's k'. -/
theorem readsBy_mapM (g : A → Replies α) (k k' : A → Nat) (P : α → β) (tk : ∀ a, Takes (g a) (k a))
    (full : ∀ a, ReadsBy (g a) (k a) id) (part : ∀ a, ReadsBy (g a) (k' a) P) :
    ∀ (xs : List A) (l : Nat) (hl : l < xs.length), ReadsBy (xs.mapM g) (((xs.take l).map k).sum + k' xs[l])
      fun fs => (fs.take l, (fs[l]?).map P)
  | [], _, hl => by simp at hl
  | a :: xs, 0, _ => by
    rw [List.mapM_cons]
    refine readsFrom_bind_zero (Q := P) (by simpa using part a) fun x x' h ms ms' z z' rest rest' e e' => ?_
    obtain ⟨_, _, -, e₂⟩ := bind_reads e
    obtain ⟨_, _, -, e₂'⟩ := bind_reads e'
    obtain ⟨rfl, -⟩ := pure_reads e₂; obtain ⟨rfl, -⟩ := pure_reads e₂'
    simp [h]
  | a :: xs, l + 1, hl => by
    rw [List.mapM_cons]
    have ih := readsBy_mapM g k k' P tk full part xs l (by simpa using hl)
    rw [show (((a :: xs).take (l + 1)).map k).sum + k' ((a :: xs)[l + 1]'hl) =
      k a + ((((xs.take l).map k).sum + k' (xs[l]'(by simpa using hl)))) by simp; omega]
    refine readsFrom_bind (tk a) (tk a) (full a) fun x x' hx => ?_
    simp only [id] at hx; subst hx
    refine readsFrom_bind_zero (Q := fun fs => (fs.take l, (fs[l]?).map P)) ih fun ys ys' h ms ms' z z' rest rest'
        e e' => ?_
    obtain ⟨rfl, -⟩ := pure_reads e; obtain ⟨rfl, -⟩ := pure_reads e'
    simp only [Prod.mk.injEq] at h
    simp [h]

end mapM

end Constructions.FlockTyped

namespace Constructions.FlockTyped
open Verity Rounds

section opening
variable {E Digest : Type} (coin : Codec E) (numberBits : Nat) (digest : Codec Digest)
  (digestBits : Nat)
local notation "num" => Format.number coin numberBits

theorem takes_readFold (m l : Nat) :
    Takes (readFold coin numberBits digest digestBits m l : Replies (Fold Digest E)) (lanesAt m l + 3) := by
  have tl := takes_listM (takes_next (num).said) (lanesAt m l - 1)
  rw [Nat.mul_one] at tl
  have := lanesAt_pos m l
  unfold readFold
  rw [show lanesAt m l + 3 = (lanesAt m l - 1) + (1 + (1 + (1 + (1 + 0)))) by omega]
  refine takes_bind tl fun _ => takes_bind (takes_next _) fun ⟨_, _⟩ => takes_bind (takes_next _) fun _ =>
    takes_bind (takes_next _) fun _ => takes_bind (takes_next _) fun _ => takes_pure _

/-- A fold's rounds and samples are fixed by its messages before its batch's. -/
theorem readsBy_readFold (m l : Nat) :
    ReadsBy (readFold coin numberBits digest digestBits m l : Replies (Fold Digest E)) (lanesAt m l + 2)
      fun f => (f.rounds, f.samples) := by
  have tl := takes_listM (takes_next (num).said) (lanesAt m l - 1)
  rw [Nat.mul_one] at tl
  have := lanesAt_pos m l
  unfold readFold
  rw [show lanesAt m l + 2 = (lanesAt m l - 1) + (1 + (1 + (1 + 0))) by omega]
  refine readsFrom_bind tl tl (readsBy_listM (takes_next _) (readsBy_next _) _) fun h h' hh => ?_
  simp only [id] at hh; subst hh
  refine readsFrom_bind (takes_next _) (takes_next _) (readsBy_next _) fun p p' hp => ?_
  simp only [id] at hp; subst hp
  obtain ⟨tail, cap⟩ := p
  refine readsFrom_bind (takes_next _) (takes_next _) (readsBy_next _) fun s s' hs => ?_
  simp only [id] at hs; subst hs
  refine readsFrom_bind (takes_next _) (takes_next _) (readsBy_next _) fun t t' ht => ?_
  simp only [id] at ht; subst ht
  refine readsFrom_bind_zero (Q := fun _ => ()) (readsFrom_const () (fun _ _ _ _ => rfl) (fun _ _ _ _ => rfl))
    fun b b' _ _ _ _ _ _ _ e e' => ?_
  obtain ⟨rfl, -⟩ := pure_reads e; obtain ⟨rfl, -⟩ := pure_reads e'; rfl

theorem readsBy_readFold_all (m l : Nat) :
    ReadsBy (readFold coin numberBits digest digestBits m l : Replies (Fold Digest E)) (lanesAt m l + 3) id := by
  have tl := takes_listM (takes_next (num).said) (lanesAt m l - 1)
  rw [Nat.mul_one] at tl
  have := lanesAt_pos m l
  unfold readFold
  rw [show lanesAt m l + 3 = (lanesAt m l - 1) + (1 + (1 + (1 + (1 + 0)))) by omega]
  refine readsFrom_bind tl tl (readsBy_listM (takes_next _) (readsBy_next _) _) fun h h' hh => ?_
  simp only [id] at hh; subst hh
  refine readsFrom_bind (takes_next _) (takes_next _) (readsBy_next _) fun p p' hp => ?_
  simp only [id] at hp; subst hp
  obtain ⟨tail, cap⟩ := p
  refine readsFrom_bind (takes_next _) (takes_next _) (readsBy_next _) fun s s' hs => ?_
  simp only [id] at hs; subst hs
  refine readsFrom_bind (takes_next _) (takes_next _) (readsBy_next _) fun t t' ht => ?_
  simp only [id] at ht; subst ht
  refine readsFrom_bind (takes_next _) (takes_next _) (readsBy_next _) fun b b' hb => ?_
  simp only [id] at hb; subst hb
  exact readsFrom_const _ (fun _ _ _ e => (pure_reads e).1.symm) (fun _ _ _ e => (pure_reads e).1.symm)

/-- What the opening's messages before level l's queries say: the value, the first message, the levels below l, and
    level l's rounds and samples. -/
def openingHead (l : Nat) (r : OpeningResponse Digest E) :=
  (r.value, r.first, r.folds.take l, (r.folds[l]?).map fun f => (f.rounds, f.samples))

/-- The opening's messages before level l's queries: its value, its first message, the levels below l and level l's
    lanes and samples. -/
def headSends (m l : Nat) : Nat := 2 + (((List.range l).map fun i => lanesAt m i + 3).sum + (lanesAt m l + 2))

/-- **The opening's messages before level l's queries fix what they say** (`openingHead`). -/
theorem readsBy_readOpening (m l : Nat) (hl : l < levelsAt m - 1) :
    ReadsBy (readOpening coin numberBits digest digestBits m : Replies (OpeningResponse Digest E)) (headSends m l)
      (openingHead l) := by
  have folds := readsBy_mapM (readFold coin numberBits digest digestBits m) (fun i => lanesAt m i + 3)
    (fun i => lanesAt m i + 2) (fun f : Fold Digest E => (f.rounds, f.samples))
    (takes_readFold coin numberBits digest digestBits m) (readsBy_readFold_all coin numberBits digest digestBits m)
    (readsBy_readFold coin numberBits digest digestBits m) (List.range (levelsAt m - 1)) l (by simpa using hl)
  rw [List.take_range, Nat.min_eq_left hl.le, List.getElem_range] at folds
  unfold readOpening headSends
  rw [show 2 + (((List.range l).map fun i => lanesAt m i + 3).sum + (lanesAt m l + 2)) =
    1 + (1 + (((List.range l).map fun i => lanesAt m i + 3).sum + (lanesAt m l + 2))) by omega]
  refine readsFrom_bind (takes_next _) (takes_next _) (readsBy_next _) fun v v' hv => ?_
  simp only [id] at hv; subst hv
  refine readsFrom_bind (takes_next _) (takes_next _) (readsBy_next _) fun f f' hf => ?_
  simp only [id] at hf; subst hf
  refine readsFrom_bind_zero folds fun fs fs' h ms ms' z z' rest rest' e e' => ?_
  obtain ⟨_, _, -, e₂⟩ := bind_reads e
  obtain ⟨⟨_, _⟩, _, -, e₃⟩ := bind_reads e₂
  obtain ⟨rfl, -⟩ := pure_reads e₃
  obtain ⟨_, _, -, e₂'⟩ := bind_reads e'
  obtain ⟨⟨_, _⟩, _, -, e₃'⟩ := bind_reads e₂'
  obtain ⟨rfl, -⟩ := pure_reads e₃'
  simp only [Prod.mk.injEq] at h
  simp [openingHead, h]

end opening

end Constructions.FlockTyped

namespace Constructions.FlockTyped
open Verity Verity.Security Rounds Rounds.Execution Common

section moves
variable {E : Type} (coin : Codec E) (numberBits : Nat)

/-- The opening's moves before level l's queries: before its lanes, its lanes, and its close's message with the next
    cap and each sample's point, value and coin. -/
def queryBefore (m bits l : Nat) : List Move :=
  lanesBefore m bits l ++ (laneTurns m l bits ++ (foldTurns m l bits).take 7)

/-- **The move of repetition w's level-l queries**: its query coins are the draws there. -/
def queryMove (S : Constraints) (bits w l : Nat) : Nat :=
  repetitionMove S bits w + (frontTurns S bits).length + (queryBefore S.m bits l).length

theorem shape_query (m bits l : Nat) (hl : l < levelsAt m - 1) :
    ∃ Ys, openingTurns m bits = queryBefore m bits l ++ Ys := by
  obtain ⟨Ys, h⟩ := shape_lanes m bits (l + 1) (by omega)
  refine ⟨(foldTurns m l bits).drop 7 ++ Ys, ?_⟩
  rw [h, queryBefore, lanesBefore, lanesBefore, List.range_succ, List.flatMap_append]
  simp only [List.flatMap_cons, List.flatMap_nil, List.append_nil, List.append_assoc]
  rw [← List.append_assoc ((foldTurns m l bits).take 7), List.take_append_drop]

/-- The front's messages, as `readFront` reads them. -/
def frontSends (S : Constraints) : Nat := 3 + (S.m - 6) + (S.kLog - 6) + S.claims

theorem sendCount_front (S : Constraints) : sendCount (frontTurns S numberBits) = frontSends S := by
  simp only [frontTurns, sendCount_append, sendCount_rounds, List.cons_append, List.nil_append, sendCount_send,
    sendCount_draw, show sendCount [] = 0 from rfl, frontSends]
  omega

theorem sendCount_query (m l : Nat) : sendCount (queryBefore m numberBits l) = headSends m l := by
  have lane : ∀ i, sendCount (laneTurns m i numberBits) = lanesAt m i - 1 := fun i => by
    rw [laneTurns, sendCount_draw, sendCount_rounds]
  have fold : ∀ i, sendCount (foldTurns m i numberBits) = 4 := fun i => by
    simp [sendCount, foldTurns, closeTurns, Move.isDraw]
  have seven : sendCount ((foldTurns m l numberBits).take 7) = 3 := by
    simp [sendCount, foldTurns, closeTurns, Move.isDraw]
  have flat : sendCount ((List.range l).flatMap fun i => laneTurns m i numberBits ++ foldTurns m i numberBits) =
      ((List.range l).map fun i => lanesAt m i + 3).sum := by
    rw [sendCount_flatMap]
    congr 1
    refine List.map_congr_left fun i _ => ?_
    have := lanesAt_pos m i
    simp only [sendCount_append, lane, fold]; omega
  have := lanesAt_pos m l
  simp only [queryBefore, lanesBefore, sendCount_append, flat, lane, seven, List.cons_append, List.nil_append,
    sendCount_send, sendCount_draw, headSends]
  omega

/-- Every message before move T is one at a move before T. -/
theorem sends_before (ts : List Move) : ∀ T i, i < sendsIn ts T → ∃ T' < T, ts[T']? = some .send ∧ sendsIn ts T' = i
  | 0, i, h => by simp [sendsIn] at h
  | T + 1, i, h => by
    by_cases lt : i < sendsIn ts T
    · obtain ⟨T', hT', hs, he⟩ := sends_before ts T i lt
      exact ⟨T', by omega, hs, he⟩
    · rcases e : ts[T]? with _ | ⟨_ | _⟩
      · simp [sendsIn, List.take_add_one, e] at h lt; omega
      · refine ⟨T, by omega, e, ?_⟩
        simp [sendsIn, List.take_add_one, e, Move.isDraw] at h lt ⊢; omega
      · simp [sendsIn, List.take_add_one, e, Move.isDraw] at h lt; omega

/-- **The messages before move T are the same** where the moves' messages before T are. -/
theorem sends_take (ts : List Move) (chain chain' : List (Option Message)) (sends sends' : List Message) (T : Nat)
    (hs : ∀ T, ts[T]? = some .send → (chain[T]?).join = sends[sendsIn ts T]?)
    (hs' : ∀ T, ts[T]? = some .send → (chain'[T]?).join = sends'[sendsIn ts T]?) (same : chain.take T = chain'.take T) :
    sends.take (sendsIn ts T) = sends'.take (sendsIn ts T) := by
  refine List.ext_getElem? fun i => ?_
  rw [List.getElem?_take, List.getElem?_take]
  split_ifs with h
  · obtain ⟨T', hT', send, rfl⟩ := sends_before ts T i h
    rw [← hs T' send, ← hs' T' send]
    have := congrArg (·[T']?) same
    simp only [List.getElem?_take_of_lt hT'] at this
    rw [this]
  · rfl

theorem sendsIn_query (S : Constraints) (w : Fin 2) (l : Nat) (hl : l < levelsAt S.m - 1) :
    sendsIn (sessionTurns S numberBits) (queryMove S numberBits w l) =
      1 + w.val * sendsIn (repetitionTurns S numberBits) (repetitionTurns S numberBits).length + frontSends S +
        headSends S.m l := by
  obtain ⟨P, Q, eq, len, sends, -⟩ := session_front numberBits S w
  obtain ⟨P', R, eq', len', -⟩ := session_opening numberBits S w
  obtain ⟨Ys, shape⟩ := shape_query S.m numberBits l hl
  have hP : P = P' := (List.append_inj (eq.symm.trans eq') (len.trans len'.symm)).1
  subst hP
  have whole : sessionTurns S numberBits = (P ++ frontTurns S numberBits ++ queryBefore S.m numberBits l) ++ (Ys ++
      R) := by
    rw [eq', shape]; simp
  have hT : queryMove S numberBits w l = (P ++ frontTurns S numberBits ++ queryBefore S.m numberBits l).length := by
    simp only [queryMove, List.length_append, len]
  rw [hT, whole]
  unfold sendsIn at sends ⊢
  rw [List.take_left, List.countP_append, List.countP_append]
  rw [List.take_length] at sends
  rw [sends, show List.countP _ (frontTurns S numberBits) = sendCount (frontTurns S numberBits) from rfl,
    show List.countP _ (queryBefore S.m numberBits l) = sendCount (queryBefore S.m numberBits l) from rfl,
    sendCount_front, sendCount_query]

end moves

end Constructions.FlockTyped

namespace Constructions.FlockTyped
open Verity Verity.Security Rounds Rounds.Execution Common

section coins
variable {E : Type} [OfNat E 0] (coin : Codec E) (numberBits : Nat)

theorem drawCount_query (m l : Nat) :
    drawCount (queryBefore m numberBits l) = drawCount (lanesBefore m numberBits l) + lanesAt m l + 4 := by
  have lane : drawCount (laneTurns m l numberBits) = lanesAt m l := by
    simp only [laneTurns]
    rw [show (Move.draw (2 * numberBits) :: rounds (lanesAt m l - 1) (2 * numberBits)) =
      [Move.draw (2 * numberBits)] ++ rounds (lanesAt m l - 1) (2 * numberBits) from rfl, drawCount_append,
      drawCount_rounds]
    have := lanesAt_pos m l
    simp [drawCount, Move.isDraw]; omega
  have seven : drawCount ((foldTurns m l numberBits).take 7) = 4 := by
    simp [drawCount, foldTurns, closeTurns, Move.isDraw, List.countP_cons]
  rw [queryBefore, drawCount_append, drawCount_append, lane, seven]; omega

/-- **The coins before level l's queries**: two coins that agree on the link points, the repetitions' before, and on
    repetition w's front coins, its opening's point and batch, its levels below l and level l's lane and sample coins,
    agree before its level-l queries. Of the draws: repetition w's opening coins, and at w = 1 the first repetition's,
    have the schedule's lengths. -/
theorem query_coinsBefore (S : Constraints) (w : Fin 2) (l : Nat) (hl : l < lastIndex S.m) (c c' : SessionCoins E S)
    (pts : c.points = c'.points) (first : w = 1 → c.first = c'.first) (fit : w = 1 → c.first.opening.Fit S)
    (fitW : (c.rep w).opening.Fit S) (fitW' : (c'.rep w).opening.Fit S)
    (hz : (c.rep w).zerocheck = (c'.rep w).zerocheck) (hlc : (c.rep w).lincheck = (c'.rep w).lincheck)
    (hr : (c.rep w).ringSwitch = (c'.rep w).ringSwitch) (point : (c.rep w).opening.point = (c'.rep w).opening.point)
    (batch : (c.rep w).opening.batch = (c'.rep w).opening.batch)
    (folds : (c.rep w).opening.folds.take l = (c'.rep w).opening.folds.take l)
    (rounds : (foldCoinsAt (c.rep w).opening l).rounds = (foldCoinsAt (c'.rep w).opening l).rounds)
    (samples : (foldCoinsAt (c.rep w).opening l).samples = (foldCoinsAt (c'.rep w).opening l).samples) :
    coinsBefore coin numberBits c (queryMove S numberBits w l) =
      coinsBefore coin numberBits c' (queryMove S numberBits w l) := by
  have hl' : l < levelsAt S.m - 1 := by simpa [lastIndex, length_schedule] using hl
  obtain ⟨Ys, shape⟩ := shape_query S.m numberBits l hl'
  refine opening_coinsBefore coin numberBits S w _ Ys shape c c' pts first fit fitW fitW'
    (by simp only [frontDraws, hz, hlc, hr]) ?_
  have head : ∀ oc : OpeningCoins E, oc.Fit S → ∃ B, openingDraws coin numberBits oc =
      ([(Format.count (Format.number coin numberBits) oc.point.length).write oc.point,
        (Format.number coin numberBits).write oc.batch] ++ (oc.folds.take l).flatMap (foldDraws coin numberBits) ++
        ((foldCoinsAt oc l).rounds.map (Format.number coin numberBits).wide.write ++
          (foldCoinsAt oc l).samples.flatMap fun (z, β) => [(Format.count (Format.number coin numberBits)
              z.length).write z,
            (Format.number coin numberBits).write β])) ++ B ∧
        drawCount (queryBefore S.m numberBits l) = ([(Format.count (Format.number coin numberBits)
          oc.point.length).write oc.point, (Format.number coin numberBits).write oc.batch] ++
          (oc.folds.take l).flatMap (foldDraws coin numberBits) ++
          ((foldCoinsAt oc l).rounds.map (Format.number coin numberBits).wide.write ++
            (foldCoinsAt oc l).samples.flatMap fun (z, β) => [(Format.count (Format.number coin numberBits)
                z.length).write z,
              (Format.number coin numberBits).write β])).length := fun oc h => by
    have hc : l < oc.folds.length := by rw [h.2.1]; simpa [length_schedule] using hl'
    have hfc : foldCoinsAt oc l = oc.folds[l] := by
      simp [foldCoinsAt, List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hc]
    refine ⟨queryDraws coin numberBits (foldCoinsAt oc l).query ++ (oc.folds.drop (l + 1)).flatMap (foldDraws coin
        numberBits) ++
      (oc.rounds.map (Format.number coin numberBits).wide.write ++ queryDraws coin numberBits oc.query), ?_, ?_⟩
    · rw [openingDraws]
      conv_lhs => rw [← List.take_append_drop l oc.folds, List.drop_eq_getElem_cons hc]
      simp only [hfc, List.flatMap_append, List.flatMap_cons, foldDraws, tailDraws, List.append_assoc,
        List.cons_append, List.nil_append]
    · have each := (h.2.2.1 l hc)
      have folds := congrArg (List.take l) (folds_lengths S oc h)
      simp only [← List.map_take, List.take_range, Nat.min_eq_left hl'.le] at folds
      rw [drawCount_query, drawCount_lanesBefore, List.length_append, List.length_append, List.length_append,
        length_foldsDraws, folds, List.length_map, List.length_flatMap, hfc]
      simp only [List.get_eq_getElem] at each
      rw [each.1]
      have h2 := each.2.1
      obtain ⟨⟨z₁, β₁⟩, ⟨z₂, β₂⟩, hs⟩ : ∃ a b, oc.folds[l].samples = [a, b] := by
        match e : oc.folds[l].samples, h2 with
        | [a, b], _ => exact ⟨a, b, rfl⟩
      rw [hs]
      simp [lanesAt, schedule, List.getD_eq_getElem?_getD, show l < levelsAt S.m by omega]; omega
  obtain ⟨B₁, e₁, d₁⟩ := head _ fitW
  obtain ⟨B₂, e₂, -⟩ := head _ fitW'
  rw [e₁, e₂, d₁, point, batch, folds, rounds, samples, List.take_left, List.take_left]

end coins

end Constructions.FlockTyped

namespace Constructions.FlockTyped
open Verity Verity.Security Rounds Rounds.Execution Common

section response
variable {E Digest : Type} (coin : Codec E) (numberBits : Nat) (digest : Codec Digest)
  (digestBits : Nat)
local notation "num" => Format.number coin numberBits

theorem takes_readFront (S : Constraints) : Takes (readFront coin numberBits S) (frontSends S) := by
  have v := fun {α : Type} (f : Format α) n => takes_vectorM (takes_next f) n
  simp only [Nat.mul_one] at v
  unfold readFront
  rw [show frontSends S = 1 + ((S.m - 6) + (1 + ((S.kLog - 6) + (1 + (S.claims + 0))))) by simp [frontSends]; omega]
  exact takes_bind (takes_next _) fun ⟨_, _⟩ => takes_bind (v _ _) fun _ => takes_bind (takes_next _) fun ⟨_, _⟩ =>
    takes_bind (v _ _) fun _ => takes_bind (takes_next _) fun _ => takes_bind (v _ _) fun _ => takes_pure _

/-- **Where repetition w's opening is read**: past the cap, the repetitions before and its front. -/
theorem readSession_opening (S : Constraints) (sends : List Message) (m : SessionResponse Digest E E S)
    (h : (readSession coin numberBits digest digestBits S).all sends = some m)
    (len : sends.length = sendsIn (sessionTurns S numberBits) (sessionTurns S numberBits).length) (w : Fin 2) :
    ∃ rest, readOpening coin numberBits digest digestBits S.m
      (sends.drop (1 + w.val * sendsIn (repetitionTurns S numberBits) (repetitionTurns S numberBits).length +
        frontSends S)) = some ((m.rep w).opening, rest) := by
  obtain ⟨rest, e⟩ := readSession_rep coin numberBits digest digestBits S sends m h len w
  unfold readRepetition at e
  obtain ⟨⟨z, l, rs⟩, ms', e₁, h₁⟩ := bind_reads e
  dsimp only at h₁
  obtain ⟨op, ms'', e₂, h₂⟩ := bind_reads h₁
  obtain ⟨hr, rfl⟩ := pure_reads h₂
  obtain ⟨-, rfl⟩ := takes_readFront coin numberBits S _ _ _ e₁
  rw [List.drop_drop] at e₂
  exact ⟨_, by rw [← hr]; exact e₂⟩

end response

section run
variable {E Digest : Type} (coin : Codec E) (numberBits : Nat) (digest : Codec Digest)
  (digestBits : Nat) {Op : Nat → Type} {Blind : Type} {width : Nat} (D : CircuitDescription Op)
  (commit : Commitment Blind width) (constraints : DecidedStatement D commit → Constraints)
  (s : DecidedStatement D commit) (σ : Strategy)

/-- **Any prover's opening before level l's queries is fixed by the coins before them**: at two coins that agree before
    repetition w's level-l queries, the responses, where they read, have the same value, first message, levels below l
    and level-l rounds and samples. -/
theorem opening_head (w : Fin 2) (l : Nat) (hl : l < lastIndex (constraints s).m) (c c' : SessionCoins E
    (constraints s))
    (same : coinsBefore coin numberBits c (queryMove (constraints s) numberBits w l) =
      coinsBefore coin numberBits c' (queryMove (constraints s) numberBits w l))
    (m m' : SessionResponse Digest E E (constraints s))
    (hm : response coin numberBits digest digestBits D commit constraints s σ c = some m)
    (hm' : response coin numberBits digest digestBits D commit constraints s σ c' = some m') :
    openingHead l (m.rep w).opening = openingHead l (m'.rep w).opening := by
  have hl' : l < levelsAt (constraints s).m - 1 := by simpa [lastIndex, length_schedule] using hl
  obtain ⟨sends, hall, len, hs⟩ := response_reads coin numberBits digest digestBits D commit constraints s σ c m hm
  obtain ⟨sends', hall', len', hs'⟩ := response_reads coin numberBits digest digestBits D commit constraints s σ c'
      m' hm'
  have pre := sends_take _ _ _ sends sends' _ hs hs'
    (messages_of_coinsBefore coin numberBits (constraints s) σ c c' _ same)
  rw [sendsIn_query numberBits (constraints s) w l hl'] at pre
  obtain ⟨_, e⟩ := readSession_opening coin numberBits digest digestBits _ sends m hall len w
  obtain ⟨_, e'⟩ := readSession_opening coin numberBits digest digestBits _ sends' m' hall' len' w
  refine readsBy_readOpening coin numberBits digest digestBits _ l hl' _ _ _ _ _ _ ?_ e e'
  have := congrArg (List.drop (1 + w.val * sendsIn (repetitionTurns (constraints s) numberBits)
    (repetitionTurns (constraints s) numberBits).length + frontSends (constraints s))) pre
  rwa [List.drop_take, List.drop_take, Nat.add_sub_cancel_left] at this

end run

end Constructions.FlockTyped

namespace Constructions.FlockTyped
open Verity

section claim
variable {E : Type} [Field E] [Extension E] (packing : Packing E)
  {Digest : Type} (low : E → Nat)

/-- **The check's state before level l reads only** the batched claim, the value, the first message, the point, the
    batch, and each level below l's messages, coins and rows. Of the messages and coins: the schedule's many levels. -/
theorem carried_congr (S : Constraints) (b : Batched E E S) (r r' : OpeningResponse Digest E) (c c' : OpeningCoins E)
    (o o' : Openings Digest) (hr : r.folds.length = lastIndex S.m) (hr' : r'.folds.length = lastIndex S.m)
    (hc : c.folds.length = lastIndex S.m) (hc' : c'.folds.length = lastIndex S.m) (value : r.value = r'.value)
    (first : r.first = r'.first) (point : c.point = c'.point) (batch : c.batch = c'.batch) :
    ∀ l ≤ lastIndex S.m, (∀ k < l, foldMessagesAt r k = foldMessagesAt r' k) →
      (∀ k < l, foldCoinsAt c k = foldCoinsAt c' k) →
      (∀ k < l, (o.getD k ⟨[], [], []⟩).rows = (o'.getD k ⟨[], [], []⟩).rows) →
      carriedAt packing low S b r c o l = carriedAt packing low S b r' c' o' l
  | 0, _, _, _, _ => by simp only [carriedAt, List.take_zero, List.foldl_nil, value, first, point, batch]
  | k + 1, hk, msgs, coins, rows => by
    rw [carried_succ packing low S b r c o hr hc k (by omega), carried_succ packing low S b r' c' o' hr' hc' k (by
        omega),
      carried_congr S b r r' c c' o o' hr hr' hc hc' value first point batch k (by omega) (fun j hj => msgs j (by
          omega))
        (fun j hj => coins j (by omega)) (fun j hj => rows j (by omega)), msgs k (by omega), coins k (by omega)]
    simp only [level, query, rows k (by omega)]

/-- **The claim after level l's samples reads only** the check's state before level l and level l's lane and sample
    messages and coins. -/
theorem claimSampled_congr (S : Constraints) (b : Batched E E S) (r r' : OpeningResponse Digest E)
    (c c' : OpeningCoins E) (o o' : Openings Digest) (l : Nat) (hl : l < lastIndex S.m)
    (carried : carriedAt packing low S b r c o l = carriedAt packing low S b r' c' o' l)
    (rounds : (foldMessagesAt r l).rounds = (foldMessagesAt r' l).rounds)
    (samples : (foldMessagesAt r l).samples = (foldMessagesAt r' l).samples)
    (crounds : (foldCoinsAt c l).rounds = (foldCoinsAt c' l).rounds)
    (csamples : (foldCoinsAt c l).samples = (foldCoinsAt c' l).samples) :
    claimSampled packing low S b r c o l = claimSampled packing low S b r' c' o' l := by
  simp only [claimSampled, claimLanes, laneMessages, laneCoins, hl, ↓reduceIte, carried, rounds, samples, crounds,
    csamples]

end claim

end Constructions.FlockTyped

namespace Constructions.FlockTyped
open Verity Verity.Security Rounds Rounds.Execution Common

theorem sum_range_le (g a : Nat → Nat) (h : ∀ i, a i ≤ g i) :
    ∀ j l, j ≤ l → ((List.range j).map g).sum + a j ≤ ((List.range l).map g).sum + a l
  | j, 0, hj => by obtain rfl : j = 0 := by omega
                   exact le_rfl
  | j, l + 1, hj => by
    rcases Nat.eq_or_lt_of_le hj with rfl | lt
    · exact le_rfl
    · have := sum_range_le g a h j l (by omega)
      have := h l
      simp only [List.range_succ, List.map_append, List.sum_append, List.map_cons, List.map_nil, List.sum_cons,
        List.sum_nil]
      omega

/-- Level j's close, at most l, comes before level l's queries. -/
theorem closeMove_le (S : Constraints) (bits w j l : Nat) (hj : j ≤ l) :
    closeMove S bits w j ≤ queryMove S bits w l := by
  have := sum_range_le (fun i => (laneTurns S.m i bits ++ foldTurns S.m i bits).length)
    (fun i => (laneTurns S.m i bits).length) (fun i => by simp) j l hj
  simp only [closeMove, closeInOpening, queryMove, queryBefore, lanesBefore, List.length_append, List.length_flatMap,
    List.length_cons, List.length_nil, List.length_take] at this ⊢
  omega

section order
variable {F : Type} [Field F] [Extension F] (lagrange : F → Fin 64 → F) (skip : SkipDomain F)
  (pinned : Fin 7 → F) (packing : Packing F) (ω : ℕ → F) {Digest : Type} [DecidableEq Digest]
  (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest) (saltBits : ℕ) (low : F → ℕ)
  (coin : Codec F) (numberBits : Nat) (digest : Codec Digest) (digestBits : Nat) {Op : Nat → Type} {Blind : Type}
  {width : Nat} (D : CircuitDescription Op) (commit : Commitment Blind width)
  (constraints : DecidedStatement D commit → Constraints) (s : DecidedStatement D commit) (σ : Strategy)

omit [Extension F] in
theorem foldCoinsAt_set_ne {S : Constraints} (l k : ℕ) (rc : RepetitionCoins F S) (q : QueryCoins F) (hk : k ≠ l) :
    foldCoinsAt (setQuery l rc q).opening k = foldCoinsAt rc.opening k := by
  simp [setQuery, foldCoinsAt, List.getD_eq_getElem?_getD, List.getElem?_set_ne (Ne.symm hk)]

/-- **QueryOrder at any prover's run of the conversation** (`QueryOrder`), with the words above level 0 functions of
    the coins drawn before their level's cap is sent. Checks on the parameters: 22 ≤ m ≤ 35. Of the draws: at w = 1 the
    first repetition's opening coins, and repetition w's at each query block, have the schedule's lengths. -/
theorem query_order (h1 : 22 ≤ (constraints s).m) (h2 : (constraints s).m ≤ 35) (elements : List F) (l : ℕ)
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
  have below : ∀ k < l, foldCoinsAt (c.rep w).opening k = foldCoinsAt (c₁.rep w).opening k := fun k hk => by
    rw [rep, rep₁, foldCoinsAt_set_ne l k _ _ (by omega), foldCoinsAt_set_ne l k _ _ (by omega)]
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
  have same := query_coinsBefore coin numberBits (constraints s) w l hl c c₁ pts first fit fitW fitW₁ hz hlc hrs
      point batch take
    crounds csamples
  have bef : ∀ j ≤ l, coinsBefore coin numberBits c (closeMove (constraints s) numberBits w j) =
      coinsBefore coin numberBits c₁ (closeMove (constraints s) numberBits w j) := fun j hj => by
    rw [coinsBefore_mono coin numberBits c (closeMove_le (constraints s) numberBits w j l hj),
      coinsBefore_mono coin numberBits c₁ (closeMove_le (constraints s) numberBits w j l hj), same]
  have head := opening_head coin numberBits digest digestBits D commit constraints s σ w l hl c c₁ same m m₁ hm hm₁
  simp only [openingHead, Prod.mk.injEq] at head
  obtain ⟨hv, hf, htake, hat⟩ := head
  obtain ⟨fz, flc, frs⟩ := front_fixed coin numberBits digest digestBits D commit constraints s σ w c c₁ pts first fit
    hz hlc hrs m m₁ hm hm₁
  have hb := front_congr lagrange skip pinned packing links (m.rep w) (m₁.rep w) (c.rep w) (c₁.rep w) fz flc frs hz hlc
    hrs
  have hW := weight_fixed coin numberBits digest digestBits D commit constraints s σ lagrange skip pinned packing ω low
    w l c c₁ links pts first fit hz hlc hrs point batch take m m₁ hm hm₁
  have hr := bit_folds packing ω low node leaf saltBits (constraints s) _ _ _ _ _ bit
  have hr₁ := bit_folds packing ω low node leaf saltBits (constraints s) _ _ _ _ _ bit₁
  have msgs : ∀ k < l, foldMessagesAt (m.rep w).opening k = foldMessagesAt (m₁.rep w).opening k := fun k hk => by
    have := congrArg (·[k]?) htake
    simp only [List.getElem?_take_of_lt hk] at this
    simp [foldMessagesAt, List.getD_eq_getElem?_getD, this]
  have atl : foldMessagesAt (m.rep w).opening l = (m.rep w).opening.folds[l]'(by omega) := by
    simp only [foldMessagesAt, List.getD_eq_getElem?_getD]
    rw [List.getElem?_eq_getElem (by omega)]; rfl
  have atl₁ : foldMessagesAt (m₁.rep w).opening l = (m₁.rep w).opening.folds[l]'(by omega) := by
    simp only [foldMessagesAt, List.getD_eq_getElem?_getD]
    rw [List.getElem?_eq_getElem (by omega)]; rfl
  rw [List.getElem?_eq_getElem (show l < _ by omega), List.getElem?_eq_getElem (show l < _ by omega)] at hat
  simp only [Option.map_some, Option.some.injEq, Prod.mk.injEq] at hat
  have word : ∀ k ≤ l, wordAt w₀ (fun l => words l (coinsBefore coin numberBits c (closeMove (constraints s)
      numberBits w (l - 1)))) k =
      wordAt w₀ (fun l => words l (coinsBefore coin numberBits c₁ (closeMove (constraints s) numberBits w (l -
          1)))) k :=
    fun k hk => by
      unfold wordAt
      split
      · rfl
      · dsimp only; rw [bef (k - 1) (by omega)]
  have rowsEq : ∀ k < l, (o.getD k ⟨[], [], []⟩).rows = (o₁.getD k ⟨[], [], []⟩).rows := fun k hk => by
    obtain ⟨e, -⟩ := rows_words packing ω low node leaf saltBits (constraints s) _ _ _ _ o h1 h2 fitW.2.1 w₀ _ bit
        rows k (by omega)
    obtain ⟨e₁, -⟩ := rows_words packing ω low node leaf saltBits (constraints s) _ _ _ _ o₁ h1 h2 fitW₁.2.1 w₀ _
        bit₁ rows₁ k
      (by omega)
    rw [e, e₁]
    simp only [levelQuery, show k < lastIndex (constraints s).m by omega, ↓reduceIte, below k hk, word k hk.le]
  have hcar := carried_congr packing low (constraints s) (front lagrange skip pinned packing (constraints s) links
      (m₁.rep w) (c₁.rep w)).1
    (m.rep w).opening (m₁.rep w).opening (c.rep w).opening (c₁.rep w).opening o o₁ hr hr₁ fitW.2.1 fitW₁.2.1 hv hf
    point batch l hl.le msgs below rowsEq
  refine ⟨?_, hW, word l le_rfl, by dsimp only; rw [Nat.add_sub_cancel, bef l le_rfl]⟩
  show claimSampled packing low (constraints s) (front lagrange skip pinned packing (constraints s) links (m.rep w)
      (c.rep w)).1 _ _ _ l = _
  rw [hb]
  exact claimSampled_congr packing low (constraints s) _ _ _ _ _ _ _ l hl hcar (by rw [atl, atl₁, hat.1]) (by rw
      [atl, atl₁, hat.2])
    crounds csamples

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
        constraints s σ h1 h2 elements l hl w c₀ fit₀ w₀ words p fun r hr => fit _ ((split l hl).mem_iff.mpr
          (List.mem_map.mpr ⟨(p, r), by unfold Transfer.pairs; simpa [hp] using hr, rfl⟩))

end conversation

end Constructions.FlockTyped
