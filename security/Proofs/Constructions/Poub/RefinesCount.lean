import Proofs.Constructions.Poub.RefinesProver
import Proofs.Constructions.Poub.RefinesSampler

/-!
# PoUB: the count over the attester's coins, for any deployed prover

`deployed_point`: over every value of the attester's coins (six 64-byte challenges and six closes of 32,832 bytes), the
runs of any one deployed prover that the deployed check accepts, while more than 2.71% of the session's receipts are
unanswered, are at most `2^-40` of all. A receipt is unanswered where at no value of its window's closing coins does the
attester's session accept the prover's openings of a sample that holds it (`Answered`).

`relayed_point`: the same for evidence the prover relays, but where the close is broken: a forged signature, or a returned
SHA-512 collision (`CloseBreak`).

The coins here are uniform and independent. The deployed device expands them from one secret by SHA-512 in counter mode
(`P2RunSpec.streamBase`, `P2RunSpec.coinAt`), so its own runs are these up to how far that stream is from uniform, which
is stated nowhere in this package.
-/

set_option autoImplicit false

namespace Verity.Constructions.Poub.Library

open _root_.Poub _root_.Poub.P2 _root_.Poub.Session Properties.Poub
open _root_.Constructions
open Flock (V)

attribute [local irreducible] closingWords PoUB.words PoUB.verdict PoUB.transcript PoUB.logAt

variable {c : P2Protocol.Commitment} {n : ℕ} {P : Prover} {κ : Coins}

/-- The receipts of window `t` of a session: those of the roots it holds. -/
def received (s : State) (t : ℕ) : ℕ := (lengths s t).toList.sum

/-- The coins `κ` with window `t`'s close `w`. -/
def Coins.reclose (κ : Coins) (t : ℕ) (w : ByteArray) : Coins := { κ with close := fun u => if u = t then w else κ.close u }

/-- **Receipt `u` of window `t` is answered**: at some value of the window's closing coins, the rest as they are, the
attester's session accepts the prover's openings of a sample that holds the receipt. -/
def Answered (c : P2Protocol.Commitment) (n : ℕ) (P : Prover) (κ : Coins) (t u : ℕ) : Prop :=
  ∃ w : ByteArray, w.size = COIN ∧ ∃ y, drive c.held n P (κ.reclose t w) (toOpenings t) = .ok y ∧
    y.state.windows[t]!.verdict = some .accept ∧
    ∃ ds, y.state.windows[t]!.drawn = some ds ∧ Poub.place (lengths y.state t) u ∈ ds

/-- The unanswered receipts of window `t`. -/
noncomputable def unanswered (c : P2Protocol.Commitment) (n : ℕ) (P : Prover) (κ : Coins) (s : State) (t : ℕ) : ℕ :=
  Verity.hits (List.range (received s t)) fun u => ¬ Answered c n P κ t u

/-- More than `a / b` of the session's receipts are unanswered. -/
def ManyWrong (c : P2Protocol.Commitment) (n : ℕ) (P : Prover) (κ : Coins) (s : State) (a b : ℕ) : Prop :=
  a * ((List.range 6).map (received s)).sum < b * ((List.range 6).map (unanswered c n P κ s)).sum

/-! ## A session the interaction reaches, as a replay -/

theorem replay_of_fold {p : P2Protocol.Params} {e : P2Protocol.Evidence} {x : Session.Params} {s : State}
    (hr : P2Session.requestOf c.held P2Session.SESSION p.request = .ok x)
    (hf : (e.log.toList.map (·.op)).foldlM (P2Protocol.step c.held)
      (P2Session.init c.held x (Array.replicate (2 * x.windows) ByteArray.empty) p.notBeforeNs) = .ok s) :
    P2Protocol.replay p c e = .ok s := by
  have key : ∀ (f : ℕ → State → Except String (ForInStep State)),
      (∀ k x s', P2Protocol.step c.held x e.log[k]!.op = .ok s' → f k x = .ok (.yield s')) →
      ∀ (m i : ℕ) (s0 : State), i + m = e.log.size →
        ((e.log.toList.map (·.op)).drop i).foldlM (P2Protocol.step c.held) s0 = .ok s →
        forIn (List.range' i m) s0 f = .ok s := by
    intro f hok m
    induction m with
    | zero =>
      intro i s0 hi hf
      rw [List.drop_eq_nil_of_le (by simp; omega)] at hf
      cases hf; rfl
    | succ m ih =>
      intro i s0 hi hf
      rw [List.drop_eq_getElem_cons (by simp; omega), List.foldlM_cons] at hf
      have e1 : (e.log.toList.map (·.op))[i]'(by simp; omega) = e.log[i]!.op := by
        rw [getElem!_pos _ i (by omega)]; simp
      rw [e1] at hf
      rw [List.range'_succ, List.forIn_cons]
      cases hs : P2Protocol.step c.held s0 e.log[i]!.op with
      | error w => rw [hs] at hf; cases hf
      | ok s1 =>
        rw [hs] at hf
        rw [hok i s0 s1 hs]
        exact ih (i + 1) s1 (by omega) hf
  unfold P2Protocol.replay
  rw [hr]
  simp only [bind, Except.bind, pure, Except.pure, Std.Legacy.Range.forIn_eq_forIn_range']
  rw [key _ (fun k x s' hs => by rw [hs]) _ 0 _ (by simp [Std.Legacy.Range.size]) hf]

/-- The log of an interaction, as evidence no one signed. -/
def unsigned (x : At) : P2Protocol.Evidence := ⟨(x.log.map fun op => ⟨.empty, op⟩).toArray, ⟨.empty, 0, .empty, .empty⟩⟩

theorem unsigned_logged {x : At} {op : P2Protocol.Op} (h : Logged (unsigned x) op) : op ∈ x.log := by
  obtain ⟨l, hl, rfl⟩ := h
  simp only [unsigned, List.mem_toArray, List.mem_map] at hl
  obtain ⟨op, hop, rfl⟩ := hl
  exact hop

theorem replay_drive {p : P2Protocol.Params} {q : Session.Params}
    (hr : P2Session.requestOf c.held P2Session.SESSION p.request = .ok q) {ks : List P2RunSpec.Kind} {y : At}
    (h : drive c.held p.notBeforeNs P κ ks = .ok y) : P2Protocol.replay p c (unsigned y) = .ok y.state := by
  obtain rfl := requestOf_ok hr
  obtain ⟨l, hl, hs, -, -⟩ := fold_trace _ _ _ h
  rw [init_log, List.nil_append] at hl
  refine replay_of_fold hr ?_
  have : (unsigned y).log.toList.map (·.op) = l := by simp [unsigned, hl, Function.comp_def]
  rw [this]
  exact hs

theorem lengths_replicate (t k : ℕ) : PoUB.lengths (session c) t k = List.replicate k c.held.plan.length := by
  simp [PoUB.lengths, session]

theorem received_eq {p : P2Protocol.Params} {e : P2Protocol.Evidence} {s : State} (hc : Canonical c.held)
    (h : P2Protocol.replay p c e = .ok s) {t : ℕ} (ht : t < s.windows.size) :
    received s t = PoUB.size (session c) t s.windows[t]!.roots.size := by
  unfold received PoUB.size
  rw [lengths_eq hc h ht, lengths_replicate]

theorem lt_of_drawn {s : State} {t : ℕ} {ds : Array (ℕ × ℕ)} (h : s.windows[t]!.drawn = some ds) : t < s.windows.size := by
  by_contra hn
  rw [getElem!_neg s.windows t hn] at h
  cases h

/-! ## Shown in the library is answered in the deployed session -/

section

variable {width : ℕ} {extra : ℕ → ByteArray}

/-- The library's scheme, session and prover at a deployed prover. -/
noncomputable abbrev schemeOf (c : P2Protocol.Commitment) (width : ℕ) : PoUB.Scheme := scheme c.held.reg c.held.plan width
noncomputable abbrev strategyOf (c : P2Protocol.Commitment) (n : ℕ) (P : Prover) (extra : ℕ → ByteArray) (width : ℕ) :
    Rounds.Execution.Strategy := playing (schemeOf c width) (induce c.held n P extra)

theorem coins_set {v : List ℕ} {t w : ℕ} (ht : 2 * t + 2 < v.length) :
    coinsOfWords extra (PoUB.coinsOf (v.set (2 * t + 2) w)) = (coinsOfWords extra (PoUB.coinsOf v)).reclose t (coinOf w) := by
  unfold coinsOfWords Coins.reclose
  congr 1
  · funext u
    rw [PoUB.coinsOf_set_ne v w (by unfold PoUB.coinNo PoUB.challengeIx; omega)]
  · funext u
    dsimp only
    split
    · rename_i e
      subst e
      simp [PoUB.coinsOf, List.getD_eq_getElem?_getD, ht]
    · rw [PoUB.coinsOf_set_ne v w (by omega)]

theorem opened_nil {S : PoUB.Scheme} {D : PoUB.Params} {at_ : ℕ → Option PoUB.Receipt} :
    ∀ {us : List ℕ}, PoUB.opened S D at_ us [] = true → us = []
  | [], _ => rfl
  | _ :: _, h => by simp [PoUB.opened] at h

/-- **A receipt the induced prover shows is one the deployed prover answers.** -/
theorem answered_of_shown {b : ByteArray} {p : P2Protocol.Params} {q : Session.Params}
    (decoded : P2Protocol.decodeCommitment b = .ok c)
    (hr : P2Session.requestOf c.held P2Session.SESSION p.request = .ok q) (hw : 0 < width) {v : List ℕ} {t u : ℕ}
    (lt : t < 6) (hv : 2 * t + 2 < v.length)
    (fits : ∀ w ∈ closingWords, Fits c.held p.notBeforeNs P extra width (PoUB.coinsOf (v.set (2 * t + 2) w)))
    (h : PoUB.Shown (schemeOf c width) (session c) (strategyOf c p.notBeforeNs P extra width) closingWords v t u) :
    Answered c p.notBeforeNs P (coinsOfWords extra (PoUB.coinsOf v)) t u := by
  have hc := canonical_of_decoded decoded
  obtain ⟨w, mw, ok, mem⟩ := h
  unfold PoUB.windowOf at ok mem
  unfold PoUB.sampled at mem
  refine ⟨coinOf w, coinOf_size w, ?_⟩
  rw [← coins_set hv]
  have tl := tells (c := c) (n := p.notBeforeNs) (P := P) (extra := extra) hw (fits w mw)
  have at_ : PoUB.coinsOf (v.set (2 * t + 2) w) (2 * t + 2) = w := by
    simp [PoUB.coinsOf, List.getD_eq_getElem?_getD, hv]
  generalize PoUB.coinsOf (v.set (2 * t + 2) w) = ω at ok mem tl at_ ⊢
  have wd := fun i (lt : i < 26) => words_program tl (i := i) lt
  have hopen : PoUB.opened (schemeOf c width) (session c) _ _ _ = true := (Bool.and_eq_true _ _ ▸ ok : _ ∧ _).2
  have all : ∀ j ≤ PoUB.openingsIx t, (table c.held p.notBeforeNs P extra ω j).isSome := by
    by_contra hn
    have e := wd (PoUB.openingsIx t) (by unfold PoUB.openingsIx; omega)
    rw [ite_eq_right hn] at e
    dsimp only [PoUB.window] at hopen
    rw [e] at hopen
    dsimp only [PoUB.window] at mem
    rw [opened_nil hopen] at mem
    cases mem
  have eo := all (PoUB.openingsIx t) le_rfl
  rw [table_openings] at eo
  unfold openingsAt at eo
  split at eo
  rotate_left
  · cases eo
  rename_i y hy
  split at eo
  rotate_left
  · cases eo
  rename_i hacc
  refine ⟨y, hy, hacc, ?_⟩
  have rep := replay_drive hr hy
  have good := replay_good rep
  obtain ⟨ds, os, hd, h0, -, -⟩ := good.accepted t hacc
  obtain ⟨-, -, coin, ⟨now, hrel⟩, hdraw⟩ := good.sampled t ds hd
  have hcoin : coin = coinOf w := by
    rw [drive_released hy (unsigned_logged hrel)]
    simp only [coinsOfWords, at_]
  subst hcoin
  obtain ⟨us, read, hus, rfl⟩ := sample_draw hdraw h0
  refine ⟨_, hd, Array.mem_map.2 ⟨u, ?_, rfl⟩⟩
  obtain ⟨y₀, hy₀, hroots⟩ := roots_kept' lt hy
  have er : (PoUB.window (session c) (PoUB.words (schemeOf c width) (session c)
      (strategyOf c p.notBeforeNs P extra width) ω) t).roots.length = y.state.windows[t]!.roots.size := by
    have e := wd (PoUB.rootsIx t) (by unfold PoUB.rootsIx; omega)
    rw [ite_eq_left fun j le => all j (by unfold PoUB.rootsIx at le; unfold PoUB.openingsIx; omega), table_roots lt] at e
    unfold rootsAt at e
    rw [hy₀] at e
    have := congrArg List.length e
    simpa [PoUB.window, hroots] using this
  have ec : (PoUB.window (session c) (PoUB.words (schemeOf c width) (session c)
      (strategyOf c p.notBeforeNs P extra width) ω) t).coin = w := by
    have e := wd (PoUB.closingIx t) (by unfold PoUB.closingIx; omega)
    rw [ite_eq_left fun j le => all j (by unfold PoUB.closingIx at le; unfold PoUB.openingsIx; omega),
      table_coin (by unfold PoUB.closingIx; omega),
      show PoUB.coinNo (PoUB.closingIx t) = 2 * t + 2 by unfold PoUB.coinNo PoUB.closingIx; omega, at_] at e
    exact congrArg (fun l : List ℕ => l.headD 0) e
  have mem : u ∈ (schemeOf c width).sample _ (PoUB.size (session c) t _) (session c).samples := mem
  have hsum := received_eq hc rep (lt_of_drawn hd)
  unfold received at hsum
  erw [er, ec, ← hsum, scheme_sample, session_samples, draws_ok hus] at mem
  exact Array.mem_toList_iff.1 mem

/-- **An accepted deployed run is an accepted library run**, of the same windows' sizes, with every receipt the deployed
prover leaves unanswered wrong. -/
theorem wrong_of_deployed {b : ByteArray} {p : P2Protocol.Params} (decoded : P2Protocol.decodeCommitment b = .ok c)
    (hw : 0 < width) {v : List ℕ} {Cs : List (List ℕ)} (hv : v.length = 13)
    (closing : ∀ t < 6, Cs.getD (2 * t + 2) [] = closingWords) (co : Coined (PoUB.coinsOf v))
    (fits : Fits c.held p.notBeforeNs P extra width (PoUB.coinsOf v))
    (fits' : ∀ t < 6, ∀ w ∈ closingWords, Fits c.held p.notBeforeNs P extra width (PoUB.coinsOf (v.set (2 * t + 2) w)))
    {x : At} (ok : Accepts p c P (coinsOfWords extra (PoUB.coinsOf v)) x) :
    PoUB.verdict (schemeOf c width) (session c) (strategyOf c p.notBeforeNs P extra width) (PoUB.coinsOf v) = some [true] ∧
      ∀ t < 6, PoUB.receiptsOf (schemeOf c width) (session c) (strategyOf c p.notBeforeNs P extra width) v t =
          received x.state t ∧
        unanswered c p.notBeforeNs P (coinsOfWords extra (PoUB.coinsOf v)) x.state t ≤
          PoUB.wrong (schemeOf c width) (session c) (strategyOf c p.notBeforeNs P extra width) Cs v t := by
  refine ⟨bridge decoded hw fits co ok, fun t lt => ?_⟩
  have hc := canonical_of_decoded decoded
  obtain ⟨all, -⟩ := accepts_table decoded co ok width
  obtain ⟨hd, e, out, prof, hk, hver⟩ := ok
  obtain ⟨s, -, -, hs, -, h6, -, -⟩ := relation_of_accept hver
  obtain rfl := replay_kept hd hk hs
  obtain ⟨q, hr, -⟩ := InGraph.replay_fold hs
  have tl := tells (c := c) (n := p.notBeforeNs) (P := P) (extra := extra) hw fits
  have rec_ : PoUB.receiptsOf (schemeOf c width) (session c) (strategyOf c p.notBeforeNs P extra width) v t =
      received x.state t := by
    rw [received_eq hc hs (by omega)]
    unfold PoUB.receiptsOf
    congr 1
    have e := words_program tl (i := PoUB.rootsIx t) (by unfold PoUB.rootsIx; show _ < 4 * 6 + 2; omega)
    rw [ite_eq_left fun j le => all j (by unfold PoUB.rootsIx at le; omega), table_roots lt] at e
    obtain ⟨y, hy, hroots⟩ := roots_kept lt hd
    unfold rootsAt at e
    rw [hy] at e
    have := congrArg List.length e
    simpa [PoUB.windowOf, PoUB.window, hroots] using this
  refine ⟨rec_, ?_⟩
  unfold unanswered PoUB.wrong
  rw [rec_, closing t lt]
  exact Verity.hits.mono _ fun u hu hs => hu (answered_of_shown decoded hr hw lt (by omega) (fits' t lt) hs)

end

/-! ## Every coin string -/

theorem mem_vectors_iff : ∀ (Cs : List (List ℕ)) (v : List ℕ), v ∈ Common.vectors Cs ↔
    v.length = Cs.length ∧ ∀ j < Cs.length, v.getD j 0 ∈ Cs.getD j []
  | [], v => by simp [Common.vectors]
  | C :: Cs, v => by
    constructor
    · intro m
      obtain ⟨c, hc, m⟩ := List.mem_flatMap.1 m
      obtain ⟨w, hw, rfl⟩ := List.mem_map.1 m
      obtain ⟨h1, h2⟩ := (mem_vectors_iff Cs w).1 hw
      refine ⟨by simp [h1], fun j lt => ?_⟩
      cases j with
      | zero => simpa using hc
      | succ j => simpa using h2 j (by simpa using lt)
    · rintro ⟨h1, h2⟩
      cases v with
      | nil => simp at h1
      | cons a v =>
        refine Common.mem_vectors_cons.mpr ⟨by simpa using h2 0 (by simp), (mem_vectors_iff Cs v).2 ⟨by simpa using h1, fun j lt => ?_⟩⟩
        simpa using h2 (j + 1) (by simpa using lt)

theorem vectors_length : ∀ Cs : List (List ℕ), (Common.vectors Cs).length = (Cs.map List.length).prod
  | [] => rfl
  | C :: Cs => by
    simp only [Common.vectors, List.length_flatMap, List.length_map, vectors_length Cs, List.map_cons, List.prod_cons,
      List.map_const', List.sum_replicate, smul_eq_mul]

/-- **Some width fits every run of a finite family of coins.** -/
theorem fits_some (held : P2Session.Held) (n : ℕ) (P : Prover) (extra : ℕ → ByteArray) (L : List (ℕ → ℕ))
    (closing : ∀ ω ∈ L, ∀ t < 6, ω (2 * t + 2) < 256 ^ COIN) : ∃ width, 0 < width ∧ ∀ ω ∈ L, Fits held n P extra width ω := by
  have one : ∀ ω : ℕ → ℕ, ∃ N, ∀ i < 26, ∀ ws, table held n P extra ω i = some ws → ∀ x ∈ ws, x ≤ N := by
    intro ω
    refine ⟨((List.range 26).map fun i => ((table held n P extra ω i).getD []).sum).sum, fun i lt ws he x hx => ?_⟩
    refine (List.single_le_sum (by simp) x hx).trans ?_
    refine List.single_le_sum (by simp) _ (List.mem_map.2 ⟨i, List.mem_range.2 lt, ?_⟩)
    rw [he]; rfl
  choose N hN using one
  refine ⟨(L.map N).sum + 1, by omega, fun ω m i lt ws he x hx => ?_⟩
  split
  · rename_i h3
    rw [table_coin (by omega)] at he
    cases he
    rw [List.mem_singleton.1 hx, pow_mul, show PoUB.coinNo i = 2 * (i / 4) + 2 by unfold PoUB.coinNo; omega]
    exact closing ω m (i / 4) (by omega)
  · refine lt_of_le_of_lt (hN ω i lt ws he x hx) ?_
    have h1 : N ω ≤ (L.map N).sum := List.single_le_sum (by simp) _ (List.mem_map_of_mem m)
    exact lt_of_le_of_lt h1 ((Nat.lt_succ_self _).trans Nat.lt_two_pow_self)

/-- A 32-byte challenge as the library's word. -/
@[irreducible] noncomputable def challengeWord (x : Fin 32 → Fin 256) : ℕ := code (Properties.Spot.bytesOf x)

theorem uncode_challengeWord (x : Fin 32 → Fin 256) : uncode (challengeWord x) = Properties.Spot.bytesOf x := by
  unfold challengeWord; exact uncode_code _

/-- A close's bytes as the library's word. -/
@[irreducible] def closeWord (x : Fin COIN → Fin 256) : ℕ := (finFunctionFinEquiv x).val

theorem closeWord_lt (x : Fin COIN → Fin 256) : closeWord x < 256 ^ COIN := by unfold closeWord; exact (finFunctionFinEquiv x).isLt

theorem coinOf_closeWord (x : Fin COIN → Fin 256) : coinOf (closeWord x) = Properties.Spot.bytesOf x := by
  unfold closeWord; exact coinOf_equiv x

theorem closeWord_inj {x y : Fin COIN → Fin 256} (h : closeWord x = closeWord y) : x = y := by
  unfold closeWord at h; exact finFunctionFinEquiv.injective (Fin.ext h)

theorem closeWord_mem (x : Fin COIN → Fin 256) : closeWord x ∈ closingWords := by
  unfold closingWords
  rw [List.mem_range, pow_mul]
  exact lt_of_lt_of_eq (closeWord_lt x) (by norm_num)

/-- The number of 32-byte strings. Irreducible, so no check counts them one by one. -/
irreducible_def CHALLENGES : ℕ := 256 ^ 32

/-- Every challenge word. -/
noncomputable def challengeWords : List ℕ :=
  (List.range CHALLENGES).map fun n => if h : n < 256 ^ 32 then challengeWord (finFunctionFinEquiv.symm ⟨n, h⟩) else 0

theorem mem_challengeWords (x : Fin 32 → Fin 256) : challengeWord x ∈ challengeWords := by
  have lt : (finFunctionFinEquiv x).val < CHALLENGES := by rw [CHALLENGES_def]; exact (finFunctionFinEquiv x).isLt
  refine List.mem_map.2 ⟨finFunctionFinEquiv x, List.mem_range.2 lt, ?_⟩
  rw [dite_eq_left (finFunctionFinEquiv x).isLt, Fin.eta, Equiv.symm_apply_apply]

theorem challengeWords_length : challengeWords.length = 256 ^ 32 := by
  rw [challengeWords, List.length_map, List.length_range, CHALLENGES_def]

theorem of_mem_challengeWords {a : ℕ} (h : a ∈ challengeWords) : ∃ x, a = challengeWord x := by
  obtain ⟨n, hn, rfl⟩ := List.mem_map.1 h
  have hn : n < 256 ^ 32 := by have := List.mem_range.1 hn; rwa [CHALLENGES_def] at this
  exact ⟨_, dite_eq_left hn⟩

/-- The library's coins, in order: a challenge first, then each window's next challenge and its close. The challenge after
the last window is read by nothing, so it is one word. -/
noncomputable def coinLists : List (List ℕ) :=
  [challengeWords, challengeWords, closingWords, challengeWords, closingWords, challengeWords, closingWords,
    challengeWords, closingWords, challengeWords, closingWords, [0], closingWords]

theorem lists_closing : ∀ t < 6, coinLists.getD (2 * t + 2) [] = closingWords := by
  intro t lt
  interval_cases t <;> rfl

theorem lists_challenge : ∀ t < 6, coinLists.getD (PoUB.coinNo (PoUB.challengeIx t)) [] = challengeWords := by
  intro t lt
  interval_cases t <;> simp only [PoUB.coinNo, PoUB.challengeIx] <;> rfl

theorem bytesOf_size {m : ℕ} (x : Fin m → Fin 256) : (Properties.Spot.bytesOf x).size = m := by
  simp [Properties.Spot.bytesOf, ← ByteArray.size_data]

theorem coined_of_mem {v : List ℕ} (m : v ∈ Common.vectors coinLists) : Coined (PoUB.coinsOf v) := by
  obtain ⟨-, h⟩ := (mem_vectors_iff _ _).1 m
  constructor
  · intro t lt
    have := h (PoUB.coinNo (PoUB.challengeIx t)) (by show _ < 13; unfold PoUB.coinNo PoUB.challengeIx; omega)
    rw [lists_challenge t lt] at this
    obtain ⟨x, hx⟩ := of_mem_challengeWords this
    refine ⟨_, bytesOf_size x, ?_⟩
    unfold PoUB.coinsOf
    rw [hx]
    unfold challengeWord
    rfl
  · intro t lt
    have := h (2 * t + 2) (by show _ < 13; omega)
    rw [lists_closing t lt] at this
    unfold closingWords at this
    have := List.mem_range.1 this
    rwa [pow_mul] at this

theorem mem_set {v : List ℕ} (m : v ∈ Common.vectors coinLists) {t w : ℕ} (lt : t < 6) (hw : w ∈ closingWords) :
    v.set (2 * t + 2) w ∈ Common.vectors coinLists := by
  obtain ⟨h1, h2⟩ := (mem_vectors_iff _ _).1 m
  refine (mem_vectors_iff _ _).2 ⟨by simpa using h1, fun j lj => ?_⟩
  by_cases e : j = 2 * t + 2
  · subst e
    rw [lists_closing t lt]
    have : 2 * t + 2 < v.length := by rw [h1]; exact lj
    simpa [List.getD_eq_getElem?_getD, this] using hw
  · have : (v.set (2 * t + 2) w).getD j 0 = v.getD j 0 := by
      simp only [List.getD_eq_getElem?_getD, List.getElem?_set_ne (Ne.symm e)]
    rw [this]
    exact h2 j lj

theorem fits_all (held : P2Session.Held) (n : ℕ) (P : Prover) (extra : ℕ → ByteArray) :
    ∃ width, 0 < width ∧ ∀ v ∈ Common.vectors coinLists, Fits held n P extra width (PoUB.coinsOf v) := by
  obtain ⟨width, hw, fits⟩ := fits_some held n P extra ((Common.vectors coinLists).map PoUB.coinsOf) (by
    intro ω hω
    obtain ⟨v, hv, rfl⟩ := List.mem_map.1 hω
    exact (coined_of_mem hv).close)
  exact ⟨width, hw, fun v m => fits _ (List.mem_map_of_mem m)⟩

/-- **The count, one value of the challenges' unread halves at a time.** COUNT over the library's coins, any one deployed
prover: `deployed_headline` at the prover it induces. -/
theorem count_words {b : ByteArray} (decoded : P2Protocol.decodeCommitment b = .ok c) (p : P2Protocol.Params)
    (P : Prover) (extra : ℕ → ByteArray) :
    Verity.hits (Common.vectors coinLists) (fun v => ∃ x, Accepts p c P (coinsOfWords extra (PoUB.coinsOf v)) x ∧
      ManyWrong c p.notBeforeNs P (coinsOfWords extra (PoUB.coinsOf v)) x.state 271 10000) * 2 ^ 40 ≤
        (Common.vectors coinLists).length := by
  obtain ⟨width, hw, fits⟩ := fits_all c.held p.notBeforeNs P extra
  refine (Nat.mul_le_mul_right _ (Verity.hits.mono_mem _ fun v m h => ?_)).trans
    (deployed_headline c width (strategyOf c p.notBeforeNs P extra width) coinLists rfl lists_closing)
  obtain ⟨x, ok, many⟩ := h
  obtain ⟨yes, each⟩ := wrong_of_deployed decoded hw ((mem_vectors_iff _ _).1 m).1 lists_closing (coined_of_mem m)
    (fits v m) (fun t lt w hw => fits _ (mem_set m lt hw)) ok
  refine ⟨yes, ?_⟩
  rw [show (session c).windows = 6 from rfl, List.map_congr_left fun t m => (each t (List.mem_range.1 m)).1]
  exact lt_of_lt_of_le many (Nat.mul_le_mul_left _ (List.sum_le_sum fun t m => (each t (List.mem_range.1 m)).2))

/-- **The attester's coins**: six challenges of 64 bytes, and six closes of `COIN` = 32,832 bytes. -/
abbrev CoinString := (Fin 6 → Fin 64 → Fin 256) × (Fin 6 → Fin COIN → Fin 256)

/-- A coin string as the interaction reads it. -/
def CoinString.coins (κ : CoinString) : Coins where
  challenge t := if h : t < 6 then Properties.Spot.bytesOf (κ.1 ⟨t, h⟩) else .empty
  close t := if h : t < 6 then Properties.Spot.bytesOf (κ.2 ⟨t, h⟩) else .empty

/-- **The deployed run on `κ` accepts while more than `a / b` of the session's receipts are unanswered.** -/
def Cheats (p : P2Protocol.Params) (c : P2Protocol.Commitment) (P : Prover) (a b : ℕ) (κ : Coins) : Prop :=
  ∃ x, Accepts p c P κ x ∧ ManyWrong c p.notBeforeNs P κ x.state a b

theorem answered_congr {κ' : Coins} (h : κ.Agree 6 6 κ') {t u : ℕ} (lt : t < 6) :
    Answered c n P κ t u ↔ Answered c n P κ' t u := by
  have e : ∀ w, drive c.held n P (κ.reclose t w) (toOpenings t) = drive c.held n P (κ'.reclose t w) (toOpenings t) :=
    fun w => openings_blind6 lt ⟨h.1, fun u lt' => by simp only [Coins.reclose, h.2 u lt']⟩
  constructor
  · rintro ⟨w, hw, y, hy, rest⟩; exact ⟨w, hw, y, (e w).symm.trans hy, rest⟩
  · rintro ⟨w, hw, y, hy, rest⟩; exact ⟨w, hw, y, (e w).trans hy, rest⟩

theorem cheats_congr {p : P2Protocol.Params} {κ' : Coins} (h : κ.Agree 6 6 κ') {a b : ℕ} :
    Cheats p c P a b κ ↔ Cheats p c P a b κ' := by
  have hd : drive c.held p.notBeforeNs P κ order = drive c.held p.notBeforeNs P κ' order := order_blind h
  have hm : ∀ s, ManyWrong c p.notBeforeNs P κ s a b ↔ ManyWrong c p.notBeforeNs P κ' s a b := by
    intro s
    have : (List.range 6).map (unanswered c p.notBeforeNs P κ s) = (List.range 6).map (unanswered c p.notBeforeNs P κ' s) :=
      List.map_congr_left fun t m => congrArg (Verity.hits _)
        (funext fun u => propext (not_congr (answered_congr h (List.mem_range.1 m))))
    unfold ManyWrong
    rw [this]
  unfold Cheats Accepts
  constructor
  · rintro ⟨x, ⟨h1, h2⟩, h3⟩; exact ⟨x, ⟨hd.symm.trans h1, h2⟩, (hm _).1 h3⟩
  · rintro ⟨x, ⟨h1, h2⟩, h3⟩; exact ⟨x, ⟨hd.trans h1, h2⟩, (hm _).2 h3⟩

/-- The halves of the coins: each challenge's first 32 bytes with every close, and the challenges' other halves. -/
abbrev Read := (Fin 6 → Fin 32 → Fin 256) × (Fin 6 → Fin COIN → Fin 256)
abbrev Unread := Fin 6 → Fin 32 → Fin 256

def split : CoinString ≃ Unread × Read where
  toFun κ := (fun t (i : Fin 32) => κ.1 t (Fin.natAdd 32 i : Fin (32 + 32)),
    (fun t (i : Fin 32) => κ.1 t (Fin.castAdd 32 i : Fin (32 + 32))), κ.2)
  invFun x := (fun t => Fin.append (x.2.1 t) (x.1 t), x.2.2)
  left_inv κ := by
    refine Prod.ext (funext fun t => ?_) rfl
    exact Fin.append_castAdd_natAdd (m := 32) (n := 32) (f := κ.1 t)
  right_inv x := by
    obtain ⟨z, a, b⟩ := x
    refine Prod.ext (funext fun t => funext fun i => Fin.append_right _ _ i)
      (Prod.ext (funext fun t => funext fun i => Fin.append_left _ _ i) rfl)

/-- The library's coins for the halves the session reads. -/
noncomputable def wordsOfRead (y : Read) : List ℕ :=
  let a t := challengeWord (y.1 t)
  let z t := closeWord (y.2 t)
  [a 0, a 1, z 0, a 2, z 1, a 3, z 2, a 4, z 3, a 5, z 4, 0, z 5]

theorem bytesOf_append {i j : ℕ} (x : Fin i → Fin 256) (y : Fin j → Fin 256) :
    Properties.Spot.bytesOf (Fin.append x y) = Properties.Spot.bytesOf x ++ Properties.Spot.bytesOf y := by
  refine ByteArray.ext ?_
  simp only [Properties.Spot.bytesOf, ByteArray.data_append]
  refine Array.ext' ?_
  simp only [Array.toList_append, Array.toList_ofFn]
  rw [← List.ofFn_fin_append]
  congr 1
  funext k
  refine Fin.addCases (fun k => ?_) (fun k => ?_) k <;> simp

theorem split_agree (z : Unread) (y : Read) :
    (split.symm (z, y)).coins.Agree 6 6
      (coinsOfWords (fun t => if h : t < 6 then Properties.Spot.bytesOf (z ⟨t, h⟩) else .empty) (PoUB.coinsOf (wordsOfRead y))) := by
  have e : split.symm (z, y) = (fun t => Fin.append (y.1 t) (z t), y.2) := rfl
  rw [e]
  constructor
  · intro t lt
    have this : PoUB.coinsOf (wordsOfRead y) (PoUB.coinNo (PoUB.challengeIx t)) = challengeWord (y.1 ⟨t, lt⟩) := by
      interval_cases t <;> simp only [PoUB.coinNo, PoUB.challengeIx] <;> rfl
    show (if h : t < 6 then Properties.Spot.bytesOf (Fin.append (y.1 ⟨t, h⟩) (z ⟨t, h⟩)) else .empty) =
      uncode (PoUB.coinsOf (wordsOfRead y) (PoUB.coinNo (PoUB.challengeIx t))) ++
        (if h : t < 6 then Properties.Spot.bytesOf (z ⟨t, h⟩) else .empty)
    rw [dite_eq_left lt, dite_eq_left lt, bytesOf_append, this, uncode_challengeWord]
  · intro t lt
    have this : PoUB.coinsOf (wordsOfRead y) (2 * t + 2) = closeWord (y.2 ⟨t, lt⟩) := by
      interval_cases t <;> rfl
    show (if h : t < 6 then Properties.Spot.bytesOf (y.2 ⟨t, h⟩) else .empty) = coinOf (PoUB.coinsOf (wordsOfRead y) (2 * t + 2))
    rw [dite_eq_left lt, this, coinOf_closeWord]

theorem bytesOf_inj {m : ℕ} {x y : Fin m → Fin 256} (h : Properties.Spot.bytesOf x = Properties.Spot.bytesOf y) :
    x = y := by
  have h2 : List.ofFn (fun i => UInt8.ofFin (x i)) = List.ofFn (fun i => UInt8.ofFin (y i)) := by
    have := congrArg (fun b : ByteArray => b.data.toList) h
    simpa only [Properties.Spot.bytesOf, Array.toList_ofFn] using this
  funext i
  have := congrFun (List.ofFn_injective h2) i
  exact congrArg UInt8.toFin this

theorem challengeWord_inj : Function.Injective challengeWord := by
  intro x y h
  have h : Properties.Spot.bytesOf x = Properties.Spot.bytesOf y := by
    rw [← uncode_challengeWord, ← uncode_challengeWord, h]
  exact bytesOf_inj h

theorem wordsOfRead_inj : Function.Injective wordsOfRead := by
  intro y y' h
  dsimp only [wordsOfRead] at h
  obtain ⟨a0, h⟩ := List.cons_eq_cons.1 h
  obtain ⟨a1, h⟩ := List.cons_eq_cons.1 h
  obtain ⟨z0, h⟩ := List.cons_eq_cons.1 h
  obtain ⟨a2, h⟩ := List.cons_eq_cons.1 h
  obtain ⟨z1, h⟩ := List.cons_eq_cons.1 h
  obtain ⟨a3, h⟩ := List.cons_eq_cons.1 h
  obtain ⟨z2, h⟩ := List.cons_eq_cons.1 h
  obtain ⟨a4, h⟩ := List.cons_eq_cons.1 h
  obtain ⟨z3, h⟩ := List.cons_eq_cons.1 h
  obtain ⟨a5, h⟩ := List.cons_eq_cons.1 h
  obtain ⟨z4, h⟩ := List.cons_eq_cons.1 h
  obtain ⟨-, h⟩ := List.cons_eq_cons.1 h
  obtain ⟨z5, -⟩ := List.cons_eq_cons.1 h
  refine Prod.ext (funext fun t => ?_) (funext fun t => ?_)
  · fin_cases t
    exacts [challengeWord_inj a0, challengeWord_inj a1, challengeWord_inj a2, challengeWord_inj a3,
      challengeWord_inj a4, challengeWord_inj a5]
  · fin_cases t
    exacts [closeWord_inj z0, closeWord_inj z1, closeWord_inj z2, closeWord_inj z3, closeWord_inj z4, closeWord_inj z5]

theorem wordsOfRead_mem (y : Read) : wordsOfRead y ∈ Common.vectors coinLists := by
  refine (mem_vectors_iff _ _).2 ⟨rfl, fun j lt => ?_⟩
  have lt : j < 13 := lt
  interval_cases j
  exacts [mem_challengeWords _, mem_challengeWords _, closeWord_mem _, mem_challengeWords _, closeWord_mem _,
    mem_challengeWords _, closeWord_mem _, mem_challengeWords _, closeWord_mem _, mem_challengeWords _, closeWord_mem _,
    List.mem_singleton_self _, closeWord_mem _]

theorem length_coinLists : (Common.vectors coinLists).length = Fintype.card Read := by
  have z : closingWords.length = 256 ^ COIN := by
    unfold closingWords; rw [List.length_range, pow_mul]; norm_num
  rw [vectors_length]
  simp only [coinLists, List.map_cons, List.map_nil, List.prod_cons, List.prod_nil, List.length_singleton,
    challengeWords_length, z]
  rw [Fintype.card_prod, Fintype.card_fun, Fintype.card_fun, Fintype.card_fun, Fintype.card_fun, Fintype.card_fin 6,
    Fintype.card_fin 32, Fintype.card_fin 256, Fintype.card_fin COIN]
  ring

open Classical in
/-- A count over the halves the session reads is at most the count over the library's coins. -/
theorem card_le_hits (Q : List ℕ → Prop) :
    (Finset.univ.filter fun y : Read => Q (wordsOfRead y)).card ≤ Verity.hits (Common.vectors coinLists) Q := by
  have nd : (((Finset.univ.filter fun y : Read => Q (wordsOfRead y))).toList.map wordsOfRead).Nodup :=
    (Finset.nodup_toList _).map wordsOfRead_inj
  have sub : ((Finset.univ.filter fun y : Read => Q (wordsOfRead y)).toList.map wordsOfRead).Subperm (Common.vectors coinLists) :=
    List.subperm_of_subset nd fun v m => by
      obtain ⟨y, -, rfl⟩ := List.mem_map.1 m
      exact wordsOfRead_mem y
  unfold Verity.hits
  refine le_trans (le_of_eq ?_) (sub.countP_le _)
  rw [List.countP_eq_length.2]
  · simp
  · intro v m
    obtain ⟨y, hy, rfl⟩ := List.mem_map.1 m
    simpa using hy

set_option linter.constructorNameAsVariable false in
open Classical in
/-- **A count over the library's coins is one over the deployed coins**: an event of the interaction's coins that is rare
at every value of the challenges' unread halves is as rare over every coin string. COUNT. -/
theorem count_strings (Q : Coins → Prop) (congr : ∀ κ κ' : Coins, κ.Agree 6 6 κ' → (Q κ ↔ Q κ')) (den : ℕ)
    (words : ∀ extra : ℕ → ByteArray, Verity.hits (Common.vectors coinLists)
      (fun v => Q (coinsOfWords extra (PoUB.coinsOf v))) * den ≤ (Common.vectors coinLists).length) :
    (Finset.univ.filter fun κ : CoinString => Q κ.coins).card * den ≤ Fintype.card CoinString := by
  have fiber : ∀ z : Unread, (Finset.univ.filter fun y : Read => Q (split.symm (z, y)).coins).card * den ≤
      Fintype.card Read := by
    intro z
    rw [← length_coinLists]
    refine le_trans (Nat.mul_le_mul_right _ ?_)
      (words fun t => if h : t < 6 then Properties.Spot.bytesOf (z ⟨t, h⟩) else .empty)
    have hle := card_le_hits fun v =>
      Q (coinsOfWords (fun t => if h : t < 6 then Properties.Spot.bytesOf (z ⟨t, h⟩) else .empty) (PoUB.coinsOf v))
    have sub : (Finset.univ.filter fun y : Read => Q (split.symm (z, y)).coins) ⊆
        Finset.univ.filter fun y : Read => Q (coinsOfWords (fun t => if h : t < 6 then Properties.Spot.bytesOf (z ⟨t, h⟩)
          else .empty) (PoUB.coinsOf (wordsOfRead y))) := by
      intro y hy
      rw [Finset.mem_filter] at hy ⊢
      exact ⟨@Finset.mem_univ _ _ y, (congr _ _ (split_agree z y)).1 hy.2⟩
    exact le_trans (Finset.card_le_card sub) hle
  have e : (Finset.univ.filter fun κ : CoinString => Q κ.coins).card =
      ∑ z : Unread, (Finset.univ.filter fun y : Read => Q (split.symm (z, y)).coins).card := by
    rw [Finset.card_filter, ← split.symm.sum_comp, Fintype.sum_prod_type]
    simp only [Finset.card_filter]
  rw [e, Finset.sum_mul, Fintype.card_congr split, Fintype.card_prod]
  calc _ ≤ ∑ _z : Unread, Fintype.card Read := Finset.sum_le_sum fun z _ => fiber z
    _ = _ := by rw [Finset.sum_const_nat (fun _ _ => rfl), Finset.card_univ]

open Classical in
/-- **The deployed point, for any deployed prover.** COUNT over the attester's coins, every string of six 64-byte
challenges and six closes, for any one prover: a function from the lines it has been sent to its next line, and to when
it sends it. The strings on which the deployed check accepts the interaction's log, while more than 2.71% of the
session's receipts are unanswered, are at most `2^-40` of all, once for the six windows. Its one hypothesis is of the
input: the commitment is one the verifier decoded. -/
theorem deployed_point {b : ByteArray} (decoded : P2Protocol.decodeCommitment b = .ok c) (p : P2Protocol.Params)
    (P : Prover) :
    (Finset.univ.filter fun κ : CoinString => Cheats p c P 271 10000 κ.coins).card * 2 ^ 40 ≤ Fintype.card CoinString :=
  count_strings _ (fun _ _ h => cheats_congr h) _ fun extra => count_words decoded p P extra

/-! ## The evidence the prover relays -/

/-- **The attester signs its own log**: every close it signed under `pk` is over decoded lines, which are the requests of
the interaction under its coins. -/
def Signs (p : P2Protocol.Params) (c : P2Protocol.Commitment) (P : Prover) (κ : Coins) (S : Closes) : Prop :=
  ∀ pk, ∀ y ∈ S pk, Verity.Constructions.Poub.Decoded y.2 ∧ ∃ x, drive c.held p.notBeforeNs P κ order = .ok x ∧ y.2.toList.map (·.op) = x.log

open Properties.Certifier.Bytes Merkle in
/-- **Evidence the check accepts holds the attester's log, or its close is broken**: a forgery, or a returned collision. -/
theorem kept_of_close {p : P2Protocol.Params} {S : Closes} (hS : Signs p c P κ S) {e : P2Protocol.Evidence}
    (hd : Verity.Constructions.Poub.Decoded e.log) {out : P2Protocol.Public} {prof : Lean.Json} (ok : verify p c e = .accept out prof)
    (hb : ¬ CloseBreak p c S e) : ∃ x, Accepts p c P κ x ∧ Kept e x := by
  classical
  obtain ⟨-, hr, -⟩ := (verify_iff p c e out prof).1 ok
  obtain ⟨htr, hlines, hchain, hI, m, hm, hv⟩ := close_ok hr
  have hs : ∃ x ∈ S e.close.publicKey, closeMessageOf (e.close.publicKey.extract 0 16) p.session x.1 x.2 = .ok m :=
    Classical.byContradiction fun hn => hb ⟨m, hm, htr, hv, .inl fun x hx he => hn ⟨x, hx, he⟩⟩
  obtain ⟨⟨h', log'⟩, hx, hm'⟩ := hs
  have hnc := fun hc => hb ⟨m, hm, htr, hv, .inr ⟨_, hx, hm', hc⟩⟩
  rw [closeMessageOf, P2Close.closeMessage, P2Close.memoryAttesterMessage_eq hI] at hm'
  rw [P2Close.closeMessage, P2Close.memoryAttesterMessage_eq hI, hlines, hchain] at hm
  have hpre := (eq_or_collides (X := closeHashed _ p.session (P2Protocol.headOf p c) e.log)
    (Y := closeHashed _ p.session h' log')
    (.inr rfl) (.inr rfl) ((Except.ok.inj hm).trans (Except.ok.inj hm').symm)).resolve_right hnc
  have hrec := field_inj (append_inj hpre (by simp [ByteArray.size_append])).2
  have hch := (append_inj hrec (by simp [ByteArray.size_append, be64_size])).2
  rcases chain_bind _ _ _ le_rfl hch with hl | hc
  rotate_left
  · exact absurd (hc.mono (fun _ => .inl) fun _ => .inl) hnc
  obtain ⟨-, hl⟩ := List.cons.inj hl
  obtain ⟨hd', x, hx, hops⟩ := hS _ _ hx
  have hk : Kept e x := by
    unfold Kept
    rw [← hops]
    have hlen : e.log.toList.length = log'.toList.length := by simpa using congrArg List.length hl
    refine List.ext_getElem (by simpa using hlen) fun i h1 h2 => ?_
    have h1 : i < e.log.toList.length := by simpa using h1
    have h2 : i < log'.toList.length := by simpa using h2
    simp only [List.getElem_map]
    have hb' : e.log.toList[i].bytes = log'.toList[i].bytes := by
      have := congrArg (fun l => l[i]?) hl
      simp only [List.getElem?_map, List.getElem?_eq_getElem h1, List.getElem?_eq_getElem h2, Option.map_some] at this
      exact Option.some.inj this
    obtain ⟨j, hs, hj⟩ := hd _ (Array.mem_toList_iff.1 (List.getElem_mem h1))
    obtain ⟨j', hs', hj'⟩ := hd' _ (Array.mem_toList_iff.1 (List.getElem_mem h2))
    exact op_of_bytes hs hs' hj hj' hb'
  exact ⟨x, ⟨hx, e, out, prof, hk, ok⟩, hk⟩

set_option linter.constructorNameAsVariable false in
open Classical in
/-- **The deployed point on the evidence the prover relays.** COUNT over the attester's coins, for any one prover and any
evidence `e κ` it relays: the strings on which the deployed check accepts it, its close is not broken, and more than
2.71% of the receipts of the session it replays to are unanswered, are at most `2^-40` of all. `Signs`: the attester's
device signs its own log and nothing else under the session's key. -/
theorem relayed_point {b : ByteArray} (decoded : P2Protocol.decodeCommitment b = .ok c) (p : P2Protocol.Params)
    (P : Prover) (e : CoinString → P2Protocol.Evidence) (S : CoinString → Closes)
    (hd : ∀ κ, Verity.Constructions.Poub.Decoded (e κ).log) (hS : ∀ κ : CoinString, Signs p c P κ.coins (S κ)) :
    (Finset.univ.filter fun κ : CoinString => (∃ out prof, verify p c (e κ) = .accept out prof) ∧
      ¬ CloseBreak p c (S κ) (e κ) ∧ ∃ s, P2Protocol.replay p c (e κ) = .ok s ∧
        ManyWrong c p.notBeforeNs P κ.coins s 271 10000).card * 2 ^ 40 ≤ Fintype.card CoinString := by
  refine le_trans (Nat.mul_le_mul_right _ (Finset.card_le_card fun κ h => ?_)) (deployed_point decoded p P)
  rw [Finset.mem_filter] at h ⊢
  refine ⟨@Finset.mem_univ _ _ κ, ?_⟩
  obtain ⟨-, h⟩ := h
  obtain ⟨⟨out, prof, ok⟩, hb, s, hs, many⟩ := h
  obtain ⟨x, acc, hk⟩ := kept_of_close (hS κ) (hd κ) ok hb
  obtain rfl := replay_kept acc.1 hk hs
  exact ⟨x, acc, many⟩

end Verity.Constructions.Poub.Library
