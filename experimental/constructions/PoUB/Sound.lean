import constructions.PoUB.Run
import security.Definitions.Causality

/-! What acceptance establishes for any strategy. ONE execution: every sampled receipt of every
    window is opened to data on the store's root whose receipt is on its pass's root, and the data is
    the store's or a break of the store's commitment is exhibited. Over the executions of one
    strategy: each message is fixed by the attester's coins before it. No assumption. -/
set_option autoImplicit false
namespace Constructions.PoUB
open Verity Verity.Security Rounds Rounds.Execution

/-! ONE execution. -/

theorem accepts_window {S : Scheme} {D : Session} {ms : List (List Nat)} (ok : accepts S D ms = true)
    {t : Nat} (lt : t < D.windows) : windowOk S D t (window D ms t) = true := by
  simp only [accepts,Bool.and_eq_true,List.all_eq_true,List.mem_range] at ok
  exact ok.2 t lt

theorem opened_holds (S : Scheme) (D : Session) (at_ : Nat → Option Receipt) : ∀ (us ws : List Nat),
    opened S D at_ us ws = true → ∀ u ∈ us, ∃ r data, at_ u = some r ∧ r.Holds S D data
  | [], _, _, _, mem => by cases mem
  | u :: us, data :: sp :: pp :: ws, ok, x, mem => by
    simp only [opened,Bool.and_eq_true,Option.any_eq_true] at ok
    rcases List.mem_cons.mp mem with rfl | mem
    · obtain ⟨r,eq,c⟩ := ok.1
      exact ⟨r,data,eq,Receipt.holds_of_checks c⟩
    · exact opened_holds S D at_ us ws ok.2 x mem
  | _ :: _, [], ok, _, _ | _ :: _, [_], ok, _, _ | _ :: _, [_,_], ok, _, _ => by simp [opened] at ok

/-- The receipts a window's closing coin samples. -/
def sampled (S : Scheme) (D : Session) (t : Nat) (w : Window) : List Nat :=
  S.sample w.coin (size D t w.roots.length) D.samples

/-- **A window that passes has every sampled receipt opened**, with enough passes and no more
    receipts than the cap. -/
theorem window_holds {S : Scheme} {D : Session} {t : Nat} {w : Window} (ok : windowOk S D t w = true) :
    D.minPasses ≤ w.roots.length ∧ size D t w.roots.length ≤ D.cap ∧
      ∀ u ∈ sampled S D t w, ∃ r data, receiptAt S D t w u = some r ∧ r.Holds S D data := by
  simp only [windowOk,Bool.and_eq_true,decide_eq_true_eq] at ok
  exact ⟨ok.1.1,ok.1.2,opened_holds S D _ _ _ ok.2⟩

/-- **What an accepted run holds.** ONE execution, any strategy, no assumption. In every window,
    each receipt its closing coin samples is `receipt seed unit (sketch seed data)` on its pass's
    root, for data on the store's root at the unit the plan names; the seed is of the window's
    challenge, the pass and the root sent before the pass's. -/
theorem accepted_holds (S : Scheme) (D : Session) (σ : Strategy) (ω : Nat → Nat)
    (ok : verdict S D σ ω = some [true]) {t : Nat} (lt : t < D.windows) :
    ∀ u ∈ sampled S D t (window D (words S D σ ω) t), ∃ r data,
      receiptAt S D t (window D (words S D σ ω) t) u = some r ∧ r.Holds S D data :=
  (window_holds (accepts_window (accepted S D σ ω ok).2 lt)).2.2

/-- The opening a window's openings give its u-th receipt: the data, its path to the store's root and
    the receipt's path to its pass's root, at the first place the sample holds u. -/
def openingOf : List Nat → List Nat → Nat → Option (Nat × Nat × Nat)
  | u' :: us, d :: sp :: pp :: ws, u => if u' = u then some (d,sp,pp) else openingOf us ws u
  | _, _, _ => none

theorem opened_openingOf (S : Scheme) (D : Session) (at_ : Nat → Option Receipt) : ∀ (us ws : List Nat),
    opened S D at_ us ws = true → ∀ u ∈ us, ∃ r d sp pp, at_ u = some r ∧ openingOf us ws u = some (d,sp,pp) ∧
      r.checks S D d sp pp = true
  | [], _, _, _, mem => by cases mem
  | u' :: us, d :: sp :: pp :: ws, ok, u, mem => by
    simp only [opened,Bool.and_eq_true,Option.any_eq_true] at ok
    by_cases e : u' = u
    · subst e
      obtain ⟨r,eq,c⟩ := ok.1
      exact ⟨r,d,sp,pp,eq,by simp [openingOf],c⟩
    · have mem' : u ∈ us := by
        rcases List.mem_cons.mp mem with h | h
        · exact absurd h.symm e
        · exact h
      obtain ⟨r,d',sp',pp',a,o,c⟩ := opened_openingOf S D at_ us ws ok.2 u mem'
      exact ⟨r,d',sp',pp',a,by simp [openingOf,e,o],c⟩
  | _ :: _, [], ok, _, _ | _ :: _, [_], ok, _, _ | _ :: _, [_,_], ok, _, _ => by simp [opened] at ok

/-- Two openings of the store's root at one unit: a datum and its path each. -/
structure StorePair where
  unit : Nat
  data : Nat
  path : Nat
  data' : Nat
  path' : Nat
  deriving DecidableEq, Repr

/-- **A collision of the store's commitment**: the pair's two data differ and both open the store's
    root at the pair's unit. -/
def StorePair.Collides (S : Scheme) (D : Session) (b : StorePair) : Prop :=
  b.data ≠ b.data' ∧ S.inStore D.storeRoot b.unit b.data b.path = true ∧
    S.inStore D.storeRoot b.unit b.data' b.path' = true

instance (S : Scheme) (D : Session) (b : StorePair) : Decidable (b.Collides S D) := by
  unfold StorePair.Collides; infer_instance

/-- The pair this run's u-th receipt of window t gives against a store: the data and path the run's
    openings message holds, and the store's datum at the unit with its path. -/
def storePair (S : Scheme) (D : Session) (store storePath : Nat → Nat) (σ : Strategy) (ω : Nat → Nat)
    (t u : Nat) : Option StorePair := do
  let w := window D (words S D σ ω) t
  let r ← receiptAt S D t w u
  let (d,sp,_) ← openingOf (sampled S D t w) w.openings u
  some ⟨r.unit,d,sp,store r.unit,storePath r.unit⟩

/-- **The opened data is the store's, or this run's opening collides with the store's.** ONE
    execution, any strategy, no assumption. For any store with a path `storePath g` for each unit g,
    each receipt a closing coin samples is opened by the run's openings message to data d with paths
    sp and pp; either d is the store's datum at the unit, so the receipt of the store's sketch is on
    the pass's root by pp, or `storePair` of this run is a collision of the store's commitment. -/
theorem store_or_break (S : Scheme) (D : Session) (store storePath : Nat → Nat)
    (stored : ∀ g, S.inStore D.storeRoot g (store g) (storePath g) = true) (σ : Strategy) (ω : Nat → Nat)
    (ok : verdict S D σ ω = some [true]) {t : Nat} (lt : t < D.windows) {u : Nat}
    (mem : u ∈ sampled S D t (window D (words S D σ ω) t)) :
    ∃ r d sp pp, receiptAt S D t (window D (words S D σ ω) t) u = some r ∧
      openingOf (sampled S D t (window D (words S D σ ω) t)) (window D (words S D σ ω) t).openings u =
        some (d,sp,pp) ∧
      storePair S D store storePath σ ω t u = some ⟨r.unit,d,sp,store r.unit,storePath r.unit⟩ ∧
      (S.inPass r.seed r.root r.position (S.receipt r.seed r.unit (S.sketch r.seed (store r.unit))) pp = true ∨
        StorePair.Collides S D ⟨r.unit,d,sp,store r.unit,storePath r.unit⟩) := by
  have w := (accepts_window (accepted S D σ ω ok).2 lt)
  simp only [windowOk,Bool.and_eq_true] at w
  obtain ⟨r,d,sp,pp,a,o,c⟩ := opened_openingOf S D _ _ _ w.2 u mem
  refine ⟨r,d,sp,pp,a,o,by simp only [storePair,a,sampled,o]; rfl,?_⟩
  simp only [Receipt.checks,Bool.and_eq_true] at c
  by_cases same : d = store r.unit
  · exact .inl (same ▸ c.2)
  · exact .inr ⟨same,c.1,stored r.unit⟩

/-- Two openings of one pass's root at one position under one seed: a receipt value and its path each. -/
structure PassPair where
  seed : Nat
  root : Nat
  position : Nat
  value : Nat
  path : Nat
  value' : Nat
  path' : Nat
  deriving DecidableEq, Repr

/-- **A collision of a pass's commitment**: the pair's two receipt values differ and both open its
    root at its position under its seed. -/
def PassPair.Collides (S : Scheme) (b : PassPair) : Prop :=
  b.value ≠ b.value' ∧ S.inPass b.seed b.root b.position b.value b.path = true ∧
    S.inPass b.seed b.root b.position b.value' b.path' = true

instance (S : Scheme) (b : PassPair) : Decidable (b.Collides S) := by
  unfold PassPair.Collides; infer_instance

/-- The pair two openings of one receipt give: the receipt value of each one's data, with its path. -/
def passPair (S : Scheme) (r : Receipt) (d pp d' pp' : Nat) : PassPair :=
  ⟨r.seed,r.root,r.position,S.receipt r.seed r.unit (S.sketch r.seed d),pp,
    S.receipt r.seed r.unit (S.sketch r.seed d'),pp'⟩

/-- **One receipt value at a position, or the two openings collide.** Two openings of one receipt
    that both check give the same receipt value, or `passPair` of the two is a collision of the
    pass's commitment. The two openings are the caller's: `continuations_or_break` (`Breaks.lean`)
    takes them from two continuations of one strategy's run. -/
theorem pass_or_break (S : Scheme) (D : Session) {r : Receipt} {d sp pp d' sp' pp' : Nat}
    (a : r.checks S D d sp pp = true) (b : r.checks S D d' sp' pp' = true) :
    S.receipt r.seed r.unit (S.sketch r.seed d) = S.receipt r.seed r.unit (S.sketch r.seed d') ∨
      (passPair S r d pp d' pp').Collides S := by
  simp only [Receipt.checks,Bool.and_eq_true] at a b
  by_cases same : S.receipt r.seed r.unit (S.sketch r.seed d) = S.receipt r.seed r.unit (S.sketch r.seed d')
  · exact .inl same
  · exact .inr ⟨same,a.2,b.2⟩

/-! Fixed before. A message is a function of the attester's coins before it. -/

theorem length_turn (σ : Strategy) (ω : Nat → Nat) (h : Log) (a : ∀ n, Action Ask n) :
    (turn σ "prover" (coins ω) h a).length = h.length + 1 := by simp [turn_eq]

private theorem turns_fixed (S : Scheme) (σ : Strategy) (u w : Nat → Nat) :
    ∀ (ks : List Kind) (h : Log), (∀ i, i < h.length + ks.length → u (coinNo i) = w (coinNo i)) →
      (moves S "prover" "attester" ks).foldl (turn σ "prover" (coins u)) h =
        (moves S "prover" "attester" ks).foldl (turn σ "prover" (coins w)) h := by
  intro ks
  induction ks with
  | nil => intro _ _; rfl
  | cons k ks ih =>
    intro h same
    simp only [moves,List.map_cons,List.foldl_cons]
    have e : turn σ "prover" (coins u) h (Kind.action S "prover" "attester" k) =
        turn σ "prover" (coins w) h (Kind.action S "prover" "attester" k) := by
      cases k with
      | prover => simp [turn_eq,reply,StateT.run,record_fst,Kind.action]
      | close => simp [turn_eq,reply,StateT.run,record_fst,Kind.action,Action.respond,PrivateInput.respond]
      | coin =>
        have := same h.length (by simp)
        simp [turn_eq,reply,StateT.run,record_fst,Kind.action,Action.respond,PrivateInput.respond,coins,this]
    rw [e]
    apply ih
    intro i lt
    apply same
    rw [length_turn] at lt
    simp only [List.length_cons]
    omega

/-- **The first m messages are fixed by the attester's coins among them**: the coins numbered up to
    m/2. Over the executions of one strategy as the coins vary; derived from the run of the graph;
    no assumption. -/
theorem fixed_before (S : Scheme) (D : Session) (σ : Strategy) (m : Nat) :
    (fun (ω : Nat → Nat) (j : Fin (m/2 + 1)) => ω j) ⟶[∞,0] (fun ω => logAt S D σ ω m) := by
  intro u w same
  apply turns_fixed
  intro i lt
  simp only [List.length_nil,Nat.zero_add,List.length_take] at lt
  exact congrFun same ⟨coinNo i,by unfold coinNo; omega⟩

theorem said_fold (σ : Strategy) (ω : Nat → Nat) : ∀ (as : List (∀ n, Action Ask n)) (h : Log),
    ∃ l, said (as.foldl (turn σ "prover" (coins ω)) h) = said h ++ l ∧ l.length = as.length
  | [], h => ⟨[],by simp,rfl⟩
  | a :: as, h => by
    obtain ⟨l,eq,len⟩ := said_fold σ ω as (turn σ "prover" (coins ω) h a)
    refine ⟨reply σ "prover" (coins ω) h a :: l,?_,by simp [len]⟩
    rw [List.foldl_cons,eq,said_turn]
    simp

/-- The first m messages of the run are the messages of the log after m. -/
theorem transcript_take (S : Scheme) (D : Session) (σ : Strategy) (ω : Nat → Nat) (m : Nat) :
    (transcript S D σ ω).take m = said (logAt S D σ ω m) := by
  unfold transcript logAt moves
  rw [List.take_length]
  conv => lhs; rw [← List.take_append_drop m (kinds D.windows),List.map_append,List.foldl_append]
  obtain ⟨l,eq,len⟩ := said_fold σ ω (((kinds D.windows).take m).map (Kind.action S "prover" "attester")) []
  obtain ⟨l',eq',len'⟩ := said_fold σ ω (((kinds D.windows).drop m).map (Kind.action S "prover" "attester"))
    ((((kinds D.windows).take m).map (Kind.action S "prover" "attester")).foldl (turn σ "prover" (coins ω)) [])
  rw [eq',eq]
  have nil : said [] = [] := rfl
  rw [nil,List.nil_append]
  simp only [List.length_map,List.length_take,List.length_drop] at len len'
  by_cases le : m ≤ (kinds D.windows).length
  · rw [List.take_append_of_le_length (by omega)]
    exact List.take_of_length_le (by omega)
  · have : l' = [] := List.eq_nil_of_length_eq_zero (by omega)
    rw [this,List.append_nil]
    exact List.take_of_length_le (by omega)

/-- The words of message i of a run. -/
theorem words_getD (S : Scheme) (D : Session) (σ : Strategy) (ω : Nat → Nat) (i : Nat) :
    (words S D σ ω).getD i [] = dec (widthAt S i) (((transcript S D σ ω)[i]?).join.getD []) := by
  unfold words decs
  rw [List.getD_eq_getElem?_getD,List.getElem?_mapIdx,List.getElem?_map]
  cases (transcript S D σ ω)[i]? with
  | none => rfl
  | some y => cases y <;> rfl

/-- **The words of a message are fixed by the attester's coins up to it.** Two coin sequences that
    agree on the coins numbered up to (i + 1)/2 give message i the same words. -/
theorem words_fixed (S : Scheme) (D : Session) (σ : Strategy) (u w : Nat → Nat) (i : Nat)
    (same : ∀ j, 2 * j ≤ i + 1 → u j = w j) :
    (words S D σ u).getD i [] = (words S D σ w).getD i [] := by
  have log : logAt S D σ u (i+1) = logAt S D σ w (i+1) :=
    fixed_before S D σ (i+1) (funext fun j => same j (by have := j.2; omega))
  have at_ : ∀ ω, (transcript S D σ ω)[i]? = (said (logAt S D σ ω (i+1)))[i]? := fun ω => by
    rw [← transcript_take,List.getElem?_take_of_lt (Nat.lt_succ_self i)]
  rw [words_getD,words_getD,at_ u,at_ w,log]

/-! The closing coin the verifier reads is the attester's. -/

theorem length_logAt (S : Scheme) (D : Session) (σ : Strategy) (ω : Nat → Nat) (m : Nat) :
    (logAt S D σ ω m).length = min m (4 * D.windows + 2) := by
  unfold logAt moves
  have : ∀ (as : List (∀ n, Action Ask n)) (h : Log),
      (as.foldl (turn σ "prover" (coins ω)) h).length = h.length + as.length := by
    intro as
    induction as with
    | nil => intro h; rfl
    | cons a as ih => intro h; rw [List.foldl_cons,ih,length_turn]; simp; omega
  rw [this]
  simp [kinds]

theorem length_said_logAt (S : Scheme) (D : Session) (σ : Strategy) (ω : Nat → Nat) (m : Nat) :
    (said (logAt S D σ ω m)).length = min m (4 * D.windows + 2) := by
  obtain ⟨l,eq,len⟩ := said_fold σ ω (moves S "prover" "attester" ((kinds D.windows).take m)) []
  unfold logAt
  rw [eq]
  simp [said,len,moves,kinds]

/-- What the verifier reads of a coin: its low bits, as many as the coin's width. -/
def read (S : Scheme) (c : Nat) : Nat := unword (word S.coinWidth c)

private theorem head_dec_word (w c : Nat) : (dec w (word w c)).headD 0 = unword (word w c) := by
  cases w with
  | zero => rfl
  | succ w =>
    have len : (word (w+1) c).length = w+1 := by simp [word]
    unfold dec
    rw [len]
    generalize eq : word (w+1) c = m at len
    cases m with
    | nil => cases len
    | cons b m =>
      simp only [decN,List.headD_cons]
      rw [List.take_of_length_le (by rw [len]; exact Nat.le_refl _)]

private theorem mapM_take {A : Type} : ∀ (xs : List (Option A)) (ms : List A) (m : Nat),
    xs.mapM id = some ms → (xs.take m).mapM id = some (ms.take m)
  | _, _, 0, _ => by simp
  | [], ms, _+1, all => by simp at all; simp [all]
  | none :: _, _, _+1, all => by simp at all
  | some x :: xs, ms, m+1, all => by
    cases rest : xs.mapM id with
    | none => simp [List.mapM_cons,rest] at all
    | some ms' =>
      simp [List.mapM_cons,rest] at all
      subst all
      simp [List.mapM_cons,mapM_take xs ms' m rest]

/-- **A window's closing coin, as an accepted run's verifier reads it, is the attester's coin
    numbered 2t + 2.** ONE execution, any strategy. -/
theorem closing_coin (S : Scheme) (D : Session) (σ : Strategy) (ω : Nat → Nat)
    (ok : verdict S D σ ω = some [true]) {t : Nat} (lt : t < D.windows) :
    (window D (words S D σ ω) t).coin = read S (ω (2 * t + 2)) := by
  obtain ⟨⟨ms,all⟩,-⟩ := accepted S D σ ω ok
  show ((words S D σ ω).getD (closingIx t) []).headD 0 = _
  have kind : (kinds D.windows)[4 * t + 3]? = some .coin := by
    unfold kinds
    rw [List.getElem?_map,List.getElem?_range (by omega)]
    simp only [Option.map_some,kindAt]
    split
    · omega
    · split
      · omega
      · rfl
  have step : logAt S D σ ω (4 * t + 4) =
      turn σ "prover" (coins ω) (logAt S D σ ω (4 * t + 3)) (Kind.action S "prover" "attester" .coin) := by
    unfold logAt moves
    rw [List.take_add_one,kind]
    simp
  have len := length_logAt S D σ ω (4 * t + 3)
  have slen := length_said_logAt S D σ ω (4 * t + 3)
  rw [Nat.min_eq_left (by omega)] at len slen
  have args : (some [] :: said (logAt S D σ ω (4 * t + 3))).mapM id = some ([] :: ms.take (4 * t + 3)) := by
    rw [← transcript_take,List.mapM_cons,mapM_take _ ms _ all]
    rfl
  have msg : (transcript S D σ ω)[4 * t + 3]? = some (some (word S.coinWidth (ω (2 * t + 2)))) := by
    rw [← List.getElem?_take_of_lt (Nat.lt_succ_self _),transcript_take,step,said_turn,
      List.getElem?_append_right (by omega),slen,Nat.sub_self]
    have wd : widthAt S (4 * t + 3) = S.coinWidth := by unfold widthAt; split <;> first | rfl | omega
    have no : coinNo (4 * t + 3) = 2 * t + 2 := by unfold coinNo; omega
    simp [reply,StateT.run,record_fst,args,len,Kind.action,Action.respond,PrivateInput.respond,coins,wd,no,word]
    change Option.bind (some _) _ = _
    simp
  rw [closingIx,words_getD,msg]
  have wd : widthAt S (4 * t + 3) = S.coinWidth := by unfold widthAt; split <;> first | rfl | omega
  rw [wd]
  exact head_dec_word _ _

end Constructions.PoUB
