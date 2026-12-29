import constructions.PoUB.Run
import security.Definitions.Causality

/-! What acceptance establishes for any prover. ONE execution: every sampled receipt is opened, to the
    store's data or a break of its commitment. Over the executions of one prover: each message is fixed
    by the attester's coins before it. No assumption. -/
set_option autoImplicit false
namespace Constructions.PoUB
open Verity Verity.Security Rounds Rounds.Execution Common

/-! ONE execution. -/

theorem accepts_window {S : Scheme} {D : Params} {ms : List (List Nat)} (ok : accepts S D ms = true)
    {t : Nat} (lt : t < D.windows) : windowOk S D t (window D ms t) = true := by
  simp only [accepts,Bool.and_eq_true,List.all_eq_true,List.mem_range] at ok
  exact ok.2 t lt

theorem opened_holds (S : Scheme) (D : Params) (at_ : Nat → Option Receipt) : ∀ (us ws : List Nat),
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
def sampled (S : Scheme) (D : Params) (t : Nat) (w : Window) : List Nat :=
  S.sample w.coin (size D t w.roots.length) D.samples

/-- **A window that passes has every sampled receipt opened**, with enough passes and no more
    receipts than the cap. -/
theorem window_holds {S : Scheme} {D : Params} {t : Nat} {w : Window} (ok : windowOk S D t w = true) :
    D.minPasses ≤ w.roots.length ∧ size D t w.roots.length ≤ D.cap ∧
      ∀ u ∈ sampled S D t w, ∃ r data, receiptAt S D t w u = some r ∧ r.Holds S D data := by
  simp only [windowOk,Bool.and_eq_true,decide_eq_true_eq] at ok
  exact ⟨ok.1.1,ok.1.2,opened_holds S D _ _ _ ok.2⟩

/-- **What an accepted run holds.** ONE execution, any prover; no assumption. Each receipt a window's
    closing coin samples is on its pass's root, for data on the store's root at the plan's unit. -/
theorem accepted_holds (S : Scheme) (D : Params) (σ : Strategy) (ω : Nat → Nat)
    (ok : verdict S D σ ω = some [true]) {t : Nat} (lt : t < D.windows) :
    ∀ u ∈ sampled S D t (window D (words S D σ ω) t), ∃ r data,
      receiptAt S D t (window D (words S D σ ω) t) u = some r ∧ r.Holds S D data :=
  (window_holds (accepts_window (accepted S D σ ω ok).2 lt)).2.2

/-- The opening a window's openings give its u-th receipt: the data, its path to the store's root and
    the receipt's path to its pass's root, at the first place the sample holds u. -/
def openingOf : List Nat → List Nat → Nat → Option (Nat × Nat × Nat)
  | u' :: us, d :: sp :: pp :: ws, u => if u' = u then some (d,sp,pp) else openingOf us ws u
  | _, _, _ => none

theorem opened_openingOf (S : Scheme) (D : Params) (at_ : Nat → Option Receipt) : ∀ (us ws : List Nat),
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
def StorePair.Collides (S : Scheme) (D : Params) (b : StorePair) : Prop :=
  b.data ≠ b.data' ∧ S.inStore D.storeRoot b.unit b.data b.path = true ∧
    S.inStore D.storeRoot b.unit b.data' b.path' = true

instance (S : Scheme) (D : Params) (b : StorePair) : Decidable (b.Collides S D) := by
  unfold StorePair.Collides; infer_instance

/-- The pair this run's u-th receipt of window t gives against a store: the data and path the run's
    openings message holds, and the store's datum at the unit with its path. -/
def storePair (S : Scheme) (D : Params) (store storePath : Nat → Nat) (σ : Strategy) (ω : Nat → Nat)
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
theorem store_or_break (S : Scheme) (D : Params) (store storePath : Nat → Nat)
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
theorem pass_or_break (S : Scheme) (D : Params) {r : Receipt} {d sp pp d' sp' pp' : Nat}
    (a : r.checks S D d sp pp = true) (b : r.checks S D d' sp' pp' = true) :
    S.receipt r.seed r.unit (S.sketch r.seed d) = S.receipt r.seed r.unit (S.sketch r.seed d') ∨
      (passPair S r d pp d' pp').Collides S := by
  simp only [Receipt.checks,Bool.and_eq_true] at a b
  by_cases same : S.receipt r.seed r.unit (S.sketch r.seed d) = S.receipt r.seed r.unit (S.sketch r.seed d')
  · exact .inl same
  · exact .inr ⟨same,a.2,b.2⟩

/-! Fixed before. A message is a function of the attester's coins before it. -/

/-- **The first m messages are fixed by the attester's coins among them**, those numbered up to m/2.
    Over the executions of one prover as the coins vary; no assumption. -/
theorem messages_fixed (S : Scheme) (D : Params) (σ : Strategy) (m : Nat) :
    (fun (ω : Nat → Nat) (j : Fin (m/2 + 1)) => ω j) ⟶[∞,0] (fun ω => logAt S D σ ω m) := by
  intro u w same
  refine turns_fixed _ fun pre a sub other xs => ?_
  have len := sub.length_le
  obtain ⟨k,-,rfl⟩ := List.mem_map.mp (sub.subset (List.mem_append_right pre List.mem_cons_self))
  simp only [List.length_append,List.length_singleton,moves,List.length_map,List.length_take] at len
  cases k with
  | prover => exact absurd rfl other
  | close => rfl
  | coin =>
    have := congrFun same ⟨coinNo pre.length,by unfold coinNo; omega⟩
    simp only at this
    simp [Kind.action,Action.respond,PrivateInput.respond,coins,this]

/-- The first m messages of the run are the messages of the log after m. -/
theorem transcript_take (S : Scheme) (D : Params) (σ : Strategy) (ω : Nat → Nat) (m : Nat) :
    (transcript S D σ ω).take m = said (logAt S D σ ω m) := by
  unfold transcript logAt moves
  rw [List.take_length,said_take,List.map_take]

/-- The words of message i of a run. -/
theorem words_getD (S : Scheme) (D : Params) (σ : Strategy) (ω : Nat → Nat) (i : Nat) :
    (words S D σ ω).getD i [] = dec (widthAt S i) (((transcript S D σ ω)[i]?).join.getD []) := by
  unfold words decs
  rw [List.getD_eq_getElem?_getD,List.getElem?_mapIdx,List.getElem?_map]
  cases (transcript S D σ ω)[i]? with
  | none => rfl
  | some y => cases y <;> rfl

/-- **The words of a message are fixed by the attester's coins up to it.** Two coin sequences that
    agree on the coins numbered up to (i + 1)/2 give message i the same words. -/
theorem words_fixed (S : Scheme) (D : Params) (σ : Strategy) (u w : Nat → Nat) (i : Nat)
    (same : ∀ j, 2 * j ≤ i + 1 → u j = w j) :
    (words S D σ u).getD i [] = (words S D σ w).getD i [] := by
  have log : logAt S D σ u (i+1) = logAt S D σ w (i+1) :=
    messages_fixed S D σ (i+1) (funext fun j => same j (by have := j.2; omega))
  have at_ : ∀ ω, (transcript S D σ ω)[i]? = (said (logAt S D σ ω (i+1)))[i]? := fun ω => by
    rw [← transcript_take,List.getElem?_take_of_lt (Nat.lt_succ_self i)]
  rw [words_getD,words_getD,at_ u,at_ w,log]

/-! The closing coin the verifier reads is the attester's. -/

theorem length_logAt (S : Scheme) (D : Params) (σ : Strategy) (ω : Nat → Nat) (m : Nat) :
    (logAt S D σ ω m).length = min m (4 * D.windows + 2) := by
  simp [logAt,moves,length_turns,kinds]

theorem length_said_logAt (S : Scheme) (D : Params) (σ : Strategy) (ω : Nat → Nat) (m : Nat) :
    (said (logAt S D σ ω m)).length = min m (4 * D.windows + 2) := by
  rw [logAt,length_said_turns]
  simp [moves,kinds]

/-- What the verifier reads of a coin: its low bits, as many as the coin's width. -/
def read (S : Scheme) (c : Nat) : Nat := unword (word S.coinWidth c)

/-- **A window's closing coin, as an accepted run's verifier reads it, is the attester's coin
    numbered 2t + 2.** ONE execution, any prover. -/
theorem closing_coin (S : Scheme) (D : Params) (σ : Strategy) (ω : Nat → Nat)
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
      turn σ "prover" (coins ω) [] (logAt S D σ ω (4 * t + 3)) (Kind.action S "prover" "attester" .coin) := by
    unfold logAt moves
    rw [List.take_add_one,kind]
    simp
  have len := length_logAt S D σ ω (4 * t + 3)
  have slen := length_said_logAt S D σ ω (4 * t + 3)
  rw [Nat.min_eq_left (by omega)] at len slen
  have args : (some [] :: said (logAt S D σ ω (4 * t + 3))).mapM id = some ([] :: ms.take (4 * t + 3)) := by
    rw [← transcript_take,eq_map_some all,← List.map_take]
    exact mapM_map_some ([] :: ms.take (4 * t + 3))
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
