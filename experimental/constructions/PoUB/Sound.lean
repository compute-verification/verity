import constructions.PoUB.Run
import constructions.Common.Break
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

/-- **The finder of a run's store break**, against a store: the data the run's openings message gives its
    u-th receipt of window t and the store's datum at that unit, where they differ and both open the
    store's root there. -/
def storePair (S : Scheme) (D : Params) (store storePath : Nat → Nat) (σ : Strategy) (ω : Nat → Nat)
    (t u : Nat) : Option (Opened fun (_ : Unit) => S.inStore) := do
  let w := window D (words S D σ ω) t
  let r ← receiptAt S D t w u
  let (d,sp,_) ← openingOf (sampled S D t w) w.openings u
  if h : d ≠ store r.unit ∧ S.inStore D.storeRoot r.unit d sp = true ∧
      S.inStore D.storeRoot r.unit (store r.unit) (storePath r.unit) = true then
    some ⟨((),D.storeRoot,r.unit),d,store r.unit,sp,storePath r.unit,h.1,h.2.1,h.2.2⟩
  else none

/-- The break the finder returns is of the store's root at the receipt's unit: the run's opening of the
    receipt on the left, the store's on the right. -/
theorem storePair_mem {S : Scheme} {D : Params} {store storePath : Nat → Nat} {σ : Strategy} {ω : Nat → Nat} {t u : Nat}
    {b : Opened fun (_ : Unit) => S.inStore} (h : storePair S D store storePath σ ω t u = some b) :
    ∃ r pp, receiptAt S D t (window D (words S D σ ω) t) u = some r ∧
      openingOf (sampled S D t (window D (words S D σ ω) t)) (window D (words S D σ ω) t).openings u =
        some (b.left,b.leftOpening,pp) ∧
      b.commitment = ((),D.storeRoot,r.unit) ∧ b.right = store r.unit ∧ b.rightOpening = storePath r.unit := by
  obtain ⟨r,a,h⟩ := Option.bind_eq_some_iff.mp h
  obtain ⟨⟨d,sp,pp⟩,o,h⟩ := Option.bind_eq_some_iff.mp h
  dsimp only at h
  split at h
  · cases h
    exact ⟨r,pp,a,o,rfl,rfl,rfl⟩
  · cases h

/-- **The opened data is the store's, or this run's opening collides with the store's.** ONE
    execution, any prover, no assumption. For any store with a path `storePath g` for each unit g,
    each receipt a closing coin samples is opened by the run's openings message to data d with paths
    sp and pp; either d is the store's datum at the unit, so the receipt of the store's sketch is on
    the pass's root by pp, or the finder `storePair` of this run returns a collision of the store's
    commitment. -/
theorem store_or_break (S : Scheme) (D : Params) (store storePath : Nat → Nat)
    (stored : ∀ g, S.inStore D.storeRoot g (store g) (storePath g) = true) (σ : Strategy) (ω : Nat → Nat)
    (ok : verdict S D σ ω = some [true]) {t : Nat} (lt : t < D.windows) {u : Nat}
    (mem : u ∈ sampled S D t (window D (words S D σ ω) t)) :
    ∃ r d sp pp, receiptAt S D t (window D (words S D σ ω) t) u = some r ∧
      openingOf (sampled S D t (window D (words S D σ ω) t)) (window D (words S D σ ω) t).openings u =
        some (d,sp,pp) ∧
      (S.inPass r.seed r.root r.position (S.receipt r.seed r.unit (S.sketch r.seed (store r.unit))) pp = true ∨
        (storePair S D store storePath σ ω t u).isSome = true) := by
  have w := (accepts_window (accepted S D σ ω ok).2 lt)
  simp only [windowOk,Bool.and_eq_true] at w
  obtain ⟨r,d,sp,pp,a,o,c⟩ := opened_openingOf S D _ _ _ w.2 u mem
  refine ⟨r,d,sp,pp,a,o,?_⟩
  simp only [Receipt.checks,Bool.and_eq_true] at c
  by_cases same : d = store r.unit
  · exact .inl (same ▸ c.2)
  · refine .inr ?_
    simp only [storePair,a,sampled,o,Option.bind_eq_bind,Option.bind_some]
    rw [dite_eq_left ⟨same,c.1,stored r.unit⟩]
    rfl

/-- **The finder of a pass's break**, from two openings of one receipt: the receipt values of their data,
    where they differ and both open the pass's root at the receipt's position under its seed. -/
def passPair (S : Scheme) (r : Receipt) (d pp d' pp' : Nat) : Option (Opened S.inPass) :=
  if h : S.receipt r.seed r.unit (S.sketch r.seed d) ≠ S.receipt r.seed r.unit (S.sketch r.seed d') ∧
      S.inPass r.seed r.root r.position (S.receipt r.seed r.unit (S.sketch r.seed d)) pp = true ∧
      S.inPass r.seed r.root r.position (S.receipt r.seed r.unit (S.sketch r.seed d')) pp' = true then
    some ⟨(r.seed,r.root,r.position),_,_,pp,pp',h.1,h.2.1,h.2.2⟩
  else none

/-- The break the finder returns is of the receipt's root and position, at the two openings' values. -/
theorem passPair_mem {S : Scheme} {r : Receipt} {d pp d' pp' : Nat} {b : Opened S.inPass}
    (h : passPair S r d pp d' pp' = some b) : b.commitment = (r.seed,r.root,r.position) ∧
      b.left = S.receipt r.seed r.unit (S.sketch r.seed d) ∧ b.leftOpening = pp ∧
      b.right = S.receipt r.seed r.unit (S.sketch r.seed d') ∧ b.rightOpening = pp' := by
  unfold passPair at h
  split at h
  · cases h
    exact ⟨rfl,rfl,rfl,rfl,rfl⟩
  · cases h

/-- **One receipt value at a position, or the two openings collide.** Two openings of one receipt
    that both check give the same receipt value, or the finder `passPair` of the two returns a collision
    of the pass's commitment. The two openings are the caller's: `continuations_or_break` (`Breaks.lean`)
    takes them from two continuations of one prover's run. -/
theorem pass_or_break (S : Scheme) (D : Params) {r : Receipt} {d sp pp d' sp' pp' : Nat}
    (a : r.checks S D d sp pp = true) (b : r.checks S D d' sp' pp' = true) :
    S.receipt r.seed r.unit (S.sketch r.seed d) = S.receipt r.seed r.unit (S.sketch r.seed d') ∨
      (passPair S r d pp d' pp').isSome = true := by
  simp only [Receipt.checks,Bool.and_eq_true] at a b
  by_cases same : S.receipt r.seed r.unit (S.sketch r.seed d) = S.receipt r.seed r.unit (S.sketch r.seed d')
  · exact .inl same
  · exact .inr (by rw [passPair,dite_eq_left ⟨same,a.2,b.2⟩]; rfl)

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
  have wd : widthAt S (4 * t + 3) = S.coinWidth := by unfold widthAt; split <;> first | rfl | omega
  have no : coinNo (4 * t + 3) = 2 * t + 2 := by unfold coinNo; omega
  have sent := eq_map_some all
  have msg : (transcript S D σ ω)[4 * t + 3]? = some (some (word S.coinWidth (ω (2 * t + 2)))) := by
    rw [sent,List.getElem?_map]
    unfold transcript logAt at sent
    rw [List.take_length] at sent
    obtain ⟨g,-,at_⟩ := message_at sent (4 * t + 3) (Kind.action S "prover" "attester" .coin)
      (by rw [moves,List.getElem?_map,kind]; rfl)
    rw [at_]
    simp [Kind.action,Action.respond,PrivateInput.respond,coins,wd,no]
    change Option.bind (some _) _ = _
    simp [length_word]
  rw [closingIx,words_getD,msg]
  rw [wd]
  exact head_dec_word _ _

end Constructions.PoUB
