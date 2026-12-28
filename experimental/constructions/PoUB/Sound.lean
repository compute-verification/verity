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
  (window_holds (accepts_window (accepted S D σ ω ok) lt)).2.2

/-- A break of the store's commitment: two data on one root at one unit. -/
def StoreBreak (S : Scheme) (D : Session) : Prop :=
  ∃ g d d' π π', d ≠ d' ∧ S.inStore D.storeRoot g d π = true ∧ S.inStore D.storeRoot g d' π' = true

/-- **The opened data is the store's, or the store's commitment is broken.** For any store with a
    path for every unit: a receipt that holds of some data is the receipt of the store's unit's
    sketch, or the two openings are a break, returned. -/
theorem store_or_break (S : Scheme) (D : Session) (store : Nat → Nat)
    (stored : ∀ g, ∃ π, S.inStore D.storeRoot g (store g) π = true) {r : Receipt} {data : Nat}
    (holds : r.Holds S D data) :
    (∃ π, S.inPass r.root r.position (S.receipt r.seed r.unit (S.sketch r.seed (store r.unit))) π = true) ∨
      StoreBreak S D := by
  obtain ⟨⟨π,a⟩,b⟩ := holds
  obtain ⟨π',c⟩ := stored r.unit
  by_cases same : data = store r.unit
  · exact .inl (same ▸ b)
  · exact .inr ⟨r.unit,data,store r.unit,π,π',same,a,c⟩

/-! Fixed before. A message is a function of the attester's coins before it. -/

/-- The attester's turns among the first m messages. -/
def coinsBefore (n m : Nat) : Nat := ((kinds n).take m).countP (· != .prover)

private theorem nextTurn_other (h : Log) (i : Nat) (r q : Party) (args : Option (List Message))
    (y : Option Message) (ne : r ≠ q) : nextTurn (h ++ [.turn i r args y]) q = nextTurn h q := by
  cases args <;> simp [nextTurn,List.countP_append,ne]

private theorem nextTurn_le (h : Log) (e : Delivery) (q : Party) : nextTurn (h ++ [e]) q ≤ nextTurn h q + 1 := by
  unfold nextTurn
  rw [List.countP_append]
  exact Nat.add_le_add_left List.countP_le_length _

private theorem turns_fixed (S : Scheme) (D : Session) (σ : Strategy) (u w : Nat → Nat) :
    ∀ (ks : List Kind) (h : Log), (∀ i, i < nextTurn h "attester" + ks.countP (· != .prover) → u i = w i) →
      (moves S D "prover" "attester" ks).foldl (turn σ "prover" (coins u)) h =
        (moves S D "prover" "attester" ks).foldl (turn σ "prover" (coins w)) h := by
  intro ks
  induction ks with
  | nil => intro _ _; rfl
  | cons k ks ih =>
    intro h same
    simp only [moves,List.map_cons,List.foldl_cons]
    have e : turn σ "prover" (coins u) h (Kind.action S D "prover" "attester" k) =
        turn σ "prover" (coins w) h (Kind.action S D "prover" "attester" k) := by
      cases k with
      | prover => simp [turn_eq,reply,StateT.run,record_fst,Kind.action]
      | close => simp [turn_eq,reply,StateT.run,record_fst,Kind.action,Action.respond,PrivateInput.respond]
      | coin =>
        have := same (nextTurn h "attester") (by simp)
        simp [turn_eq,reply,StateT.run,record_fst,Kind.action,Action.respond,PrivateInput.respond,coins,this]
    rw [e]
    apply ih
    intro i lt
    apply same
    rw [turn_eq] at lt
    cases k with
    | prover =>
      have := nextTurn_other h (nextTurn h (Kind.action S D "prover" "attester" .prover (h.length + 1)).party)
        "prover" "attester" ((some [] :: said h).mapM id)
        (reply σ "prover" (coins w) h (Kind.action S D "prover" "attester" .prover)) (by decide)
      have c : (Kind.prover :: ks).countP (· != .prover) = ks.countP (· != .prover) := by simp
      rw [c]
      change i < nextTurn (h ++ [.turn _ "prover" _ _]) "attester" + _ at lt
      omega
    | close =>
      have := nextTurn_le h (.turn (nextTurn h (Kind.action S D "prover" "attester" .close (h.length + 1)).party)
        (Kind.action S D "prover" "attester" .close (h.length + 1)).party ((some [] :: said h).mapM id)
        (reply σ "prover" (coins w) h (Kind.action S D "prover" "attester" .close))) "attester"
      have c : (Kind.close :: ks).countP (· != .prover) = ks.countP (· != .prover) + 1 := by simp
      rw [c]
      omega
    | coin =>
      have := nextTurn_le h (.turn (nextTurn h (Kind.action S D "prover" "attester" .coin (h.length + 1)).party)
        (Kind.action S D "prover" "attester" .coin (h.length + 1)).party ((some [] :: said h).mapM id)
        (reply σ "prover" (coins w) h (Kind.action S D "prover" "attester" .coin))) "attester"
      have c : (Kind.coin :: ks).countP (· != .prover) = ks.countP (· != .prover) + 1 := by simp
      rw [c]
      omega

/-- **The first m messages are fixed by the attester's coins among them.** Over the executions of one
    strategy as the coins vary; derived from the run of the graph; no assumption. -/
theorem fixed_before (S : Scheme) (D : Session) (σ : Strategy) (m : Nat) :
    (fun (ω : Nat → Nat) (i : Fin (coinsBefore D.windows m)) => ω i) ⟶[∞,0] (fun ω => logAt S D σ ω m) := by
  intro u w same
  apply turns_fixed
  intro i lt
  simp [nextTurn] at lt
  exact congrFun same ⟨i,lt⟩

private theorem said_fold (σ : Strategy) (ω : Nat → Nat) : ∀ (as : List (∀ n, Action Ask n)) (h : Log),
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
  obtain ⟨l,eq,len⟩ := said_fold σ ω (((kinds D.windows).take m).map (Kind.action S D "prover" "attester")) []
  obtain ⟨l',eq',len'⟩ := said_fold σ ω (((kinds D.windows).drop m).map (Kind.action S D "prover" "attester"))
    ((((kinds D.windows).take m).map (Kind.action S D "prover" "attester")).foldl (turn σ "prover" (coins ω)) [])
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
    (words S D σ ω).getD i [] = dec (widthAt S D i) (((transcript S D σ ω)[i]?).join.getD []) := by
  unfold words decs
  rw [List.getD_eq_getElem?_getD,List.getElem?_mapIdx,List.getElem?_map]
  cases (transcript S D σ ω)[i]? with
  | none => rfl
  | some y => cases y <;> rfl

/-- **The words of a message are fixed by the attester's coins up to it.** Two coin sequences that
    agree on the attester's turns among the first i + 1 messages give message i the same words. -/
theorem words_fixed (S : Scheme) (D : Session) (σ : Strategy) (u w : Nat → Nat) (i : Nat)
    (same : ∀ j, j < coinsBefore D.windows (i+1) → u j = w j) :
    (words S D σ u).getD i [] = (words S D σ w).getD i [] := by
  have log : logAt S D σ u (i+1) = logAt S D σ w (i+1) :=
    fixed_before S D σ (i+1) (funext fun j => same j j.2)
  have at_ : ∀ ω, (transcript S D σ ω)[i]? = (said (logAt S D σ ω (i+1)))[i]? := fun ω => by
    rw [← transcript_take,List.getElem?_take_of_lt (Nat.lt_succ_self i)]
  rw [words_getD,words_getD,at_ u,at_ w,log]

end Constructions.PoUB
