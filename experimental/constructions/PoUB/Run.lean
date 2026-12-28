import constructions.PoUB.Honest
import security.Proofs.Dataflow

/-! The run of the graph against any strategy: its turns one after another, an accepted run's
    messages, and which messages the coins before them fix. ONE execution each, or the executions
    of one strategy as the coins vary; no assumption. -/
set_option autoImplicit false
namespace Constructions.PoUB
open Verity Rounds Rounds.Execution

variable {I : Inputs}

/-- The replies a log records, in order. -/
def said (h : Log) : List (Option Message) := h.filterMap fun
  | .turn _ _ _ y => some y
  | .choice .. => none

/-- One turn of a chain against a strategy: the action reads the graph's input and every reply so far. -/
def turn (σ : Strategy) (p : Party) (input : Nat → Provider I Id) (h : Log) (a : ∀ n, Action I n) : Log :=
  ((σ.record p input (a (h.length + 1)) ((some [] :: said h).mapM id)).run h).2

private def snoc {k : Nat} (x : Fin (k+1) → Option Message) (y : Option Message) : Fin (k+2) → Option Message :=
  fun j => if h : j.val < k+1 then x ⟨j.val,h⟩ else y

private theorem ofFn_snoc {k : Nat} (x : Fin (k+1) → Option Message) (y : Option Message) :
    List.ofFn (snoc x y) = List.ofFn x ++ [y] := by
  rw [List.ofFn_succ_last]
  congr 1
  · congr 1; funext i; simp [snoc]
  · simp [snoc]

private theorem play_chain (σ : Strategy) (p : Party) (input : Nat → Provider I Id)
    (acts : List (∀ n, Action I n)) : ∀ (k : Nat) (h : Log) (x : Fin (k+1) → Option Message),
    k = h.length → List.ofFn x = some [] :: said h →
    ((σ.play p input (chain k acts) x).run h).2 = acts.foldl (turn σ p input) h ∧
    ((σ.play p input (chain k acts) x).run h).1 () =
      ((some [] :: said (acts.foldl (turn σ p input) h))[h.length + acts.length]?).join := by
  induction acts with
  | nil =>
    intro k h x hk inv
    subst hk
    refine ⟨rfl,?_⟩
    simp only [List.foldl_nil,List.length_nil,Nat.add_zero]
    rw [← inv]
    show x (Fin.last _) = ((List.ofFn x)[h.length]?).join
    rw [List.getElem?_ofFn]
    simp [Fin.last]
  | cons a as ih =>
    intro k h x hk inv
    subst hk
    have args : (fun i => x ((Vector.ofFn id).get i)) = x := by funext i; simp [Vector.get]; rfl
    have step : ((σ.play p input (chain h.length (a :: as)) x).run h) =
        ((σ.play p input (chain (h.length + 1) as)
          (snoc x ((σ.record p input (a (h.length + 1)) ((some [] :: said h).mapM id)).run h).1)).run
            (turn σ p input h a)) := by
      simp only [Strategy.play,interactFlow,chain,Dataflow.step,Dataflow.foldM,Dataflow.foldM_rewire]
      rw [show (x ∘ (Vector.ofFn id).get) = x from args]
      have env : ∀ y : Option Message, ((Sum.elim x fun _ => y) ∘ fun j : Fin (h.length + 1 + 1) =>
          if c : j.val < h.length + 1 then Sum.inl ⟨j.val,c⟩ else Sum.inr ()) = snoc x y := by
        intro y; funext j
        simp only [snoc,Function.comp]
        split <;> rfl
      simp only [turn,inv,StateT.run_bind,env]
      rfl
    have len : (turn σ p input h a).length = h.length + 1 := by simp [turn,Strategy.record,StateT.run]
    have next := ih (h.length + 1) (turn σ p input h a)
      (snoc x ((σ.record p input (a (h.length + 1)) ((some [] :: said h).mapM id)).run h).1) len.symm (by
      rw [ofFn_snoc,inv]
      simp [turn,Strategy.record,StateT.run,said,List.filterMap_append])
    rw [step]
    refine ⟨next.1,?_⟩
    rw [next.2,len]
    simp [List.foldl_cons,Nat.add_assoc,Nat.add_comm 1]

theorem record_fst (σ : Strategy) (p : Party) (input : Nat → Provider I Id) {n : Nat} (op : Action I n)
    (args : Option (List Message)) (h : Log) : (σ.record p input op args h).1 = args.bind fun xs =>
      if op.party == p then σ (delivered p h ++ [xs]) else op.respond (input (nextTurn h op.party)) xs := rfl

/-- The reply of a turn. -/
def reply (σ : Strategy) (p : Party) (input : Nat → Provider I Id) (h : Log) (a : ∀ n, Action I n) :
    Option Message := ((σ.record p input (a (h.length + 1)) ((some [] :: said h).mapM id)).run h).1

theorem turn_eq (σ : Strategy) (p : Party) (input : Nat → Provider I Id) (h : Log) (a : ∀ n, Action I n) :
    turn σ p input h a = h ++ [.turn (nextTurn h (a (h.length + 1)).party) (a (h.length + 1)).party
      ((some [] :: said h).mapM id) (reply σ p input h a)] := rfl

theorem said_turn (σ : Strategy) (p : Party) (input : Nat → Provider I Id) (h : Log) (a : ∀ n, Action I n) :
    said (turn σ p input h a) = said h ++ [reply σ p input h a] := by
  simp [turn,reply,Strategy.record,StateT.run,said,List.filterMap_append]

/-- The log after the first m messages of a strategy's run. -/
def logAt (S : Scheme) (D : Session) (σ : Strategy) (ω : Nat → Nat) (m : Nat) : Log :=
  (moves S "prover" "attester" ((kinds D.windows).take m)).foldl (turn σ "prover" (coins ω)) []

/-- The messages of a strategy's run, before the verdict; none where a party aborted. -/
def transcript (S : Scheme) (D : Session) (σ : Strategy) (ω : Nat → Nat) : List (Option Message) :=
  said (logAt S D σ ω (kinds D.windows).length)

/-- The words of every message of a strategy's run, an aborted message's none. -/
def words (S : Scheme) (D : Session) (σ : Strategy) (ω : Nat → Nat) : List (List Nat) :=
  decs S ((transcript S D σ ω).map fun m => m.getD [])

/-- **An accepted run's messages pass the verifier's check.** ONE execution, any strategy; no
    assumption. -/
theorem accepted (S : Scheme) (D : Session) (σ : Strategy) (ω : Nat → Nat)
    (ok : verdict S D σ ω = some [true]) :
    (∃ ms, (transcript S D σ ω).mapM id = some ms) ∧ accepts S D (words S D σ ω) = true := by
  unfold verdict graph at ok
  generalize acts : moves S "prover" "attester" (kinds D.windows) = as at ok
  have run := (play_chain σ "prover" (coins ω) (as ++ [fun _ => .test "verifier" fun xs =>
    accepts S D (decs S xs.tail)]) 0 [] (fun _ => some []) rfl (by simp [said])).2
  rw [run,List.foldl_append,List.foldl_cons,List.foldl_nil,said_turn] at ok
  have len : ∀ (bs : List (∀ n, Action Ask n)) (h : Log),
      (said (bs.foldl (turn σ "prover" (coins ω)) h)).length = (said h).length + bs.length := by
    intro bs
    induction bs with
    | nil => intro h; rfl
    | cons a bs ih => intro h; rw [List.foldl_cons,ih,said_turn]; simp; omega
  have len' : (said (as.foldl (turn σ "prover" (coins ω)) [])).length = as.length := by
    simpa [said] using len as []
  have full : transcript S D σ ω = said (as.foldl (turn σ "prover" (coins ω)) []) := by
    unfold transcript logAt
    rw [List.take_length,acts]
  unfold words
  rw [full]
  generalize as.foldl (turn σ "prover" (coins ω)) [] = L at ok len' ⊢
  simp only [List.length_nil,Nat.zero_add,List.length_append,List.length_singleton,List.getElem?_cons_succ] at ok
  rw [List.getElem?_append_right (by rw [len']; exact Nat.le_refl _),len',Nat.sub_self] at ok
  simp only [List.getElem?_cons_zero,Option.join_some,reply] at ok
  cases all : (said L).mapM id with
  | none => simp [StateT.run,all,record_fst] at ok
  | some ms =>
    have same : (said L).map (fun m => m.getD []) = ms := by
      clear ok len'
      generalize said L = xs at all
      induction xs generalizing ms with
      | nil => simp at all; simp [all]
      | cons x xs ih =>
        cases x with
        | none => simp at all
        | some m =>
          cases rest : xs.mapM id with
          | none => simp [List.mapM_cons,rest] at all
          | some ms' =>
            simp [List.mapM_cons,rest] at all
            subst all
            simp [ih ms' rest]
    rw [same]
    refine ⟨⟨ms,rfl⟩,?_⟩
    simp [StateT.run,all,record_fst,Action.test,Action.respond,PrivateInput.respond] at ok
    change some [accepts S D (decs S ms)] = some [true] at ok
    simpa using ok

end Constructions.PoUB
