module

public import constructions.ForcedReads.Expiry
public import security.Proofs.Dataflow
public import security.Definitions.Causality
public import security.Proofs.Finite

/-! What acceptance establishes for any prover, on Core's execution.

    ONE execution: the run of the graph is its turns one after another, and an accepted run's messages
    pass the check. Over the executions of one prover as the coins vary: which messages are fixed
    before which coin. No assumption anywhere. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.ForcedReads
open Verity Common
open Rounds Rounds.Execution Verity.Security

/-! Read the graph as a sequence of senders for the proofs about transcript prefixes. -/

/-- A coin of the verifier: fresh bits, as many as the width of the message it is (the turn reads the
    n − 1 messages before it). -/
def coinTurn (wd : List Nat) (v : Party) (n : Nat) : Local Ask n :=
  (.atParty v (.ask (.coin v (wd.getD (n-1) 0))) (fun bits _ => if bits.length = wd.getD (n-1) 0 then some bits else none))

/-- The turns of a chain for a sequence of senders: the prover's action, or a coin of the verifier at
    its message's width. -/
def movesOf (wd : List Nat) (A : ∀ n, Local Ask n) (senders : List Bool) (v : Party := "verifier") : List (∀ n, Local Ask n) :=
  senders.map fun prover => if prover then A else coinTurn wd v

def passProverTurn (S : Scheme) (passes : List (List Event)) (p : Party) (n : Nat) : Local Ask n :=
  .ofFn p (.ask (.plan p)) (encodedReply S passes)

theorem drop_cons {A : Type} {l : List A} {k : Nat} {a : A} {r : List A} (d : A) (h : l.drop k = a :: r) :
    l.getD k d = a ∧ l.drop (k+1) = r := by
  refine ⟨?_,by rw [← List.drop_drop,h]; rfl⟩
  have : (l.drop k)[0]? = l[k]? := by rw [List.getElem?_drop]; rfl
  rw [List.getD_eq_getElem?_getD,← this,h]; rfl

private theorem chain_pattern (S : Scheme) (passes : List (List Event)) (p v : Party) (k : Nat)
    (ts : List (Option Reply × (Widths → Nat)))
    (width : (passWidths S.widths passes).drop k = ts.map fun t => t.2 S.widths) :
    chain k ((ts.map (message S passes p v)).map (fun a n => (a n).native) ++
      [fun _ => .test v (test S passes)]) =
    chain k (movesOf (passWidths S.widths passes) (passProverTurn S passes p)
      (ts.map fun t => t.1.isSome) v ++ [fun _ => .test v (test S passes)]) := by
  induction ts generalizing k with
  | nil => rfl
  | cons t ts ih =>
    rw [List.map_cons] at width
    obtain ⟨now,rest⟩ := drop_cons 0 width
    specialize ih (k+1) rest
    simp only [movesOf] at ih
    simp only [movesOf, List.map_cons, List.cons_append, chain, ih]
    rcases t with ⟨_|r,w⟩
    · simp only [Option.isSome_none, Bool.false_eq_true, ite_false, coinTurn, Nat.add_sub_cancel, now]
      rfl
    · rfl

theorem passGraph_eq (S : Scheme) (passes : List (List Event)) (p v : Party)
    (σ : Strategy) (q : Party) (input : Nat → Provider Ask Id) (d : Message) :
    outcome σ q input d (passGraph S passes p v) =
    outcome σ q input d (chain 0 (movesOf (passWidths S.widths passes) (passProverTurn S passes p)
      (passTurns passes) v ++ [fun _ => .test v (test S passes)])) := by
  have hs : (pattern passes).map (fun t => t.1.isSome) = passTurns passes := by
    simp [pattern, passTurns, List.map_flatMap]
    rfl
  have hw : (passWidths S.widths passes).drop 0 = (pattern passes).map fun t => t.2 S.widths := by
    simp [pattern, passWidths, List.map_flatMap]
    rfl
  rw [outcome, outcome, outcomeOf, outcomeOf, passGraph, messages, live_history, chain_pattern S passes p v 0 _ hw, hs]

/-- Prefix of the same chain that passGraph executes, including prior passes' closes. -/
def passLogAt (S : Scheme) (passes : List (List Event)) (σ : Strategy) (ω : Nat → Nat) (m : Nat) : Log :=
  (movesOf (passWidths S.widths passes) (passProverTurn S passes "prover") ((passTurns passes).take m)).foldl
    (turn σ "prover" (coins ω) []) []

def logAt (S : Scheme) (events : List Event) := passLogAt S [events]

/-- Openings that pass: every sampled read is checked against a data word, a salt and an encoding
    among the words opened. -/
theorem opened_checks (S : Scheme) (reads : List Read) (ts ws : List Nat) (ok : opened S reads ts ws = true)
    (t : Nat) (mem : t ∈ ts) :
    ∃ r B salt E, reads[t]? = some r ∧ r.checks S B salt E = true ∧ B ∈ ws ∧ salt ∈ ws :=
  have ⟨B,salt,E,_,c,within⟩ := eachOpened_checks ok t mem
  have ⟨r,eq,c⟩ := (Option.any_eq_true ..).mp c
  ⟨r,B,salt,E,eq,c,within⟩

/-- The messages of a prover's run of passes, before the verdict. -/
def passTranscript (S : Scheme) (passes : List (List Event)) (σ : Strategy) (ω : Nat → Nat) : List (Option Message) :=
  said (passLogAt S passes σ ω (passTurns passes).length)

/-- Apply R to each selected read at its original key and commitment.
    Parsing must consume the transcript and every selected index must exist. -/
def ForallReads (S : Scheme) (R : Read → Prop) : List (List Event) → List (List Nat) → View → Prop
  | [], ms, _ => ms = []
  | es :: rest, ms, v => ∃ v' coin ws ms', view es ms {v with reads := []} = some (v',[coin] :: ws :: ms') ∧
      (∀ t ∈ S.sample coin v'.reads.length, ∃ r, v'.reads[t]? = some r ∧ R r) ∧
      ForallReads S R rest ms' v'

/-- R holds for the reads selected in all passes of this prover's actual run. -/
def EverySampledRead (S : Scheme) (passes : List (List Event)) (P : Strategy)
    (challenges : Nat → Nat) (R : Read → Prop) : Prop :=
  ∃ ms, (passTranscript S passes P challenges).mapM id = some ms ∧
    ForallReads S R passes (decs (widthAt (passWidths S.widths passes)) ms) {}

theorem acceptsPasses_holds (S : Scheme) : ∀ (passes : List (List Event)) (ms : List (List Nat)) (v : View),
    acceptsPasses S passes ms v = true →
      ForallReads S (fun r => ∃ B blind, r.Holds S B blind) passes ms v
  | [], [], _, _ => rfl
  | [], _ :: _, _, ok => by cases ok
  | es :: rest, ms, v, ok => by
    unfold acceptsPasses at ok
    split at ok
    · next v' coin ws ms' eq =>
      simp only [Bool.and_eq_true] at ok
      refine ⟨v',coin,ws,ms',eq,fun t mem => ?_,acceptsPasses_holds S rest ms' v' ok.2⟩
      obtain ⟨r,B,salt,E,at_,checks,_,_⟩ := opened_checks S v'.reads _ ws ok.1 t mem
      exact ⟨r,at_,B,salt,((Read.checks_iff S r B salt E).mp checks).1⟩
    · cases ok

/-- **An accepted run of passes fixes every pass's sampled digests.** ONE execution of Core's graph
    over the passes, any prover; no assumption: in every pass, every read the pass's own coin opens
    carries H(challenge, Encode(key, B)) under the commitment and key the block had when the read was named,
    for data B the commitment opens to. -/
theorem passes_fix_digests (S : Scheme) (passes : List (List Event)) (σ : Strategy) (ω : Nat → Nat)
    (ok : passVerdict S passes σ ω = some [true]) :
    EverySampledRead S passes σ ω (fun r => ∃ B blind, r.Holds S B blind) := by
  rw [passVerdict, passGraph_eq] at ok
  obtain ⟨ms,said,pass⟩ := chain_accepted (by decide) _ _ ok
  refine ⟨ms,?_,acceptsPasses_holds S passes _ _ pass⟩
  rw [passTranscript,passLogAt,List.take_length,said]
  exact mapM_map_some ms

/-- **Two openings of a read hold the same data, or the finder `findOpeningBreak` returns the two, a collision of
    the commitment.** ONE execution; break returned. -/
theorem same_data_or_collision (S : Scheme) (r : Read) (B salt B' salt' : Nat) (a : r.Holds S B salt)
    (b : r.Holds S B' salt') : B = B' ∨ (findOpeningBreak S.commit B salt B' salt').isSome = true := by
  by_cases e : B = B'
  · exact .inl e
  · exact .inr (findOpeningBreak_isSome e (a.1.symm.trans b.1))

/-! Fixed before. A message is a function of the coins of the verifier's turns before it. -/

section
variable (wd : List Nat) (A : ∀ n, Local Ask n) (party : ∀ n, (A n).party = "prover")
include party

/-- The verifier has at most one turn for each coin among the senders. -/
private theorem nextTurn_moves (σ : Strategy) (ω : Nat → Nat) : ∀ (bs : List Bool) (h : Log),
    nextTurn ((movesOf wd A bs).foldl (turn σ "prover" (coins ω) []) h) "verifier" ≤ nextTurn h "verifier" + bs.count false
  | [], _ => Nat.le_refl _
  | b :: bs, h => by
    refine Nat.le_trans (nextTurn_moves σ ω bs _) ?_
    rw [turn_eq]
    cases b <;> cases (some [] :: said h).mapM id <;>
      simp [nextTurn,List.countP_append,party,coinTurn] <;> omega

private theorem moves_fixed (σ : Strategy) (bs : List Bool) (N : Nat) (le : bs.count false ≤ N) :
    (fun (ω : Nat → Nat) (i : Fin N) => ω i) ⟶[∞,0]
      (fun ω => (movesOf wd A bs).foldl (turn σ "prover" (coins ω) []) []) := by
  intro u w same
  refine turns_fixed _ fun pre a ⟨rest,sub⟩ other xs => ?_
  obtain ⟨bs,_,split,first,_⟩ := List.map_eq_append_iff.mp sub.symm
  obtain ⟨before,_,rfl,rfl,one⟩ := List.map_eq_append_iff.mp first
  obtain ⟨b,rfl,rfl⟩ := List.map_eq_singleton_iff.mp one
  cases b with
  | true => exact absurd (party _) other
  | false =>
    have few := nextTurn_moves wd A party σ u before []
    have lt : nextTurn ((movesOf wd A before).foldl (turn σ "prover" (coins u) []) []) "verifier" < N := by
      rw [split] at le
      simp only [List.count_append,List.count_cons_self] at le
      simp only [nextTurn,List.countP_nil,Nat.zero_add] at few ⊢
      omega
    have := congrFun same ⟨_,lt⟩
    simp only [movesOf] at this
    simp [coinTurn,Local.respond,PrivateInput.respond,coins,this]

end

/-- One fixed prover, any number of passes. Later challenges cannot affect this prefix.
    Each verifier turn counts once, including the draw at a pass close. -/
theorem pass_messages_fixed (S : Scheme) (passes : List (List Event)) (σ : Strategy) (m N : Nat)
    (le : ((passTurns passes).take m).count false ≤ N) :
    (fun (ω : Nat → Nat) (i : Fin N) => ω i) ⟶[∞,0] (fun ω => passLogAt S passes σ ω m) :=
  moves_fixed _ (passProverTurn S passes "prover") (fun _ => rfl) σ _ N le

/-- **The first m messages are fixed by the coins of the verifier's turns among them.** Over the
    executions of one prover as the coins vary; derived from the run of the graph; no assumption. -/
theorem messages_fixed (S : Scheme) (events : List Event) (σ : Strategy) (m N : Nat)
    (le : ((turns events).take m).count false ≤ N) :
    (fun (ω : Nat → Nat) (i : Fin N) => ω i) ⟶[∞,0] (fun ω => logAt S events σ ω m) :=
  pass_messages_fixed S [events] σ m N (by simpa [passTurns] using le)

/-- The messages before event a. -/
def before (events : List Event) (a : Nat) : List Bool := (events.take a).flatMap Event.turns

/-- **A block's commitment is fixed before the coins of every later event.** If event a writes a block
    and event b comes later, the log up to and including the block's commitment does not vary with the
    first coin of event b (its key, when b writes or re-keys) or any later coin. Over the executions of
    one prover; no assumption. With `data_before_keys`, whose order of times is this order of events
    when times do not decrease along the sequence: under both rules, every credited block's commitment
    is fixed before every key in use. -/
theorem commitment_before_later_coins (S : Scheme) (events : List Event) (σ : Strategy) (a b x : Nat)
    (lt : a < b) (wr : events[a]? = some (.write x)) :
    (fun (ω : Nat → Nat) (i : Fin ((before events b).count false)) => ω i) ⟶[∞,0]
      (fun ω => logAt S events σ ω ((before events a).length + 1)) := by
  apply messages_fixed
  obtain ⟨ha,hx⟩ := List.getElem?_eq_some_iff.mp wr
  have split : events = events.take a ++ .write x :: events.drop (a+1) := by
    rw [← hx,← List.drop_eq_getElem_cons ha,List.take_append_drop]
  have first : turns events = before events a ++ (true :: false ::
      ((events.drop (a+1)).flatMap Event.turns ++ [false,true])) := by
    conv => lhs; rw [turns,split]
    simp [before,Event.turns,Event.pattern]
  have later : before events b = before events a ++ ((events.take b).drop a).flatMap Event.turns := by
    rw [before,before,← List.flatMap_append]
    congr 1
    have := List.take_append_drop a (events.take b)
    rw [List.take_take,Nat.min_eq_left (Nat.le_of_lt lt)] at this
    exact this.symm
  rw [first,List.take_length_add_append,later,List.count_append,List.count_append]
  simp

/-- **Under both rules, a credited block's commitment is fixed before every key in use.** For a
    sequence whose times do not decrease, at any moment up to the horizon: the write that committed a
    credited block x's data and the write or re-key that drew block y's key in use are events a and b
    of the sequence, and in the run of any prover the log up to and including x's commitment does
    not vary with y's key (the first coin of event b) or any later coin. Over the executions of one
    prover; no assumption. -/
theorem credited_commitment_before_key (S : Scheme) (es : Timed) (sorted : es.Pairwise fun a b => a.1 ≤ b.1)
    (σ : Strategy) {P T t x y d k : Nat} (r1 : KeysExpire es P T) (le : t ≤ T) (credited : Credited P es x t)
    (mem : y ∈ blocks es) (dx : dataTime es x t = some d) (ky : keyTime es y t = some k) :
    ∃ a b : Nat, es[a]? = some (d,Event.write x) ∧
      (es[b]? = some (k,Event.write y) ∨ es[b]? = some (k,Event.rekey y)) ∧
      (fun (ω : Nat → Nat) (i : Fin ((before (es.map (·.2)) b).count false)) => ω i) ⟶[∞,0]
        (fun ω => logAt S (es.map (·.2)) σ ω ((before (es.map (·.2)) a).length + 1)) := by
  obtain ⟨a,b,ab,ha,hb⟩ := write_before_key sorted dx ky (data_before_keys r1 le x credited y mem d k dx ky)
  exact ⟨a,b,ha,hb,commitment_before_later_coins S _ σ a b x ab (by simp [List.getElem?_map,ha])⟩

end Constructions.ForcedReads
