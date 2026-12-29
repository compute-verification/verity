import constructions.ForcedReads.Expiry
import security.Proofs.Dataflow
import security.Definitions.Causality
import security.Proofs.Finite

/-! What acceptance establishes for any prover, on Core's execution.

    ONE execution: what an accepted run fixes, and two openings of one read. Over the executions of one prover as the
    coins vary: which messages are fixed before which coin. No assumption anywhere. -/
set_option autoImplicit false
namespace Constructions.ForcedReads
open Verity Common
open Rounds Rounds.Execution Verity.Security

variable {I : Inputs}

/-- The log of a prover's run of one pass after its first m messages. -/
def logAt (S : Scheme) (events : List Event) (σ : Strategy) (ω : Nat → Nat) (m : Nat) : Log :=
  (movesOf (passWidths S.widths [events]) (proverTurn S [events] "prover") "verifier" ((turns events).take m)).foldl (turn σ "prover" (coins ω) []) []

/-- Openings that pass: every sampled read is checked against a data word, a salt and an encoding
    among the words opened. -/
theorem opened_checks (S : Scheme) (reads : List Read) (ts ws : List Nat) (ok : opened S reads ts ws = true)
    (t : Nat) (mem : t ∈ ts) :
    ∃ r B salt E, reads[t]? = some r ∧ r.checks S B salt E = true ∧ B ∈ ws ∧ salt ∈ ws :=
  have ⟨B,salt,E,_,c,within⟩ := eachOpened_checks ok t mem
  have ⟨r,eq,c⟩ := (Option.any_eq_true ..).mp c
  ⟨r,B,salt,E,eq,c,within⟩

/-- What the check of the passes establishes, pass by pass: the pass's messages parse into a view from the
    commitments and keys the view held when the pass began, and every read the pass's own coin picks has data
    and a salt for which its relation holds. -/
def PassesHold (S : Scheme) : List (List Event) → List (List Nat) → View → Prop
  | [], _, _ => True
  | es :: rest, ms, v => ∃ v' coin ws ms', view es ms {v with reads := []} = some (v',[coin] :: ws :: ms') ∧
      (∀ t ∈ S.sample coin v'.reads.length, ∃ r B salt, v'.reads[t]? = some r ∧ r.Holds S B salt) ∧ PassesHold S rest ms' v'

theorem accepts_holds (S : Scheme) : ∀ (passes : List (List Event)) (ms : List (List Nat)) (v : View),
    acceptsPasses S passes ms v = true → PassesHold S passes ms v
  | [], _, _, _ => trivial
  | es :: rest, ms, v, ok => by
    unfold acceptsPasses at ok
    split at ok
    · next v' coin ws ms' eq =>
      simp only [Bool.and_eq_true] at ok
      refine ⟨v',coin,ws,ms',eq,fun t mem => ?_,accepts_holds S rest ms' v' ok.2⟩
      obtain ⟨r,B,salt,E,at_,checks,_,_⟩ := opened_checks S v'.reads _ ws ok.1 t mem
      exact ⟨r,B,salt,at_,((Read.checks_iff S r B salt E).mp checks).1⟩
    · cases ok

/-- **An accepted run fixes every pass's sampled digests**, for ANY prover: every message was sent, and in
    every pass every read the pass's own coin picks carries H(seed, Encode(key, B)), under the commitment and
    key its block had when the read was named, for data B the commitment opens to (`PassesHold`,
    `Read.Holds`). ONE execution of Core's graph over the passes; no assumption. -/
theorem passes_fix_digests (S : Scheme) (passes : List (List Event)) (σ : Strategy) (ω : Nat → Nat)
    (ok : passVerdict S passes σ ω = some [true]) : ∃ ms : List Message,
      said ((movesOf (passWidths S.widths passes) (proverTurn S passes "prover") "verifier" (passTurns passes)).foldl
        (turn σ "prover" (coins ω) []) []) = ms.map some ∧
      PassesHold S passes (decs (widthAt (passWidths S.widths passes)) ms) {} := by
  obtain ⟨ms,sent,pass⟩ := chain_accepted (by decide) _ _ ok
  exact ⟨ms,sent,accepts_holds S passes _ _ pass⟩

/-- **Two openings of a read hold the same data, or the finder `findOpeningBreak` returns the two, a collision of
    the commitment.** ONE execution; break returned. -/
theorem same_data_or_collision (S : Scheme) (r : Read) (B salt B' salt' : Nat) (a : r.Holds S B salt)
    (b : r.Holds S B' salt') : B = B' ∨ (findOpeningBreak S.commit B salt B' salt').isSome = true := by
  by_cases e : B = B'
  · exact .inl e
  · exact .inr (findOpeningBreak_isSome e (a.1.symm.trans b.1))

/-! Fixed before. A message is a function of the coins of the verifier's turns before it. -/

/-- The verifier has at most one turn for each coin among the senders. -/
private theorem nextTurn_moves (S : Scheme) (events : List Event) (σ : Strategy) (ω : Nat → Nat) : ∀ (bs : List Bool) (h : Log),
    nextTurn ((movesOf (passWidths S.widths [events]) (proverTurn S [events] "prover") "verifier" bs).foldl (turn σ "prover" (coins ω) []) h) "verifier" ≤ nextTurn h "verifier" + bs.count false
  | [], _ => Nat.le_refl _
  | b :: bs, h => by
    refine Nat.le_trans (nextTurn_moves S events σ ω bs _) ?_
    rw [turn_eq]
    cases b <;> cases (some [] :: said h).mapM id <;>
      simp [nextTurn,List.countP_append,proverTurn,coinTurn] <;> omega

/-- **The first m messages are fixed by the coins of the verifier's turns among them.** Over the
    executions of one prover as the coins vary; derived from the run of the graph; no assumption. -/
theorem messages_fixed (S : Scheme) (events : List Event) (σ : Strategy) (m N : Nat)
    (le : ((turns events).take m).count false ≤ N) :
    (fun (ω : Nat → Nat) (i : Fin N) => ω i) ⟶[∞,0] (fun ω => logAt S events σ ω m) := by
  intro u w same
  refine turns_fixed _ fun pre a ⟨rest,sub⟩ other xs => ?_
  obtain ⟨bs,_,split,first,_⟩ := List.map_eq_append_iff.mp sub.symm
  obtain ⟨before,_,rfl,rfl,one⟩ := List.map_eq_append_iff.mp first
  obtain ⟨b,rfl,rfl⟩ := List.map_eq_singleton_iff.mp one
  cases b with
  | true => exact absurd rfl other
  | false =>
    have few := nextTurn_moves S events σ u before []
    have lt : nextTurn ((movesOf (passWidths S.widths [events]) (proverTurn S [events] "prover") "verifier" before).foldl (turn σ "prover" (coins u) []) []) "verifier" < N := by
      rw [split] at le
      simp only [List.count_append,List.count_cons_self] at le
      simp only [nextTurn,List.countP_nil,Nat.zero_add] at few ⊢
      omega
    have := congrFun same ⟨_,lt⟩
    simp only [movesOf] at this
    simp [coinTurn,Action.respond,PrivateInput.respond,coins,this]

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
    simp [before,Event.turns]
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
