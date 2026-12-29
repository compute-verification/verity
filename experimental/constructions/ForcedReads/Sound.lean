import constructions.ForcedReads.Expiry
import security.Proofs.Dataflow
import security.Definitions.Causality
import security.Proofs.Finite

/-! What acceptance establishes for any prover, on Core's execution.

    ONE execution: the run of the graph is its turns one after another, and an accepted run's messages
    pass the check. Over the executions of one prover as the coins vary: which messages are fixed
    before which coin. No assumption anywhere. -/
set_option autoImplicit false
namespace Constructions.ForcedReads
open Verity Common
open Rounds Rounds.Execution Verity.Security

variable {I : Inputs}

/-- The protocol's turns before the verdict, for a sequence of senders. -/
def moves (S : Scheme) (passes : List (List Event)) (senders : List Bool) : List (∀ n, Action Ask n) :=
  movesOf (passWidths S.widths passes) (proverTurn S passes "prover") senders

/-- The log of a prover's run of passes after its first m messages. -/
def passLogAt (S : Scheme) (passes : List (List Event)) (σ : Strategy) (ω : Nat → Nat) (m : Nat) : Log :=
  (moves S passes ((passTurns passes).take m)).foldl (turn σ "prover" (coins ω) []) []

/-- The messages of a prover's run of passes, before the verdict. -/
def passTranscript (S : Scheme) (passes : List (List Event)) (σ : Strategy) (ω : Nat → Nat) : List (Option Message) :=
  said (passLogAt S passes σ ω (passTurns passes).length)

/-- The log of a prover's run of one pass after its first m messages. -/
def logAt (S : Scheme) (events : List Event) (σ : Strategy) (ω : Nat → Nat) (m : Nat) : Log := passLogAt S [events] σ ω m

/-- The messages of a prover's run of one pass, before the verdict. -/
def transcript (S : Scheme) (events : List Event) (σ : Strategy) (ω : Nat → Nat) : List (Option Message) :=
  passTranscript S [events] σ ω

/-- **An accepted run's messages pass the verifier's check.** ONE execution, any prover; no
    assumption. -/
theorem accepted (S : Scheme) (passes : List (List Event)) (σ : Strategy) (ω : Nat → Nat)
    (ok : passVerdict S passes σ ω = some [true]) : ∃ ms, (passTranscript S passes σ ω).mapM id = some ms ∧
      acceptsPasses S passes (decs (widthAt (passWidths S.widths passes)) ms) {} = true := by
  obtain ⟨ms,all,pass⟩ := chain_accepted (by decide) (moves S passes (passTurns passes)) _ ok
  refine ⟨ms,?_,pass⟩
  rw [passTranscript,passLogAt,List.take_length,all]
  exact mapM_map_some ms

/-- An accepted check parsed the messages into a view and passed the openings of its sampled reads. -/
theorem accepts_opened (S : Scheme) (events : List Event) (ms : List (List Nat))
    (ok : accepts S events ms = true) : ∃ v coin ws, view events ms {} = some (v,[[coin],ws]) ∧
      opened S v.reads (S.sample coin v.reads.length) ws = true := by
  unfold accepts acceptsPasses at ok
  split at ok
  · next v coin ws ms' eq =>
    simp only [Bool.and_eq_true] at ok
    cases ms' with
    | nil => exact ⟨v,coin,ws,eq,ok.1⟩
    | cons => cases ok.2
  · cases ok

/-- Openings that pass: every sampled read is checked against a data word, a salt and an encoding
    among the words opened. -/
theorem opened_checks (S : Scheme) (reads : List Read) (ts ws : List Nat) (ok : opened S reads ts ws = true)
    (t : Nat) (mem : t ∈ ts) :
    ∃ r B salt E, reads[t]? = some r ∧ r.checks S B salt E = true ∧ B ∈ ws ∧ salt ∈ ws :=
  have ⟨B,salt,E,_,c,within⟩ := eachOpened_checks ok t mem
  have ⟨r,eq,c⟩ := (Option.any_eq_true ..).mp c
  ⟨r,B,salt,E,eq,c,within⟩

/-- **What the check establishes**: the messages parse into a view, and every read the sample coin
    picks has an opening under which its relation holds. ONE execution; no assumption. -/
theorem accepts_holds (S : Scheme) (events : List Event) (ms : List (List Nat))
    (ok : accepts S events ms = true) : ∃ v coin ws, view events ms {} = some (v,[[coin],ws]) ∧
      ∀ t ∈ S.sample coin v.reads.length, ∃ r B salt, v.reads[t]? = some r ∧ r.Holds S B salt := by
  obtain ⟨v,coin,ws,eq,opens⟩ := accepts_opened S events ms ok
  refine ⟨v,coin,ws,eq,fun t mem => ?_⟩
  obtain ⟨r,B,salt,E,at_,checks,-⟩ := opened_checks S v.reads _ _ opens t mem
  exact ⟨r,B,salt,at_,((r.checks_iff S B salt E).mp checks).1⟩

/-- **Two openings of a read hold the same data, or the finder `findOpeningBreak` returns the two, a collision of
    the commitment.** ONE execution; break returned. -/
theorem same_data_or_collision (S : Scheme) (r : Read) (B salt B' salt' : Nat) (a : r.Holds S B salt)
    (b : r.Holds S B' salt') : B = B' ∨ (findOpeningBreak S.commit B salt B' salt').isSome = true := by
  by_cases e : B = B'
  · exact .inl e
  · exact .inr (findOpeningBreak_isSome e (a.1.symm.trans b.1))

/-! Fixed before. A message is a function of the coins of the verifier's turns before it. -/

/-- The verifier has at most one turn for each coin among the senders. -/
private theorem nextTurn_moves (S : Scheme) (passes : List (List Event)) (σ : Strategy) (ω : Nat → Nat) : ∀ (bs : List Bool) (h : Log),
    nextTurn ((moves S passes bs).foldl (turn σ "prover" (coins ω) []) h) "verifier" ≤ nextTurn h "verifier" + bs.count false
  | [], _ => Nat.le_refl _
  | b :: bs, h => by
    refine Nat.le_trans (nextTurn_moves S passes σ ω bs _) ?_
    rw [turn_eq]
    cases b <;> cases (some [] :: said h).mapM id <;>
      simp [nextTurn,List.countP_append,proverTurn,coinTurn] <;> omega

/-- **The first m messages are fixed by the coins of the verifier's turns among them.** Over the
    executions of one prover as the coins vary; derived from the run of the graph; no assumption. -/
theorem pass_messages_fixed (S : Scheme) (passes : List (List Event)) (σ : Strategy) (m N : Nat)
    (le : ((passTurns passes).take m).count false ≤ N) :
    (fun (ω : Nat → Nat) (i : Fin N) => ω i) ⟶[∞,0] (fun ω => passLogAt S passes σ ω m) := by
  intro u w same
  refine turns_fixed _ fun pre a ⟨rest,sub⟩ other xs => ?_
  obtain ⟨bs,_,split,first,_⟩ := List.map_eq_append_iff.mp sub.symm
  obtain ⟨before,_,rfl,rfl,one⟩ := List.map_eq_append_iff.mp first
  obtain ⟨b,rfl,rfl⟩ := List.map_eq_singleton_iff.mp one
  cases b with
  | true => exact absurd rfl other
  | false =>
    have few := nextTurn_moves S passes σ u before []
    have lt : nextTurn ((moves S passes before).foldl (turn σ "prover" (coins u) []) []) "verifier" < N := by
      rw [split] at le
      simp only [List.count_append,List.count_cons_self] at le
      simp only [nextTurn,List.countP_nil,Nat.zero_add] at few ⊢
      omega
    have := congrFun same ⟨_,lt⟩
    simp only [moves,movesOf] at this
    simp [coinTurn,Action.respond,PrivateInput.respond,coins,this]

/-- `pass_messages_fixed` for one pass. -/
theorem messages_fixed (S : Scheme) (events : List Event) (σ : Strategy) (m N : Nat)
    (le : ((turns events).take m).count false ≤ N) :
    (fun (ω : Nat → Nat) (i : Fin N) => ω i) ⟶[∞,0] (fun ω => logAt S events σ ω m) :=
  pass_messages_fixed S [events] σ m N (by rwa [passTurns_one])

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

/-! A read alone. -/

/-- **A digest fixed before the read's seed passes for few seeds.** Everything else in a read's
    relation is fixed before its seed (`messages_fixed`), so for a digest that is too, the relation holds
    for at most c of the seeds, where c bounds how many seeds H sends to one digest for one encoding. A
    count over executions that differ in the read's seed: probability at most c over the number of
    seeds. The bound c is a property of H; for H an idealized random function with d-bit digests it is
    about the number of seeds over 2^d. -/
theorem digest_before_seed (S : Scheme) (seeds : List Nat) (c : Nat)
    (spread : ∀ E h, seeds.countP (fun s => S.hash s E = h) ≤ c) (r : Read) (B salt h : Nat) :
    seeds.countP (fun s => decide (({r with seed := s, digest := h} : Read).Holds S B salt)) ≤ c :=
  Nat.le_trans (List.countP_mono_left fun _ _ ok =>
    decide_eq_true (of_decide_eq_true ok : Read.Holds S _ B salt).2.symm) (spread (S.codec.encode r.key B) h)

end Constructions.ForcedReads
