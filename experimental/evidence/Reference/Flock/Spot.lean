import evidence.Constructions.Flock.Spot
import evidence.Reference.Flock.Session

/-! The registered two-stage run numbered, for the proofs, and its graph's
    execution read through it. -/
set_option autoImplicit false
namespace Verity.Flock.Argument
open _root_.Flock
open Verity.Security
open Rounds (Handler)

namespace Registered
variable (r : Registered)

/-- Flock's rounds at `next` onward, then the verdict over the parent's
    statement and every one of those rounds. The prover's replies read the
    parent's statement, which it sent or was sent, and Flock's own earlier
    rounds. -/
def baseRoundsWith (o : Ops) (next : Nat) (_samples statement : List Nat)
    (decision : List Rounds.Message → V Unit := fun ms => r.decisionWith o ms) : Rounds.Protocol Ask :=
  let turns := r.schedule.turns
  interactionFrom statement next turns ++
    [Rounds.verdict "verifier" (statement ++ List.range' next turns.length) fun ms => (decision ms).isOk]

def baseRounds (next : Nat) (samples statement : List Nat) : Rounds.Protocol Ask :=
  inlined% r.baseRoundsWith Plain.ops next samples statement r.decision

theorem baseRounds_with (next : Nat) (samples statement : List Nat) :
    r.baseRounds next samples statement = r.baseRoundsWith Plain.ops next samples statement := rfl

/-- The prover's stage-one commitment, then Core's SPOT. The prover's
    stage-two commitment is its reply at position 2. The first challenge
    has the bytes that select one block; the second is one bit. -/
def protocolWith (o : Ops)
    (base : Nat → List Nat → List Nat → Rounds.Protocol Ask := fun next samples statement =>
      r.baseRoundsWith o next samples statement) : Rounds.Protocol Ask :=
  ⟨"prover",[],.ask (.reply 0),fun m _ => some m,false⟩ ::
    Rounds.spotPrefix "prover" "verifier" (.reply 2) (.coins 1, 8 * SPOT.challengeBytes r.blocks 1) (.coins 3, 1)
      (fun x _ => some x) ++ base 4 [1,3] [0,1,2,3]

def protocol : Rounds.Protocol Ask := inlined% r.protocolWith Plain.ops r.baseRounds

theorem protocol_with : r.protocol = r.protocolWith Plain.ops := rfl

section Laws

/-- Core's SPOT, as the three rounds it schedules before the argument. -/
theorem spot_eq {I : Rounds.Inputs} {X : Type} {p v : Rounds.Party} (witness : I p X) (first second : I v Rounds.Message × Nat)
    (commit : X → Rounds.Message → Option Rounds.Message) :
    Rounds.spotPrefix p v witness first second commit =
      [Rounds.challenge v [0] first, Rounds.reply p witness 1 commit, Rounds.challenge v [2] second] := rfl

/-- The protocol ends in its one verdict, at `last`. -/
theorem protocol_eq : ∃ g : Rounds.Protocol Ask, g.length = r.last ∧
    r.protocol = g ++ [Rounds.verdict "verifier" r.reads fun ms => (r.decision ms).isOk] := by
  refine ⟨r.protocol.dropLast,?_,?_⟩
  · simp [protocol, baseRounds, spot_eq, last, interaction_length]; omega
  · simp [protocol, baseRounds, reads, spot_eq, List.dropLast_cons_of_ne_nil]

theorem valid : r.protocol.valid = true := by
  have turns := interaction_valid (turns := r.schedule.turns) [0,1,2,3] 4 (by simp)
  change Rounds.Protocol.valid ([_] ++ ([_,_,_] ++ (interactionFrom [0,1,2,3] 4 r.schedule.turns ++ [_]))) 0 = true
  simp only [Rounds.Protocol.valid_append, Rounds.valid_verdict, List.length_cons, List.length_nil, Nat.zero_add,
    turns, interaction_length, Bool.and_eq_true, Bool.true_and]
  refine ⟨by simp [Rounds.Protocol.valid],by simp [Rounds.Protocol.valid, Rounds.challenge, Rounds.reply, Rounds.Action.wire],?_⟩
  simp
  omega

/-- Any prover: its replies are arbitrary and the verifier follows the
    protocol. A verdict of one means the two commitments and the two
    challenges arrived, the challenges select block i and child k, and
    Flock's verifier accepted Flock's messages for the statement set up for
    that child alone: `setting` on the two commitments, i and k. -/
theorem protocol_accepted {reply : Rounds.Reply Ask} {h : Rounds.History} (honest : Rounds.Follows "verifier" reply)
    (ran : Rounds.Protocol.interact r.protocol reply = .ok h) (one : h[r.last]?.join = some [true]) :
    ∃ d c m e rest stageOne first stageTwo i k s,
      r.reads.mapM (fun i => h[i]?.join) = some (d :: c :: m :: e :: rest) ∧
      toBytes d = some stageOne ∧ toBytes c = some first ∧ toBytes m = some stageTwo ∧
      r.sample first e = .ok (i,k) ∧ r.setting stageOne stageTwo i k = .ok s ∧ Accepts s rest := by
  obtain ⟨g,length,shape⟩ := r.protocol_eq
  rw [shape] at ran
  obtain ⟨ms,read,ok⟩ := (Rounds.verdict_one_of honest ran).mp (length ▸ one)
  cases e : r.decision ms with
  | error => rw [e] at ok; cases ok
  | ok =>
    unfold decision at e
    match ms, e with
    | d :: c :: m :: second :: rest, e =>
      dsimp only at e
      split at e
      case h_2 => cases e
      rename_i stageOne one
      split at e
      case h_2 => cases e
      rename_i first two
      split at e
      case h_2 => cases e
      rename_i stageTwo three
      obtain ⟨⟨i,k⟩,sampled,e⟩ := bind_ok e
      obtain ⟨s,set,e⟩ := bind_ok e
      exact ⟨d,c,m,second,rest,stageOne,first,stageTwo,i,k,s,read,one,two,three,sampled,set,
        decision_ok (by rw [e]; rfl)⟩

/-- An omitted commitment, challenge or Flock message leaves no verdict. -/
theorem protocol_absent {reply : Rounds.Reply Ask} {h : Rounds.History} (honest : Rounds.Follows "verifier" reply)
    (ran : Rounds.Protocol.interact r.protocol reply = .ok h)
    {i : Nat} (lt : i < r.last) (omitted : h[i]?.join = none) : h[r.last]?.join = none := by
  obtain ⟨g,length,shape⟩ := r.protocol_eq
  rw [shape] at ran
  rw [← length]
  refine Rounds.verdict_absent_of honest ran ?_ omitted
  simp only [reads, List.mem_append, List.mem_range'_1]
  unfold last at lt
  by_cases small : i < 4
  · left; simp; omega
  · right; omega

/-- The registered run's graph is the chain of `step`s. -/
theorem graphWith_steps (o : Ops) (decision : List Rounds.Message → V Unit) :
    r.graphWith o decision =
      (readAt [] (fun _ h => nomatch h) ⟨"prover",.ask (.reply 0),fun m _ => some m⟩ <|
      readAt [0] (fun _ h => by simp at h; omega)
        (Rounds.Action.challenge "verifier" (.coins 1, 8 * SPOT.challengeBytes r.blocks 1)) <|
      readAt [1] (fun _ h => by simp at h; omega) (Rounds.Action.reply "prover" (.reply 2) fun x _ => some x) <|
      readAt [2] (fun _ h => by simp at h; omega) (Rounds.Action.challenge "verifier" (.coins 3, 1)) <|
      r.baseWith o decision) := by
  unfold graphWith Registered.baseWith
  simp only [turnsWired_eq,readWired_eq]
  exact Rounds.rewire_id _

/-- The graph of the registered run is scheduled to its numbered protocol. -/
theorem graphWith_scheduled (o : Ops) (decision : List Rounds.Message → V Unit) :
    Rounds.schedule (r.graphWith o decision) (fun a => a) 0 id =
      some ((r.protocolWith o fun next samples statement => r.baseRoundsWith o next samples statement decision).unmark,
        fun _ => r.last) := by
  rw [graphWith_steps]
  apply Rounds.schedule_of_flat
  unfold Registered.baseWith
  have turns := turnsFrom_scheduled (fun ms => (decision ms).isOk) [0,1,2,3] 4 (fun a h => by simp at h; omega) 0
    r.schedule.turns
  rw [scheduleFlat_readAt,scheduleFlat_readAt,scheduleFlat_readAt,scheduleFlat_readAt]
  change Rounds.scheduleFlat _ _ (3+1) id = _ at turns
  rw [turns]
  have same : ∀ ts : List Turn, ∀ i, ((ts.zipIdx i).map fun x => x.1.round [0,1,2,3] 4 x.2).map
      (fun q : Rounds.Round Ask => {q with output := false}) = (ts.zipIdx i).map fun x => x.1.round [0,1,2,3] 4 x.2 := by
    intro ts i
    rw [List.map_map]
    apply List.map_congr_left
    rintro ⟨t,j⟩ -
    cases t <;> rfl
  have range : List.range (4 + 0 + r.schedule.turns.length) = [0,1,2,3] ++ List.range' 4 r.schedule.turns.length := by
    rw [List.range_eq_range',Nat.add_zero,← List.range'_append_1]
    rfl
  simp only [protocolWith,spot_eq,baseRoundsWith,interactionFrom,Rounds.Protocol.unmark,List.map_append,List.map_cons,
    List.map_nil,same,Option.map_some,last,range]
  rfl

/-- **The registered run's graph at execution.** Against every handler
    its run is `Protocol.interact` on the numbered protocol: the verdict is
    the entry at `last` and the record is the history. -/
theorem graph_interact_protocol {m : Type → Type} [Monad m] [LawfulMonad m] [MonadExceptOf String m]
    (reply : Handler Ask m) :
    r.graph.interact reply Fin.elim0 =
      (do let h ← r.protocol.interact (Handler.numbered reply)
          pure (h[r.last]?.join,h)) :=
  Rounds.Graph.interact_closed _ (r.graphWith_scheduled Plain.ops r.decision) reply

/-- Any prover, at graph execution. A verdict of one means the two
    commitments and the two challenges arrived, the challenges select block
    i and child k, and Flock's verifier accepted Flock's messages for the
    statement set up for that child alone. -/
theorem graph_accepted {reply : Handler Ask (Except String)} {h : Rounds.Record}
    (honest : Handler.Follows "verifier" reply) (ran : r.graph.interact reply Fin.elim0 = .ok (some [true],h)) :
    ∃ d c m e rest stageOne first stageTwo i k s,
      r.reads.mapM (fun i => h[i]?.join) = some (d :: c :: m :: e :: rest) ∧
      toBytes d = some stageOne ∧ toBytes c = some first ∧ toBytes m = some stageTwo ∧
      r.sample first e = .ok (i,k) ∧ r.setting stageOne stageTwo i k = .ok s ∧ Accepts s rest := by
  rw [graph_interact_protocol] at ran
  obtain ⟨ran,one⟩ := ok_of_bind ran
  exact r.protocol_accepted (Handler.numbered_follows honest) ran one.symm

/-- An omitted commitment, challenge or Flock message leaves no verdict. -/
theorem graph_absent {reply : Handler Ask (Except String)} {h : Rounds.Record} {out : Option Rounds.Message}
    (honest : Handler.Follows "verifier" reply) (ran : r.graph.interact reply Fin.elim0 = .ok (out,h))
    {i : Nat} (lt : i < r.last) (omitted : h[i]?.join = none) : out = none := by
  rw [graph_interact_protocol] at ran
  obtain ⟨numbered,rfl⟩ := ok_of_bind ran
  exact r.protocol_absent (Handler.numbered_follows honest) numbered lt omitted

end Laws
end Registered
end Verity.Flock.Argument
