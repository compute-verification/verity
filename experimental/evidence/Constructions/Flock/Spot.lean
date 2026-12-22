import verity.protocols.proof.SPOT
import evidence.Constructions.Subset
import evidence.Constructions.Flock.Session

/-! Flock as the base argument of Core's two-stage SPOT. The prover's
    stage-one commitment is the public file: one row commitment per block
    and port, with the frame-v3 roots of every port. The first challenge
    selects blocks by a subset sample. Each selected block is its own single
    child, so the stage-two commitment and the second challenge are empty.
    Flock's statement takes its ports from the stage-one rows of the
    selected blocks, unchanged. Its rounds follow the second challenge. -/
set_option autoImplicit false
namespace Verity.Flock.Argument
open _root_.Flock
open Lean (Json)

/-- What the verifier fixes before stage one. -/
structure Registered where
  circuit : ByteArray
  partition : ByteArray
  program : ByteArray
  population : Nat
  count : Nat
  /-- the interaction for statements of this registered circuit and count -/
  schedule : Schedule

/-- The selected statement. It depends on the stage-one commitment and
    the first challenge alone. -/
def Registered.select (r : Registered) (stageOne coins : ByteArray) : V Setting := do
  let some ids := SPOT.subset r.population r.count coins | throw "SPOT: the challenge selects no sample"
  let p ← Plain.prepare (← Plain.inputs r.circuit stageOne r.partition r.program) r.count
  unless p.population == r.population do throw "SPOT: the stage-one commitment covers another population"
  let s ← setting p (Plain.subset p.population ids) r.schedule.bound
  unless s.schedule == r.schedule do throw "SPOT: the statement's interaction is not the registered one"
  return s

/-- Positions 0 to 3 of the parent, then Flock's messages in order. -/
def Registered.decision (r : Registered) (messages : List Rounds.Message) : V Unit := do
  let d :: c :: refined :: second :: rest := messages | throw "SPOT: missing statement"
  unless refined.isEmpty && second.isEmpty do throw "SPOT: stage two refines nothing here"
  let some stageOne := toBytes d | throw "SPOT: stage-one commitment"
  let some coins := toBytes c | throw "SPOT: first challenge"
  Argument.decision (← r.select stageOne coins) rest

/-- Flock's rounds at `next` onward, then the verdict over the parent's
    statement and every one of those rounds. -/
def Registered.base (r : Registered) (next : Nat) (_samples statement : List Nat) : Rounds.Protocol Ask :=
  let turns := r.schedule.turns
  interactionFrom next turns ++
    [Rounds.verdict "verifier" (statement ++ List.range' next turns.length) fun ms => (r.decision ms).isOk]

/-- The prover's stage-one commitment, then Core's SPOT. The prover's
    stage-two commitment is its reply at position 2. -/
def Registered.protocol (r : Registered) : Rounds.Protocol Ask :=
  ⟨"prover",[],.ask (.reply 0),fun m _ => some m,false⟩ ::
    Rounds.spot "prover" "verifier" (.reply 2) (.coins 1) (.coins 3) (fun x _ => some x) r.base

section Laws
variable (r : Registered)

/-- Every round of the protocol but its verdict. -/
def Registered.rounds : Rounds.Protocol Ask :=
  [⟨"prover",[],.ask (.reply 0),fun m _ => some m,false⟩,
   Rounds.challenge "verifier" [0] (.coins 1),
   ⟨"prover",[1],.ask (.reply 2),fun x xs => xs.head?.bind fun _ => some x,false⟩,
   Rounds.challenge "verifier" [2] (.coins 3)] ++ interactionFrom 4 r.schedule.turns

/-- The messages the verdict reads: the parent's four, then Flock's. -/
def Registered.reads : List Nat := [0,1,2,3] ++ List.range' 4 r.schedule.turns.length

theorem Registered.protocol_eq :
    r.protocol = r.rounds ++ [Rounds.verdict "verifier" r.reads fun ms => (r.decision ms).isOk] := by
  simp [Registered.protocol, Registered.rounds, Registered.base, Registered.reads, Rounds.spot]

theorem Registered.length : r.rounds.length = 4 + r.schedule.turns.length := by
  simp [Registered.rounds, interactionFrom]; omega

theorem Registered.early : ∀ a ∈ r.reads, a < r.rounds.length := by
  intro a mem
  simp only [Registered.reads, List.mem_append, List.mem_range'_1] at mem
  rw [r.length]
  rcases mem with small | ⟨_,lt⟩
  · simp at small; omega
  · omega

theorem Registered.valid : r.protocol.valid = true := by
  rw [r.protocol_eq]
  apply List.all_eq_true.mpr
  rintro ⟨round,i⟩ mem
  rw [List.mem_zipIdx_iff_getElem?] at mem
  apply List.all_eq_true.mpr
  intro j hj
  simp only [Nat.zero_add, decide_eq_true_eq]
  by_cases lt : i < r.rounds.length
  · rw [List.getElem?_append_left lt] at mem
    by_cases small : i < 4
    · simp only [Registered.rounds] at mem
      rw [List.getElem?_append_left (by simpa using small)] at mem
      match i, small with
      | 0, _ | 1, _ | 2, _ | 3, _ =>
        simp [Rounds.challenge] at mem; subst mem; simp at hj <;> omega
    · simp only [Registered.rounds] at mem
      rw [List.getElem?_append_right (by simp; omega)] at mem
      simp only [interactionFrom, List.getElem?_map, List.getElem?_zipIdx, List.length_cons,
        List.length_nil] at mem
      obtain ⟨t,_,rfl⟩ := Option.map_eq_some_iff.mp (by simpa using mem)
      cases t <;> (simp only [Turn.round] at hj; have := before_lt hj; omega)
  · rw [List.getElem?_append_right (by omega)] at mem
    have zero : i - r.rounds.length = 0 := by
      by_cases h : i - r.rounds.length = 0
      · exact h
      · obtain ⟨k,hk⟩ := Nat.exists_eq_succ_of_ne_zero h
        simp [hk] at mem
    simp only [zero, List.getElem?_cons_zero, Option.some.injEq] at mem
    subst mem
    have := r.early j (by simpa [Rounds.verdict] using hj)
    omega

/-- Any prover, possibly deviating: a verdict of one means every message
    arrived, the selected statement is a function of the stage-one
    commitment and the first challenge, stage two is empty, and the
    repository's verifier accepted the record written from Flock's messages
    for that statement. -/
theorem Registered.accepted {I : Rounds.Inputs} (g : Rounds.Protocol I)
    {answer : ∀ {p : Rounds.Party} {α : Type}, I p α → Option α} {h : Rounds.History}
    (length : g.length = r.rounds.length)
    (valid : (g ++ [Rounds.verdict "verifier" r.reads fun ms => (r.decision ms).isOk] : Rounds.Protocol I).valid = true)
    (run : play (g ++ [Rounds.verdict "verifier" r.reads fun ms => (r.decision ms).isOk]) answer = .ok h)
    (one : h[g.length]?.join = some [true]) :
    ∃ d c rest stageOne coins s, r.reads.mapM (fun i => h[i]?.join) = some (d :: c :: [] :: [] :: rest) ∧
      toBytes d = some stageOne ∧ toBytes c = some coins ∧ r.select stageOne coins = .ok s ∧
      ∃ m proofs text spec t, rest.mapM toBytes = some m ∧ record s m.toArray proofs = .ok text ∧
        Plain.setup s.profile s.sample = .ok (spec,t) ∧
        _root_.Flock.verify spec #[Setup.ofCircuit t] text proofs = .ok () := by
  have early : ∀ a ∈ r.reads, a < g.length := fun a mem => length ▸ r.early a mem
  obtain ⟨ms,read,ok⟩ := (verdict_one_of g "verifier" r.reads early valid run).mp one
  cases e : r.decision ms with
  | error => rw [e] at ok; cases ok
  | ok =>
    unfold Registered.decision at e
    match ms, e with
    | d :: c :: refined :: second :: rest, e =>
      dsimp only at e
      split at e
      case isFalse => cases e
      rename_i empty
      simp only [Bool.and_eq_true, List.isEmpty_iff] at empty
      obtain ⟨rfl,rfl⟩ := empty
      split at e
      case h_2 => cases e
      rename_i stageOne first
      split at e
      case h_2 => cases e
      rename_i coins second
      cases sel : r.select stageOne coins with
      | error => rw [sel] at e; cases e
      | ok s =>
        rw [sel] at e
        obtain ⟨m,proofs,text,spec,t,rest'⟩ := decision_ok (s := s) (messages := rest) (by change Argument.decision s rest = _ at e; rw [e]; rfl)
        exact ⟨d,c,rest,stageOne,coins,s,read,first,second,sel,m,proofs,text,spec,t,rest'⟩

theorem Registered.protocol_accepted {answer : ∀ {p : Rounds.Party} {α : Type}, Ask p α → Option α}
    {h : Rounds.History} (run : play r.protocol answer = .ok h) (one : h[r.rounds.length]?.join = some [true]) :
    ∃ d c rest stageOne coins s, r.reads.mapM (fun i => h[i]?.join) = some (d :: c :: [] :: [] :: rest) ∧
      toBytes d = some stageOne ∧ toBytes c = some coins ∧ r.select stageOne coins = .ok s ∧
      ∃ m proofs text spec t, rest.mapM toBytes = some m ∧ record s m.toArray proofs = .ok text ∧
        Plain.setup s.profile s.sample = .ok (spec,t) ∧
        _root_.Flock.verify spec #[Setup.ofCircuit t] text proofs = .ok () := by
  have valid := r.valid
  rw [r.protocol_eq] at run valid
  exact r.accepted r.rounds rfl valid run one

/-- An omitted commitment, challenge or Flock message leaves no verdict. -/
theorem Registered.protocol_absent {answer : ∀ {p : Rounds.Party} {α : Type}, Ask p α → Option α}
    {h : Rounds.History} (run : play r.protocol answer = .ok h)
    {i : Nat} (lt : i < r.rounds.length) (omitted : h[i]?.join = none) : h[r.rounds.length]?.join = none := by
  have valid := r.valid
  rw [r.protocol_eq] at run valid
  refine verdict_absent_of r.rounds "verifier" r.reads r.early valid run ?_ omitted
  simp only [Registered.reads, List.mem_append, List.mem_range'_1]
  rw [r.length] at lt
  by_cases small : i < 4
  · left; simp; omega
  · right; omega

end Laws
end Verity.Flock.Argument
