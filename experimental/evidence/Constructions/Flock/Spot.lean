import Commitments.FV3
import verity.protocols.proof.SPOT
import evidence.Constructions.Subset
import evidence.Constructions.Flock.Session
import evidence.Constructions.Flock.Statement

/-! Flock as the base argument of Core's two-stage SPOT. A stage-one block
    is two instances of the registered circuit in a chain. The stage-one
    commitment has four row commitments per block: the first instance's
    two inputs, then the second's own input and its output. The first
    challenge selects one block. The stage-two commitment is one row
    commitment, to the value between the two instances. The second
    challenge selects one of them. Flock proves that instance for the three
    commitments of its ports: those of stage one, unchanged, and the one of
    stage two. Its rounds follow the second challenge. -/
set_option autoImplicit false
namespace Verity.Flock.Argument
open _root_.Flock
open Lean (Json)

/-- A Flock public file: its header line and one 128-byte commitment per
    instance and row. -/
structure Rows where
  header : String
  body : ByteArray

def Rows.parse (file : ByteArray) : V Rows := do
  let some i := findByte file 10 | throw "public header"
  let some header := String.fromUTF8? (file.extract 0 i) | throw "public header"
  return ⟨header,file.extract (i+1) file.size⟩

def Rows.row (r : Rows) (i : Nat) : ByteArray := r.body.extract (128*i) (128*(i+1))
def Rows.file (r : Rows) : ByteArray := (r.header ++ "\n").toUTF8 ++ r.body

/-- The frame-v3 root of row p of every instance, under the header's domain. -/
def Rows.root (r : Rows) (names : Array String) (p : Nat) : V String := do
  let name := names.getD p ""
  let fv ← (← Json.parse r.header).getObjVal? "frame_v3"
  let domain ← unhex (← (← (← fv.getObjVal? "domain_ids").getObjVal? name).getStr?)
  let schema ← (← (← fv.getObjVal? "schemas").getObjVal? name).getStr?
  let leaves := (Array.range (r.body.size/(128*names.size))).map fun h =>
    FV3.leaf domain h schema (Hm96.Default512.treeLeaf (r.row (names.size*h+p))) Sha512.hash
  return hexOf (FV3.root domain leaves Sha512.hash)

/-- Other rows under the same header, with the roots that belong to them. -/
def Rows.change (r : Rows) (names : Array String) (body : ByteArray) : V Rows := do
  let roots ← (← (← Json.parse r.header).getObjVal? "frame_v3").getObjVal? "roots"
  let mut header := r.header
  for (name,p) in names.zipIdx do
    header := header.replace s!"\"{name}\":\"{← (← roots.getObjVal? name).getStr?}\"" s!"\"{name}\":\"NEW{p}\""
  for (name,p) in names.zipIdx do
    header := header.replace s!"\"{name}\":\"NEW{p}\"" s!"\"{name}\":\"{← Rows.root ⟨r.header,body⟩ names p}\""
  return ⟨header,body⟩

/-- What the verifier fixes before stage one. -/
structure Registered where
  circuit : ByteArray
  partition : ByteArray
  program : ByteArray
  /-- a public header of the circuit's population, whose roots are replaced -/
  header : String
  /-- the rows of an instance, in the order of Flock's table -/
  rows : Array String
  /-- the commitment in every row outside the selected instance -/
  filler : ByteArray
  blocks : Nat
  /-- the interaction for one instance of this circuit -/
  schedule : Schedule

namespace Registered
variable (r : Registered)

def shape : TwoStage.Shape := chain r.blocks

/-- The block and the child that the two challenges select. -/
def sample (first : ByteArray) (second : Rounds.Message) : V (Fin r.shape.blocks × Fin r.shape.children) := do
  let some #[i] := SPOT.subset r.blocks 1 first | throw "SPOT: the first challenge selects no block"
  let [b] := second | throw "SPOT: the second challenge selects no child"
  if lt : i < r.blocks then return (⟨i,lt⟩,if b then ⟨1,Nat.lt_succ_self 1⟩ else ⟨0,Nat.succ_pos 1⟩)
  else throw "SPOT: the first challenge selects no block"

/-- The commitments of the selected child's ports, in the order of its
    statement. -/
def commitments (stageOne stageTwo : ByteArray) (i : Fin r.shape.blocks) (k : Fin r.shape.children) :
    List ByteArray :=
  r.shape.select (entry stageOne) (entry stageTwo) i k

/-- Flock's public file for one instance of the population with the given
    row commitments. Flock opens no row of another instance. -/
def file (h : Nat) (rows : List ByteArray) : V ByteArray := do
  unless rows.length == r.rows.size && rows.all (·.size == 128) do throw "SPOT: one commitment per row"
  let other := r.rows.foldl (fun b _ => b ++ r.filler) .empty
  let body := (List.range (2*r.blocks)).foldl (fun b g => b ++ if g == h then rows.foldl (· ++ ·) .empty else other) .empty
  return (← Rows.change ⟨r.header,.empty⟩ r.rows body).file

/-- Flock's statement for the selected child. It depends on the two
    commitments and the two challenges alone. -/
def setting (stageOne stageTwo : ByteArray) (i : Fin r.shape.blocks) (k : Fin r.shape.children) : V Setting := do
  unless stageOne.size == 128*(r.shape.ones*r.shape.blocks) do throw "SPOT: the stage-one commitment has another size"
  unless stageTwo.size == 128*r.shape.twos do throw "SPOT: the stage-two commitment has another size"
  let h := 2*i.val + k.val
  let pub ← r.file h (r.commitments stageOne stageTwo i k)
  let p ← Plain.prepare (← Plain.inputs r.circuit pub r.partition r.program) 1
  unless p.population == 2*r.blocks do throw "SPOT: the circuit has another population"
  let s ← Argument.setting p (Plain.subset p.population #[h]) r.schedule.bound
  unless s.schedule == r.schedule do throw "SPOT: the statement's interaction is not the registered one"
  return s

/-- Positions 0 to 3 of the parent, then Flock's messages in order. -/
def decision (messages : List Rounds.Message) : V Unit := do
  let d :: c :: m :: e :: rest := messages | throw "SPOT: missing statement"
  let some stageOne := toBytes d | throw "SPOT: stage-one commitment"
  let some first := toBytes c | throw "SPOT: first challenge"
  let some stageTwo := toBytes m | throw "SPOT: stage-two commitment"
  let (i,k) ← r.sample first e
  Argument.decision (← r.setting stageOne stageTwo i k) rest

/-- Flock's rounds at `next` onward, then the verdict over the parent's
    statement and every one of those rounds. -/
def base (next : Nat) (_samples statement : List Nat) : Rounds.Protocol Ask :=
  let turns := r.schedule.turns
  interactionFrom next turns ++
    [Rounds.verdict "verifier" (statement ++ List.range' next turns.length) fun ms => (r.decision ms).isOk]

/-- The prover's stage-one commitment, then Core's SPOT. The prover's
    stage-two commitment is its reply at position 2. -/
def protocol : Rounds.Protocol Ask :=
  ⟨"prover",[],.ask (.reply 0),fun m _ => some m,false⟩ ::
    Rounds.spot "prover" "verifier" (.reply 2) (.coins 1) (.coins 3) (fun x _ => some x) r.base

section Laws

/-- Every round of the protocol but its verdict. -/
def rounds : Rounds.Protocol Ask :=
  [⟨"prover",[],.ask (.reply 0),fun m _ => some m,false⟩,
   Rounds.challenge "verifier" [0] (.coins 1),
   ⟨"prover",[1],.ask (.reply 2),fun x xs => xs.head?.bind fun _ => some x,false⟩,
   Rounds.challenge "verifier" [2] (.coins 3)] ++ interactionFrom 4 r.schedule.turns

/-- The messages the verdict reads: the parent's four, then Flock's. -/
def reads : List Nat := [0,1,2,3] ++ List.range' 4 r.schedule.turns.length

theorem protocol_eq :
    r.protocol = r.rounds ++ [Rounds.verdict "verifier" r.reads fun ms => (r.decision ms).isOk] := by
  simp [protocol, rounds, base, reads, Rounds.spot]

theorem length : r.rounds.length = 4 + r.schedule.turns.length := by
  simp [rounds, interactionFrom]; omega

theorem early : ∀ a ∈ r.reads, a < r.rounds.length := by
  intro a mem
  simp only [reads, List.mem_append, List.mem_range'_1] at mem
  rw [r.length]
  rcases mem with small | ⟨_,lt⟩
  · simp at small; omega
  · omega

theorem valid : r.protocol.valid = true := by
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
    · simp only [rounds] at mem
      rw [List.getElem?_append_left (by simpa using small)] at mem
      match i, small with
      | 0, _ | 1, _ | 2, _ | 3, _ =>
        simp [Rounds.challenge] at mem; subst mem; simp at hj <;> omega
    · simp only [rounds] at mem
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

private theorem bind_ok {α β : Type} {x : V α} {f : α → V β} {b : β} (h : (x >>= f) = .ok b) :
    ∃ a, x = .ok a ∧ f a = .ok b := by
  cases x with
  | error => cases h
  | ok a => exact ⟨a,rfl,h⟩

/-- The statement set up for a child is Flock's for one instance, 2i+k,
    of the registered circuit, on the public file that carries the child's
    commitments and nothing else of either message. -/
theorem setting_eq {stageOne stageTwo : ByteArray} {i : Fin r.shape.blocks} {k : Fin r.shape.children} {s : Setting}
    (h : r.setting stageOne stageTwo i k = .ok s) :
    ∃ pub, r.file (2*i.val+k.val) (r.commitments stageOne stageTwo i k) = .ok pub ∧
      s.profile.files.publicFile = pub ∧ s.profile.files.circuitFile = r.circuit ∧
      s.sample = Plain.subset (2*r.blocks) #[2*i.val+k.val] := by
  unfold setting at h
  dsimp only at h
  split at h
  case isFalse => cases h
  split at h
  case isFalse => cases h
  obtain ⟨pub,written,h⟩ := bind_ok h
  obtain ⟨files,read,h⟩ := bind_ok h
  obtain ⟨p,prepared,h⟩ := bind_ok h
  split at h
  case isFalse => cases h
  rename_i population
  obtain ⟨s',set,h⟩ := bind_ok h
  split at h
  case isFalse => cases h
  cases h
  have files_eq : files.publicFile = pub ∧ files.circuitFile = r.circuit := by
    unfold Plain.inputs at read
    split at read
    case h_2 => cases read
    split at read
    case h_2 =>
      split at read
      · obtain ⟨_,thrown,-⟩ := bind_ok read
        cases thrown
      · cases read
    dsimp only at read
    split at read
    · obtain ⟨_,thrown,-⟩ := bind_ok read
      cases thrown
    · obtain ⟨_,-,read⟩ := bind_ok read
      cases read
      exact ⟨rfl,rfl⟩
  have profile : p.files = files ∧ p.population = 2*r.blocks := by
    refine ⟨?_,by simpa using population⟩
    unfold Plain.prepare at prepared
    obtain ⟨_,-,prepared⟩ := bind_ok prepared
    dsimp only at prepared
    split at prepared
    case isFalse => cases prepared
    obtain ⟨_,-,prepared⟩ := bind_ok prepared
    cases prepared
    rfl
  have built : s.profile = p ∧ s.sample = Plain.subset p.population #[2*i.val+k.val] := by
    unfold Argument.setting at set
    obtain ⟨_,-,set⟩ := bind_ok set
    obtain ⟨_,-,set⟩ := bind_ok set
    split at set
    case h_2 => cases set
    cases set
    exact ⟨rfl,rfl⟩
  exact ⟨pub,written,by rw [built.1, profile.1]; exact files_eq.1,by rw [built.1, profile.1]; exact files_eq.2,
    by rw [built.2, profile.2]⟩

/-- Any prover: its replies are arbitrary and the verifier follows the
    protocol. A verdict of one means the two commitments and the two
    challenges arrived, the challenges select block i and child k, and the
    repository's verifier accepted the record written from Flock's messages
    for the statement set up for that child alone: `setting` on the two
    commitments, i and k. -/
theorem protocol_accepted {reply : Reply Ask} {h : Rounds.History} (honest : Follows "verifier" reply)
    (ran : Rounds.Protocol.interact r.protocol reply = .ok h) (one : h[r.rounds.length]?.join = some [true]) :
    ∃ d c m e rest stageOne first stageTwo i k s,
      r.reads.mapM (fun i => h[i]?.join) = some (d :: c :: m :: e :: rest) ∧
      toBytes d = some stageOne ∧ toBytes c = some first ∧ toBytes m = some stageTwo ∧
      r.sample first e = .ok (i,k) ∧ r.setting stageOne stageTwo i k = .ok s ∧
      ∃ bytes proofs text spec t, rest.mapM toBytes = some bytes ∧ record s bytes.toArray proofs = .ok text ∧
        Plain.setup s.profile s.sample = .ok (spec,t) ∧
        _root_.Flock.verify spec #[Setup.ofCircuit t] text proofs = .ok () := by
  rw [r.protocol_eq] at ran
  obtain ⟨ms,read,ok⟩ := (verdict_one_of honest ran).mp one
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
      obtain ⟨bytes,proofs,text,spec,t,flock⟩ := decision_ok (s := s) (messages := rest) (by rw [e]; rfl)
      exact ⟨d,c,m,second,rest,stageOne,first,stageTwo,i,k,s,read,one,two,three,sampled,set,
        bytes,proofs,text,spec,t,flock⟩

/-- An omitted commitment, challenge or Flock message leaves no verdict. -/
theorem protocol_absent {reply : Reply Ask} {h : Rounds.History} (honest : Follows "verifier" reply)
    (ran : Rounds.Protocol.interact r.protocol reply = .ok h)
    {i : Nat} (lt : i < r.rounds.length) (omitted : h[i]?.join = none) : h[r.rounds.length]?.join = none := by
  rw [r.protocol_eq] at ran
  refine verdict_absent_of honest ran ?_ omitted
  simp only [reads, List.mem_append, List.mem_range'_1]
  rw [r.length] at lt
  by_cases small : i < 4
  · left; simp; omega
  · right; omega

end Laws
end Registered
end Verity.Flock.Argument
