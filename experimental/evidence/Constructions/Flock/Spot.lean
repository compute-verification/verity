import Commitments.FV3
import verity.protocols.proof.SPOT
import evidence.Constructions.Subset
import evidence.Constructions.Flock.Session
import security.Definitions.Protocols.Layout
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
open Verity.Security

/-! ## The chain as a circuit

Flock relates no instance to another, so this circuit is SPOT's: the
declared computation whose blocks the two stages sample. That the second
instance of a block reads the first's output holds only through the one
commitment both statements list. -/

/-- Instances 2j and 2j+1 of a netlist as block j. Where the rows of the
    second would read its first port, they read the output of the first.
    The second's own first-port positions stay input gates that nothing
    reads and no child owns. -/
structure Chain where
  wiring : Wiring
  /-- positions 1 to `first` are the first port -/
  first : Nat
  /-- the positions of the output, in the order of its port -/
  out : Array Nat

namespace Chain
/-- The second instance of a block. -/
def fed (h : Nat) : Bool := h % 2 == 1

variable (c : Chain)

/-- A position of a fed instance that its rows read from the instance before. -/
def borrowed (h i : Nat) : Bool := fed h && 0 < i && i ≤ c.first

/-- A position within instance h as a gate of the chain. A borrowed
    position is a gate of the instance before. The fed instance's own gates
    at those positions stay in the circuit as inputs: no child owns them
    and no gate reads them, which the layout's checks confirm. -/
def place (h i : Nat) : Nat :=
  if c.borrowed h i then (h-1)*c.wiring.stride + c.out.getD (i-1) 0 else h*c.wiring.stride + i

/-- What reading an instance in the chain needs: rows read earlier
    positions, and the output is as wide as the first port, inside the
    inputs' width, at distinct positions of the instance. -/
def wellFormed : Bool :=
  c.wiring.ordered && c.out.size == c.first && decide (c.first ≤ c.wiring.inputs) &&
    decide c.out.toList.Nodup && c.out.all (· < c.wiring.stride)

/-- n instances in pairs. Each gate is the netlist's at its position. -/
def circuit (n : Nat) : CircuitDescription Op where
  size := n*c.wiring.stride
  gate g := c.wiring.gate (c.place (g.val / c.wiring.stride)) g.val (g.val % c.wiring.stride)
  outputCount := 0
  output := Fin.elim0

/-- Positions of instance h as gates of the chain. A well-formed chain
    places every position of an instance inside the circuit. -/
def gates (n h : Nat) (r : List Nat) : List (c.circuit n).Gate :=
  r.filterMap fun i => if lt : c.place h i < n*c.wiring.stride then some ⟨c.place h i,lt⟩ else none

/-- The child that owns a gate: its instance, but for a position the
    instance borrows. -/
def owner (blocks : Nat) (g : Nat) : Option (Fin blocks × Fin 2) :=
  let h := g / c.wiring.stride
  if c.borrowed h (g % c.wiring.stride) then none
  else if lt : h/2 < blocks then some (⟨h/2,lt⟩,⟨h%2,Nat.mod_lt _ (by decide)⟩) else none

end Chain

/-- The chain of a table of three rows: two inputs and an output. -/
def Table.chain (t : Table) : Chain :=
  ⟨t.wiring,(t.rows.head?.map (·.gates.length)).getD 0,((t.rows.getLast?.map (·.gates)).getD []).toArray⟩

/-- Block j is instances 2j and 2j+1. Its stage-one ports are the first
    instance's inputs, then the second's own input and its output. Its
    stage-two port is the value between them. A child's ports are in the
    order of Flock's table: inputs, then the output. -/
def pairs (blocks : Nat) : Sampled.PortShape :=
  ⟨blocks,2,4,1,fun k => if k.val = 0 then [.one 0,.one 1,.two 0] else [.two 0,.one 2,.one 3]⟩

/-- The layout of a chain of `blocks` pairs whose instances commit the
    three rows `rows`. The slot of a row is its row in Flock's public file.
    A fed instance's first row is the row before it, the output of the
    instance it reads. -/
def Chain.layout (c : Chain) (rows : List (List Nat)) (blocks : Nat) : Sampled.PortLayout (c.circuit (2*blocks)) :=
  let slot := fun (h p : Nat) => if Chain.fed h && p == 0 then h*rows.length - 1 else h*rows.length + p
  let port := fun (h p : Nat) => (⟨slot h p,c.gates (2*blocks) h (rows.getD p [])⟩ : Port (c.circuit (2*blocks)).Gate)
  let block := (Array.range blocks).map fun j =>
    ([port (2*j) 0,port (2*j) 1,port (2*j+1) 1,port (2*j+1) 2],[port (2*j) 2])
  -- the row of a position within an instance
  let row := rows.zipIdx.foldl (fun a (r,p) => r.foldl (fun a i => a.set! i (some p)) a)
    (Array.replicate c.wiring.stride none)
  { toPortShape := pairs blocks
    owner := fun g => c.owner blocks g.val
    one := fun j => (block.getD j.val ([],[])).1
    two := fun j => (block.getD j.val ([],[])).2
    slot := fun g =>
      let (h,i) := (g.val / c.wiring.stride,g.val % c.wiring.stride)
      if c.borrowed h i then none else (row.getD i none).map (slot h) }

/-- The layout of a table's chain, for a population in pairs. -/
def Table.layout (t : Table) :
    V (Sampled.PortLayout (t.chain.circuit (2*(t.population/2)))) := do
  let c := t.chain
  unless t.population == 2*(t.population/2) && t.rows.length == 3 && c.wellFormed &&
      t.rows.all (·.gates.all (· < c.wiring.stride)) &&
      t.rows.head?.map (·.gates) == some ((List.range c.first).map (· + 1)) do
    throw "SPOT: not a chain of pairs"
  return c.layout (t.rows.map (·.gates)) (t.population/2)

/-- Commitment q of a commitment message. -/
def entry (message : ByteArray) (q : Nat) : ByteArray := message.extract (128*q) (128*(q+1))

/-- The statement of child k of block i under the two commitment
    messages: its gates, and its ports with the stage-one commitments of
    its block and the stage-two commitments. -/
def selected {D : CircuitDescription Op} (L : Sampled.PortLayout D) (stageOne stageTwo : ByteArray)
    (i : Fin L.blocks) (k : Fin L.children) : CircuitStatement D rowCommitment :=
  L.statement rowCommitment (fun j q => rowBits 1024 (entry stageOne (L.ones*j.val+q)))
    (fun q => rowBits 1024 (entry stageTwo q)) i k

/-- Its commitments, in order, are the ones the shape selects from the
    two messages: what the verifier writes into Flock's public file. -/
theorem selected_commitments {D : CircuitDescription Op} (L : Sampled.PortLayout D) (ok : L.sized = true)
    (stageOne stageTwo : ByteArray) (i : Fin L.blocks) (k : Fin L.children) :
    (selected L stageOne stageTwo i k).ports.map (·.2) =
      (L.select (entry stageOne) (entry stageTwo) i k).map (rowBits 1024) :=
  L.commitments ok (rowBits 1024) (entry stageOne) (entry stageTwo) i k

/-! ## The protocol -/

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

def shape : Sampled.PortShape := pairs r.blocks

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
  unless rows.length == r.rows.size && rows.all (·.size == 128) && r.filler.size == 128 do
    throw "SPOT: one 128-byte commitment per row"
  let other := r.rows.foldl (fun b _ => b ++ r.filler) .empty
  let body := (List.range (2*r.blocks)).foldl (fun b g => b ++ if g == h then rows.foldl (· ++ ·) .empty else other) .empty
  return (← Rows.change ⟨r.header,.empty⟩ r.rows body).file

/-- Flock's statement for the selected child. It depends on the two
    commitments and the two challenges alone. The registration fixes no
    profile: `o` is the one whose verifier decides the child. -/
def settingWith (o : Ops) (stageOne stageTwo : ByteArray) (i : Fin r.shape.blocks) (k : Fin r.shape.children)
    (child : Plain.Profile → Json → Nat → V Setting := Argument.settingWith o) : V Setting := do
  unless stageOne.size == 128*(r.shape.ones*r.shape.blocks) do throw "SPOT: the stage-one commitment has another size"
  unless stageTwo.size == 128*r.shape.twos do throw "SPOT: the stage-two commitment has another size"
  let h := 2*i.val + k.val
  let pub ← r.file h (r.commitments stageOne stageTwo i k)
  let p ← Plain.prepare (← Plain.inputs r.circuit pub r.partition r.program) 1
  unless p.population == 2*r.blocks do throw "SPOT: the circuit has another population"
  let s ← child p (Plain.subset p.population #[h]) r.schedule.bound
  unless s.schedule == r.schedule do throw "SPOT: the statement's interaction is not the registered one"
  return s

def setting (stageOne stageTwo : ByteArray) (i : Fin r.shape.blocks) (k : Fin r.shape.children) : V Setting :=
  inlined% r.settingWith Plain.ops stageOne stageTwo i k Argument.setting

theorem setting_with (stageOne stageTwo : ByteArray) (i : Fin r.shape.blocks) (k : Fin r.shape.children) :
    r.setting stageOne stageTwo i k = r.settingWith Plain.ops stageOne stageTwo i k := rfl

/-- The coins of one run: the first challenge, the second, then Flock's. -/
abbrev Coins := Bits (8*SPOT.challengeBytes r.blocks 1) × Bool × _root_.Verity.Flock.Argument.Coins r.schedule

/-- The verifier's answers in a run with these coins. -/
def provide (c : r.Coins) {p : Rounds.Party} {α : Type} : Ask p α → Option α
  | .coins 1 => some (List.ofFn c.1)
  | .coins 3 => some [c.2.1]
  | request => c.2.2.provide 4 request

/-- Positions 0 to 3 of the parent, then Flock's messages in order. -/
def decisionWith (o : Ops) (messages : List Rounds.Message)
    (setting : ByteArray → ByteArray → Fin r.shape.blocks → Fin r.shape.children → V Setting :=
      fun one two i k => r.settingWith o one two i k)
    (child : Setting → List Rounds.Message → V Unit := Argument.decisionWith o) : V Unit := do
  let d :: c :: m :: e :: rest := messages | throw "SPOT: missing statement"
  let some stageOne := toBytes d | throw "SPOT: stage-one commitment"
  let some first := toBytes c | throw "SPOT: first challenge"
  let some stageTwo := toBytes m | throw "SPOT: stage-two commitment"
  let (i,k) ← r.sample first e
  child (← setting stageOne stageTwo i k) rest

def decision (messages : List Rounds.Message) : V Unit :=
  inlined% r.decisionWith Plain.ops messages r.setting Argument.decision

theorem decision_with (messages : List Rounds.Message) :
    r.decision messages = r.decisionWith Plain.ops messages := rfl

/-- Flock's rounds at `next` onward, then the verdict over the parent's
    statement and every one of those rounds. The prover's replies read the
    parent's statement, which it sent or was sent, and Flock's own earlier
    rounds. -/
def baseWith (o : Ops) (next : Nat) (_samples statement : List Nat)
    (decision : List Rounds.Message → V Unit := fun ms => r.decisionWith o ms) : Rounds.Protocol Ask :=
  let turns := r.schedule.turns
  interactionFrom statement next turns ++
    [Rounds.verdict "verifier" (statement ++ List.range' next turns.length) fun ms => (decision ms).isOk]

def base (next : Nat) (samples statement : List Nat) : Rounds.Protocol Ask :=
  inlined% r.baseWith Plain.ops next samples statement r.decision

theorem base_with (next : Nat) (samples statement : List Nat) :
    r.base next samples statement = r.baseWith Plain.ops next samples statement := rfl

/-- The prover's stage-one commitment, then Core's SPOT. The prover's
    stage-two commitment is its reply at position 2. The first challenge
    has the bytes that select one block; the second is one bit. -/
def protocolWith (o : Ops)
    (base : Nat → List Nat → List Nat → Rounds.Protocol Ask := fun next samples statement =>
      r.baseWith o next samples statement) : Rounds.Protocol Ask :=
  ⟨"prover",[],.ask (.reply 0),fun m _ => some m,false⟩ ::
    Rounds.spot "prover" "verifier" (.reply 2) (.coins 1, 8 * SPOT.challengeBytes r.blocks 1) (.coins 3, 1)
      (fun x _ => some x) base

def protocol : Rounds.Protocol Ask := inlined% r.protocolWith Plain.ops r.base

theorem protocol_with : r.protocol = r.protocolWith Plain.ops := rfl

section Laws

/-- Core's SPOT, as the three rounds it schedules before the argument. -/
theorem spot_eq {I : Rounds.Inputs} {X : Type} {p v : Rounds.Party} (witness : I p X) (first second : I v Rounds.Message × Nat)
    (commit : X → Rounds.Message → Option Rounds.Message) (base : Nat → List Nat → List Nat → Rounds.Protocol I) :
    Rounds.spot p v witness first second commit base =
      [Rounds.challenge v [0] first, Rounds.reply p witness 1 commit, Rounds.challenge v [2] second] ++
        base 4 [1,3] [0,1,2,3] := rfl

/-- The position of the verdict: after the parent's four messages and Flock's. -/
def last : Nat := 4 + r.schedule.turns.length

/-- The messages the verdict reads: the parent's four, then Flock's. -/
def reads : List Nat := [0,1,2,3] ++ List.range' 4 r.schedule.turns.length

/-- The protocol ends in its one verdict, at `last`. -/
theorem protocol_eq : ∃ g : Rounds.Protocol Ask, g.length = r.last ∧
    r.protocol = g ++ [Rounds.verdict "verifier" r.reads fun ms => (r.decision ms).isOk] := by
  refine ⟨r.protocol.dropLast,?_,?_⟩
  · simp [protocol, base, spot_eq, last, interaction_length]; omega
  · simp [protocol, base, reads, spot_eq, List.dropLast_cons_of_ne_nil]

theorem valid : r.protocol.valid = true := by
  have turns := interaction_valid (turns := r.schedule.turns) [0,1,2,3] 4 (by simp)
  change Rounds.Protocol.valid ([_] ++ ([_,_,_] ++ (interactionFrom [0,1,2,3] 4 r.schedule.turns ++ [_]))) 0 = true
  simp only [Rounds.Protocol.valid_append, Rounds.valid_verdict, List.length_cons, List.length_nil, Nat.zero_add,
    turns, interaction_length, Bool.and_eq_true, Bool.true_and]
  refine ⟨by simp [Rounds.Protocol.valid],by simp [Rounds.Protocol.valid, Rounds.challenge, Rounds.reply, Rounds.Action.wire],?_⟩
  simp
  omega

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

end Laws
end Registered
end Verity.Flock.Argument
