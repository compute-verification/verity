import Commitments.FV3
import evidence.Constructions.Flock.Session
import evidence.Constructions.Flock.Statement
import evidence.Constructions.Flock.Spot
import evidence.Constructions.Flock.Zk
import Reference

/-! Run Flock's interaction through Core on a session read from disk. The
    provider plays back the prover's messages and the verifier's coins. The
    statement, the schedule and the record come from Session. -/
set_option autoImplicit false
open Lean (Json)
open Verity Verity.Flock Verity.Flock.Argument
open _root_.Flock (V hexOf unhex)

namespace Run

def fail {α : Type} (why : String) : IO α := throw (IO.userError why)
def need (b : Bool) (why : String) : IO Unit := unless b do fail why
def get {α : Type} (v : V α) : IO α := IO.ofExcept v

structure Files where
  circuit : ByteArray
  pub : ByteArray
  partition : ByteArray
  program : ByteArray

def readFiles (stage : System.FilePath) : IO Files := do
  let read := fun name => IO.FS.readBinFile (stage / name)
  return ⟨← read "circuit.txt",← read "pub-32.bin",← read "partition.json",← read "program.json"⟩

/-- The setting a profile's function gives on the public files and a sample of the instances. -/
def prepared (f : Files) (ids : Array Nat) (setting : Plain.Profile → Json → V Setting) : V Setting := do
  let p ← Plain.prepare (← Plain.inputs f.circuit f.pub f.partition f.program) ids.size
  setting p (Plain.subset p.population ids)

/-- The plain verifier's setting. -/
def settingOf (f : Files) (ids : Array Nat) : V Setting := prepared f ids fitted

def tableOf (s : Setting) : V Table := do table (← Plain.setup s.profile s.sample).2

/-! ## The recorded messages -/

def field (j : Json) (path : List String) : V Json := path.foldlM (fun j k => j.getObjVal? k) j
def bytes (j : Json) (path : List String) : V ByteArray := do unhex (← (← field j path).getStr?)
/-- Field elements in the byte order of a message. -/
def join (j : Json) : V ByteArray := do
  (← j.getArr?).foldlM (fun b x => return b ++ ⟨(← unhex (← x.getStr?)).data.reverse⟩) .empty

/-- One message per turn, with the number of coins the record lists per round. -/
def recorded (table : String) (bound : Nat) (j : Json) (proofs : Array ByteArray) :
    V (Array ByteArray × List Nat) := do
  let mut m := #[← bytes j ["coin_tree","nonce"],
    (← bytes j ["coin_tree","root"]) ++ (← bytes j ["coin_tree","key"]),
    ← bytes j ["link","root_b",table]]
  let points ← (← (← field j ["link","points"]).getArr?).mapM join
  m := m.push (points.foldl (· ++ ·) .empty) |>.push (← join (← field j ["link","y"]))
  let mut plan := []
  for s in ← (← field j ["streams"]).getArr? do
    let rounds ← (← field s ["rounds"]).getArr?
    plan ← rounds.toList.mapM fun r => do (← field r ["n"]).getNat?
    for r in rounds do
      m := m.push (← bytes r ["msg"]) |>.push (← join (← field r ["coins"]))
  for (proof,r) in proofs.zipIdx do
    let some frame := encodeProof bound table r proof | throw "proof too large"
    m := m.push (bytesOfBits frame)
  return (m,plan)

/-- Every field the verifier wrote also stands in the recorded session. -/
partial def within (mine theirs : Json) (path : String := "") : V Unit := do
  match mine,theirs with
  | .obj kvs,_ => for (k,v) in kvs.toArray do
      match theirs.getObjVal? k with
      | .ok other => within v other s!"{path}.{k}"
      | .error _ => unless v matches .null do throw s!"{path}.{k} is not recorded"
  | .arr xs,.arr ys =>
    unless xs.size == ys.size do throw s!"{path} has another length"
    for ((x,y),i) in (xs.zip ys).zipIdx do within x y s!"{path}[{i}]"
  | _,_ => unless mine.compress == theirs.compress do throw s!"{path} differs"

/-! ## One run through Core -/

abbrev Sent := Array (Option Rounds.Message)

/-- One message per turn. Position 1 carries every bit of the key but its last. -/
def send (m : Array ByteArray) : Sent := (m.map (some ∘ ofBytes)).modify 1 (·.map (·.dropLast))

def provider (sent : Sent) {p : Rounds.Party} {α : Type} : Ask p α → Except String (Option α)
  | .reply i => pure sent[i]?.join
  | .coins i => pure sent[i]?.join

/-- Core's `run` with the recorded answers. -/
def play (g : Rounds.Protocol Ask) (sent : Sent) : V Rounds.History := g.run (provider sent)

/-- A protocol that ends in one verdict, and the verifier's decision behind it. -/
structure Checked where
  protocol : Rounds.Protocol Ask
  /-- the position of the verdict -/
  last : Nat
  decision : List Rounds.Message → V Unit

/-- The two profiles of Flock at Core's rounds. -/
inductive Mode where
  | plain | masked

def Mode.setting : Mode → Plain.Profile → Json → V Setting
  | .plain => fitted
  | .masked => Masked.fitted

def Mode.flock (m : Mode) (s : Setting) : Checked :=
  let (protocol,decision) := match m with
    | .plain => (protocol s,decision s)
    | .masked => (Masked.protocol s,Masked.decision s)
  ⟨protocol,s.schedule.turns.length,decision⟩

/-- Two-stage SPOT whose child this profile decides. -/
def Mode.twoStageOf (m : Mode) (r : Registered) : Checked :=
  let (protocol,decision) := match m with
    | .plain => (r.protocol,r.decision)
    | .masked => (r.protocolWith Masked.ops,fun ms => r.decisionWith Masked.ops ms)
  ⟨protocol,r.last,decision⟩

def Mode.ops : Mode → Ops
  | .plain => Plain.ops
  | .masked => Masked.ops

/-- The rounds after Ligerito's: the masked profile's inner proof. -/
def Mode.inner : Mode → Nat
  | .plain => 0
  | .masked => 4

def Mode.settingOf (m : Mode) (f : Files) (ids : Array Nat) : V Setting := prepared f ids m.setting

/-- The labelled output of the run. None is an absent verdict. -/
def Checked.run (c : Checked) (sent : Sent) : V (Option Rounds.Message) := do
  let h ← play c.protocol sent
  unless c.protocol.outputs == [c.last] do throw "expected one output"
  return h[c.last]?.join

def Checked.why (c : Checked) (sent : Sent) : String := match sent.toList.mapM id with
  | none => "a message is absent"
  | some ms => match c.decision ms with | .ok _ => "" | .error e => e

/-- One run with the verdict it must give. A verdict of zero has a reason. -/
def expect (name : String) (c : Checked) (sent : Sent) (verdict : Bool) (reason : String := "") : IO Unit := do
  let e := c.why sent
  need ((← get (c.run sent)) == some [verdict]) s!"{name}: expected {verdict}, {e}"
  need (e.startsWith reason) s!"{name}: unexpected reason {e.take 200}"
  IO.println s!"{if verdict then 1 else 0}       {name}{if e.isEmpty then "" else "\n          " ++ e.take 150}"

def Mode.refused (m : Mode) (name reason : String) (s : Setting) (sent : Sent) : IO Unit :=
  expect name (m.flock s) sent false reason

/-- A challenge of another width: Core's round refuses it, so the run has
    no verdict, and the decision behind the verdict refuses it as well. -/
def unheard (name : String) (c : Checked) (sent : Sent) (reason : String) : IO Unit := do
  let e := c.why sent
  need ((← get (c.run sent)) == none) s!"{name}: expected no verdict"
  need (e.startsWith reason) s!"{name}: unexpected reason {e.take 200}"
  IO.println s!"absent  {name}\n          {e.take 150}"

def flip (b : ByteArray) (i : Nat) : ByteArray := b.set! i (b[i]! ^^^ 1)

/-- Refuse a statement before any message is sent. -/
def unprepared (name reason : String) (v : V Setting) : IO Unit := match v with
  | .ok _ => fail s!"{name}: the setup passed"
  | .error e => do
    need (e.startsWith reason) s!"{name}: unexpected reason {e.take 200}"
    IO.println s!"refused {name}\n          {e.take 150}"

/-! ## Changed public files -/

def rowsOf (f : Files) : IO Rows := get (Rows.parse f.pub)

def ports := #["x","cs","out"]

/-- The body with row i replaced by `f i`. -/
def _root_.Verity.Flock.Argument.Rows.rebuilt (r : Rows) (f : Nat → ByteArray) : ByteArray :=
  (List.range (r.body.size/128)).foldl (fun b i => b ++ f i) .empty

/-- Replace the rows and publish the roots that belong to them. -/
def _root_.Verity.Flock.Argument.Rows.replace (r : Rows) (f : Nat → ByteArray) : V Rows :=
  r.change ports (r.rebuilt f)

/-! ## The checks -/

def timed {α : Type} (name : String) (act : Unit → IO α) : IO α := do
  let start ← IO.monoMsNow
  let a ← act ()
  IO.println s!"-- {name}: {(← IO.monoMsNow) - start} ms"
  return a

def statement (f : Files) (s : Setting) : IO Unit := do
  let t ← get (tableOf s)
  let list ← get t.ports
  let rows ← rowsOf f
  need (t.rows.map (·.name) == ports.toList) "port names"
  need (list.length == ports.size*t.ids.length) "the number of ports"
  -- inputs x and cs of every claimed instance, then the outputs
  let expected := (t.ids.flatMap fun h => [3*h,3*h+1]) ++ t.ids.map (3*· + 2)
  for ((port,commitment),place) in list.zip expected do
    need (port.slot == place && port.gates.length == 1024) s!"port at row {place}"
    need ((bytesOfBits commitment).data == (rows.row place).data) s!"the commitment at row {place}"
  IO.println s!"Statement: {t.circuit.size} gates in {t.population} instances, {t.ids.length} claimed, {list.length} ports of 1024 bits, inputs then outputs. The commitments are the rows of the public file."

structure Session where
  mode : Mode
  files : Files
  ids : Array Nat
  setting : Setting
  messages : Array ByteArray
  sent : Sent

/-- The record of a session and the instances it sampled. -/
def sampled (session : System.FilePath) : IO (Json × Array Nat) := do
  let theirs ← get (Json.parse (← IO.FS.readFile (session / "session.json")))
  return (theirs,← get (do (← (← field theirs ["unit_draw","units"]).getArr?).mapM (·.getNat?)))

/-- Its two proofs and its messages, one per turn of the statement's schedule. -/
def messagesOf (s : Setting) (session : System.FilePath) (theirs : Json) : IO (Array ByteArray × Array ByteArray) := do
  let name := s.profile.files.tags.table
  let proofs ← #["rep0","rep1"].mapM fun r => IO.FS.readBinFile (session / s!"{name}.{r}.bin")
  let (m,plan) ← get (recorded name s.schedule.bound theirs proofs)
  need (plan == s.schedule.plan && m.size == s.schedule.turns.length) "the schedule differs from the session"
  return (proofs,m)

def load (mode : Mode) (stage session : System.FilePath) : IO Session := do
  let f ← readFiles stage
  let (theirs,ids) ← sampled session
  let s ← timed "setup" fun _ => get (mode.settingOf f ids)
  let (proofs,m) ← messagesOf s session theirs
  need (mode.flock s).protocol.valid "the schedule is not valid"
  within (← get (Json.parse (← get (record s m proofs)))) theirs |> get
  return ⟨mode,f,ids,s,m,send m⟩

def honest (x : Session) : IO Unit := do
  let s := x.setting
  IO.println s!"Schedule: {s.schedule.turns.length} messages before the verdict, {s.schedule.plan.length} rounds in each repetition, {s.schedule.plan.sum} coins of 128 bits in each."
  let verdict ← timed "honest run" fun _ => get ((x.mode.flock s).run x.sent)
  need (verdict == some [true]) s!"honest run: {(x.mode.flock s).why x.sent}"
  IO.println "1       the honest interaction"
  IO.println "The record written from the messages agrees with the recorded session in every field it has."
  statement x.files s
  -- The nonce protects the prover. The verifier only requires its form.
  need ((← get ((x.mode.flock s).run (x.sent.set! 0 (some (ofBytes (flip x.messages[0]! 0)))))) == some [true]) "changed nonce"
  IO.println "1       changed nonce (the prover's own randomness, which this verifier does not bind)"
  need ((← get ((x.mode.flock s).run (x.sent.set! 1 (some (ofBytes x.messages[1]!))))) == none) "a key of 2560 bits"
  IO.println "absent  a coin-tree key drawn with its last bit, which the round does not take: the verifier sets it to zero"
  timed "omissions" fun _ => do
    for i in [0:x.sent.size] do
      let h ← get (play (x.mode.flock s).protocol (x.sent.set! i none))
      need ((h.extract i h.size).all (·.isNone) && (h.extract 0 i).all (·.isSome)) s!"omitted message {i}"
  IO.println s!"absent  every one of the {x.sent.size} messages omitted in turn, coins included"

/-- Each case changes one bit of one message, by position and byte. -/
def flips (x : Session) (cases : List (String × Nat × Nat × String)) : IO Unit := do
  for (title,i,j,reason) in cases do
    x.mode.refused title reason x.setting (x.sent.set! i (some (ofBytes (flip x.messages[i]! j))))

def replies (x : Session) : IO Unit := do
  let s := x.setting
  flips x [("changed root_B",2,0,"S16/R1"),
    ("changed link value",4,31,"S10"),
    ("changed first message of repetition 0",s.schedule.place 0 0,40,"R2: round 0"),
    ("changed message of repetition 1, round 40",s.schedule.place 1 40,20,"R2: round 40"),
    ("changed last message of repetition 1",s.schedule.place 1 (s.schedule.plan.length-1),0,s!"R2: round {s.schedule.plan.length-1}")]

def frames (x : Session) : IO Unit := do
  let s := x.setting
  let last := s.schedule.place 2 0
  flips x [("changed proof frame 0, byte 100000",last,100000,"merkle"),
    ("changed proof frame 1, byte 280000",last+1,280000,"merkle"),
    ("changed padding of proof frame 0",last,s.schedule.bound-1,"nonzero padding")]
  x.mode.refused "proof frames exchanged" "incorrect stream" s
    ((x.sent.set! last x.sent[last+1]!).set! (last+1) x.sent[last]!)
  x.mode.refused "truncated proof frame" "frame length" s
    (x.sent.set! last (some (ofBytes (x.messages[last]!.extract 0 1000))))

/-- The replies answer the recorded coins, not these. A link point has
    m_pts coordinates of 16 bytes, and the second point follows the first. -/
def coins (x : Session) : IO Unit := do
  let s := x.setting
  let at_ := fun (point coordinate : Nat) => 16*(point*s.spec.mPts + coordinate)
  flips x [("other link coins, point 0, coordinate 9",3,at_ 0 9,"opening: ring-switch claim 2"),
    ("other link coins, point 0, coordinate 24",3,at_ 0 24,"opening: ring-switch claim 2"),
    ("other link coins, point 1, coordinate 26",3,at_ 1 26 + 15,"opening: ring-switch claim 3"),
    ("other coins in repetition 0, round 1",s.schedule.place 0 1+1,0,""),
    ("other coins in repetition 1, round 50",s.schedule.place 1 50+1,0,""),
    ("other coins in repetition 0, round 50",s.schedule.place 0 50+1,0,"")]

/-- Coins that no later message depends on. -/
def unbound (x : Session) : IO Unit := do
  let s := x.setting
  let at_ := fun (point coordinate : Nat) => 16*(point*s.spec.mPts + coordinate)
  -- The prover's messages do not depend on these coordinates. The verifier
  -- evaluates coordinates 0 to 5 of each claim itself, and no region of
  -- this statement reads coordinates 11 to 23.
  for (point,coordinate) in [(0,0),(0,5),(0,11),(0,23),(1,0)] do
    let changed := x.sent.set! 3 (some (ofBytes (flip x.messages[3]! (at_ point coordinate))))
    need ((← get ((x.mode.flock s).run changed)) == some [true]) s!"link coordinate {coordinate}"
    IO.println s!"1       other link coins, point {point}, coordinate {coordinate}, which no message depends on"
  -- Flock.bindAndZerocheck draws six coins first and discards them. In the
  -- last two rounds of Ligerito, its coins weigh checks that the opened rows and
  -- the final proof already satisfy, and no message follows them.
  let last := s.schedule.plan.length-1-x.mode.inner
  for (r,k,what) in [(0,0,"which the verifier draws and discards"),(1,0,"which the verifier draws and discards"),
      (0,last-1,"which weighs the consistency of rows already opened"),
      (1,last-1,"which weighs the consistency of rows already opened"),
      (0,last,"which weighs equations the final proof satisfies"),
      (1,last,"which weighs equations the final proof satisfies")] do
    let changed := x.sent.set! (s.schedule.place r k+1) (some (ofBytes (flip x.messages[s.schedule.place r k+1]! 0)))
    need ((← get ((x.mode.flock s).run changed)) == some [true]) s!"repetition {r}, round {k}"
    IO.println s!"1       other coins in repetition {r}, round {k}, {what}"

/-- The same messages against another statement. -/
def commitments (x : Session) : IO Unit := do
  let f := x.files
  let ids := x.ids
  let rows ← rowsOf f
  need ((← get (rows.replace rows.row)).file == f.pub) "the recomputed public file differs"
  let i := 3*ids[0]!
  let j := 3*ids[1]!
  let output := fun r => if r == i+2 then flip (rows.row r) 5 else rows.row r
  let onlyRow : Rows := ⟨rows.header,rows.rebuilt output⟩
  unprepared "changed output commitment under the old root" "row out: the rows' b || c do not hash"
    (x.mode.settingOf {f with pub := onlyRow.file} ids)
  for (title,g,reason) in [("changed output commitment with its root",output,"opening: ring-switch claim 6"),
      ("output commitments of two instances exchanged, with the root",
        fun r => if r == i+2 then rows.row (j+2) else if r == j+2 then rows.row (i+2) else rows.row r,
        "opening: ring-switch claim 6"),
      ("ports x and cs exchanged in one instance, with their roots",
        fun r => if r == i then rows.row (i+1) else if r == i+1 then rows.row i else rows.row r,
        "opening: ring-switch claim 2"),
      ("ports x and cs exchanged everywhere, with their roots",
        fun r => match r%3 with | 0 => rows.row (r+1) | 1 => rows.row (r-1) | _ => rows.row r,
        "opening: ring-switch claim 2")] do
    let changed ← get (rows.replace g)
    x.mode.refused title reason (← get (x.mode.settingOf {f with pub := changed.file} ids)) x.sent

def circuits (x : Session) : IO Unit := do
  let f := x.files
  let some free := (Array.range x.setting.profile.population).find? (!x.ids.contains ·) | fail "a free instance"
  let other := (x.ids.pop.push free).qsort fun a b => a < b
  x.mode.refused "another claimed instance" "" (← get (x.mode.settingOf f other)) x.sent
  -- A circuit the program does not define, first alone, then with its pin updated.
  let some text := String.fromUTF8? f.circuit | fail "circuit file"
  let lines := (text.splitOn "\n").toArray
  let some unit := lines.findIdx? (·.startsWith "CIRCUIT unit ") | fail "unit netlist"
  -- any row of the unit's netlist
  let row := unit + 2 + 3000
  let words := (lines[row]!.splitOn " ").toArray
  let changed := (String.intercalate "\n" (lines.set! row (" ".intercalate (words.set! 1
    (if words[1]! == "0" then "1" else "0")).toList)).toList).toUTF8
  need (changed != f.circuit) "circuit change"
  let rows ← rowsOf f
  let pin := fun file => hexOf (_root_.Flock.Sha512.hash file)
  let pinned : Rows := ⟨rows.header.replace (pin f.circuit) (pin changed),rows.body⟩
  need (pinned.header != rows.header) "circuit pin"
  unprepared "changed gate in the circuit file" "" (x.mode.settingOf {f with circuit := changed} x.ids)
  unprepared "changed gate with its pin" "" (x.mode.settingOf {f with circuit := changed, pub := pinned.file} x.ids)

/-- Two substitutions for the selected statement: the messages of a proof
    of another set of blocks over the same public files, and a commitment
    to the same port from another staging of the same values. -/
def substitution (x : Session) (other : System.FilePath) (elsewhere : System.FilePath) : IO Unit := do
  let s := x.setting
  let (theirs,ids) ← sampled other
  need (ids.all (!x.ids.contains ·)) "the other proof covers other blocks"
  let (_,m) ← messagesOf s other theirs
  need ((← get ((x.mode.flock (← get (x.mode.settingOf x.files ids))).run (send m))) == some [true]) "the other proof for its own blocks"
  IO.println "1       the other proof, for its own blocks"
  x.mode.refused "the other proof, for the selected blocks" "opening: ring-switch claim 2" s (send m)
  let mine ← rowsOf x.files
  let theirRows ← rowsOf (← readFiles elsewhere)
  let i := 3*x.ids[0]!
  need (mine.row i != theirRows.row i) "the other staging uses other salts"
  for (title,r) in [("x of the first claimed instance",i),("out of the first claimed instance",i+2)] do
    let changed ← get (mine.replace fun k => if k == r then theirRows.row k else mine.row k)
    x.mode.refused s!"substituted commitment to {title}, from another staging" ""
      (← get (x.mode.settingOf {x.files with pub := changed.file} x.ids)) x.sent

/-! ## The masked profile's own messages -/

/-- Where the fields of a masked proof file start. -/
structure Places where
  round1ab : Nat
  round1c : Nat
  /-- the zerocheck's rounds, final_a, final_b, final_c -/
  rounds : Nat
  finalC : Nat
  /-- the lincheck's rounds -/
  lincheck : Nat
  zPartial : Nat
  /-- the first extra lane of the first opened row of level 0 -/
  lane : Nat
  /-- Ligerito's sumcheck messages, the lane rounds first -/
  messages : Nat
  /-- its out-of-domain values, level 0's first -/
  ood : Nat
  level0 : Nat
  inner : Nat
  /-- the symbols of Y -/
  word : Nat

def places (s : Setting) (proof : ByteArray) : V Places := do
  let (_,t) ← Masked.setup s.profile s.sample
  let (sched,tPad) ← _root_.Flock.Zk.schedule t.wideLeaf t.m
  let lay := _root_.Flock.Zk.PadLayout.new t.m t.c.kLog sched.k0
  let l0 := sched.levels.getD 0 default
  let cap := 8 + 64*2^l0.cap
  -- the PCS parameters take 33 bytes, and every list has its length before it
  let round1ab := cap + 33 + 8
  let round1c := round1ab + 1024 + 8
  let rounds := round1c + 1024 + 8
  let finalC := rounds + 32*(t.m-6) + 32
  let lincheck := finalC + 16 + 8 + 8
  let zPartial := lincheck + 32*(t.c.kLog-6) + 8
  let claims := 2 + s.spec.points*t.regions.size
  let lane := zPartial + 1024 + 16 + 8 + claims*(8 + 2048 + 8) + 8 + cap + 8 + 8 + 16*2^l0.lanes
  let inner := proof.size - Masked.innerBytes lay.len
  let level0 := inner - (96 + 8 + 32*tPad)
  -- before the tag: the nonces of R+1 levels, 3R+2 claim batches and no fold, then the values
  let R := sched.levels.size - 1
  let ood := level0 - 1 - (8 + 8*(R+1)) - (8 + 8*(3*R+2)) - 8 - 16*(1+2*R)
  let messages := ood - 8 - (8 + 8*(R+1)) - 64*(sched.k0 + 8 + 7*(R-1))
  unless proof[level0-1]? == some 1 do throw "the tag of level 0's hiding messages"
  return ⟨round1ab,round1c,rounds,finalC,lincheck,zPartial,lane,messages,ood,level0,inner,lay.len + _root_.Flock.Zk.K_PAD⟩

def sameAt (a : ByteArray) (i : Nat) (b : ByteArray) (j n : Nat) : Bool :=
  i + n ≤ a.size && (List.range n).all fun k => a[i+k]! == b[j+k]!

/-- Change one byte of repetition r's proof and, if a round carries that
    element, the same byte of that round's message, as a prover would that
    sent the changed value throughout. Returns the round it found. -/
def throughout (x : Session) (r start at_ : Nat) : IO (Sent × Option Nat) := do
  let s := x.setting
  let frame := s.schedule.place 2 0 + r
  let i := start + at_
  let mut sent := x.sent.set! frame (some (ofBytes (flip x.messages[frame]! i)))
  for k in [0:s.schedule.plan.length] do
    let p := s.schedule.place r k
    let m := x.messages[p]!
    for j in [0:m.size-15] do
      if m[j]! == x.messages[frame]![i]! && sameAt m j x.messages[frame]! i 16 then
        sent := sent.set! p (some (ofBytes (flip m j)))
        return (sent,some k)
  return (sent,none)

/-- Each kind of message the plain profile does not send, or sends unmasked:
    changed in its round, changed in the proof, and changed in both. Shard
    i of n takes every n-th kind. -/
def maskedMessages (x : Session) (i n : Nat) : IO Unit := do
  let s := x.setting
  let r := 1
  let frame := s.schedule.place 2 0 + r
  let head := 13 + s.profile.files.tags.table.utf8ByteSize
  let length := (List.range 4).foldr (fun i n => (x.messages[frame]![head-4+i]!).toNat + 256*n) 0
  let p ← get (places s (x.messages[frame]!.extract head (head+length)))
  let (spec,t) ← get (Masked.setup s.profile s.sample)
  need (s.schedule.bound == Masked.frameBytes s.profile spec t) "the frame's computed length"
  need (head + 4 + length ≤ s.schedule.bound) "the frame's length"
  IO.println s!"Frame: computed from the statement {s.schedule.bound} bytes. The proof file has {length}, with its header {head + 4 + length}."
  let y := p.inner + 400
  let opened := y + 16*p.word + 8
  let salts := opened + 32*_root_.Flock.Zk.Q + 8
  -- the field, its place, the check that refuses it when it is changed throughout
  let kinds := [
      ("the pads' commitment",p.inner+8,true,"zk inner: column"),
      ("masked round1_ab",p.round1ab,true,"zk inner: the batched constraint"),
      ("masked round1_c",p.round1c,true,"zk inner: the batched constraint"),
      ("a masked zerocheck round",p.rounds,true,"zk inner: the batched constraint"),
      ("masked final_a",p.finalC-32,true,"zk inner: the batched constraint"),
      ("masked final_b",p.finalC-16,true,"zk inner: the batched constraint"),
      ("a masked lincheck round",p.lincheck,true,"zk inner: the batched constraint"),
      ("level 0's masked out-of-domain value",p.ood,true,"zk inner: the batched constraint"),
      ("a masked lane round",p.messages,true,"zk inner: the batched constraint"),
      ("masked final_c",p.finalC,true,"zk inner: the batched constraint"),
      ("masked z_partial",p.zPartial,true,"zk inner: the batched constraint"),
      ("level 0's pair sum e",p.level0,true,"zk inner: the batched constraint"),
      ("level 0's blinded claim T'",p.level0+64,true,""),
      ("level 0's padding combination ybar",p.level0+104,true,""),
      ("the triple's rho",p.inner+72,true,"zk inner: the batched constraint"),
      ("the triple's sigma",p.inner+88,true,"zk inner: the batched constraint"),
      ("the commitment to tau",p.inner+112,true,"zk inner: τ does not open"),
      ("Y",y,true,"zk inner: the batched constraint"),
      ("the salt of tau",p.inner+184,false,"zk inner: τ does not open"),
      ("tau",p.inner+376,false,"zk inner: τ does not open"),
      ("an opened column of the pads",opened,false,"zk inner: column"),
      ("the salt of an opened column",salts,false,"zk inner: column"),
      ("the last node of the last path",length-1,false,"zk inner: column"),
      ("an extra lane of an opened row of level 0",p.lane,false,"merkle")]
  for ((name,at_,sentIn,reason),k) in kinds.zipIdx do
    unless k % n == i do continue
    let (both,found) ← throughout x r head at_
    match found with
    | none =>
      need (!sentIn) s!"{name}: in no round"
      x.mode.refused s!"changed {name}, in the proof alone (no round carries it)" reason s both
    | some k =>
      need sentIn s!"{name}: in round {k}"
      let place := s.schedule.place r k
      x.mode.refused s!"changed {name}, in round {k} alone" s!"R2: round {k}" s (x.sent.set! place both[place]!)
      x.mode.refused s!"changed {name}, in the proof alone" s!"R2: round {k}" s (x.sent.set! frame both[frame]!)
      x.mode.refused s!"changed {name}, in round {k} and the proof" reason s both

/-- A session of the same statement and sample under other coins. -/
def replayed (x : Session) (again : System.FilePath) : IO Unit := do
  let s := x.setting
  let (theirs,ids) ← sampled again
  need (ids == x.ids) "the other session's sample"
  let other := send (← messagesOf s again theirs).2
  expect "the other session, under its own coins" (x.mode.flock s) other true
  let coins := s.schedule.coinTurns.map (·.1)
  need (coins.any fun i => other[i]! != x.sent[i]!) "the same coins"
  x.mode.refused "the other session's messages and proofs, under these coins" "" s
    (coins.foldl (fun sent i => sent.set! i x.sent[i]!) other)
  let last := s.schedule.place 2 0
  x.mode.refused "the other session's proofs in place of these" "" s
    ((x.sent.set! last other[last]!).set! (last+1) other[last+1]!)

/-- A plain and a masked proof of one statement, each given to the other's
    verifier: the proof alone in Core's rounds, then the whole session. -/
def crossed (x : Session) (plainSession : System.FilePath) : IO Unit := do
  let (theirs,ids) ← sampled plainSession
  need (ids == x.ids) "the plain session's sample"
  -- A frame that holds either proof.
  let own ← get (prepared x.files ids fun p sample => setting p sample x.setting.schedule.bound)
  need (own.spec.sigma != x.setting.spec.sigma) "one Σ for both profiles"
  IO.println "The two profiles' sessions over this statement have different Σ."
  let (plainProofs,m) ← messagesOf own plainSession theirs
  let plainSent := send m
  expect "the plain session, for the plain verifier" (Mode.plain.flock own) plainSent true
  let swap := fun (to : Setting) (sent : Sent) (from_ : Setting) (other : Sent) =>
    let (i,j) := (to.schedule.place 2 0,from_.schedule.place 2 0)
    (sent.set! i other[j]!).set! (i+1) other[j+1]!
  x.mode.refused "plain proofs in a masked session" "" x.setting (swap x.setting x.sent own plainSent)
  Mode.plain.refused "masked proofs in a plain session" "" own (swap own plainSent x.setting x.sent)
  let maskedProofs ← get (Plain.decode x.setting.profile (n := x.setting.schedule.bound)
    (rowBits _ x.messages[x.setting.schedule.place 2 0]!,rowBits _ x.messages[x.setting.schedule.place 2 0 + 1]!))
  for (name,verdict) in [
      ("the plain record and proofs, for the masked verifier",
        do Masked.verify own.profile own.sample (← record own m plainProofs) plainProofs),
      ("the masked record and proofs, for the plain verifier",
        do Plain.verify own.profile own.sample (← record x.setting x.messages maskedProofs) maskedProofs)] do
    unprepared name "" (verdict.map fun _ => own)

/-! ## Two-stage SPOT -/

/-- Challenge bytes for which the subset sample selects exactly this block. -/
def coinsFor (population block : Nat) : IO ByteArray := do
  let w := (population.log2 + 72) / 8
  let word : ByteArray := ⟨(Array.range w).map fun k => (block >>> (8*(w-1-k))).toUInt8⟩
  let out := word ++ ⟨Array.replicate (SPOT.challengeBytes population 1 - w) 0⟩
  need (SPOT.subset population 1 out == some #[block]) "the constructed challenge"
  return out

/-- The commitment to a zero row under a zero salt. -/
def filler : ByteArray := rowBytes (n := 1024) (fun _ => false) (fun _ => false)

/-- What the verifier registers: the circuit's files, a public header of
    its population and the interaction for one instance. -/
def registered (mode : Mode) (f : Files) : IO Registered := do
  let s ← get (mode.settingOf f #[0])
  return ⟨f.circuit,f.partition,f.program,(← rowsOf f).header,ports,filler,s.profile.population/2,s.schedule⟩

/-- The table of the registered circuit, whose chain SPOT samples. -/
def chainOf (f : Files) : IO Table := do
  get (tableOf (← get (settingOf f #[0])))

/-- The chain of the whole population. -/
abbrev chained (t : Table) : CircuitDescription Op := t.chain.circuit (2*(t.population/2))

/-- A committed row as the prover holds it. -/
structure Opening where
  value : ByteArray
  salt : ByteArray

def Opening.commitment (o : Opening) : ByteArray := rowBytes (rowBits 1024 o.value) (rowBits 1536 o.salt)

/-- The prover's openings, five a block: the four of stage one in the
    order of the commitment, then the value between the two instances. -/
structure Openings where
  blocks : Nat
  data : ByteArray

def Openings.opening (c : Openings) (j q : Nat) : Opening :=
  let at_ := 320*(5*j+q)
  ⟨c.data.extract at_ (at_+128),c.data.extract (at_+128) (at_+320)⟩

/-- The openings of a child's ports, in the order of its statement. -/
def Openings.child (c : Openings) (j : Nat) (k : Fin 2) : List Opening :=
  if k.val = 0 then [c.opening j 0,c.opening j 1,c.opening j 4] else [c.opening j 4,c.opening j 2,c.opening j 3]

def Openings.stageOne (c : Openings) : ByteArray :=
  (List.range c.blocks).foldl (fun b j => (List.range 4).foldl (fun b q => b ++ (c.opening j q).commitment) b) .empty

/-- The gates of one block, evaluated on its three inputs. -/
def evaluateBlock (t : Table) (x cs cs' : ByteArray) : Array Bool :=
  let w := t.chain
  Reference.evaluate (w.circuit 2) fun g =>
    let (h,i) := (g / w.wiring.stride,g % w.wiring.stride)
    if w.borrowed h i then false
    else if h == 0 then (if i ≤ w.first then bitAt x (i-1) else bitAt cs (i-1-w.first)) else bitAt cs' (i-1-w.first)

/-- The honest prover's stage one: fresh inputs and salts for every block,
    and the two instances of each evaluated in a chain. -/
def stage (dir out : System.FilePath) : IO Unit := do
  let f ← readFiles dir
  let t ← chainOf f
  let w := t.chain
  need (w.wiring.inputs == 2*w.first && w.first == 1024 && w.out.size == 1024) "the circuit's ports"
  let mut data : ByteArray := .empty
  for _ in [0:t.population/2] do
    let x ← IO.getRandomBytes 128
    let cs ← IO.getRandomBytes 128
    let cs' ← IO.getRandomBytes 128
    let values := evaluateBlock t x cs cs'
    let output := fun (h : Nat) => bytesOfBits (n := 1024) fun i => values.getD (w.place h (w.out.getD i.val 0)) false
    for value in [x,cs,cs',output 1,output 0] do
      data := data ++ value ++ (← IO.getRandomBytes 192)
  let chain : Openings := ⟨t.population/2,data⟩
  IO.FS.writeBinFile (out / "chain.bin") data
  IO.FS.writeBinFile (out / "one.bin") chain.stageOne
  IO.println s!"Staged {chain.blocks} blocks: {chain.stageOne.size} bytes of stage-one commitments"

def chain (r : Registered) (out : System.FilePath) : IO Openings := do
  return ⟨r.blocks,← IO.FS.readBinFile (out / "chain.bin")⟩

/-- The files Flock's prover reads for one child: the verifier's public
    file for the child's commitments and the openings of its three rows.
    Every other instance is the zero row. `fresh` commits to the child's
    first port again, under another salt. -/
def child (dir out : System.FilePath) (i : Nat) (k : Fin 2) (fresh : Bool) (to : System.FilePath) : IO Unit := do
  -- the files are the same for both profiles
  let r ← registered .plain (← readFiles dir)
  let c ← chain r out
  let mut opened := c.child i k
  if fresh then
    opened := opened.modify 0 ({· with salt := ← IO.getRandomBytes 192})
  let h := 2*i + k.val
  let pub ← get (r.file h (opened.map (·.commitment)))
  let rows ← get (Rows.parse pub)
  let fill := fun (size : Nat) (own : Opening → ByteArray) => (List.range (2*r.blocks)).foldl (fun b g =>
    b ++ if g == h then opened.foldl (· ++ own ·) .empty else ⟨Array.replicate (3*size) 0⟩) ByteArray.empty
  IO.FS.createDirAll (to / "stage" / "tables")
  IO.FS.writeBinFile (to / "stage" / "pub-32.bin") pub
  IO.FS.writeBinFile (to / "stage" / "inst-32.bin")
    ((rows.header.replace "\"rows\":false" "\"rows\":true" ++ "\n").toUTF8 ++ fill 128 (·.value) ++ fill 192 (·.salt) ++ rows.body)
  IO.FS.writeFile (to / "sample.json") (Plain.subset (2*r.blocks) #[h]).compress

/-- The SPOT history: stage-one commitment, first challenge, stage-two
    commitment, second challenge, then Flock's messages. -/
def spotSent (one coins two : ByteArray) (second : Bool) (flock : Sent) : Sent :=
  #[some (ofBytes one),some (ofBytes coins),some (ofBytes two),some [second]] ++ flock

/-- The layout of the chain on the registered netlist: the executable
    checks that `Security.Sampled.PortLayout.binding` requires. -/
def layout (f : Files) : IO Unit := do
  let t ← chainOf f
  let L ← get t.layout
  need ((chained t).size == L.blocks*2*t.wiring.stride) "the size of the chain"
  need (← timed "sized" fun _ => return L.sized) "a block with another number of ports"
  need (← timed "ported" fun _ => return L.ported) "a boundary gate in no port"
  need (← timed "closed" fun _ => return L.closed) "a block reads another"
  need (← timed "separate" fun _ => return L.separate) "two ports share a gate"
  need (← timed "interior" fun _ => return L.interior) "a stage-two port on the boundary of its block"
  IO.println s!"Layout: {(chained t).size} gates in {L.blocks} blocks of {L.children} children. Every boundary gate of a child is in one of its ports, no block reads another, no two entries share a gate, and the stage-two port is inside its block."
  -- The same checks refuse the layouts they should.
  let bare : Security.Sampled.PortLayout (chained t) := {L with two := fun _ => []}
  need (!bare.ported) "ported without the stage-two port"
  let doubled : Security.Sampled.PortLayout (chained t) := {L with one := fun j => L.one j ++ L.two j}
  need (!doubled.separate) "an entry of both stages"
  let outer : Security.Sampled.PortLayout (chained t) := {L with two := fun j => (L.one j).take 1}
  need (!outer.interior) "a stage-two port of primary inputs"
  IO.println "Fails   without the stage-two port (ported), with it in both stages (separate), with a primary input in stage two (interior)"

/-- Without a proof of a child: the registered protocol and its refusals. -/
def spot (x : Session) : IO Unit := do
  let r ← registered x.mode x.files
  let spot := x.mode.twoStageOf r
  need r.protocol.valid "the schedule is not valid"
  need (r.schedule == x.setting.schedule) "one instance has another interaction than sixteen"
  layout x.files
  let one : ByteArray := (List.range (4*r.blocks)).foldl (fun b _ => b ++ filler) .empty
  let coins ← coinsFor r.blocks 3
  let sent := spotSent one coins filler false x.sent
  expect "SPOT: the recorded proof of sixteen instances, for one child" spot sent false ""
  expect "SPOT: an empty stage-two commitment" spot (sent.set! 2 (some [])) false "SPOT: the stage-two commitment has another size"
  expect "SPOT: a stage-two commitment of two entries" spot (sent.set! 2 (some (ofBytes (filler ++ filler)))) false
    "SPOT: the stage-two commitment has another size"
  expect "SPOT: a stage-one commitment short of one entry" spot (sent.set! 0 (some (ofBytes (one.extract 128 one.size)))) false
    "SPOT: the stage-one commitment has another size"
  unheard "SPOT: a first challenge of another length" spot (sent.set! 1 (some (ofBytes (coins.push 0))))
    "SPOT: the first challenge selects no block"
  unheard "SPOT: a second challenge of two bits" spot (sent.set! 3 (some [false,true]))
    "SPOT: the second challenge selects no child"
  for k in [0:sent.size] do
    let h ← get (play r.protocol (sent.set! k none))
    need (h[r.last]?.join == none) s!"omitted position {k}"
  IO.println s!"absent  SPOT: each of the {sent.size} messages omitted in turn: the two commitments, the two challenges and every message of Flock"

/-- The statement Flock's own setup reads from the verifier's public file
    is the layout's statement for the selected child: the same slots,
    gates and commitments, in the same order. -/
def sameStatement (r : Registered) (t : Table) (L : Security.Sampled.PortLayout (chained t)) (one two : ByteArray)
    (i : Fin L.blocks) (k : Fin L.children) (s : Setting) : IO Unit := do
  let h := 2*i.val + k.val
  let flock ← get (tableOf s)
  need (flock.ids == [h]) "Flock claims another instance"
  need ((List.finRange (chained t).size).all fun g =>
    (g.val / t.wiring.stride == h && !t.chain.borrowed h (g.val % t.wiring.stride)) == decide (L.owner g = some (i,k)))
    "the child owns other gates"
  let theirs ← get flock.ports
  let mine := (selected L one two i k).ports
  need (theirs.map (fun e => (bytesOfBits e.2).data) == mine.map fun e => (bytesOfBits e.2).data) "the commitments"
  -- Flock's port is positions of its own instance. The child's is the same
  -- positions of the chain, where a fed first port is the output before it.
  need (theirs.length == mine.length && (theirs.zip mine).all fun (theirs,mine) =>
    theirs.1.gates.map (fun g => t.chain.place h (g.val % flock.wiring.stride)) == mine.1.gates.map Fin.val)
    "Flock's ports are not the selected child's"
  let file ← get (Rows.parse s.profile.files.publicFile)
  need ((L.select (entry one) (entry two) i k).map (·.data) ==
    (List.range r.rows.size).map fun p => (file.row (r.rows.size*h+p)).data) "the rows of the public file"

/-- With proofs of children of blocks i and j from the CPU prover. -/
def twoStage (mode : Mode) (dir out : System.FilePath) (i j : Nat) : IO Unit := do
  let f ← readFiles dir
  let r ← registered mode f
  let spot := mode.twoStageOf r
  let c ← chain r out
  let one ← IO.FS.readBinFile (out / "one.bin")
  need (one == c.stageOne) "the stage-one commitment"
  let two := fun (j : Nat) => (c.opening j 4).commitment
  let coins ← coinsFor r.blocks i
  let other ← coinsFor r.blocks j
  let t ← chainOf f
  let L ← get t.layout
  need (L.sized && L.blocks == r.blocks) "the layout"
  -- The setting depends on the commitments and the sample alone.
  let one_ ← get (mode.settingOf f #[0])
  let regions := (← get (mode.ops.setup one_.profile one_.sample)).2.regions.size
  -- The registration fixes one frame length before the sample, so every child's proof must fit it.
  let setting := fun (block : Nat) (k : Fin 2) (one two : ByteArray) => do
    if lt : block < r.shape.blocks then
      let s ← get (r.settingWith mode.ops one two ⟨block,lt⟩ k)
      let (spec,st) ← get (mode.ops.setup s.profile s.sample)
      need (st.regions.size == regions) s!"block {block}, child {k}: {st.regions.size} regions, not the registered {regions}"
      need (mode.ops.frameBytes s.profile spec st ≤ r.schedule.bound) s!"block {block}, child {k}: a longer proof frame than the registered one"
      IO.println s!"Frame: block {block}, child {k}: {st.regions.size} regions, {mode.ops.frameBytes s.profile spec st} bytes of {r.schedule.bound} registered"
      return s
    else fail "block"
  let s ← setting i 0 one (two i)
  let proofOf := fun (s : Setting) (session : System.FilePath) => do
    return send (← messagesOf s session (← sampled session).1).2
  let first ← proofOf s (out / "a" / "session")
  let second ← proofOf s (out / "b" / "session")
  let elsewhere ← proofOf s (out / "c" / "session")
  let again ← proofOf s (out / "d" / "session")
  let sent := spotSent one coins (two i) false first
  expect s!"SPOT: honest, block {i}, child 0" spot sent true
  expect s!"SPOT: honest, block {i}, child 1, under the same two commitments" spot (spotSent one coins (two i) true second) true
  expect s!"SPOT: honest, block {j}, child 0" spot (spotSent one other (two j) false elsewhere) true
  -- Flock's statement is the layout's.
  if lt : i < L.blocks then
    if two_ : L.children = 2 then
      for k in [0,1] do
        if lk : k < L.children then
          sameStatement r t L one (two i) ⟨i,lt⟩ ⟨k,lk⟩ (← setting i ⟨k,by omega⟩ one (two i))
  IO.println "Statement: for each child, Flock's setup on the verifier's public file claims that instance alone, with the commitments of the two stages in the layout's order. Its ports are the child's once a fed first port is read as the output before it, which Flock does not enforce."
  -- The honest prover's openings satisfy both statements in one trace.
  if lt : i < L.blocks then
    let values := evaluateBlock t (c.opening i 0).value (c.opening i 1).value (c.opening i 2).value
    let start := 2*i*t.wiring.stride
    let trace : (chained t).Trace := fun g => values.getD (g.val - start) false
    for k in [0,1] do
      if lk : k < L.children then
        let st := selected L one (two i) ⟨i,lt⟩ ⟨k,lk⟩
        let salts := (c.child i ⟨k % 2,Nat.mod_lt _ (by decide)⟩).map (·.salt)
        let w : st.Witness := ⟨trace,fun q => rowBits 1536 (salts.getD q.val .empty)⟩
        need (Reference.gates (chained t) (fun g => decide (L.owner g = some (⟨i,lt⟩,⟨k,lk⟩))) trace) "a gate of the child"
        need (Reference.ports st w) "an opening of the child"
    IO.println s!"Holds   both children of block {i} in one trace: every gate, and the three openings of each"
  let swap := fun (q : Nat) (b : ByteArray) => one.extract 0 (128*q) ++ b ++ one.extract (128*(q+1)) one.size
  let entry := fun (q : Nat) => one.extract (128*q) (128*(q+1))
  expect "SPOT: a stage-one entry of the selected block substituted" spot
    (sent.set! 0 (some (ofBytes (swap (4*i) (entry (4*j)))))) false "opening: ring-switch claim 2"
  expect "SPOT: a stage-one entry of the selected block's other child substituted" spot
    (sent.set! 0 (some (ofBytes (swap (4*i+3) (entry (4*j+3)))))) true
  expect "SPOT: a stage-one entry of another block substituted" spot
    (sent.set! 0 (some (ofBytes (swap (4*j) (entry (4*i)))))) true
  expect "SPOT: the stage-two entry substituted" spot (sent.set! 2 (some (ofBytes (two j)))) false "opening: ring-switch claim"
  expect "SPOT: a proof that commits to the shared first port again, not the stage-one entry" spot
    (spotSent one coins (two i) false again) false "opening: ring-switch claim 2"
  expect "SPOT: the other child's proof" spot (spotSent one coins (two i) false second) false "opening: ring-switch claim"
  expect "SPOT: the first child's proof when the second challenge selects the other" spot
    (spotSent one coins (two i) true first) false "opening: ring-switch claim"
  expect "SPOT: another block's proof" spot (spotSent one coins (two i) false elsewhere) false "opening: ring-switch claim"
  expect "SPOT: the proof when the first challenge selects another block" spot
    (spotSent one other (two i) false first) false "opening: ring-switch claim"
  expect "SPOT: the selected child's two input ports in the other order" spot
    (sent.set! 0 (some (ofBytes (swap (4*i) (entry (4*i+1)) |> fun b =>
      b.extract 0 (128*(4*i+1)) ++ entry (4*i) ++ b.extract (128*(4*i+2)) b.size)))) false "opening: ring-switch claim"
  for k in [0:sent.size] do
    let h ← get (play r.protocol (sent.set! k none))
    need (h[r.last]?.join == none) s!"omitted position {k}"
  IO.println s!"absent  SPOT: each of the {sent.size} messages omitted in turn"

/-- Check the pinned relation on known openings. The witness covers the
    population, and the statement claims the given instances. -/
def witness (stage : System.FilePath) (ids : Array Nat) : IO Unit := do
  let f ← readFiles stage
  let t ← get (tableOf (← get (settingOf f ids)))
  let list ← get t.ports
  let st := t.statement list
  let secret ← IO.FS.readBinFile (stage / "inst-32.bin")
  let some i := _root_.Flock.findByte secret 10 | fail "private header"
  let data := secret.extract (i+1) secret.size
  let rows := ports.size*t.population
  need (data.size == rows*(128+192+128)) "private rows"
  -- the instance's inputs are its first two rows
  let values ← timed "evaluate the circuit" fun _ => do
    let v := Reference.evaluate t.circuit fun g =>
      g % t.wiring.stride ≤ t.wiring.inputs && bitAt data (8*128*ports.size*(g / t.wiring.stride) + g % t.wiring.stride - 1)
    need (v.size == t.circuit.size) "evaluation"
    return v
  let trace : t.circuit.Trace := fun g => values.getD g.val false
  let claimed := fun (g : t.circuit.Gate) => t.wiring.claimed t.ids g.val
  let salts : Fin list.length → Bits 1536 := fun i =>
    rowBits 1536 (data.extract (rows*128 + 192*(list.get i).1.slot) (rows*128 + 192*((list.get i).1.slot+1)))
  timed "claimed gates" fun _ => do
    need (Reference.gates t.circuit claimed trace) "a claimed gate"
  let opened ← timed "openings" fun _ => return Reference.ports st ⟨trace,salts⟩
  need opened "an opening"
  IO.println s!"Holds   {list.length} openings and every gate of {t.ids.length} instances"
  let refuse := fun (name : String) (l : Security.Ports t.circuit.Gate 1024) (same : l.length = list.length) =>
    need (!Reference.ports (t.statement l) ⟨trace,salts ∘ Fin.cast same⟩) name
  let output := 2*t.ids.length
  let bad := list.modify output fun (p,c) => (p,fun i => c i ^^ (i.val == 9))
  refuse "changed output commitment" bad (by simp [bad])
  let order := list.modify 0 fun (p,c) => (⟨p.slot,p.gates.reverse⟩,c)
  refuse "reordered gates" order (by simp [order])
  let some (Security.Port.mk _ (g::_),_) := list[output]? | fail "an output gate"
  let wrong : t.circuit.Trace := fun k => if k == g then !trace k else trace k
  need (!Reference.gates t.circuit claimed wrong) "changed output"
  IO.println "Fails   for a changed output commitment, a reordered port and a changed output bit"

end Run

def usage := "usage: [--zk] STAGE SESSION PART... | [--zk] two-stage STAGE OUT I J | witness STAGE | stage STAGE OUT | child STAGE OUT I K TO"

def main (args : List String) : IO Unit := do
  match args with
  | ["witness",stage] => Run.witness stage #[0,3,5,6,9,10,11,12,13,14,16,18,20,21,27,31]
  | ["stage",dir,out] => Run.stage dir out
  | ["child",dir,out,i,k,to] => Run.child dir out i.toNat! (if k == "1" then 1 else 0) false to
  | ["again",dir,out,i,k,to] => Run.child dir out i.toNat! (if k == "1" then 1 else 0) true to
  | ["--zk","two-stage",dir,out,i,j] => Run.twoStage .masked dir out i.toNat! j.toNat!
  | ["two-stage",dir,out,i,j] => Run.twoStage .plain dir out i.toNat! j.toNat!
  | args =>
    let (mode,args) := if args.head? == some "--zk" then (Run.Mode.masked,args.tail) else (Run.Mode.plain,args)
    let stage::session::parts := args | throw (IO.userError usage)
    let x ← Run.load mode stage session
    for part in parts do
      match part with
      | "honest" => Run.honest x
      | "replies" => Run.replies x
      | "frames" => Run.frames x
      | "coins" => Run.coins x
      | "unbound" => Run.unbound x
      | "commitments" => Run.commitments x
      | "circuits" => Run.circuits x
      | "spot" => Run.spot x
      | _ =>
        match part.splitOn ":" with
        | ["substitution",other,elsewhere] => Run.substitution x other elsewhere
        | ["masked",i,n] => Run.maskedMessages x i.toNat! n.toNat!
        | ["replayed",again] => Run.replayed x again
        | ["crossed",session] => Run.crossed x session
        | _ => throw (IO.userError s!"unknown part {part}")
