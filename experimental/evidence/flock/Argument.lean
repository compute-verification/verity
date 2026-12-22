import Commitments.FV3
import evidence.Constructions.Flock.Session
import evidence.Constructions.Flock.Statement
import evidence.Constructions.Flock.Spot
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

/-- The verifier's setup on the public files and a sample of the instances. -/
def settingOf (f : Files) (ids : Array Nat) : V Setting := do
  let p ← Plain.prepare (← Plain.inputs f.circuit f.pub f.partition f.program) ids.size
  setting p (Plain.subset p.population ids)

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

def send (m : Array ByteArray) : Sent := m.map (some ∘ ofBytes)

def provider (sent : Sent) {p : Rounds.Party} {α : Type} : Ask p α → Except String (Option α)
  | .reply i => pure sent[i]?.join
  | .coins i => pure sent[i]?.join

/-- Core's `run` with the recorded answers. -/
def play (g : Rounds.Protocol Ask) (sent : Sent) : V Rounds.History := g.run (provider sent)

/-- The labelled output of the run. None is an absent verdict. -/
def run (s : Setting) (sent : Sent) : V (Option Rounds.Message) := do
  let h ← play (protocol s) sent
  unless (protocol s).outputs == [s.turns.length] do throw "expected one output"
  return h[s.turns.length]?.join

def why (s : Setting) (sent : Sent) : String := match sent.toList.mapM id with
  | none => "a message is absent"
  | some ms => match decision s ms with | .ok _ => "" | .error e => e

/-- A refusal is a verdict of zero with the stated reason. -/
def refused (name : String) (reason : String) (s : Setting) (sent : Sent) : IO Unit := do
  need ((← get (run s sent)) == some [false]) s!"{name}: expected a verdict of zero, {why s sent}"
  let e := why s sent
  need (e.startsWith reason) s!"{name}: unexpected reason {e.take 200}"
  IO.println s!"0       {name}\n          {e.take 150}"

def flip (b : ByteArray) (i : Nat) : ByteArray := b.set! i (b[i]! ^^^ 1)

/-- Refuse a statement before any message is sent. -/
def unprepared (name reason : String) (v : V Setting) : IO Unit := match v with
  | .ok _ => fail s!"{name}: the setup passed"
  | .error e => do
    need (e.startsWith reason) s!"{name}: unexpected reason {e.take 200}"
    IO.println s!"refused {name}\n          {e.take 150}"

/-! ## Changed public files -/

structure Rows where
  header : String
  /-- three commitments of 128 bytes per instance -/
  body : ByteArray

def rowsOf (f : Files) : IO Rows := do
  let some i := _root_.Flock.findByte f.pub 10 | fail "public header"
  let some header := String.fromUTF8? (f.pub.extract 0 i) | fail "public header"
  return ⟨header,f.pub.extract (i+1) f.pub.size⟩

def Rows.row (r : Rows) (i : Nat) : ByteArray := r.body.extract (128*i) (128*(i+1))

def ports := #["x","cs","out"]

/-- The frame-v3 root of one port over the whole population. -/
def Rows.root (r : Rows) (p : Nat) : V String := do
  let name := ports[p]!
  let fv ← field (← Json.parse r.header) ["frame_v3"]
  let domain ← bytes fv ["domain_ids",name]
  let schema ← (← field fv ["schemas",name]).getStr?
  let H := _root_.Flock.Sha512.hash
  let leaves := (Array.range (r.body.size/384)).map fun h =>
    _root_.Flock.FV3.leaf domain h schema (_root_.Flock.Hm96.Default512.treeLeaf (r.row (3*h+p))) H
  return hexOf (_root_.Flock.FV3.root domain leaves H)

/-- Replace the rows and publish the roots that belong to them. -/
def Rows.change (r : Rows) (f : Nat → ByteArray) : V Rows := do
  let body := (List.range (r.body.size/128)).foldl (fun b i => b ++ f i) ByteArray.empty
  let next : Rows := ⟨r.header,body⟩
  let mut header := r.header
  for p in [0:3] do header := header.replace s!"\"{ports[p]!}\":\"{← r.root p}\"" s!"\"{ports[p]!}\":\"NEW{p}\""
  for p in [0:3] do header := header.replace s!"NEW{p}" (← next.root p)
  return ⟨header,body⟩

def Rows.file (r : Rows) : ByteArray := (r.header ++ "\n").toUTF8 ++ r.body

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
  need (list.length == 48 && t.ids.length == 16) "the number of ports"
  -- inputs x and cs of every claimed instance, then the outputs
  let expected := (t.ids.flatMap fun h => [3*h,3*h+1]) ++ t.ids.map (3*· + 2)
  for ((port,commitment),place) in list.zip expected do
    need (port.slot == place && port.gates.length == 1024) s!"port at row {place}"
    need ((bytesOfBits commitment).data == (rows.row place).data) s!"the commitment at row {place}"
  IO.println s!"Statement: {t.circuit.size} gates in {t.population} instances, {t.ids.length} claimed, {list.length} ports of 1024 bits, inputs then outputs. The commitments are the rows of the public file."

structure Session where
  files : Files
  ids : Array Nat
  setting : Setting
  messages : Array ByteArray
  sent : Sent

def load (stage session : System.FilePath) : IO Session := do
  let f ← readFiles stage
  let theirs ← get (Json.parse (← IO.FS.readFile (session / "session.json")))
  let ids ← get (do (← (← field theirs ["unit_draw","units"]).getArr?).mapM (·.getNat?))
  let s ← timed "setup" fun _ => get (settingOf f ids)
  let name := s.profile.files.tags.table
  let proofs ← #["rep0","rep1"].mapM fun r => IO.FS.readBinFile (session / s!"{name}.{r}.bin")
  let (m,plan) ← get (recorded name s.bound theirs proofs)
  need (plan == s.plan && m.size == s.turns.length) "the schedule differs from the session"
  need (protocol s).valid "the schedule is not valid"
  within (← get (Json.parse (← get (record s m proofs)))) theirs |> get
  return ⟨f,ids,s,m,send m⟩

def honest (x : Session) : IO Unit := do
  let s := x.setting
  IO.println s!"Schedule: {s.turns.length} messages before the verdict, {s.plan.length} rounds in each repetition, {s.plan.sum} coins of 128 bits in each."
  let verdict ← timed "honest run" fun _ => get (run s x.sent)
  need (verdict == some [true]) s!"honest run: {why s x.sent}"
  IO.println "1       the honest interaction"
  IO.println "The record written from the messages agrees with the recorded session in every field it has."
  statement x.files s
  -- The nonce protects the prover. The verifier only requires its form.
  need ((← get (run s (x.sent.set! 0 (some (ofBytes (flip x.messages[0]! 0)))))) == some [true]) "changed nonce"
  IO.println "1       changed nonce (the prover's own randomness, which this verifier does not bind)"
  timed "omissions" fun _ => do
    for i in [0:x.sent.size] do
      let h ← get (play (protocol s) (x.sent.set! i none))
      need ((h.extract i h.size).all (·.isNone) && (h.extract 0 i).all (·.isSome)) s!"omitted message {i}"
  IO.println s!"absent  every one of the {x.sent.size} messages omitted in turn, coins included"

/-- Each case changes one bit of one message, by position and byte. -/
def flips (x : Session) (cases : List (String × Nat × Nat × String)) : IO Unit := do
  for (title,i,j,reason) in cases do
    refused title reason x.setting (x.sent.set! i (some (ofBytes (flip x.messages[i]! j))))

def replies (x : Session) : IO Unit := do
  let s := x.setting
  flips x [("changed root_B",2,0,"S16/R1"),
    ("changed link value",4,31,"S10"),
    ("changed first message of repetition 0",s.place 0 0,40,"R2: round 0"),
    ("changed message of repetition 1, round 40",s.place 1 40,20,"R2: round 40"),
    ("changed last message of repetition 1",s.place 1 (s.plan.length-1),0,"R2: round 93")]

def frames (x : Session) : IO Unit := do
  let s := x.setting
  let last := s.place 2 0
  flips x [("changed proof frame 0, byte 100000",last,100000,"merkle"),
    ("changed proof frame 1, byte 280000",last+1,280000,"merkle"),
    ("changed padding of proof frame 0",last,s.bound-1,"nonzero padding")]
  refused "proof frames exchanged" "incorrect stream" s
    ((x.sent.set! last x.sent[last+1]!).set! (last+1) x.sent[last]!)
  refused "truncated proof frame" "frame length" s
    (x.sent.set! last (some (ofBytes (x.messages[last]!.extract 0 1000))))

/-- The replies answer the recorded coins, not these. A link point has
    m_pts coordinates of 16 bytes, and the second point follows the first. -/
def coins (x : Session) : IO Unit := do
  let s := x.setting
  let at_ := fun (point coordinate : Nat) => 16*(point*s.spec.mPts + coordinate)
  flips x [("other link coins, point 0, coordinate 9",3,at_ 0 9,"opening: ring-switch claim 2"),
    ("other link coins, point 0, coordinate 24",3,at_ 0 24,"opening: ring-switch claim 2"),
    ("other link coins, point 1, coordinate 26",3,at_ 1 26 + 15,"opening: ring-switch claim 3"),
    ("other coins in repetition 0, round 1",s.place 0 1+1,0,""),
    ("other coins in repetition 1, round 50",s.place 1 50+1,0,""),
    ("other coins in repetition 0, round 50",s.place 0 50+1,0,"")]

/-- Coins that no later message depends on. -/
def unbound (x : Session) : IO Unit := do
  let s := x.setting
  let at_ := fun (point coordinate : Nat) => 16*(point*s.spec.mPts + coordinate)
  -- The prover's messages do not depend on these coordinates. The verifier
  -- evaluates coordinates 0 to 5 of each claim itself, and no region of
  -- this statement reads coordinates 11 to 23.
  for (point,coordinate) in [(0,0),(0,5),(0,11),(0,23),(1,0)] do
    let changed := x.sent.set! 3 (some (ofBytes (flip x.messages[3]! (at_ point coordinate))))
    need ((← get (run s changed)) == some [true]) s!"link coordinate {coordinate}"
    IO.println s!"1       other link coins, point {point}, coordinate {coordinate}, which no message depends on"
  -- Flock.bindAndZerocheck draws six coins first and discards them. In the
  -- last two rounds, Ligerito's coins weigh checks that the opened rows and
  -- the final proof already satisfy, and no message follows them.
  let last := s.plan.length-1
  for (r,k,what) in [(0,0,"which the verifier draws and discards"),(1,0,"which the verifier draws and discards"),
      (0,last-1,"which weighs the consistency of rows already opened"),
      (1,last-1,"which weighs the consistency of rows already opened"),
      (0,last,"which weighs equations the final proof satisfies"),
      (1,last,"which weighs equations the final proof satisfies")] do
    let changed := x.sent.set! (s.place r k+1) (some (ofBytes (flip x.messages[s.place r k+1]! 0)))
    need ((← get (run s changed)) == some [true]) s!"repetition {r}, round {k}"
    IO.println s!"1       other coins in repetition {r}, round {k}, {what}"

/-- The same messages against another statement. -/
def commitments (x : Session) : IO Unit := do
  let f := x.files
  let ids := x.ids
  let rows ← rowsOf f
  need ((← get (rows.change rows.row)).file == f.pub) "the recomputed public file differs"
  let i := 3*ids[0]!
  let j := 3*ids[1]!
  let output := fun r => if r == i+2 then flip (rows.row r) 5 else rows.row r
  let onlyRow : Rows := ⟨rows.header,(List.range 96).foldl (fun b r => b ++ output r) .empty⟩
  unprepared "changed output commitment under the old root" "row out: the rows' b || c do not hash"
    (settingOf {f with pub := onlyRow.file} ids)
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
    let changed ← get (rows.change g)
    refused title reason (← get (settingOf {f with pub := changed.file} ids)) x.sent

def circuits (x : Session) : IO Unit := do
  let f := x.files
  let some free := (Array.range 32).find? (!x.ids.contains ·) | fail "a free instance"
  let other := (x.ids.pop.push free).qsort fun a b => a < b
  refused "another claimed instance" "" (← get (settingOf f other)) x.sent
  -- A circuit the program does not define, first alone, then with its pin updated.
  let some text := String.fromUTF8? f.circuit | fail "circuit file"
  let lines := (text.splitOn "\n").toArray
  let some unit := lines.findIdx? (·.startsWith "CIRCUIT unit ") | fail "unit netlist"
  let row := unit + 2 + 3000
  let words := (lines[row]!.splitOn " ").toArray
  let changed := (String.intercalate "\n" (lines.set! row (" ".intercalate (words.set! 1
    (if words[1]! == "0" then "1" else "0")).toList)).toList).toUTF8
  need (changed != f.circuit) "circuit change"
  let rows ← rowsOf f
  let pin := fun file => hexOf (_root_.Flock.Sha512.hash file)
  let pinned : Rows := ⟨rows.header.replace (pin f.circuit) (pin changed),rows.body⟩
  need (pinned.header != rows.header) "circuit pin"
  unprepared "changed gate in the circuit file" "" (settingOf {f with circuit := changed} x.ids)
  unprepared "changed gate with its pin" "" (settingOf {f with circuit := changed, pub := pinned.file} x.ids)

/-- Two substitutions for the selected statement: the messages of a proof
    of another set of blocks over the same public files, and a commitment
    to the same port from another staging of the same values. -/
def substitution (x : Session) (other : System.FilePath) (elsewhere : System.FilePath) : IO Unit := do
  let s := x.setting
  let name := s.profile.files.tags.table
  let theirs ← get (Json.parse (← IO.FS.readFile (other / "session.json")))
  let ids ← get (do (← (← field theirs ["unit_draw","units"]).getArr?).mapM (·.getNat?))
  need (ids.all (!x.ids.contains ·)) "the other proof covers other blocks"
  let proofs ← #["rep0","rep1"].mapM fun r => IO.FS.readBinFile (other / s!"{name}.{r}.bin")
  let (m,_) ← get (recorded name s.bound theirs proofs)
  need ((← get (run (← get (settingOf x.files ids)) (send m))) == some [true]) "the other proof for its own blocks"
  IO.println "1       the other proof, for its own blocks"
  refused "the other proof, for the selected blocks" "opening: ring-switch claim 2" s (send m)
  let mine ← rowsOf x.files
  let theirRows ← rowsOf (← readFiles elsewhere)
  let i := 3*x.ids[0]!
  need (mine.row i != theirRows.row i) "the other staging uses other salts"
  for (title,r) in [("x of the first claimed instance",i),("out of the first claimed instance",i+2)] do
    let changed ← get (mine.change fun k => if k == r then theirRows.row k else mine.row k)
    refused s!"substituted commitment to {title}, from another staging" ""
      (← get (settingOf {x.files with pub := changed.file} x.ids)) x.sent

/-! ## Two-stage SPOT -/

/-- Challenge bytes for which the subset sample selects exactly these
    blocks: each word names the next block's place in the remaining ones. -/
def coinsFor (population : Nat) (ids : Array Nat) : IO ByteArray := do
  let size := SPOT.challengeBytes population ids.size
  let mut order := (Array.range population)
  let mut out : ByteArray := .empty
  for (target,i) in ids.zipIdx do
    let some j := (order.extract i order.size).findIdx? (· == target) | fail "coins"
    let w := ((population-i).log2 + 72) / 8
    out := out ++ ⟨(Array.range w).map fun k => (j >>> (8*(w-1-k))).toUInt8⟩
    order := order.swapIfInBounds i (i+j)
  out := out ++ ⟨Array.replicate (size - out.size) 0⟩
  need (SPOT.subset population ids.size out == some ids) "the constructed challenge"
  return out

def registered (x : Session) : Registered :=
  ⟨x.files.circuit,x.files.partition,x.files.program,32,x.ids.size,x.setting.schedule⟩

/-- The SPOT history: stage-one commitment, first challenge, empty stage
    two, then Flock's messages. -/
def spotSent (pub coins : ByteArray) (flock : Sent) : Sent :=
  #[some (ofBytes pub),some (ofBytes coins),some [],some []] ++ flock

def spotRun (r : Registered) (sent : Sent) : IO (Option Rounds.Message) := do
  let h ← get (play r.protocol sent)
  need (r.protocol.outputs == [r.rounds.length]) "expected one output"
  return h[r.rounds.length]?.join

def spotWhy (r : Registered) (sent : Sent) : String := match sent.toList.mapM id with
  | none => "a message is absent"
  | some ms => match r.decision ms with | .ok _ => "" | .error e => e

def spotExpect (name : String) (r : Registered) (sent : Sent) (verdict : Bool) (reason : String := "") : IO Unit := do
  let v ← spotRun r sent
  need (v == some [verdict]) s!"{name}: expected {verdict}, {spotWhy r sent}"
  let e := spotWhy r sent
  need (e.startsWith reason) s!"{name}: unexpected reason {e.take 200}"
  IO.println s!"{if verdict then 1 else 0}       SPOT: {name}{if e.isEmpty then "" else "\n          " ++ e.take 150}"

def spot (x : Session) : IO Unit := do
  let r := registered x
  let coins ← coinsFor 32 x.ids
  spotExpect "honest" r (spotSent x.files.pub coins x.sent) true
  let rows ← rowsOf x.files
  let i := 3*x.ids[0]!
  let some free := (Array.range 32).find? (!x.ids.contains ·) | fail "a free block"
  let other := x.ids.pop.push free |>.qsort fun a b => a < b
  spotExpect "a challenge that selects another block, same proof" r
    (spotSent x.files.pub (← coinsFor 32 other) x.sent) false "opening: ring-switch claim"
  let swap := fun (k : Nat) (b : ByteArray) => do
    return (← get (rows.change fun j => if j == k then b else rows.row j)).file
  spotExpect "stage-one entry of a selected block substituted, roots recomputed" r
    (spotSent (← swap i (rows.row (i+3*(free-x.ids[0]!)))) coins x.sent) false "opening: ring-switch claim 2"
  spotExpect "stage-one entry of an unselected block substituted, roots recomputed" r
    (spotSent (← swap (3*free) (rows.row i)) coins x.sent) true
  let bare : Rows := ⟨rows.header,(List.range 96).foldl (fun b j => b ++ (if j == i then flip (rows.row j) 0 else rows.row j)) .empty⟩
  spotExpect "stage-one entry substituted under the old root" r (spotSent bare.file coins x.sent) false "row x: the rows"
  spotExpect "a nonempty stage-two commitment" r
    ((spotSent x.files.pub coins x.sent).set! 2 (some [true])) false "SPOT: stage two"
  spotExpect "a challenge of another length" r
    (spotSent x.files.pub (coins.push 0) x.sent) false "SPOT: the challenge selects no sample"
  for k in [0,1,2,3,4] do
    let h ← get (play r.protocol ((spotSent x.files.pub coins x.sent).set! k none))
    need (h[r.rounds.length]?.join == none) s!"omitted position {k}"
  IO.println "absent  SPOT: each of the stage-one commitment, the challenges, the stage-two commitment and the first Flock message omitted"

/-- Another block's proof offered for the selected statement. -/
def spotOther (x : Session) (other : System.FilePath) : IO Unit := do
  let r := registered x
  let name := x.setting.profile.files.tags.table
  let theirs ← get (Json.parse (← IO.FS.readFile (other / "session.json")))
  let ids ← get (do (← (← field theirs ["unit_draw","units"]).getArr?).mapM (·.getNat?))
  let proofs ← #["rep0","rep1"].mapM fun r => IO.FS.readBinFile (other / s!"{name}.{r}.bin")
  let (m,_) ← get (recorded name x.setting.bound theirs proofs)
  spotExpect "honest, this staging" r (spotSent x.files.pub (← coinsFor 32 x.ids) x.sent) true
  spotExpect "the proof of other blocks, for the selected blocks" r
    (spotSent x.files.pub (← coinsFor 32 x.ids) (send m)) false "opening: ring-switch claim 2"
  spotExpect "the proof of other blocks, when the challenge selects them" r
    (spotSent x.files.pub (← coinsFor 32 ids) (send m)) true

/-- Check the pinned relation on known openings. The witness covers the
    population, and the statement claims the given instances. -/
def witness (stage : System.FilePath) (ids : Array Nat) : IO Unit := do
  let f ← readFiles stage
  let t ← get (tableOf (← get (settingOf f ids)))
  let list ← get t.ports
  let secret ← IO.FS.readBinFile (stage / "inst-32.bin")
  let some i := _root_.Flock.findByte secret 10 | fail "private header"
  let data := secret.extract (i+1) secret.size
  need (data.size == 96*(128+192+128)) "private rows"
  -- the instance's inputs are its first two rows
  let bit := fun (b : ByteArray) (i : Nat) => b[i/8]!.toBitVec.getLsbD (i%8)
  let values ← timed "evaluate the circuit" fun _ => do
    let v := Reference.evaluate t.circuit fun g =>
      let h := (g-1) / t.wiring.stride
      bit data (8*384*h + (g-1) % t.wiring.stride)
    need (v.size == t.circuit.size) "evaluation"
    return v
  let trace : t.circuit.Trace := fun g => values.getD g.val false
  let salts : Fin list.length → Bits 1536 := fun i =>
    bitsOf 1536 (data.extract (96*128 + 192*(list.get i).1.slot) (96*128 + 192*((list.get i).1.slot+1)))
  timed "claimed gates" fun _ => do
    need (Reference.gates t.circuit (t.wiring.claimed t.ids) trace) "a claimed gate"
  let opened ← timed "openings" fun _ => return Reference.ports t list ⟨trace,salts⟩
  need opened "an opening"
  IO.println s!"Holds   {list.length} openings and every gate of {t.ids.length} instances"
  let refuse := fun (name : String) (l : Security.Ports t.circuit.Gate 1024) (same : l.length = list.length) =>
    need (!Reference.ports t l ⟨trace,salts ∘ Fin.cast same⟩) name
  let bad := list.modify 32 fun (p,c) => (p,fun i => c i ^^ (i.val == 9))
  refuse "changed output commitment" bad (by simp [bad])
  let order := list.modify 0 fun (p,c) => (⟨p.slot,p.gates.reverse⟩,c)
  refuse "reordered gates" order (by simp [order])
  let some (Security.Port.mk _ (g::_),_) := list[32]? | fail "an output gate"
  let wrong : t.circuit.Trace := fun k => if k == g then !trace k else trace k
  need (!Reference.gates t.circuit (t.wiring.claimed t.ids) wrong) "changed output"
  IO.println "Fails   for a changed output commitment, a reordered port and a changed output bit"

end Run

def main (args : List String) : IO Unit := do
  match args with
  | ["witness",stage] => Run.witness stage #[0,3,5,6,9,10,11,12,13,14,16,18,20,21,27,31]
  | stage::session::parts =>
    let x ← Run.load stage session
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
        | ["spot"] => Run.spot x
        | ["spot",other] => Run.spotOther x other
        | _ => throw (IO.userError s!"unknown part {part}")
  | _ => throw (IO.userError "usage: STAGE SESSION PART... | witness STAGE")
