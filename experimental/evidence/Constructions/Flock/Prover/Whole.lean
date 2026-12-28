import WP.ZkSession
import WP.Session
import Flock.ZkServer.Drive
import evidence.Constructions.Flock.Zk

/-! The whole honest prover in Lean (`FlockComplete.sessionPZk`, `sessionP`) on a witness's bits, answered by fresh coins,
then Core's run of the argument on its messages. `run.sh` builds it over `generate.py`'s copies of the proofs' definitions.
It differs from the modelled prover in this:

* a level's rows are the FFT's (`Finish.rowsOf`, `Link.rows`): `commitP_eq`, `commitPZk_eq`;
* the rank check is `Frame.maskRank`: `FlockArgument.Prover.maskRank_iff`;
* the products `A·z` and `B·z` are `mulPlaced`, not `mulBlocks`: no theorem yet, and it refuses lookup slots and
  overlapping ranges;
* the session runs once, on coins fixed in advance, and its messages are laid out as `msgsOfRun` does;
* the session's record text, which Core's run does not read, is empty. -/

open Flock Verity Verity.Flock Verity.Flock.Argument
open Lean (Json)

abbrev PM := StateT (Array ByteArray) (EIO String)
instance : MonadLift V (EIO String) := ⟨fun x => match x with | .ok a => pure a | .error e => throw e⟩

def liftV {α : Type} (x : V α) : IO α := IO.ofExcept x

def bitsOf (b : ByteArray) : Array Bool := (Array.range (8 * b.size)).map fun i => (b[i / 8]!).toNat.testBit (i % 8)

/-- One level-0 matrix times `z`, slot by slot: the placed local matrices, then Δ's pairs. The ranges must be disjoint. -/
def mulPlaced (st : Stmt) (side : Net → Sparse) (comp : Sparse) (delta : Array (Nat × Nat)) (z : Array Bool) : Array Bool :=
  Id.run do
  let nb := 2 ^ st.c.kLog
  let mut out := Array.replicate z.size false
  for o in [0:z.size / nb] do
    for rg in st.c.ranges do
      let m? : Option Sparse := match rg.kind with
        | .mask => none
        | .comp => some comp
        | .net n => some (side (st.c.nets.getD n default).2)
      for s in [0:rg.count] do
        let base := o * nb + rg.slot s
        match m? with
        | none => for i in [0:2 ^ rg.slotLog] do out := out.set! (base + i) z[base + i]!
        | some m =>
          for i in [0:m.rows] do
            let mut acc := false
            for t in [0:m.len[i]!] do acc := acc ^^ z[base + m.col i t]!
            out := out.set! (base + i) acc
    for (r, j) in delta do
      if z[o * nb + j]! then out := out.set! (o * nb + r) (!out[o * nb + r]!)
  return out

def disjoint (st : Stmt) : Bool :=
  let rs := st.c.ranges.map fun r => (r.start, r.start + r.count * 2 ^ r.slotLog)
  (List.range rs.size).all fun i => (List.range i).all fun j => rs[i]!.2 ≤ rs[j]!.1 || rs[j]!.2 ≤ rs[i]!.1

def rnd (n : Nat) : IO ByteArray := do
  let mut b := ByteArray.empty
  while b.size < n do b := b ++ (← IO.getRandomBytes (min 1048576 (n - b.size)).toUSize)
  return b
def words (n : Nat) : IO (Array F128) := do
  let b ← rnd (16 * n)
  return (Array.range n).map fun i => ⟨u64OfLE b (16 * i), u64OfLE b (16 * i + 8)⟩

def asks (t0 : Nat) (resp : Array ByteArray) : FlockComplete.Asks PM :=
  let send := fun (body : ByteArray) => (do
    let l ← get
    set (l.push body)
    if l.size % 10 == 0 then
      let now ← (IO.monoMsNow : BaseIO Nat)
      let _ ← (IO.eprintln s!"  send {l.size} at {now - t0} ms" |>.toBaseIO : BaseIO _)
    let c := resp.getD l.size ByteArray.empty
    pure fun i => (⟨u64OfLE c (16 * i), u64OfLE c (16 * i + 8)⟩ : F128) : PM (Nat → F128))
  { link := fun rootB _ => send (rootB.foldl (· ++ ·) ByteArray.empty), round := send }

def main (args : List String) : IO UInt32 := do
  let arg := fun k => match Witness.argOf args k with
    | some v => pure v
    | none => throw (IO.userError s!"{k} missing")
  let zk := args.contains "--zk"
  let stage ← arg "--stage"
  let some unit := (← arg "--unit").toNat? | return 2
  let rd := fun (n : String) => IO.FS.readBinFile s!"{stage}/{n}"
  let t0 ← IO.monoMsNow
  let tick := fun (s : String) => do IO.println s!"{(← IO.monoMsNow) - t0} ms: {s}"; (← IO.getStdout).flush
  let i ← liftV (Plain.inputs (← rd "circuit.txt") (← rd "pub-32.bin") (← rd "partition.json") (← rd "program.json"))
  let p ← liftV (Plain.prepare i 1)
  let ops := if zk then Masked.ops else Plain.ops
  let s ← liftV (fittedWith ops p (Plain.subset p.population #[unit]))
  let (spec, t) ← liftV (ops.setup p s.sample)
  let st := Setup.ofCircuit t
  tick s!"setting: m {t.m} kLog {t.c.kLog} blocks {2 ^ t.nbl} regions {t.regions.size} rounds a rep {s.schedule.plan.length} frame bytes {s.schedule.bound}"
  unless disjoint t do throw (IO.userError "ranges overlap")
  if t.c.nets.any (·.2.lookup.isSome) then throw (IO.userError "lookup slot: not handled here")
  -- the witness, its mask slot redrawn from the tape
  let gb ← IO.FS.readBinFile (← arg "--witness")
  unless 8 * gb.size == 2 ^ t.m do throw (IO.userError "witness size")
  let mut z := bitsOf gb
  let mut slot : ZkServer.Frame.MaskSlot := default
  if zk then
    slot ← liftV (ZkServer.Drive.maskSlot t)
    let mu ← words slot.size
    for k in [0:slot.size] do
      for v in [0:128] do z := z.set! (128 * slot.word t.c.kLog k + v) (mu[k]!.bit v)
  let az := mulPlaced t (·.a) t.leaf.comp.a t.da z
  let bz := mulPlaced t (·.b) t.leaf.comp.b t.db z
  let sat := (List.range z.size).all fun k => (az[k]! && bz[k]!) == z[k]!
  tick s!"trace: {z.size} addresses, a·b = z: {sat}"
  if let some d := Witness.argOf args "--ab" then
    -- the Rust prover's a and b, outside the redrawn mask slot
    let a' := bitsOf (← IO.FS.readBinFile s!"{d}/a")
    let b' := bitsOf (← IO.FS.readBinFile s!"{d}/b")
    let mine := (Array.range (z.size / 128)).filter fun w => (List.range 128).any fun v => az[128*w+v]! != a'[128*w+v]! || bz[128*w+v]! != b'[128*w+v]!
    let mask := (Array.range slot.size).map (slot.word t.c.kLog)
    IO.println s!"words where a or b differs from Rust's: {mine.size}, outside the mask slot: {(mine.filter (!mask.contains ·)).size}"
  let tr : FlockComplete.Trace := ⟨z, az, bz⟩
  -- the verifier's coins, a message for each coin turn
  let mut coins : Array ByteArray := Array.replicate (s.schedule.turns.length) ByteArray.empty
  for (pos, bits) in s.schedule.coinTurns do coins := coins.set! pos (← rnd ((bits + 7) / 8))
  let mut resp : Array ByteArray := #[coins[3]!]
  for j in [0:2 * s.schedule.plan.length] do resp := resp.push coins[6 + 2 * j]!
  -- the tape
  let sch ← liftV (do if zk then return (← Zk.schedule st.wideLeaf st.m) else
    match fast100 st.m with | some x => return (x, 0) | none => throw "schedule")
  let salts0 ← rnd (192 * 2 ^ (sch.1.levels.getD 0 default).d)
  let salts ← (Array.range (2 * sch.1.levels.size)).mapM fun q => rnd (192 * 2 ^ (sch.1.levels.getD (q / 2) default).d)
  let salt := fun (_ r l q : Nat) =>
    if l == 0 then salts0.extract (192 * q) (192 * q + 192) else (salts.getD (2 * l + r) .empty).extract (192 * q) (192 * q + 192)
  let nonce ← rnd 32
  tick "coins and tape"
  let tabs := #[st]
  let t1 ← IO.monoMsNow
  let io := asks t1 resp
  let hs : Hashes PM := Hashes.ofSha512 Sha512.hash
  let run : PM (String × Array ByteArray) ← if zk then do
      let lay := Zk.PadLayout.new st.m st.kLog sch.1.k0
      let h ← words (2 * lay.len); let mu ← words (2 * lay.len)
      let ph ← words (2 * Zk.K_PAD); let pm ← words (2 * Zk.K_PAD)
      let ts ← rnd (2 * Zk.TAU_SALT_BYTES)
      let hi ← rnd (2 * 192 * 65536)
      let ex ← words (Zk.EXTRA_LANES * 2 ^ (sch.1.levels.getD 0 default).cols)
      let lanes := 2 ^ (sch.1.levels.getD 0 default).lanes + Zk.EXTRA_LANES
      let lp ← words (lanes * sch.2)
      let tape : FlockComplete.TapeZk := {
        salt, nonce := fun _ _ _ _ => 0
        h := fun _ r k => h[r * lay.len + k]!, mu := fun _ r k => mu[r * lay.len + k]!
        padH := fun _ r k => ph[r * Zk.K_PAD + k]!, padMu := fun _ r k => pm[r * Zk.K_PAD + k]!
        tauSalt := fun _ r => ts.extract (r * Zk.TAU_SALT_BYTES) ((r + 1) * Zk.TAU_SALT_BYTES)
        innerSalt := fun _ r j => hi.extract (192 * (r * 65536 + j)) (192 * (r * 65536 + j) + 192)
        extra := fun _ e c => ex[e * 2 ^ (sch.1.levels.getD 0 default).cols + c]!
        lanePad := fun _ l k => lp[l * sch.2 + k]!
        mask := fun _ _ => 0 }
      pure (FlockComplete.sessionPZk io hs spec tabs #[slot] #[tr] tape)
    else pure (FlockComplete.sessionP io hs spec tabs #[tr] { salt, nonce := fun _ _ _ _ => 0 })
  let ((_, proofs), bodies) ← match ← (run.run #[]).toIO' with
    | .ok r => pure r
    | .error e => throw (IO.userError s!"the prover stopped: {e}")
  tick s!"PROVER {(← IO.monoMsNow) - t1} ms; {bodies.size} sends; proof files {proofs.map (·.size)} bytes"
  -- Core's run: the honest reply's layout of the session's messages (`msgsOfRun`), the coins above
  let frames := 5 + 2 * (2 * s.schedule.plan.length)
  let mut msgs : Array (Option Rounds.Message) := #[]
  for q in [0:s.schedule.turns.length] do
    let m : Option Rounds.Message :=
      if q == 1 then some (ofBytes coins[1]!).dropLast
      else if coins[q]!.size != 0 then some (ofBytes coins[q]!)
      else if q == 0 then some (ofBytes nonce)
      else if q == 2 then bodies[0]?.map ofBytes
      else if q == 4 then some (ofBytes ⟨Array.replicate (16 * s.spec.points) 0⟩)
      else if q < frames then bodies[1 + (q - 5) / 2]?.map ofBytes
      else (encodeProof s.schedule.bound s.profile.files.tags.table (q - frames) (proofs.getD (q - frames) .empty)).map List.ofFn
    -- the masked prover sends nothing past an outer coin 1 (`StopsAt`)
    let reply := coins[q]!.size == 0
    let stopped := zk && (List.range 2).any fun r =>
      let pos := 4 + 2 * (r * s.schedule.plan.length + 2)
      pos < q && (List.range (t.m - 13)).any fun i =>
        u64OfLE coins[pos]! (16 * i) == 1 && u64OfLE coins[pos]! (16 * i + 8) == 0
    msgs := msgs.push (if reply && stopped then none else m)
  let t2 ← IO.monoMsNow
  let play := fun (msgs : Array (Option Rounds.Message)) =>
    (protocolWith ops s).run (m := Except String) (fun a => match a with
      | .reply k => pure msgs[k]?.join
      | .coins k => pure msgs[k]?.join)
  let h ← IO.ofExcept (play msgs)
  let verdict := h[s.schedule.turns.length]?.join
  tick s!"CORE RUN {(← IO.monoMsNow) - t2} ms: verdict {verdict}"
  if verdict != some [true] then
    match msgs.toList.mapM id with
    | some ms => match decisionWith ops s ms with
      | .ok _ => pure ()
      | .error e => IO.println s!"why: {e.take 400}"
    | none => IO.println "a message is absent"
    return 1
  -- one flipped bit of a proof file is refused
  let bad := msgs.modify (frames + 1) (·.map fun m => m.modify 800001 (!·))
  let hb ← IO.ofExcept (play bad)
  IO.println s!"with one proof bit flipped: verdict {hb[s.schedule.turns.length]?.join}"
  return 0
