import evidence.legacy.Runtime
import Spot.Draw
import Flock.ZkServer.Session
import evidence.Constructions.Flock.Plain
import Rows
import Connect
import Fixture
open Connect Verity Verity.Flock.Plain Fixture

-- Fixed, public test vector. No session data enters its construction.
private def expected : Array Nat := #[0,3,5,6,9,10,11,12,13,14,16,18,20,21,27,31]

private def testTape : Coins :=
  let tape : ByteArray := ⟨Array.ofFn (n := SPOT.challengeBytes population count) fun i =>
    let j := i.val / 9
    if i.val % 9 == 8 then (expected[j]?.getD 0 - j).toUInt8 else 0⟩
  Bits.ofBytes tape ∘ Fin.cast (by simp [tape, ByteArray.size])

private def refuse (name why : String) (v : Except String α) : IO Unit := do
  match v with
  | .ok _ => throw (IO.userError s!"{name} passed unexpectedly")
  | .error e =>
    unless e.startsWith why do throw (IO.userError s!"{name} unexpected refusal {e.take 160}")
    IO.println s!"{name} refused   {e.take 120}"

-- Compare with the deployed sampler, including a rejected word, exhaustion
-- and the change of word width between populations 255 and 256.
private def compareSubsets : IO Unit := do
  for (n,k) in [(1,1),(8,8),(32,16),(255,16),(256,16),(257,16),(65536,32)] do
    let width := SPOT.challengeBytes n k
    for seed in [:35] do
      let bytes : ByteArray := ⟨Array.ofFn fun i : Fin width =>
        if seed == 0 || (seed == 1 && i.val < 20) then 255
        else (i.val * (2*seed+1) + seed*7).toUInt8⟩
      let reference := (Spot.Draw.sampleUnits (.subset k) n bytes).toOption
      let candidate := SPOT.subset n k bytes
      unless candidate.map (fun ids => (ids,width)) == reference do
        throw (IO.userError s!"subset disagreement at {n}/{k} seed {seed}")
      if let some ids := candidate then
        unless ids.size == k && ids.all (· < n) && ids.toList.Pairwise (· < ·) do
          throw (IO.userError "invalid subset")
  IO.println "245 subset cases matched the reference, including exhaustion."

private def loadProfile (stage : System.FilePath) : IO Profile := do
  let #[(_,circuit),(_,pub),(_,partition),(_,program)] ← readFiles stage
    | throw (IO.userError "expected four statement files")
  let i ← IO.ofExcept (inputs circuit pub partition program)
  IO.ofExcept (prepare i count)

private def rootOf (p : Profile) : IO Root := do
  let some r := decodeBits 512 (commitment p) | throw (IO.userError "digest width")
  return r

-- In a fresh run the schedule persists the commitment before requesting
-- the challenge. The verifier keeps both outside the Rust session.
private def start (p : Profile) (root : Root) (path : System.FilePath) : IO Unit := do
  let (st,s) := Exchange.buildWith (choose p)
  let h ← s.drive Exchange.prover ⟨root,fun _ _ => false⟩ ()
    (fun _ b => IO.FS.writeBinFile (path / "digest") (Bits.toBytes b))
    (fun k => do
      let bytes ← IO.getRandomBytes ((k.width+7)/8).toUSize
      IO.FS.writeBinFile (path / "challenge") bytes
      return decodeBits k.width bytes)
  let some (some st) := st.run h.history | throw (IO.userError "selection")
  IO.FS.writeFile (path / "sample.json") st.compress

def main (args : List String) : IO Unit := do
  let live := args.head? == some "--start" || args.head? == some "--finish"
  let path :: rest := (if live then args.drop 1 else args).map System.FilePath.mk
    | throw (IO.userError "expected fixture directory")
  let profile ← loadProfile (path / "stage")
  let I := profile.files
  let root ← rootOf profile
  if args.head? == some "--start" then return ← start profile root path
  let tape : Coins ← if live then do
    if (← IO.FS.readBinFile (path / "digest")) != commitment profile then
      throw (IO.userError "public file changed")
    let some t := decodeBits (8*SPOT.challengeBytes population count)
        (← IO.FS.readBinFile (path / "challenge")) | throw (IO.userError "challenge size")
    pure t
  else pure testTape
  let some chosen := derive profile root tape | throw (IO.userError "selection")
  compareSubsets
  let first := subset population (Array.range count)
  let other : Coins := if chosen == first then testTape else fun _ => false
  let some different := derive profile root other | throw (IO.userError "alternative selection")
  if !live && (chosen != subset population expected || different != first) then
    throw (IO.userError "unexpected subset")
  let _ ← Rows.inspect I (some chosen) (← IO.ofExcept (setup profile chosen)).2
  let session := path / "session"
  let text ← IO.FS.readFile (session / "session.json")
  let a ← IO.FS.readBinFile (session / "circuit.rep0.bin")
  let b ← IO.FS.readBinFile (session / "circuit.rep1.bin")
  let m ← send bound I.tags.table 0 a
  let n ← send bound I.tags.table 1 b
  for (r,raw,frame) in [(0,a,m),(1,b,n)] do
    let reference := _root_.Flock.ZkServer.Session.proofFrame I.tags.table r raw
    unless (Bits.toBytes frame).extract 0 reference.size == reference do throw (IO.userError "proof encoding")
  let w : Proofs := fun i => if i.val == 0 then m else n
  let p := Exchange.build (audit profile fun st h => (check profile st text (n := bound) h).isOk)
  let run := fun r (t : Coins) =>
    let x := Exchange.assign (⟨r,w⟩ : Connect.Input) () () ()
    (p.tape [⟨_,t⟩]).toOption.any fun tape =>
      (p.simulate [Exchange.prover,Exchange.verifier] (fun i _ => x i) (fun _ => tape)).toOption.any
        fun result => result.verdict == some true
  unless run root tape do throw (IO.userError "composition")
  IO.println s!"Composed run passed. Both proofs ({a.size} and {b.size} bytes) checked against the selected statement."
  if run (fun i => if i.val == 0 then !root i else root i) tape then throw (IO.userError "digest change")
  if run root other then throw (IO.userError "selection change")
  IO.println "Changing only the commitment or only the challenge failed the composed run."
  refuse "Another selection, same record" "different sample" (verify profile different text #[a,b])
  refuse "Only one proof" "2 proofs expected" (verify profile chosen text #[a])
  refuse "Changed proof" "S17: circuit/rep1:" (verify profile chosen text #[a,b.extract 0 (b.size-1)])
  refuse "Reversed frames" "incorrect stream" (check profile chosen text (n := bound) (n,m))

  -- A second population supplies known openings. Never read these in the verifier.
  if rest.isEmpty then return
  let [fresh] := rest | throw (IO.userError "expected one fresh stage")
  let y ← loadProfile fresh
  let some claim := derive y (← rootOf y) testTape | throw (IO.userError "fresh selection")
  let (_,body,_) ← Rows.inspect y.files (some claim) (← IO.ofExcept (setup y claim)).2
  let file ← IO.FS.readBinFile (fresh / "inst-32.bin")
  let some nl := _root_.Flock.findByte file 10 | throw (IO.userError "private header")
  let data := file.extract (nl+1) file.size
  unless data.size == 96*448 && data.extract (96*320) data.size == body do
    throw (IO.userError "public body disagreement")
  for r in List.finRange 96 do
    let start := 96*128 + 192*r.val
    let salt := data.extract start (start+192)
    let value := Rows.original data r
    let target := some (Rows.original body r)
    unless Rows.commit value salt == target do throw (IO.userError "row opening")
    if Rows.commit value (salt.set! 0 (salt[0]! ^^^ 1)) == target then throw (IO.userError "salt change")
  IO.println "96 fresh HM96 openings matched. All changed salts refused."
