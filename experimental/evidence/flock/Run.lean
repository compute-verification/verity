import Flock.ZkServer.Session
import Constructions.Flock.Plain
import Rows
import Connect
import Fixture
open Connect VStar Verity Fixture

-- Fixed, public test vector. No session data enters its construction.
private def expected : Array Nat := #[0,3,5,6,9,10,11,12,13,14,16,18,20,21,27,31]

private def testTape : Coins :=
  let tape : ByteArray := ⟨Array.ofFn (n := SPOT.challengeBytes population count) fun i =>
    let j := i.val / 9
    if i.val % 9 == 8 then (expected[j]?.getD 0 - j).toUInt8 else 0⟩
  bitsOfBytes tape ∘ Fin.cast (by simp [tape, ByteArray.size])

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

def main (args : List String) : IO Unit := do
  let live := args.head? == some "--start" || args.head? == some "--finish"
  let path :: rest := (if live then args.drop 1 else args).map System.FilePath.mk
    | throw (IO.userError "expected fixture directory")
  let files ← readFiles (path / "stage")
  let (x,I) ← IO.ofExcept (prepare files)
  let verify := Connect.verify x I
  let some digest := SpotFlockRun.commitment x | throw (IO.userError "public digest")
  let root : Root ← if h : digest.size = 64 then pure (bitsOfBytes digest ∘ Fin.cast (by rw [h]))
                    else throw (IO.userError "digest size")
  -- Keep the verifier's original digest and challenge outside the session.
  let start := args.head? == some "--start"
  let tape : Coins ← if live then do
    let n := SPOT.challengeBytes population count
    let bytes ← if start then IO.getRandomBytes n.toUSize else IO.FS.readBinFile (path / "challenge")
    if start then
      IO.FS.writeBinFile (path / "digest") digest
      IO.FS.writeBinFile (path / "challenge") bytes
    else if (← IO.FS.readBinFile (path / "digest")) != digest then
      throw (IO.userError "public file changed")
    if h : bytes.size = n then pure (bitsOfBytes bytes ∘ Fin.cast (by rw [h]))
    else throw (IO.userError "challenge size")
  else pure testTape
  let some st := derive x root tape | throw (IO.userError "selection")
  if start then
    let some selection := st.sample | throw (IO.userError "empty sample")
    IO.FS.writeFile (path / "sample.json") selection.compress
    return
  compareSubsets
  let first := some (SpotFlockRun.sampleOf population (Array.range count))
  let other : Coins := if st.sample == first then testTape else fun _ => false
  let some alt := derive x root other | throw (IO.userError "alternative selection")
  if !live && (st.sample != some (SpotFlockRun.sampleOf population expected) || alt.sample != first) then
    throw (IO.userError "unexpected subset")
  let _ ← Rows.inspect I st.sample (← IO.ofExcept (setup I st)).2
  let session := path / "session"
  let text ← IO.FS.readFile (session / "session.json")
  let a ← IO.FS.readBinFile (session / "circuit.rep0.bin")
  let b ← IO.FS.readBinFile (session / "circuit.rep1.bin")
  let m ← send bound (FlockRun.table params) 0 a
  let n ← send bound (FlockRun.table params) 1 b
  for (r,raw,frame) in [(0,a,m),(1,b,n)] do
    let reference := _root_.Flock.ZkServer.Session.proofFrame (FlockRun.table params) r raw
    unless (bytesOfBits frame).extract 0 reference.size == reference do throw (IO.userError "proof encoding")
  -- Compare directly against the verifier without the old runtime.
  let profile ← IO.ofExcept (Verity.Flock.Plain.prepare I count)
  let some chosen := st.sample | throw (IO.userError "missing sample")
  let some different := alt.sample | throw (IO.userError "missing control")
  let rerun := Verity.Flock.Plain.verify profile
  IO.ofExcept (Verity.Flock.Plain.check profile chosen text (n := bound) (m,n))
  if (rerun different text #[a,b]).isOk || (rerun chosen text #[a]).isOk ||
      (rerun chosen text #[a,b.extract 0 (b.size-1)]).isOk ||
      (Verity.Flock.Plain.check profile chosen text (n := bound) (n,m)).isOk then
    throw (IO.userError "plain verifier control")
  IO.println "Direct Flock verification checked both proof frames and refused all four controls."
  let w : Proofs := fun i => if i.val == 0 then m else n
  let check := Connect.check x I text
  let p := audit check
  let run := fun r t => p.run (Parties.inputs x (r,w)) (((),t),(),())
  unless run root tape do
    let payload ← IO.ofExcept (decode (m,n))
    IO.ofExcept (verify st text payload)
    throw (IO.userError "composition")
  IO.println s!"Composed run passed. Both proofs ({a.size} and {b.size} bytes) checked against the selected statement."
  if run (fun i => if i.val == 0 then !root i else root i) tape then throw (IO.userError "digest change")
  if run root other then throw (IO.userError "selection change")
  IO.println "Changing only the commitment or only the challenge failed the composed run."
  refuse "Another selection, same record" "different sample" (verify alt text #[a,b])
  refuse "Only one proof" "Flock.verify " (verify st text #[a])
  refuse "Changed proof" "Flock.verify " (verify st text #[a,b.extract 0 (b.size-1)])
  refuse "Reversed frames" "incorrect stream" (decode (n,m))

  -- A second population supplies known openings. Never read these in the verifier.
  if rest.isEmpty then return
  let [fresh] := rest | throw (IO.userError "expected one fresh stage")
  let (y,J) ← IO.ofExcept (prepare (← readFiles fresh))
  let some digest := SpotFlockRun.commitment y | throw (IO.userError "fresh commitment")
  let root : Root ← if h : digest.size = 64 then pure (bitsOfBytes digest ∘ Fin.cast (by rw [h]))
                    else throw (IO.userError "fresh digest size")
  let some claim := derive y root testTape | throw (IO.userError "fresh selection")
  let (_,body,_) ← Rows.inspect J claim.sample (← IO.ofExcept (setup J claim)).2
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
