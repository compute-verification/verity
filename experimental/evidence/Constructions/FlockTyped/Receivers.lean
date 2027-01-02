module

import Proofs.Constructions.SplitLengths
import constructions.FlockTyped.Example.Toy
import security.Proofs.Endpoint.Framing
import Proofs.Constructions.FlockTyped.RawTape
import Proofs.Constructions.FlockTyped.BitHonest
import security.Proofs.Endpoint.View
import Proofs.Constructions.FlockTyped.Example.Draws
meta import Proofs.Constructions.SplitLengths
meta import constructions.FlockTyped.Example.Toy
meta import security.Proofs.Endpoint.Framing
meta import Proofs.Constructions.FlockTyped.RawTape
meta import Proofs.Constructions.FlockTyped.BitHonest
meta import security.Proofs.Endpoint.View
meta import Proofs.Constructions.FlockTyped.Example.Draws

/-! Exercise the public endpoint equalities on small inputs without
materializing a deployed prover table. -/
open Verity Endpoint Rounds Constructions.FlockTyped Network Deployed

private def sameNext {A : Type} [BEq A] (p q : Endpoint Party Bool A) : Bool :=
  match p.head, q.head with
  | .done x, .done y => x == y
  | .send l x, .send k y => l == k && x == y
  | .recv l, .recv k => l == k
  | _, _ => false

-- A zero-bit challenge and an empty reply leave no delimiter.
private def fixedFramesTest : IO Unit := do
  let request : Endpoint Party Message Bool :=
    .send prover [] (.recv prover fun _ => .recv prover fun _ =>
      .send prover [true,false] (.recv prover fun _ => .done true))
  let q := request.readFrames (fun peer => receiveFixed peer some) [2,0,1]
  let q' : Endpoint Party Bool (Option (List Message)) :=
    .recv prover fun x => .recv prover fun y =>
      .send prover true (.send prover false (.recv prover fun z => .done (some [[x,y],[],[z]])))
  let mut count := 0
  for i in [:8] do
    let bits := [i.testBit 0,i.testBit 1,i.testBit 2]
    let t := (bits.take 2).map some ++ [none,none] ++ (bits.drop 2).map some
    for j in [:6] do
      for extra in [[],[none],[some false],[some true]] do
        let hist := t.take j ++ extra
        match Endpoint.replay verifier q hist, Endpoint.replay verifier q' hist with
        | none, none => pure ()
        | some (left,x), some (right,y) =>
          unless decide (left = right) && sameNext x y do throw (.userError "endpoint mismatch")
        | _, _ => throw (.userError "different refusal")
        count := count + 1
    let some (_,r) := Endpoint.replay verifier q' t | throw (.userError "replay")
    let .done (some bs) := r.head | throw (.userError "no reply")
    unless bs == [bits.take 2,[],bits.drop 2] do throw (.userError "payload")
  IO.println s!"{count} prefix and continuation checks passed"

-- The guard may itself leak a bit by refusing only one value.
private def adaptiveTest : IO Unit := do
  let mut count := 0
  let q : Endpoint Party Bool Bool := .recv prover fun b =>
    .send prover (!b) (.recv prover fun x => .done (b == x))
  let mut lengths := []
  for b in [false,true] do
    let p : Endpoint Party Bool (Option Unit) := .send verifier b (.recv verifier fun x =>
      .send verifier x (.done (some ())))
    let net := Endpoint.peers verifier_ne_prover.symm p q
    let log := (connect prover verifier p q).1
    unless log == [(prover,b),(verifier,!b),(prover,!b)] do throw (.userError "adaptive")
    let restored := recoverView prover verifier q (interruptions verifier net)
    unless restored == log do throw (.userError "prefix recovery failed")
    let data := compactLog prover verifier log
    unless recover prover verifier q (readDelivery prover verifier data) == log do
      throw (.userError "adaptive log did not round-trip")
    let leak : Delivery Party Bool → Bool := fun e => e.value
    lengths := lengths ++ [(executePrefix net [prover] leak).1.length]
    for ss in [[],[prover],[prover,verifier],[prover,verifier,prover],
        [prover,prover],[verifier],["idle"],[prover,verifier,prover,verifier]] do
      for guard in [(fun _ => true),(fun _ => false),leak,(fun e => e.src == prover),
          (fun e => e.src == verifier),(fun e => !e.value)] do
        let (delivered,r) := executePrefix net ss guard
        let raw := delivered.map fun e => (e.src,e.value)
        let expected := if raw.length == 3 then some false else none
        unless localResult verifier prover q raw == expected do
          throw (.userError "partial history returned the wrong verdict")
        let (seen,some rest) := replayPair prover verifier q ss guard log | throw (.userError "replay failed")
        unless delivered == seen && sameNext (A := Bool) (r verifier) rest do throw (.userError "mismatch")
        let some (answer,peer) := runAgainst verifier prover (r verifier) (r prover)
          | throw (.userError "suspended exchange failed to resume")
        unless !answer && sameNext (A := Option Unit) peer (.done (some ())) do
          throw (.userError "resumed exchange changed the result")
        count := count + 1
  unless lengths == [0,1] do throw (.userError "unexpected refusal")
  let offer : Endpoint Party Bool Unit := .send prover true (.done ())
  let stop : Endpoint Party Bool Unit := .done ()
  let wait := Endpoint.recv verifier fun _ => stop
  let record := fun p : Endpoint Party Bool Unit => compactLog prover verifier (connect prover verifier p offer).1
  unless record stop == (0,[]) && record wait == (1,[]) do
    throw (.userError "a refused challenge looked like a completed transfer")
  IO.println s!"{count} runs matched, refusal lengths {lengths}"

-- Stop before, within and after a challenge or reply. The buffering
-- auditor is allowed to finish reading the current reply first.
private def bufferedTest : IO Unit := do
  let request : Endpoint Party Message Bool :=
    .recv prover fun _ => .send prover [false,false] (.recv prover fun _ =>
      .send prover [] (.recv prover fun _ => .done true))
  let widths := [2,0,1]
  let mut count := 0
  for x in [false,true] do
    for y in [false,true] do
      let reply := fun (i : Nat) (_ : Message) => [[x,y],[],[!x]][i]?
      let bits := answerTo verifier reply request 0 []
      for n in [:6] do
        let q : Endpoint Party Bool Unit := if n == 0 then .done () else .recv prover fun a =>
          if n == 1 then .done () else .recv prover fun b =>
          if n == 2 then .done () else .send prover (!b) <|
          if n == 3 then .done () else .send prover a <|
          if n == 4 then .done () else .recv prover fun _ => .done ()
        let actual := (connect prover verifier bits q).1
        let expected := if n < 4 then [[x,y]] else [[x,y],[],[!x]]
        for r in [request,fragment request] do
          let answers := offered prover verifier reply r q 0 []
          unless answers == expected do
            throw (.userError "wrong complete replies at the interruption")
          let audit := buffer prover verifier widths r q 0
          let net := Endpoint.peers verifier_ne_prover.symm bits audit
          let log := recoverView prover verifier audit (interruptions verifier net)
          unless localResult verifier prover audit log == some answers do
            throw (.userError "buffering did not recover the complete replies")
          let replay := answerTo verifier (fun i _ => answers[i]?) r 0 []
          unless (connect prover verifier replay q).1 == actual do
            throw (.userError "replaying only prover replies changed the interrupted exchange")
        for tape in [[!y,x],[y,!x]] do
          let peer := supply () q tape
          let observed := (connect prover verifier bits peer).1
          unless observed == ([(prover,x),(prover,y)] ++ tape.map (Prod.mk verifier) ++
              [(prover,!x)]).take n do
            throw (.userError "an unread suffix changed the interrupted bit view")
        count := count + 1
  IO.println s!"{count} bidirectional auditor checks passed"

-- The first reply chooses how many challenge bits to read. A partial
-- challenge cannot release the second reply. A partial reply is recorded
-- in full, but the replay must stop exactly where its peer stopped.
private def offeredTest : IO Unit := do
  let p : Endpoint Party Message Unit := .recv prover fun m =>
    .send prover (if m == [true] then [false,false] else [false]) (.recv prover fun _ => .done ())
  let mut count := 0
  for b in [false,true] do
    let d := if b then [true,false] else [true]
    for missing in [false,true] do
      let reply := fun (i : Nat) (xs : Message) =>
        if i == 0 then some [b] else if missing then none else some (xs ++ [b])
      for n in [:4] do
        let q : Endpoint Party Bool Unit := .recv prover fun _ =>
          sendAll prover (d.take n) >>= fun _ => .recv prover fun _ => .done ()
        let expected := if missing || n < d.length then [[b]] else [[b],d ++ [b]]
        let actual := offered prover verifier reply p q 0 []
        let replay := answerTo verifier (fun i _ => actual[i]?) p 0 []
        let log := (connect prover verifier (answerTo verifier reply p 0 []) q).1
        unless actual == expected && (connect prover verifier replay q).1 == log do
          throw (.userError "adaptive request replay changed the visible prefix")
        -- One evaluation at a fixed challenge vector also suffices, even
        -- when the peer will decline to finish sending that vector.
        let runFixed := fun ds =>
          let fixed := answerTo verifier (fun i _ => reply i ds) p 0 []
          (connect prover verifier fixed q).1
        unless runFixed d == log do
          throw (.userError "fixed challenge replay changed an interrupted run")
        -- Changing the first challenge bit affects exactly those runs in
        -- which the peer sees the reflected bit in the second reply.
        unless (runFixed (d.map (!·)) != log) == (!missing && decide (d.length ≤ n)) do
          throw (.userError "unexpected effect of a different challenge vector")
        count := count + 1
  IO.println s!"{count} adaptive request checks passed"

-- The template prescribes widths only. A zero-bit draw and an empty
-- reply precede the first bit. The verifier chooses the second challenge
-- after seeing the first response.
private def answerTest : IO Unit := do
  let order := [verifier,prover,verifier,prover,prover]
  let mut count := 0
  for x in [false,true] do
    for y in [false,true] do
      let template : Endpoint Party Message Bool :=
        .send prover [] (.recv prover fun _ => .send prover [x] (.recv prover fun _ =>
          .send prover [y] (.recv prover fun _ => .done true)))
      let p := answerTo verifier (fun i bs => if i == bs.length then some bs else none) template 0 []
      for b in [false,true] do
        let q : Endpoint Party Bool Bool := .send prover b (.recv prover fun u =>
          .send prover (!u) (.recv prover fun v => .recv prover fun w => .done (b == v && w == !b)))
        let log := (connect prover verifier p q).1
        unless log == [(verifier,b),(prover,b),(verifier,!b),(prover,b),(prover,!b)] do
          throw (.userError "template affected the actual reply")
        for n in [:6] do
          let (ds,r) := executePrefix (Endpoint.peers verifier_ne_prover.symm p q) (order.take n) (fun _ => true)
          let some (ok,rest) := runAgainst verifier prover (r verifier) (r prover)
            | throw (.userError "incomplete answer")
          unless ds.length == n && ok && sameNext (A := Option Unit) rest (.done (some ())) do
            throw (.userError "resuming a reply lost the challenge history")
          count := count + 1
  IO.println s!"{count} challenge history checks passed"

-- Direction changes identify these two replies. Between them two
-- consecutive challenges are fragmented into three individual bits.
private def directionTest : IO Unit := do
  let packet := fun bs => Delivery.expand id (⟨Linear.prover,Linear.verifier,bs⟩ : Delivery Nat Message)
  let request := fun bs : Message => receiveRuns Linear.prover prover (fun b => [b]) (.done true)
    (packet [false] ++ bs.map (fun b => ⟨Linear.verifier,Linear.prover,b⟩) ++ packet [false,false,false]) false
  let p := answerTo verifier (fun i bs => some (if i == 0 then [true] else bs))
    (request [false,false,false]) 0 []
  let mut count := 0
  for i in [:8] do
    let bs := [i.testBit 0,i.testBit 1,i.testBit 2]
    for k in [:5] do
      let frames := [1,3].map fun w => Endpoint.receiveUntil prover (fun m => m.length == w) k []
      let q := (request bs).readFrames (fun _ reader => reader) frames
      let expected := if 3 ≤ k then some [[true],bs] else none
      let log := framedLog verifier prover k (request bs) [[true],bs]
      unless (connect verifier prover q p).1 == log do
        throw (.userError "the oversized reply exposed a different prefix")
      unless ((connect verifier prover q p).1.map (hidePayload prover)) ==
          (framedLog verifier prover k (request bs) [[false],[false,false,false]]).map (hidePayload prover) do
        throw (.userError "public lengths predicted different traffic")
      unless (runAgainst verifier prover q p).bind Prod.fst == expected do
        throw (.userError "shared projected request changed the replies")
      count := count + 1
  -- No observation distinguishes one two-bit reply from adjacent one-bit replies.
  unless decide (packet [true,false] = packet [true] ++ packet [false]) do
    throw (.userError "a message boundary leaked onto the bit channel")
  IO.println s!"{count} shared request checks passed"

-- One frame, one challenge and a second frame. An unused send must
-- survive a local return, even when the budget would allow more bits.
private def twoReplies : Endpoint Party Message Bool :=
  .recv prover fun _ => .send prover [true] (.recv prover fun _ => .done true)

private def budgetTest : IO Unit := do
  let mut count := 0
  for n in [:5] do
    let xs := List.replicate n true
    let p : Endpoint Party Bool Unit := sendAll verifier xs >>= fun _ =>
      .recv verifier fun b => .send verifier b (.send verifier false (.done ()))
    for k in [:6] do
      let frames := [n,1].map fun w => Endpoint.receiveUntil prover (fun m => m.length == w) k []
      let q := twoReplies.readFrames (fun _ r => r) frames
      let some (answer,peer) := runAgainst verifier prover q p
        | throw (.userError "unexpected stall")
      unless (connect verifier prover q p).1.map (hidePayload prover) ==
          (framedLog verifier prover k twoReplies [List.replicate n false,[false]]).map (hidePayload prover) do
        throw (.userError "the public prediction exposed a trailing bit")
      if max n 1 ≤ k then
        unless answer == some [xs,[true]] && sameNext peer (.send verifier false (.done ())) do
          throw (.userError "wrong reply or consumed trailing bit")
      else
        unless answer.isNone do throw (.userError "oversized frame admitted")
      count := count + 1
  IO.println s!"{count} budget and trailing-send checks passed"

-- Preserve every reply boundary, including adjacent receives. Consecutive
-- challenges contribute one stream of bits up to the next reply.
private def challengeBlocks : Endpoint Party Message Bool → Message → Option (List Message)
  | .done ok, bs => if ok then some [bs] else none
  | .send l m q, bs => if l == prover then challengeBlocks q (bs ++ m) else none
  | .recv l k, bs =>
    if l == prover then (challengeBlocks (k [true,false]) []).map (bs :: ·) else none

-- A peer may stop between any two bits of the same field element.
private def checkPrefixes {α : Type} (read : Message → Option α) (tape : α → Message)
    (template : Message) : IO Unit := do
  for n in [0,1,127,128,129,template.length-1,template.length] do
    let bits := if n == 129 then (List.range n).map (fun i => i.testBit 2) else List.replicate n true
    let some c := read bits | throw (.userError "valid challenge prefix refused")
    unless tape c == bits ++ template.drop n do
      throw (.userError "challenge completion changed the prefix or its public suffix")
  unless (read (false :: template)).isNone do
    throw (.userError "excess challenge bit admitted")

private def prefixTest (S : Constraints) : IO Unit := do
  let plain := challengeTape S (zeroCoins S)
  let masked := maskedChallengeTape S (zeroMaskedCoins S)
  checkPrefixes (readPrefix S) (challengeTape S) plain
  checkPrefixes (readMaskedPrefix S) (maskedChallengeTape S) masked
  let some c := readMaskedPrefix S (List.replicate 129 true)
    | throw (.userError "short masked prefix refused")
  let some actual := challengeBlocks (maskedRequest numberCodec 128 S c) []
    | throw (.userError "incomplete masked session")
  let reference := (maskedSessionPhase numberCodec 128 digestCodec 512 S).template c
  unless challengeBlocks reference [] == some actual do
    throw (.userError "masked challenges or reply boundaries differ")
  IO.println s!"m={S.m}, plain and masked challenge prefixes checked through {plain.length} and {masked.length} bits"

private def sessionTest (S : Constraints) : IO Unit := do
  let c := Example.sessionCoins S
  let some actual := challengeBlocks (sessionRequest S c) []
    | throw (.userError "incomplete session")
  let reference := (sessionPhase numberCodec 128 digestCodec 512 S).template c
  unless challengeBlocks reference [] == some actual do
    throw (.userError "session challenges or reply boundaries differ")
  for i in [0,1,actual.length / 2,actual.length-1,actual.length] do
    unless challengeBitsBefore S i == ((actual.take (i+1)).map List.length).sum do
      throw (.userError "reply used the wrong challenge prefix")
  let tape := actual.flatten
  unless tape.length == challengeBits S && tape == challengeTape S c do
    throw (.userError "projected sends differ from the random tape")
  let read := (Draws.session (Format.number numberCodec 128) S).all
  let some decoded := read tape | throw (.userError "complete tape rejected")
  unless challengeTape S decoded == tape do throw (.userError "challenge decoder reordered bits")
  if S.m == 8 || S.m == 35 then
    for bit in [false,true] do
      let bs := List.replicate tape.length bit
      let some d := read bs | throw (.userError "constant tape rejected")
      unless challengeTape S d == bs do throw (.userError "constant tape changed")
    unless (read tape.tail).isNone && (read (true :: tape)).isNone do
      throw (.userError "wrong tape length admitted")
  let sizes := Frame.replyBits 128 512 1536 S
  unless (plainFraming S).tests.length == sizes.length && sizes.length + 1 == actual.length do
    throw (.userError "public frame count differs from the projected session")
  IO.println s!"m={S.m}, {sizes.sum} reply bits, largest frame {Frame.budget 128 512 1536 S} bits"
  IO.println s!"m={S.m}, {actual.length - 1} receives, {(actual.map List.length).sum} challenge bits"

-- Exercise the first actual circuit reader and the transition to the
-- link challenges. A well-framed empty cap can advance the transport
-- without passing the later authentication check.
private def checkCap (receive : Nat → Endpoint Party Bool (Option (List Message))) (first : Bool) : IO Unit := do
  let .done none := (receive 0).head | throw (.userError "zero budget")
  let start := receive 1
  let .recv l := start.head | throw (.userError "cap missing")
  unless l == prover do throw (.userError "cap sender")
  let some (_,short) := Endpoint.replay verifier start [some true]
    | throw (.userError "short cap not delivered")
  let .done none := short.head | throw (.userError "unfinished cap released a challenge")
  let some (_,empty) := Endpoint.replay verifier start [some false]
    | throw (.userError "empty cap not delivered")
  let .send l b := empty.head | throw (.userError "no link challenge")
  unless l == prover && b == first do throw (.userError "wrong first challenge bit")

private def capTest (S : Constraints) : IO Unit := do
  let c := Example.sessionCoins S
  let (x :: _) :: _ := sessionDraws numberCodec 128 c | throw (.userError "empty points")
  checkCap (fun limit => projectedSession S limit c) x
  let some d := readMaskedPrefix S [true] | throw (.userError "masked challenge missing")
  checkCap (fun limit => projectedMaskedSession S limit d) true
  for bit in [false,true] do
    for request in [projectedSession S 1 (zeroCoins S), projectedMaskedSession S 1 (zeroMaskedCoins S)] do
      let one := supply none request [bit]
      let some (_,more) := Endpoint.replay verifier one [some false]
        | throw (.userError "cap rejected at one-bit cut")
      let .send target seen := more.head | throw (.userError "tape did not supply a challenge")
      unless target == prover && seen == bit do throw (.userError "wrong challenge from tape")
      let some (_,endpt) := Endpoint.replay verifier more [none]
        | throw (.userError "challenge not delivered")
      let .done none := endpt.head | throw (.userError "read past the tape")
  IO.println s!"m={S.m}, plain and masked cap framing and one-bit interruptions checked"

-- The fold tail consists of two counted lists. Neither list is expected
-- to be empty, yet two zero counts are a complete frame. A third bit
-- belongs to the next frame. The semantic check will reject the counts.
private def tailTest : IO Unit := do
  let tail := (tailChecks Format.suffix_digestBlock).test
  let reader := Frame.receiveChecked prover 3 tail
  let some (_,half) := Endpoint.replay verifier reader [some false]
    | throw (.userError "first list count refused")
  unless sameNext half (.recv prover fun _ => .done none) do
    throw (.userError "second list count missing")
  let some (_,endFrame) := Endpoint.replay verifier half [some false]
    | throw (.userError "second list count refused")
  let .done (some [false,false]) := endFrame.head
    | throw (.userError "frame boundary depends on expected counts")
  let short := Frame.receiveChecked prover 1 tail
  let some (_,cut) := Endpoint.replay verifier short [some false]
    | throw (.userError "budget cut refused")
  let .done none := cut.head | throw (.userError "truncated pair admitted")

-- Compare all challenge values and directions through the final level.
private def openingTest : IO Unit := do
  for b in [0,3,8,11,17,21,27] do
    let S : Constraints := ⟨8,b,by decide,fun _ => [],fun _ => [],0,[]⟩
    if b == 0 then prefixTest S
    if b == 0 || b == 27 then capTest S
    sessionTest S
    let c := Example.openingCoins S 37
    let ts := openingTurns S.m 128
    let p := Lanes.openingRequest numberCodec 128 c
    let q := Phase.request ts (openingDraws numberCodec 128 S.m c)
    let t := ts.map fun m => match m with
      | .send => some [false,true]
      | .draw _ => none
    let some (l,s) := Endpoint.replay verifier p t | throw (.userError "projection failed")
    let some (r,u) := Endpoint.replay verifier q t | throw (.userError "original failed")
    unless decide (l = r) do throw (.userError "challenge mismatch")
    let .done true := s.head | throw (.userError "projection incomplete")
    let .done true := u.head | throw (.userError "reference incomplete")
    IO.println s!"m={S.m}, {l.length} transfers matched"

-- Each tiny reader is tested on every short input. Share its two continuations
-- so that we execute the circuit only once per distinct prefix.
private def shareReads {A : Type} : (p : Endpoint Party Bool A) → {q : Endpoint Party Bool A // q = p}
  | .recv l k =>
    let lo := shareReads (k false)
    let hi := shareReads (k true)
    ⟨.recv l (fun b => if b then hi.val else lo.val),by
      congr 1
      funext b
      cases b
      · exact lo.property
      · exact hi.property⟩
  | p => ⟨p,rfl⟩

-- Two list replies separated by a one-bit challenge. An accepted
-- response must have a single bit in each list. Their public widths
-- include the unary count and the delimiter. Try every short stream.
private def streamTest : IO Unit := do
  let parse := Replies.all (Format.bits.frame.pair Format.bits.frame).parse
  let check := fun r : Message × Message => r.1.length == 1 && r.2.length == 1
  let mut count := 0
  let mut valid := 0
  for limit in [0,2,3,7] do
    let frame := (shareReads (Frame.receiveChecked prover limit (fun n => Frame.complete (Frame.block n 1)))).val
    let reader := twoReplies.readFrames (fun _ r => r) [frame,frame]
    for n in [:9] do
      for i in [:2^n] do
        let xs := (List.range n).map i.testBit
        let online := ((fromInputs prover reader xs).join.bind parse).any check
        let fixed := (([3,3].splitExact xs).bind parse).any check
        let expected := n == 6 && xs.take 2 == [true,false] && (xs.drop 3).take 2 == [true,false]
        unless fixed == expected && online == (fixed && limit ≥ 3) do
          throw (.userError s!"replay mismatch {limit}, {xs}")
        if online then valid := valid + 1
        count := count + 1
  unless valid == 8 do throw (.userError "expected four messages at each sufficient limit")
  IO.println s!"{count} stream checks passed, {valid} accepted"

-- Supply challenges to the actual verifier. The peer chooses what to
-- do after the first bit. A one-bit cap can start the exchange, but
-- an incomplete record never authenticates.
private def checkTape (n : Nat) (start : Message → Endpoint Party Bool Bool) : IO Unit := do
  for bs in [List.replicate (n-1) false,List.replicate (n+1) true] do
    let .done false := (start bs).head | throw (.userError "invalid tape did not reject immediately")
    if verifyTape prover start (bs,[]) then throw (.userError "invalid tape replayed")
  for b in [true,false] do
    let bs := b :: (!b) :: List.replicate (n-2) true
    let peer : Endpoint Party Bool Unit :=
      .send verifier false (.recv verifier fun first =>
        if first then .done () else .recv verifier fun _ => .done ())
    let log := (Endpoint.connect verifier prover (start bs) peer).1
    unless recordTape verifier prover (fun _ : Unit => start) peer bs () == (bs,[false]) do throw (.userError "unexpected verifier record")
    let expected := [(prover,false),(verifier,b)] ++ if b then [] else [(verifier,!b)]
    unless log == expected do throw (.userError "unexpected challenge delivery before the peer stopped")
    if verifyTape prover start (bs,[false]) then throw (.userError "incomplete proof replayed")

private def verifierTest : IO Unit := do
  let S := constraints Example.toy Example.statement 22
  let .done none := (compiledProver Example.toy Example.statement 22 Example.opening []).head
    | throw (.userError "short salt tape admitted")
  checkTape (challengeBits S) (tapeVerifier Example.toy Example.statement 22 1)
  checkTape (maskedChallengeBits S) (maskedTapeVerifier Example.toy Example.statement 22 1)
  IO.println s!"m={S.m}, plain and masked verifiers checked with malformed tapes, refusals and adaptive stops"

public def main : IO Unit := do
  streamTest
  fixedFramesTest
  adaptiveTest
  answerTest
  bufferedTest
  offeredTest
  directionTest
  budgetTest
  tailTest
  openingTest
  verifierTest
