module

public import CoreProtocol.Rec
public import CoreProtocol.Rec.Hm96
public import CoreProtocol.SpecExample
meta import CoreProtocol.Rec
meta import CoreProtocol.Rec.Hm96
meta import CoreProtocol.SpecExample

/-!
Toy specs under recursion, with a toy commitment scheme and a toy outer argument system, which the `#guard`s run.
None is Verity's.
-/

@[expose] public section

namespace Core.SpecExample

open Flock (V)
open Lean (Json)

/-- A toy commitment scheme: SHA-512 of the salt and then the message. -/
def sha : Rec.Com :=
  { id := "example/sha512", size := 64, salt := 8, commit := fun message salt => Flock.Sha512.hash (salt ++ message) }

def SHOWN : String := "shown: the message is not openings, a message and a salt each"

/-- A toy outer argument system, which hides nothing: the prover sends the openings, and the verifier checks the claim
on them. Its parameter is the most bytes in the prover's message. -/
def shown : Spec where
  id := "example/shown"
  Params := Nat
  Statement := Rec.Claim
  Input := Rec.Openings
  parties := [.prover, .verifier]
  order most claim :=
    .round { sender := .prover, receivers := [.verifier], size := most, exact := false,
             compute := fun view =>
               pure (Protocol.frame (view.given.foldl (fun out (message, salt) => (out.push message).push salt) #[])) }
      fun _ =>
    .last fun view => do
      let parts ← Protocol.unframe (view.held.bytes 0)
      if parts.size % 2 != 0 then throw SHOWN
      claim.holds ((List.range (parts.size / 2)).map fun k => (parts[2 * k]!, parts[2 * k + 1]!))

/-- The most bytes in `shown`'s message, in the guards. -/
def MOST : Nat := 256

/-- `S` under recursion with the toys. -/
def recOf (S : Spec) : Spec := Rec.spec S sha shown (fun _ _ claim => claim) id

def recEcho : Spec := recOf echo

/-- A run of `recEcho` on the statement `values`, where the prover's algorithm is `prover` of the honest one on the
input `v`. -/
def recEchoRun (values : ByteArray) (prover : Algorithm → Algorithm := fun honest => honest) : Run :=
  interaction recEcho.parties
    (fun p => if p == .prover then prover (build recEcho ((), MOST) p values (Party.given v p))
      else build recEcho ((), MOST) p values (Party.given v p))
    counting 64

/-- The lengths of the messages party `p` holds of the run at `run`. -/
def lengths (r : Run) (p : Party) (run : Path := []) : Array Nat :=
  ((r.log.of p).filter (·.run == run)).map (·.bytes.size)

def salt (byte : UInt8) : ByteArray := ⟨Array.replicate 8 byte⟩

#guard recEcho.id == "rec(example/echo,example/sha512,example/shown)" && recEcho.parties == [.prover, .verifier]
#guard (recEchoRun v).bit && refusals (recEchoRun v) == []
-- the prover holds its first message and its salt, and the verifier the commitment in their place; the answer, after
-- the verifier's last message, is withheld: the prover holds it, and only the outer prover is given it
#guard lengths (recEchoRun v) .prover == #[2, 8, 64, 2, 2]
#guard lengths (recEchoRun v) .verifier == #[64, 2, 1]
#guard ((recEchoRun v).log.filter (·.run == [])).map (·.place) == #[0, 1, 2, 3, 4, 6]
#guard ((recEchoRun v).log.filter fun e => e.run == [] && e.place == 2).map (·.bytes) == #[sha.commit v (salt 2)]
#guard ((recEchoRun v).log.filter fun e => e.run == [] && e.place == 4).map (·.receivers) == #[[]]
-- each run ends with one run of the outer argument system, on the commitments and the verifier's messages
#guard ((recEchoRun v).log.filter (·.run == [5])).map (·.place) == #[0, 1]
#guard ((recEchoRun v).log.filter fun e => e.run == [5] && e.place == 0).map (·.bytes)
  == #[Protocol.frame #[v, salt 2, xor v ⟨#[4, 4]⟩, .empty]]
#guard refusal (recEcho.verdict ((), MOST) v ((recEchoRun v).log.of .verifier) 16) == none
-- what is proved is the inner check: the statement, and the answer under the random string
#guard refusals (recEchoRun c) == [([5], .verifier, ECHO_VALUES), ([], .verifier, Rec.OUTER)]
#guard refusals (recEchoRun v fun honest => deviating honest [] 4 zero)
  == [([5], .verifier, ECHO_ANSWER), ([], .verifier, Rec.OUTER)]
-- a commitment the openings do not open
#guard refusals (recEchoRun v fun honest => deviating honest [] 2 (sha.commit c (salt 2)))
  == [([5], .verifier, Rec.OPENED), ([], .verifier, Rec.OUTER)]
#guard refusals (recEchoRun v fun honest => deviating honest [5] 0 (Protocol.frame #[v, salt 2]))
  == [([5], .verifier, Rec.OPENINGS), ([], .verifier, Rec.OUTER)]
-- a withheld message given under a salt
#guard refusals (recEchoRun v fun honest =>
    deviating honest [5] 0 (Protocol.frame #[v, salt 2, xor v ⟨#[4, 4]⟩, salt 6]))
  == [([5], .verifier, Rec.OPENED), ([], .verifier, Rec.OUTER)]
-- a message longer than its round's, which its commitment hides
#guard refusals (recEchoRun v fun honest => deviating honest [] 0 ⟨#[1, 2, 3]⟩)
  == [([5], .verifier, Rec.SIZE), ([], .verifier, Rec.OUTER)]
#guard !(recEchoRun v fun honest => deviating honest [] 2 (sha.commit c (salt 2))).bit
-- a salt that is not of the scheme's length, where the toy's commitment to another message under it is the same
#guard sha.commit (⟨#[2]⟩ ++ v) ⟨Array.replicate 7 2⟩ == sha.commit v (salt 2)
#guard refusals (recEchoRun v fun honest => deviating honest [5] 0
    (Protocol.frame #[⟨#[2]⟩ ++ v, ⟨Array.replicate 7 2⟩, xor v ⟨#[4, 4]⟩, .empty]))
  == [([5], .verifier, Rec.OPENED), ([], .verifier, Rec.OUTER)]

-- a spec with an attester, and one whose verifier sends a message to no one, are refused by name
#guard refusals ((recOf audit).honest (pp, MOST) digests (Party.given store) counting 8)
  == [([], .verifier, Rec.PARTIES)]

/-- The verifier flips a byte and sends it to no one, and accepts. -/
def kept : Spec where
  id := "example/kept"
  Params := Unit
  Statement := Unit
  Input := Unit
  parties := [.prover, .verifier]
  order _ _ := .round (.random .verifier [] 1) fun _ => .last fun _ => pure ()

#guard (kept.honest () () (Party.given ()) counting 8).bit
#guard refusals ((recOf kept).honest ((), MOST) () (Party.given ()) counting 8) == [([], .verifier, Rec.COINS)]

/-- The prover sends the verifier a byte, then a byte to no one, and the verifier sends one where the order does not
read that second byte: the walk from the prover's first message reads the second as zeros, so the first is withheld,
and the verifier's message comes after it. -/
def late : Spec where
  id := "example/late"
  Params := Unit
  Statement := Unit
  Input := Unit
  parties := [.prover, .verifier]
  order _ _ :=
    .round { sender := .prover, receivers := [.verifier], size := 1, compute := fun _ => pure ⟨#[1]⟩ } fun _ =>
    .round { sender := .prover, receivers := [], size := 1, compute := fun _ => pure ⟨#[1]⟩ } fun read =>
    if read.isSome then .last fun _ => pure ()
    else .round { sender := .verifier, receivers := [.prover], size := 1, compute := fun _ => pure ⟨#[1]⟩ } fun _ =>
      .last fun _ => pure ()

#guard (late.honest () () (Party.given ()) counting 8).bit
-- a message of the verifier's after a withheld one, on a way the walk did not take, is refused by name
#guard refusals ((recOf late).honest ((), MOST) () (Party.given ()) counting 8) == [([], .verifier, Rec.LATE)]

/-- The sampled toy under recursion: the trace is committed to, and each sampled block's statement with it. -/
def recSampled : Spec := recOf sampledEcho

/-- A run of `recSampled`, where the prover's algorithm is `prover` of the honest one on the trace `held`. -/
def recSampledRun (held : ByteArray) (prover : Algorithm → Algorithm := fun honest => honest) : Run :=
  interaction recSampled.parties
    (fun p => if p == .prover then prover (build recSampled (sampling, MOST) p () (Party.given held p))
      else build recSampled (sampling, MOST) p () (Party.given held p))
    rising 256

#guard recSampled.id == "rec(sampled(example/echo),example/sha512,example/shown)"
#guard (recSampledRun trace).bit && refusals (recSampledRun trace) == []
#guard lengths (recSampledRun trace) .verifier == #[64, 4, 1]
#guard ((recSampledRun trace).log.map (·.run)).toList.eraseDups == [[], [4], [4, 5], [5], [5, 5], [6]]
#guard lengths (recSampledRun trace) .verifier [4] == #[64, 2, 1]
-- a run inside is proved from the openings above it too: the trace's, which holds its statement
#guard ((recSampledRun trace).log.filter fun e => e.run == [4, 5] && e.place == 0).size == 1
#guard ((recSampledRun trace).log.filter fun e => e.run == [4, 5] && e.place == 0).all fun e =>
  ((Protocol.unframe e.bytes).toOption.map fun parts => parts.size == 6 && parts[0]! == trace) == some true
-- a block of another trace than the committed one
#guard refusals (recSampledRun trace fun honest => deviating honest [4] 0 zero)
  == [([4, 5], .verifier, ECHO_VALUES), ([4], .verifier, Rec.OUTER), ([], .verifier, Rec.INNER)]
#guard !(recSampledRun trace fun honest => deviating honest [4] 0 zero).bit

/-- The sampled toy over the toy under recursion: the trace is in the clear, and each sampled block's run is under
recursion. -/
def sampledRec : Spec := sampled recEcho (fun block => block) (fun block => block)

def sampledRecRun : Run :=
  sampledRec.honest { blocks := 3, block := 2, inner := ((), MOST) } () (Party.given trace) rising 256

#guard sampledRec.id == "sampled(rec(example/echo,example/sha512,example/shown))"
#guard sampledRecRun.bit && refusals sampledRecRun == []
#guard lengths sampledRecRun .verifier == #[6, 4, 1]
#guard lengths sampledRecRun .verifier [2] == #[64, 2, 1]

/-- A statement said in the run, under recursion: the verifier holds a commitment to it, and each run's check is
proved at the statement the commitment opens to. Its length is the parameters' to fix. -/
def recAdaptive : Spec := recOf (echo.adaptive "adaptive(example/echo)" (fun _ => 2) pure)

/-- A run of `recAdaptive` where the prover says the statement `said` and holds `v`. -/
def recAdaptiveRun (said : ByteArray) : Run := recAdaptive.honest ((), MOST) () (Party.given (said, v)) counting 64

#guard (recAdaptiveRun v).bit && refusals (recAdaptiveRun v) == []
#guard lengths (recAdaptiveRun v) .verifier == #[64, 1]
#guard lengths (recAdaptiveRun v) .verifier [3] == #[64, 2, 1]
#guard ((recAdaptiveRun v).log.filter fun e => e.receivers.contains .verifier && e.run.length < 2).all (·.bytes != v)
#guard refusals (recAdaptiveRun c)
  == [([3, 5], .verifier, ECHO_VALUES), ([3], .verifier, Rec.OUTER), ([], .verifier, Rec.INNER)]

/-- The echo under recursion with `hm96-sha512/v1` as the commitment scheme. -/
def recHm96 : Spec := Rec.spec echo Rec.hm96 shown (fun _ _ claim => claim) id

def recHm96Run : Run := recHm96.honest ((), (1024 : Nat)) v (Party.given v) counting 64

#guard recHm96.id == "rec(example/echo,hm96-sha512/v1,example/shown)"
#guard Rec.hm96.size == 128 && Rec.hm96.salt == 192
-- the commit string `verity.commitments.hm96` gives for the message `verity` and the salt of the bytes 0 to 191
#guard Flock.hexOf (Flock.Sha512.hash (Rec.hm96.commit "verity".toUTF8 ⟨(Array.range 192).map (·.toUInt8)⟩))
  == "909ac96cd9dfe070e808bc99c8a5bc1687a4536a00c219058d50c069c1b4fbd8\
      13e7825540d883e338a30be0d035bd45d95403638723f55f837840edce90e3c3"
#guard recHm96Run.bit && refusals recHm96Run == []
#guard lengths recHm96Run .prover == #[2, 192, 128, 2, 2]
#guard lengths recHm96Run .verifier == #[128, 2, 1]

/-! The prover as two subparties (`CoreProtocol.Subparties`): one in the outer argument system's runs, which the
other shares its messages and salts with. Run together, they send what the prover sends. -/

/-- The prover in `recEcho`'s run of the outer argument system. -/
def OUTER_ECHO : Subparties := [[[some 5]]]

/-- The prover in each of `recSampled`'s runs of the outer argument system. -/
def OUTER_SAMPLED : Subparties := [[[none, some 5], [some 6]]]

#guard messages (subpartiesRun recEcho ((), MOST) v (Party.given v) .prover OUTER_ECHO counting 64)
  == messages (recEchoRun v)
#guard messages (subpartiesRun recSampled (sampling, MOST) () (Party.given trace) .prover OUTER_SAMPLED rising 256)
  == messages (recSampledRun trace)
#guard [OUTER_SAMPLED.owner [], OUTER_SAMPLED.owner [4], OUTER_SAMPLED.owner [4, 5], OUTER_SAMPLED.owner [6]]
  == [0, 0, 1, 1]

/-! The toys under recursion with their texts, which `core-spec-example` hosts. -/

def hostedRec (h : Hosted) : Hosted :=
  Rec.hosted h sha shown (fun j => Flock.J.asNat j "shown") (fun _ _ claim => claim) id

def REC_HOSTED : List Hosted := [(hostedRec hostedEcho).asAdaptive fun _ => Hosted.MESSAGE, hostedRec hostedSampled]

#guard REC_HOSTED.map (·.spec.id) == [s!"adaptive({recEcho.id})", recSampled.id]
#guard (Hosted.answer REC_HOSTED ("{\"ask\":\"honest\",\"spec\":\"adaptive(" ++ recEcho.id ++ ")\","
    ++ "\"params\":{\"inner\":null,\"outer\":64},\"given\":\"" ++ Flock.hexOf GIVEN
    ++ "\",\"coins\":7,\"fuel\":128}")).startsWith "{\"bit\":true,"

end Core.SpecExample
