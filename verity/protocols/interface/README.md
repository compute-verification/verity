# core_protocol: the spec format, the one loop, and the interface every core protocol's check implements

A protocol is written once as a spec (`Core.Spec`, `CoreProtocol/Spec.lean`), and `Core.build` (`Build.lean`) gives
every party of it the one loop, which an executable hosts (`Host.lean`) and `verity/runtime/loop.py` drives (the
section "A spec, and the one loop every party runs"). `Core.Protocol`, described first, is what remains until the
served command runs the spec.

This is a Lake package (`CoreProtocol`, namespace `Core`). Its modules import the base package (`core_base`) for
canonical JSON, bytes and hashes, and the difftest harness's Lean for its periods' port, and one module
(`CoreProtocol/Rec/Hm96.lean`) the commitments' package (`core_commitments`) for the hiding commitment recursion
commits under; nothing else: no Mathlib, no sample and nothing of Flock's verifier. A protocol's port is its own
package. It requires this one by path, defines one `Core.Protocol` value, and makes its executable
`def main (args) := myProtocol.main args`.

## The interface (`CoreProtocol/Protocol.lean`)

| field | type | what it is |
| --- | --- | --- |
| `id` | `String` | the protocol id and version, e.g. `verity/pouw/v1` |
| `Params`, `params` | `Json → V Params` | the public parameters (k, Δ, the sampling design), read from canonical JSON |
| `Commitment`, `commitment` | `ByteArray → V Commitment` | what the prover committed to before the challenge |
| `digest` | `Commitment → ByteArray` | the digest that binds it, which a record or certificate cites |
| `Evidence`, `evidence` | `ByteArray → V Evidence` | everything else the check reads: record, transcript, proofs, certificate |
| `check` | `Params → Commitment → Evidence → Outcome Public Profile` | the protocol, one total function |
| `Public`, `publicJson` | `Public → Json` | what acceptance makes public |
| `Profile`, `profileJson` | `Profile → Json` | what acceptance established (`Core.Integrity` for protocols that sample) |

An `Outcome` is `accept published profile`, `reject reason` or `undecided reason`. `undecided` means the evidence
doesn't settle the question (no certificate yet). It doesn't reject the prover, and nothing is made public. Public
outputs and the profile exist only in the `accept` case.

`Protocol.answer P params commitment evidence` is the only entry point. It requires the parameters to be canonical
JSON (`Core.canonicalJson`, the bytes `Flock.canon` writes), turns every decoding failure into a rejection prefixed
`params: `, `commitment: ` or `evidence: `, and runs `check`. Every input gets a verdict. `canonicalJson` reads its
text with the total parser (`Flock.JsonParse.parse`), so what it accepts is exactly the canonical texts of JSON values
whose numbers are integers (`Verity.CanonicalJson.canonicalJson_accepts`, `security/Proofs/Core/CanonicalJson.lean`).
`core-canonical-json-difftest` (`CoreProtocol/CanonicalJsonDifftest.lean`) serves its answer under that parser and
under Lean core's, which `tests/tools/difftest/test_canonical_json_port.py` holds alike and to a Python mirror, value
and refusal text; the difftest harness builds it by name. `Answer.canonical` writes the outcome's one canonical form:

```json
{"commitment":"<hex digest, or null when the commitment didn't decode>","profile":<JSON or null>,
 "protocol":"<id>","public":<JSON or null>,"reason":"<string or null>","verdict":"accept|reject|undecided"}
```

Canonical JSON has integers only. Write probabilities and δ as `Core.Ratio` strings (`"n/d"` in lowest terms, or `"n"`,
Python's `str(Fraction)`). `publicJson` never writes `null`.

A protocol that consumes another's answer reads it with `Answer.ofJson` and its profile with `Integrity.ofJson`. Each
accepts only what `toJson` writes (re-encoding must give the same canonical JSON) and only the shapes `answer` returns:
an `accept` has no reason and both its public outputs and its profile, while a refusal has a reason and neither.

`Protocol`, `Profile` and `Ratio` are the package's spec (`layers` in `lean-audit.json`): a property's statement may read
them, and they import only Lean's JSON, the base package's bytes and canonical JSON, and one another. `Verdict`, `Ratio` and the
profile's types derive `DecidableEq`.

## The command line (`CoreProtocol/Cli.lean`), the same for every protocol

- `<exe> id` prints the id.
- `<exe> check PARAMS COMMITMENT EVIDENCE` reads three files, prints the outcome line, and exits 0, 1 or 2 for
  accept, reject or undecided.
- `<exe> serve` reads one case per stdin line, `{"commitment":"<hex>","evidence":"<hex>","params":<JSON>}` in canonical
  JSON, and writes one flushed outcome line per case. This is the mode the difftest harness drives.
- A usage error exits 64, and an outcome that can't be written canonically exits 70.

A case is read in place by `Core.Canonical` (`CoreProtocol/Protocol/Canonical.lean`), which gives `canonicalJson`'s and
`Flock.unhex`'s answers at any size, and a protocol's decoder reads evidence that can be gigabytes with it too (PoUS's,
a composition's). Those two go through `String.toList`, whose runtime counts characters in 32 bits and spends about 30
bytes on each: `canonicalJson`, which reads its whole text through it with the total parser (`Flock.JsonParse.parse`),
refuses a canonical text of `2^32` characters or more, and `Flock.unhex` reads a prefix of one. `Canonical`'s readers
are held to them by `#guard`s over texts at every edge of canonical JSON, a test and not a theorem.
`Canonical` imports only what `Protocol` does, so it sits in `Protocol`'s layer. `serve` frees a case's line before it
decodes the evidence, and its peak memory is about 2.6 times the line.

## Blobs (`CoreProtocol/Blobs.lean`)

A check that reads bytes too large for canonical JSON (a statement's circuit file, its public file, its sessions'
records and proofs) is a `Core.BlobProtocol`: a `Protocol` with `checkBlobs`, which also takes `Core.Blobs`. The caller
passes the bytes, and the verifier holds each under the SHA-512 it computes itself, so `Blobs.get digest` finds a blob
only by the digest of its own bytes. The check names each file by a digest its parameters or evidence carry, and the
lookup is the check that the file is the committed one. `BlobProtocol.answer` is `Protocol.answer` with `checkBlobs` on
the caller's blobs. `toProtocol` is the protocol on no blobs, so a composition of `Protocol`s takes it unchanged.
`Protocol` and `Protocol.answer` don't change, and a protocol that reads no blobs needs none of this.

`BlobProtocol.main`'s command line is `Protocol.main`'s, with `check PARAMS COMMITMENT EVIDENCE [BLOB ...]` (each blob a
file) and a `serve` case that may carry `"blobs": ["<hex>", ...]` (absent: none). `CoreProtocol/BlobsExample.lean` is
the toy protocol whose guards cover both.

## Records (`CoreProtocol/Record.lean`)

`Core.Record` is a record entry: one message of a run's transcript (a registration, a commitment, the challenger's
coins or sample, a proof, a verdict), `{body, kind, prev, schema, seq, session, sig}`. `body` is the message, `kind` its
kind under `schema` (the protocol's entry schema and version), `session` its session or `null`, and entry `i` has
`seq = i` and `prev` the SHA-512 of entry `i - 1`'s line (`Record.ZERO` first). `sig` signs `Record.message role I d`,
SHA-512 of the protocol's role, the signer's LMS identifier and `d`, the schema's tagged SHA-512 of the entry without its
sig (`Record.unsigned`). `Record.ofJson` reads the form; what a protocol accepts beyond it (its schemas, kinds, bodies,
signer and sessions) is its own check. The auditor's ledger (`Spot.Challenger.ledgerEntry?`, schemas
`verity/challenger-auditor/v1|v2`) reads its entries through it. `verity/channel.py`'s `Record` is its Python.

## The profile (`CoreProtocol/Profile.lean`)

`Core.Integrity` is `verity.protocols.proof.spot.verifier.profile.IntegrityProfile.to_json`: `programs`, `prescribed`,
`linked`, `covered`, the `levels` coarse to fine (name, query, size, and sample: `{"bernoulli":"p"}`, `{"subset":k}` or
`{"law":"stratified","strata":[...]}`), `delta` and `drawn`. The one change is that δ is an exact ratio, not a float. A
protocol whose acceptance isn't a sampling design over proof blocks (a timed storage audit, a certificate check) declares its
own profile type and JSON.

## The registration log

The registration log's check (`Core.Registration`) is registration's, the accounting protocol that runs once
before any challenge: [`../registration/README.md`](../registration/README.md). The example Site
its example registers, which `Account`'s example reads too, is here (`CoreProtocol/SiteExample.lean`).

## What a protocol accounts for (`CoreProtocol/Account.lean`)

`Core.Account` is a value beside a `Core.Protocol`, not a field of it. For each amount the protocol publishes
(`Account.Amount`) it states the part of the registered hardware the amount is about (`Account.Part`: the devices'
compute, the memory of some tiers, the read rate of some tiers' memory, a link's egress) and the form it is published
in: its key, in the public output or the profile (`Account.Key`), its unit, the side of the capacity it bounds (the
verified amount from below, the free amount from above), a moment or the keys of its span, the key of its error and of
the share the error leaves out, how a period's error forms from its answers' (`Account.Pool`), the key of the capacity
an answer carries, what an answer holds when nothing is certified, and the terms the error names and does not price.
`Account.witness` is the key under which an accepted answer names the key its check ran under, a key of one of the
auditor's devices on the site; a protocol that needs no such device names none, and its answers are of the whole site.
An answer names no location and no registration's head: which hardware it is about is what the device holding its key
(`Site.holder`) reaches, a network attester's links to its host (`Site.hostLinks`) for egress and a memory attester's
hosts (`Site.hostsOf`) for compute, memory and reads, and an answer whose key no device or more than one holds counts
for nothing. `Account.rests` names the answers a protocol's own rest on, those its check read as given and did not
verify: such an answer lists each one's name (`Account.nameOf`) under a key, and counts only when each is an accepted
answer `rows` is given.

Memory's accounts state more, which `rows` does not read yet:
- the key of the step at which a moment amount held (`Amount.held`);
- memory held throughout a span whose steps the answer names (`Amount.FormedHeld`);
- the tiers an answer names, by its protocol's labels mapped to the Site's tiers (`Amount.tiers`, `Amount.labels`,
  `Amount.TiersNamed`);
- the figures an answer was computed at, each covering the registration's (`Amount.params`, `Amount.Covers`);
- groups of metrics that are alternative forms of one bound, never added (`Account.alternatives`,
  `Account.AlternativesFormed`);
- an accepted answer that stands for a line of record a verifier gives outside `Core.Protocol` (`Account.OfLine`);
- errors stated exactly, as ratio text (`Account.ErrorsExact`).

`Account.rows` reads a Site, the auditor, the period, the answers and their accounts into the accounting rows
(`Account.Row`, as JSON under `metric`, `capacity`, `verified`, `free` and `error`). Which registration the Site is, and
which answers are the period's, is the composite's: it reads the head once, from each window's record. Each amount gets
its rows for each device its answers were witnessed by, or for the whole site, and rows at one place under different
keys are separate audits of the same hardware and are never added. A row's capacity is a function of the Site
(`Account.Part.capacity`), at each reading the registration can be read at, and is never copied from an answer. A flow
has one row for the period. Its answers' amounts add only over spans shown disjoint: an answer names the steps of its
span (`Account.Steps`) and, where its steps are numbered within a session, the series they are numbered in; a verified
amount is the largest total over answers of one series whose named spans share no step, or the largest amount of an
answer that names none, and a tick's cover counts once. An amount at a moment has one row for each accepted answer and
one for the period. The period's error, of a flow and of a moment alike, is its answers' errors summed, or the one
answer's where the amount's error is stated once for the period, which two answers cannot both do. An error of 1 or more
prints "no bound at this period", and what no accepted answer covers is "not audited: charged at capacity", as is the
memory of a device's sheet that none of its leaves holds.
`Account.Example.account` (`CoreProtocol/AccountExample.lean`) is the example protocol's value; every other
protocol's is written with that protocol. A caller that holds the Site as JSON, as the registration's view does under
`site`, decodes it with `Core.Site.ofJson`, which reads exactly what `Site.toJson` writes.

## Properties

A protocol's properties go in `security/Properties/<Protocol>.lean`, stated against `P.check` (or `P.Accepts`) with its
actual parameters, every input covered and assumptions as named `Prop`s. They, not the
port, are what makes a verifier proven. All protocols share one Lake package for them, `security_properties`, with the statements in
`Properties.<Protocol>` and the proofs in `Proofs.Properties.<Protocol>`:
- It requires `security` (the spec, Definitions) and, by path, the code it states properties of. It never requires
  `security_proofs`, so code requires nothing, `security` requires no code, and nothing pulls in ArkLib.
- A result whose proof needs `security_proofs` keeps its statement in `Properties.<Protocol>`, and its proof goes in
  `security_proofs` as `Proofs.<Protocol>`, which may require `security_properties`. SPOT's `audit_profile`
  (`Proofs/Spot/Sampling/OneStage.lean`) is one such result.
- Each protocol adds its root and its `[[require]]` to that one lakefile.

`CoreProtocol/Example.lean` is a toy protocol whose `#guard`s pin every path of `answer` and `case`, and the decoders'
round trips and refusals; `core-protocol-example` runs it.

## A spec, and the one loop every party runs (`CoreProtocol/Spec.lean`, `Build.lean`, `Subparties.lean`, `Cursor.lean`, `Host.lean`, `Rec.lean`)

A spec (`Core.Spec`) is one run of a protocol: its parties and its rounds in order (`Core.Order`). A round is one
message (`Core.Message`): its sender, its receivers, its size, the coins it takes, its times, and the function of what
its sender holds that computes it, which may abort. The last round is the verifier's, and its message is the run's bit.
A spec imports another by a run of it in its own order (`Order.run`, `Spec.run`), and holds of that run only its bit.
The run's prover is given a function of the importing spec's prover's input (`Spec.run`), and in `Order.run` also of
what that prover holds of the importing run when the run starts. Two specs import others and add no round but their
last: a list of specs is the spec that runs each in turn (`Spec.all`), and a spec for each statement of a family is the
spec that runs it once for each member, its statement a statement of the imported spec for each (`Spec.forEach`; in
another spec's order, `Spec.each`). A spec on another statement (`Spec.on`) runs at the statement a function gives of
its own, so a list whose entries state one value holds that value once; a spec taking its parameters and its statement
from others (`Spec.taking`) runs at those a function gives of its own, and where the function refuses, the verifier's
last round refuses by that name; and a spec's last round can also hold a function of its parameters, its statement and
what the verifier holds of the run (`Spec.also`).

A statement is a message. A spec's `order pp x` is its order after its statement `x` is said. Where the spec that holds
a run has said `x` in a round of its own, the run starts there (`Spec.run pp x`). Where none has, the run is of
`Spec.adaptive`: the prover's first message is the statement, the verifier sends it to the run's other parties where
there are any, the rest is one run of the spec on it, and the bit is that run's where the verifier's relay is the first
message. The statement is then no parameter of the run: the record holds it as the run's first message. Every
executable serves a spec with a statement to the loop this way (`Hosted.asAdaptive`, under `adaptive(ID)`), and a request
names no statement: every request reads the statement `null`. A list's entries are the unstated specs, the list itself
said first.

`build S pp p x given` is party `p`'s algorithm for the spec `S` at public parameters `pp`: one loop
(`Order.walk`), the same for every party and every spec. Given the messages its device has received and sent, each
with the device's timestamp, and the device (`Core.Device`: its clock, its coins, what it keeps between runs, its
programs), it answers with one `Core.Move`: send a message, flip coins, wait (until a time, or for a message), give the
run's bit, abort, or done. What the loop holds a party to:

- **Time.** The clock is the device's, and every time of a spec is in its unit, on a device the nanosecond. A
  message with a deadline is due that long after the receiver's last timestamp in the run, on the receiver's clock; a
  later one is the receiver's abort. A message with an earliest time is sent once that long has passed since the
  sender's last timestamp, on the sender's clock, and no receiver checks it. Where the message names an earlier one
  (`since`), both count from the party's timestamp of that one. No party reads another's clock.
- **Order.** A party holds a message that arrives before the order reaches its place. At a run's last round a message
  it received that the order never reached is the verifier's refusal and any other party's abort.
- **Runs.** While a party waits in one run, the loop goes on into the runs that follow it, up to the next round of the
  spec that imports them.
- **A party that leaves.** A wait names the parties whose messages it waits for. Where one of them has left the run,
  its messages can never come, and the runtime has the waiting party abort.
- **Several receivers.** The order reads such a message only from a sender the auditor trusts.
- **Kept.** A message marked `kept` is what its sender's device stores under the spec's id for the next run.
- **A device's program.** A message that names a `program` is that program of the sender's device, applied to what the
  Lean function computes. A device has its programs under a spec's id, so two specs that a third imports may give one
  name to two programs.

`Core.interaction` runs every party's loop against one another, `Spec.honest` is that run with every party honest, and
`Spec.verdictAt` is the verifier's bit from what it holds at a reading of its clock (`Spec.verdict` at the latest
time among its entries), its own entries to no one, the runs' bits, left out. `Core.Hosted` is a spec with its codecs,
and `Hosted.main specs` is the command line that answers one request a line. One process holds one party's part in one
run (`Core.Opened`): `open` names the spec, its parameters, the party and what it is given; `hold` adds a message the party
sent or received, so its bytes cross once, and stores it where its device keeps it (`keep`); and `next` is the loop's next
move at the device's clock and fresh bytes, walked from where the walk stands (`Core.Cursor`),
which is the walk of every message held (`Opened.walk`); `open` with `check` walks both and refuses a move they differ on. A request is one line, and its bytes are hex in it; where `open` or `hold`
names a file (`file`), the file's bytes are what is given or the message, so a line never holds the hex of a long one. With no session it answers a spec's parties (`parties`), the verdict and
the honest run. `verity.runtime.loop` is the party that asks it.

A message's `size` is its length, or, where it is not `exact`, the most it may be: its length is then its sender's to
choose.

**A party as its subparties (`CoreProtocol/Subparties.lean`).** A layer over `build`: no spec names a subparty, and no
run's value reads one. A party's subparties (`Core.Subparties`) are devices that each run the party in some of the
spec's runs: the first in the run itself, and each other in the runs it names by where they are (`Core.Runs`: in each
order from the outermost, a place or every place) and in the runs inside them. A run is the one's that names the
innermost run holding it. `subparty S pp p x given parts k` is subparty `k`'s algorithm (`Order.subparty`). In a run of
its own it is the loop: the same step at a round (`Message.step`) and the same last move (`lastMove`). In any other run
it makes no move: it reads a round from the message that the subparty making the party's moves there shares with it,
and waits for that subparty until then. A subparty holds the messages of its own runs, of the runs around them and of
the runs inside them, and the first holds every one (`Subparties.holds`). A shared message keeps the timestamp of the
subparty that sent or received it, so a deadline that counts from a message of another subparty's run counts on that
one's clock. With no other subparty the first is `build` (`subparty_build`), and run together a party's subparties
send what the party sends (`Subparties.together`, `#guard`s on the toys). `open` takes each party's subparties
(`subparties`) and which of them the process holds (`subparty`); a `send` then says which subparty of each receiver
makes its moves in the message's run (`to`), and `hold` answers with the party's others that hold the message
(`share`).

**Recursion over a spec (`CoreProtocol/Rec.lean`).** `Rec.spec S C Out` is `S` under recursion, written once for
every spec `S` between a prover and a verifier, every commitment scheme `C` (`Rec.Com`) and every argument system's
spec `Out`. Its statement and its prover's input are `S`'s. Where `S`'s prover sends the verifier a message, the prover
makes the message and flips a salt, each a message to no one, and sends the commitment to the message under the salt,
by the message's deadline; the verifier's rounds stay. A message after the verifier's last message, where the rest of
its run holds neither a message of the verifier's nor a run inside, is withheld: the prover makes it and sends it no one, and only `Out`
is given it; a message of the verifier's or a run after one, on a way the walk did not take, is the verifier's refusal by name
(`Rec.LATE`). A message the scheme refuses (`Rec.Com`'s `refusal`) is refused by name. Each run, `S`'s and every run inside it, ends with one run of
`Out` on the run's claim (`Rec.Claim`): the commitments and the verifier's messages on the way from the first round to
the run's last (`Rec.Step`), and what is proved of openings of those commitments (`Rec.holds`): they open them, each
under a salt of the scheme's length, each withheld message is given under no salt, each opened message has its round's
length, and the run's check accepts at the
opened messages. The verifier accepts a run
where its run of `Out` and every run inside it accepted. `claim` gives `Out`'s statement from a claim and `prove` its
prover's input from the openings, so `Out` reads `S`'s verifier as data. What it asks of `S`:

- **Rounds that the prover's messages do not choose.** The order goes on after a message of the prover's as at a
  message of zeros of that length, so the run's rounds are public; what is proved walks `S`'s order at the opened
  messages. A prover's function reads the prover's own messages from what the prover holds, never from the order.
- **A check of messages alone.** What is proved gives the check no timestamp, no clock and nothing a device keeps,
  and every run inside the run as accepted.
- **A prover and a verifier, and public coins.** A spec with another party, and a message the verifier sends no one,
  are each the verifier's refusal by name (`Rec.PARTIES`, `Rec.COINS`).

Run as subparties, the prover in the runs of `Out` is the outer prover. It is given nothing: it reads the messages and
the salts from what the prover's first subparty shares with it.

`Rec.hm96` (`CoreProtocol/Rec/Hm96.lean`) is the tree's hiding commitment as a scheme: the commit string of
`hm96-sha512/v1` under its default key, on a message's SHA-512 digest.

The spec examples' test package (`tests/verity/runtime/lean/`) holds the toys: `Examples/Spec.lean` holds toy specs
whose `#guard`s pin each rule above, `Examples/Rec.lean` those under recursion with a toy commitment scheme and a toy
outer argument system, and with `Rec.hm96`, and `core-spec-example` hosts the toys.

**A protocol's check as a spec (`CoreProtocol/ProtocolSpec.lean`).** `P.spec` is the spec whose last round is `P`'s
check (`Protocol.checked`): the prover sends the commitment, then the evidence, then the blobs where the check reads any
(`BlobProtocol.spec`, the blobs one message), and the verifier's bit is 1 where `P.answer` accepts them under the run's
parameters and publishes the run's statement (`Protocol.outputs`: its public outputs and its profile). A refusal is the
answer's reason, and undecided is no accept. Its prover is given the commitment, the evidence and each blob, each
after its length (`Protocol.frame`), and a list's prover each entry's input, framed the same. It holds no round that
makes the evidence: the rounds of a protocol whose
evidence comes from an attester are its own spec's to state.

Where the check reads live coins (`Core.Live`), `P.liveSpec` puts them in the order (`Protocol.live`): the prover sends
the commitment, the verifier then flips the coins and sends them, the prover's device answers them with the evidence
(its function `evidence`), and the last round is the check at the coins the verifier flipped (`Protocol.answerAt`),
whatever coins the evidence records. It has no statement, since what such a check publishes may depend on the coins.

`Protocol.main` and `BlobProtocol.main` answer `spec ids` and `spec serve` (`Hosted.main`), so every protocol's
executable hosts its spec; `verity.runtime.loop.checked` is the prover's input to it and `loop.outputs` its statement.
A protocol whose rounds are written hosts that spec in its place, with the same last round: PoUS's run
(`PousVerifier.RunSpec`).

## Ticks, spans and monitoring periods (`CoreProtocol/Period.lean`)

The code's copy of the spec's ticks, spans and monitoring period (`security/Definitions/Core/Period.lean`), so a
verifier reads them without requiring `security/`. A `Core.TickSpan` is the ticks `[start, start + len)` on the one
clock (`OneClock`). A `Core.MonitoringPeriod` is a span with the boundaries that cut it into its execution blocks'
spans, and for each execution block the boundaries that cut its span again, into its `samplingSpans`; `valid` holds
when each is a cut. The codec reads and writes `{"len":n,"start":t}` and
`{"execution":[t,...],"sampling":[[t,...],...],"span":{...}}`, refuses any other key, and refuses a monitoring period
that isn't valid. `Properties.Core.Period` states that the copy is the spec's. `verity.protocol` mirrors it in
Python, and `core-periods-difftest` (`CoreProtocol/PeriodDifftest.lean`) holds the two together through the difftest
harness, which builds it by name.
