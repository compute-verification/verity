# The party runtime (`verity.runtime`)

The party runtime runs a protocol's parties on the machines a configuration assigns them, over channels between them,
and keeps each party's log of the run. A protocol is its spec (`Core.Spec`,
`verity/protocols/Spec.lean`), and the runtime runs every party of a spec as the one loop
(`loop.py`), whose Lean, `Core.build` and the executable that hosts a spec, is `lean/` (`core_runtime`). A manifest with hand-written parties, `Component` and `COMPOSITES`, below, is what remains until the served
command runs the spec. It knows no protocol: it is handed a spec, or a manifest and its parties' code, and it
reads no message's meaning (what a message declares is `verity.channel`'s; its frame is `framing`'s). A party does no I/O and reads no
ambient clock or randomness: its clock readings and coins are messages from sources the runtime attaches, so the same
party code runs live, simulated, replayed, or live against recorded counterparts, and a replay reproduces it exactly.
Nothing is retried: every failure the runtime sees finishes the party refused by name, and a party that dies fails its run.

Which process runs which party is the placement: every party in one process (a test), or each machine's in its own
(`parties_here`). The placement changes no message a party sends. Parties in other processes meet over TCP at the
addresses the configuration gives them (`party`'s `address`, `HOST:PORT`): of two peers, the one with no address, or
else the later in the configuration's party order, dials the other (`runner.dials`), and a party listens once, at its
address, for every peer that dials it, each connection named by its handshake's hello, or on the listening socket
its starter bound there and handed it (`runner.run`'s `listen`, a process spec's `listen_fd`), so no port is picked
and released before it listens. `verity.build.build` gives the protocol a list's
configuration states: the list it names, a spec on the loop (`loop`).

## Interface

What code outside this directory may use. Everything else here is internal.

`deployment` resolves a spec's bindings and placement. Use `placed` and `select` for parties, `bindings` and `roles` for
the processes they need, and `unbound` for missing inputs. `device`, `key` and `state_dir` resolve a role's local
resources. `unmet` reports which auditor parties share a host with the developer.

A protocol's parties are written against `verity.party`: `Party`, `Params`, `Identity` and
`Received`, and the actions (`Action`) `Send`, `Timer`, `LogEntry` and `Finish`. What a protocol declares is
`verity.protocol`'s `Manifest`, `Role`, `Channel` and `ProtocolDef` and
`verity.build`'s `Component` and `Workload`, with `verity.protocol`'s `place` and `site_of` for a placement
(`Topology`, `PlaceResult`). The configuration is the rest of `verity.build`: `check`, `build`, `digest`, `new`,
`parse`, `render`, `canonical`, `declared` and `composite`, with `COMPOSITES`, `LOCAL`, `PARTY`, `CHANNEL` and
`TRANSPORT`. The runtime is `runner`'s `run` and `RunResult`, `stream`'s
`Side`, and the sources a caller hands `runner.run` (`sources`): `VirtualClock` on a `VirtualTime`, `RealClock` (a
machine's clock and its name, `MONOTONIC` by default, which the party reads as `Identity.clock`), `SeededCoins`,
`seeded` and `OWNER`. A refusal by name is raised as the wire's `Refused`: import it from `verity.channel`.

| Entry point | What it is |
|---|---|
| `verity.party.Party` (`verity/party.py`) | A party as a sans-IO next-message machine: `start(self, params: Params, identity: Identity) -> list[Action]` and then `on(self, msg: Received) -> Iterable[Action]`, each giving its actions (`Send`, `Timer`, `LogEntry`, `Finish`), which the runtime does one by one as it gives them, as `security/Definitions/Core/Interaction.lean` states a prover and a verifier. `Identity` is who the party is and what its machine gives it, and `Received` a message that reached it. |
| `verity.protocol.Manifest`, with `Role` and `Channel`, and `verity.protocol.place(manifest: Manifest, site: Topology, bindings: Mapping[str, str], *, simulated: bool = False) -> PlaceResult` (`verity/protocol.py`) | What a protocol declares (its parties as `Role`s, its channels and its messages), and the check of a placement of its parties on a site's machines: owners, capabilities, coins never crossing a developer-owned machine, and latency bounds. `verity.protocol.ProtocolDef` is a protocol as a run takes it: its manifest, a factory for each of its parties, and a starter for each party a deployment starts on its machine (`starts`), which gives its `Start`: its parameters, capabilities and clock reading from the configuration, its deploy bindings and its state directory. The halves of one manifest, a verifier's side and a prover's, join with `\|`. |
| `verity.build.check(cfg: Mapping[str, Any], components: Mapping[str, Component], workloads: Mapping[str, Workload]) -> dict[str, Any]`, `verity.build.digest(cfg: Mapping[str, Any]) -> str` and `verity.build.new(workload: str, protocols: Sequence[str], components: Mapping[str, Component], workloads: Mapping[str, Workload], commit: str, machine: str = LOCAL) -> dict[str, Any]` (`verity/build.py`) | The configuration, `verity/config/v0`: checked against what each listed subprotocol and the workload declare (`Component`, `Workload`), each refusal by name, the keys the auditor pinned for its devices (`[[pin]]`) among what it checks; its hash, SHA-512 of its canonical JSON without the transport-only fields; and a new one that states only its choices. `parse` and `render` read and write its TOML, `declared` gives the parties and channels the declarations make between them, and `composite` the id of the configuration, onsite or remote, that the listed protocols make (`COMPOSITES`). `check_list` checks a list's configuration, `verity/config/v1`, against its spec's parties and entries. |
| `runner.run(config: Mapping[str, Any], parties_here: Sequence[str], mode: str, state_dir: str \| os.PathLike \| None, *, protocols: Mapping[str, ProtocolDef], ...) -> RunResult` (`runner.py`) | The parties placed here, run in one of the modes `simulated`, `live`, `mixed` or `replay`. `protocols` holds each protocol's `verity.protocol.ProtocolDef`. The result holds each party's outcome and its log, a `transcript.PartyLog` (`transcript.py`): a party's append-only log of a run, each entry a wire frame. `transcript.record` is the run's record, the logs' entries of the public kinds. |
| `loop.protocol(spec: Hosted) -> ProtocolDef`, with `loop.Hosted.of(command: Sequence[str], id: str) -> Hosted` (`loop.py`), and `verity.build.build(cfg: Mapping[str, Any], host: Sequence[str]) -> ProtocolDef` (`verity/build.py`) | A spec as the runtime runs it, and the one a list's configuration states: the spec it names by id, a list, registration, PoUS's setup or Pearl+'s run, which the command `host` hosts (`product spec`). Every party is one class, `LoopParty`: it starts the spec's Lean executable (`Core.Hosted.main`, `lean/Runtime/Host.lean`) once for its part in a run, tells it each message it sends or receives (the bytes of a long one in a file), asks it for the loop's next move and carries that out, so it decides nothing; the process ends, and its exit is checked, before the party finishes. Its parameters are `params` alone, a spec's statement being the prover's first message (`loop.adaptive` puts it ahead of the prover's input); what its machine gives it are the capabilities `given` (its private input), `programs` (its device's programs, by name under a spec's id) and `kept` (what the device keeps between runs, else a file in its state directory). Every message is one wire message, `Round`: the run it is of, its place there and its bytes. A message leaves at the clock reading it carries, before the executable is told of it, and a party that waits for a message of a party that has left aborts. A party may run as its subparties (`Hosted.subparties`: under a party's name, each one's name and the runs it is the party in; Lean's `Core.Subparties`): each is a role with its own clock, coins, programs and given bytes, and the party's first has the party's name. The executable says which subparty of a receiver a message goes to and which of the sender's others hold it; a subparty tells those of each message it sends or receives (`Share`), and one that is refused tells the party's others (`Left`), which finish refused by the same name. |
| `stream.Side(host: str, command: tuple[str, ...], address: tuple[str, int] \| None = None)`, with `Side.of(period: Mapping[str, Any], node: str, key: str, local: Sequence[str], what: str \| None = None) -> Side` and `Side.talk(request: Mapping[str, Any], drive: Callable[[socket.socket], T]) -> tuple[dict[str, Any], T]` and `Side.ask(request: Mapping[str, Any]) -> tuple[dict[str, Any], str, int]` (`stream.py`) | A party's side as another process or machine runs it: where `period.json` puts it, one session with it, its stream handed to the protocol's own code, and one request it answers with no session. |

Internal, which no code outside this directory imports and `runner.run` reaches from its arguments:

- `channels` (`channels.py`): the pipes, untrusted by both ends: in memory, over TCP (`dial`, and a `Listener`'s end
  for each peer), `Playback` (a recorded side) and `Adversary` (drops, delays, reorders or corrupts frames).
- `transcript` (`transcript.py`): `PartyLog` and `record`, which outside code reads as a `RunResult`'s `transcripts`
  and `record()`.
- the rest of `sources` (`sources.py`, clocks and coins as parties on the same machine): their messages, and
  `OsCoins`, which a run with no seed attaches itself, as it attaches `RealClock()`.
- `process` (`process.py`): a party in a process of its own, spawned over TCP to the run that spawned it (`spawn`), or
  started alone (`python -m verity.runtime.process SPEC.json`) from the configuration, its name, its key, its
  protocol and its device, each as data or `module:attr`.
- `framing` (`framing.py`): a message's frame under its registry (`encode`) and the parse of one as adversarial
  (`decode`, `split`, `parse`, `FrameReader`, `frames`), each rule broken refused by name; and `handshake`
  (`handshake.py`), the signed exchange that opens every channel between parties.

The served table of `verity run` runs `served_verdicts.sh` for the served window; none of its pieces runs through
`runner.run`.

## Where to look

- `tools/verity/cli/verity_cli/run.py`: `verity run` and `verity config`, the commands over this package.
- `verity/protocols/accounting/memory/poub/verifier/session_parties.py` with `verity/protocols/accounting/memory/poub/prover/session_prover.py`:
  a protocol's parties on the runtime, its two sides each in its own file.
- `tests/verity/runtime/deploy_example.py`: a two-party protocol the tests run every way the runtime runs one;
  `test_deploy.py` and `test_stream.py` beside it are the suite (`uv run tools/check/suites.py verity/runtime`), with
  `test_apart.py`: every party of a toy spec started alone in its own process, meeting over loopback TCP.
- `tests/verity/runtime/loop_example.py`: the interface's toy specs on the runtime, and `test_loop.py`: an honest run
  of each, the runtime's messages against the Lean model's, another placement sending the same messages, and a party
  run as its subparties sending them too.
