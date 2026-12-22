# Flock as Core rounds

The repository's Flock verifier runs on real prover messages inside a Core protocol. The verdict is `Flock.verify`'s, on
a record that the verifier writes from the messages it received. The statement is pinned as a `CircuitStatement`.

## Commands

From the repository root, with Lean 4.34.0 (`elan`) and Python 3.12:

```sh
uv run --no-project --with-editable ./tools/research research data fetch-fixtures \
  tests/verity/protocols/proof/flock/prover/fixtures/plain-tree
(cd verity/protocols/proof/flock/verifier && lake build Flock FlockZkServer verity-verify-proof)
bash experimental/evidence/flock/argument.sh                      # the recorded session
bash experimental/evidence/flock/argument.sh --witness "$STAGE"   # and the relation on known openings
bash experimental/evidence/flock/argument.sh --fresh "$STAGE" "$SESSION"   # and a second session
```

`$STAGE` is a private stage written by
`python tests/verity/protocols/proof/flock/prover/plain_hidden.py --out "$STAGE"`. That needs numpy and blake3 on a
`PYTHONPATH` of the repository root, `verity/protocols/proof/flock/prover/python`, `library/circuits`,
`tests/verity/protocols/proof/flock/prover`, `library/datasets` and `tools/config`. It writes the fixture's circuit byte
for byte (SHA-512 `dc204d9c…`) with new salts and its own openings (`inst-32.bin`).

For `$SESSION`:

1. Build `flock-circuit` with `verity/protocols/proof/flock/prover/check_build.sh bin DEST`.
2. In an empty directory, put copies of the four public files under `stage/`, and a `sample.json` holding the fixture's
   sample.
3. Run `experimental/evidence/flock/session.sh DEST "$STAGE"`. The session appears under `sessions/`.

The prover panics after the session, at `flock-circuit.rs:5164`, reading a circuit path. By then the record and both
proofs are written, and its own verifier has accepted them.

The first run of the verifier build takes 4 min 26 s on four cores. Once the verifier is built, the commands take the
following times:

| Step | Wall time |
|---|---|
| `argument.sh --fresh`: compile 7 modules, audit 97 theorems, run 9 parts, at most 4 at a time | 2 min 6 s |
| One honest run: setup 5–6 s, then verdict 5–7 s | 24–29 s per part, including loading |
| Witness check: evaluate 6,356,993 gates, check the claimed gates, open 48 ports | 19 s, 10 s, 0.13 s |

`argument.sh` builds a native executable with `leanc`. It links the verifier package's compiled objects from its `.lake`.
The interpreter is not used.

## What runs

These are the files, all under `experimental/evidence/`:

| File | Role |
|---|---|
| `Constructions/Flock/Rounds.lean` | Generic alternating rounds and the laws of a verdict over all messages |
| `Constructions/Flock/Session.lean` | The schedule from the statement, the record, the decision and the theorems |
| `Constructions/Flock/Statement.lean` | The map from Flock's table to a `CircuitStatement` |
| `flock/Reference.lean` | A transparent check of `Holds`, used only by tests |
| `flock/Argument.lean` | The executable and its cases |
| `flock/argument.sh` | The build and run |

`Plain.lean` and `Frames.lean` are used unchanged. `evidence/native.sh` gains an optional entry module for `link_run`,
with `Run` as the default.

`Session.setting` runs `Plain.setup` on the public files and the sample. It fixes the following before the first
message:

- the table and `SessionSpec`
- the verifier's `Hello`
- the coin schedule `RecVStar.repRounds` (94 rounds per repetition, 722 F128 coins)
- the frame size

`Setting.turns` lists the messages. `protocol s = interaction turns ++ [verdict "verifier" (0..382) …]` is an ordinary
`Rounds.Protocol`, run by Core's `Protocol.run`. There is no second runtime.

| Positions | Party | Message |
|---|---|---|
| 0 | prover | Its 32-byte nonce for the coin tree |
| 1 | verifier | The coin tree's root and key, 320 bytes |
| 2 | prover | `root_B` |
| 3 | verifier | Two link points, 2 × 27 F128 |
| 4 | prover | `y` |
| 5 to 192, then 193 to 380 | prover, then verifier | Each round's framed message, then its coins (repetition 0, then repetition 1) |
| 381, 382 | prover | The two proof frames (`encodeProof`, padded to 655,360 bytes) |
| 383 | verifier | The verdict over positions 0 to 382 |

Each round depends on the one before it. A coin is therefore released only after the message it answers.

### Where coins come from

The verifier's coins enter at positions 1 and 3 and at every odd position from 6 to 380. Each is
`PrivateInput.ask (.coins i)` of the party `"verifier"`. Core's provider answers it once, at that position, so two
positions never share an answer.

In a live run, the provider is the verifier's source of fresh bits. In these tests it plays back the coins recorded in
the session: the challenger's coin tree on the fixture, and the Rust verifier's on the fresh session. The record's
`coin_tree` is checked for form and freshness (`CoinTree.checkRecord`). Its openings are not checked here, and
`Flock.verify` does not check them either: the commitment protects the prover.

The verdict function writes the `flock-live-session/v1` record from the messages and these coins. Σ, the sample and the
`Hello` come from the setting. It then calls `Plain.verify`, which runs `Flock.verify` and `Refusals.after`. The record
written for the fixture agrees with the recorded `session.json` in every field it has.

An abort stays an absent message. If any reply or coin is absent, the verdict is absent, never zero (`protocol_absent`).
A verdict of zero means that every message arrived and the check failed.

## The statement

`Statement.table` reads Flock's `Stmt`. `Table.statement` builds a
`CircuitStatement Op (Bits 1536) 1024`:

- **Circuit.** `Wiring.circuit population` has gate 0, the constant one. Each of the 32 instances then has 2,048 input
  bits (the words of ports `x` and `cs`) and 32 units of the netlist's 6,144 rows. The netlist's constant row is
  gate 0. In total there are 6,356,993 gates.
  A row `A·z ∘ B·z = z_row` over GF(2) is the gate `Op.product |A| |B|`: the AND of two parities. Its sources are the
  row's columns. The constant column is gate 0, and an input column is the instance's word bit that `leaves_in`
  assigns to it.
- **Claimed gates.** These are the gates of the 16 sampled instances, together with gate 0. The other 16 instances are
  in the circuit but unconstrained.
- **Ports, in order.** For each sampled instance in sample order, there are `x`, `cs` and `out` (`Stmt.c.ports`), each
  with 1,024 gates. `x` and `cs` are input bits `16k + t`. `out` word `k` is the unit column that `leaves_out` returns,
  read in bits `t < 16`. Bit `t` of word `k` is bit `t mod 8` of row byte `2k + t/8`, which is Flock's convention
  (`HmOut.delta`). The slot is the row's index in the public file.
- **Commitment parameters.** The commitment is `rowCommitment value salt = b ‖ c`, with
  `b ‖ c = Hm96.Default512.commitString (SHA-512(pad("verity/sha512-row/v1\0" ‖ 01 10 ‖ be32 words, 128) ‖ value), salt)`.
  The key is Flock's fixed default, and the salt is 192 bytes.
- **Commitments.** These are the public file's 128-byte rows of the sampled instances: exactly the digests that
  `checkPublic` hashes into the frame-v3-sha512 roots, and that Flock's regions read.

The witness check with the fresh stage's openings evaluates the circuit and confirms the following:

- **Holds.** Every claimed gate holds, and all 48 ports open (`Reference.holds` turns the two Boolean checks into
  `Holds`).
- **Refusals.** The check fails for a changed output commitment, a reordered port and a changed output bit.

Because the openings succeed, the map's bit order and its output columns agree with what Flock commits.

### What does not map

1. **Positions.** An HM96 row does not bind its position, so `rowCommitment` ignores the slot. A commitment is placed
   only by its place in `ports`. Flock places rows by their index in the frame-v3 tree (`FV3.leaf dom r`). The relation
   has no tree over the population.
2. **The frame-v3 roots, the circuit pin and the program and partition binding.** All three are checked in Flock's
   setup and bound by Σ. They belong to registration and are not in the relation.
3. **The in-circuit hashing.** The `sha512x3` and `hm96` netlists, the padding instance and Δ's copies are how Flock
   checks the commitments inside its circuit. The relation states the same commitments natively. That the two agree is
   tested on one witness, not proved.
4. **No outputs.** `CircuitDescription.output` is empty. The outputs are the `out` ports.
5. **Refused forms.** `table` refuses any form outside this map: typed or templated units, lookups, tails,
   shared-row tables, bit rows, public input ports and more than one output port.

Nothing requires a change to `CircuitStatement`.

## Results

Each line is one change on the fixture's messages or statement, with the verdict and the verifier's first reason.

| Change | Verdict | Reason |
|---|---|---|
| None, fixture | 1 | |
| None, fresh session (proved here) | 1 | |
| Output commitment, old root | Refused at setup | `row out: … do not hash to the … root` |
| Output commitment, root recomputed | 0 | `ring-switch claim 6` (the out region, point 0) |
| Output commitments of two instances exchanged | 0 | Claim 6 |
| `x` and `cs` exchanged, in one instance or in all | 0 | Claim 2 |
| Another claimed instance | 0 | Claim 2 |
| A changed gate, then also its pin | Refused at setup | Public file staged for another circuit, then the class does not match |
| `root_B` | 0 | S16/R1 |
| Link value `y` | 0 | S10 |
| Replies in round 0, 40 or 93 | 0 | R2 for that round |
| A byte of either proof, or the padding | 0 | `merkle`, or `nonzero padding` |
| Frames exchanged, or truncated | 0 | `incorrect stream`, or `frame length` |
| Link coins at coordinates 9 or 24 of point 0, or 26 of point 1 | 0 | Claim 2 or 3 |
| Coins in repetition 0 at round 1 or 50, or in repetition 1 at round 50 | 0 | Zerocheck, or Ligerito final check |
| Each of the 383 messages omitted | Absent | |
| The prover's nonce | 1 | The verifier requires only its form |
| Link coordinates 0 and 5 of point 0, and 0 of point 1 | 1 | The verifier evaluates coordinates 0–5 itself (`skip` in `Stmt.extraClaims`) |
| Link coordinates 11 and 23 of point 0 | 1 | No region of this statement reads coordinates 11–23 (`Stmt.regionPoint`) |
| Round-0 coins of both repetitions | 1 | Drawn and discarded (`_rSkip` in `Flock.bindAndZerocheck`) |
| Rounds 92 and 93 of both repetitions | 1 | `alpha` and the last `bb` weigh checks that the opened rows and the final proof already satisfy |

The accepted coin changes are not soundness failures in themselves. For each of those coins, every later message is
independent of it. The six discarded round-0 coins are dead code in the verifier. Whether the batching coins come late
enough is a question for the soundness proof.

## Assumptions

- The coins are fresh and uniform when the provider supplies them. In these tests they are fixture data: the
  challenger's recorded tree, whose openings nobody checks here.
- The Lean compiler and runtime, and `leanc`, execute the definitions faithfully.
- Fixture bytes (public files, record and proofs) are input data. None is committed to git.
- The frame bound of 655,360 bytes holds a 559,778-byte proof. A larger proof is refused (`proof too large` at
  encoding).

## Claims

| Claim | Status | Where |
|---|---|---|
| The schedule is a valid Core protocol for every statement | proved | `argument_valid` |
| Running any protocol of this shape in Core with fixed answers is a fold | proved | `play_eq` |
| Verdict one ⇔ every message arrived and the check accepted | proved | `verdict_one` |
| Any prover, possibly deviating, gets verdict one ⇒ `Plain.setup` gave `(spec,t)` and `Flock.verify spec #[ofCircuit t] record proofs = ok`, on the record written from the delivered messages | proved | `accepted`, `protocol_accepted`, `decision_ok` |
| Once the frames are decoded, `Plain.check = Plain.verify` | proved | `checked` |
| An omitted message gives an absent verdict | proved, and tested at 383 positions | `protocol_absent` |
| Bytes survive the bit encoding | proved | `toBytes_ofBytes` |
| The checks in `Reference` imply `Holds` | proved | `Reference.holds` |
| No `sorry` and no axioms beyond `propext`, `Quot.sound` and `Classical.choice` | checked: 97 theorems in 5 modules | `argument.sh` |
| Honest fixture and fresh session accepted, and the record matches | tested | `honest` |
| Every change in the results table gives its verdict | tested | Parts `replies` to `circuits` |
| The map's ports, bit order and gate semantics agree with what Flock commits | tested on one witness | `witness` |
| `Holds` on that witness for the 16 claimed instances | tested | `witness` |
| The coins at positions 1, 3 and 6 to 380 are fresh in a live run | conditional on the provider | |
| Flock acceptance ⇒ `Holds` for `table`'s statement, up to an error (knowledge soundness) | open | |
| `table` agrees with the constraints `Stmt` builds (Δ, regions, claims) for every statement it accepts | open | |

## Smallest remaining blocker

There is no theorem connecting `Flock.verify … = .ok ()` to `CircuitStatement.Holds` for `table`'s statement.

The next lemma is deterministic and states that the map reads what Flock checks: whenever `table st = .ok t` and
`t.ports = .ok l`, for every `i`, `(l.get i).2 = bitsOf 1024 (st.pub.digest h p 3)`, and the gates of port `p` are the
columns of `st`'s region `digest p` for instance `h`. Knowledge soundness of the zerocheck, lincheck and Ligerito
opening for those regions then follows, with its error.
