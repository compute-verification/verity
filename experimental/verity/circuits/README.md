# Circuit descriptions

A [circuit](Description.lean) lists gates in dependency order. Each gate receives an input or applies an operation to earlier wires. The operation family fixes the gates and their arities. The evaluator gives them meaning. A trace assigns a value to each wire. [Evaluation](Evaluation.lean) proves that the inputs determine the correct trace for a given evaluator.

## Executing and unrolling a program

For a [program](Program.lean) with single-output operations, use `p.execute eval x` to obtain the circuit and trace. The initial wires carry `x`. A final optional list supplies any additional values requested along the path. Execution consumes that list exactly. For interactive replay, `executeEvents` checks the channel of each delivery and can stop at a prefix.

Use `Bool` for a bit program or `Bool ⊕ α` for flags and data of type `α`. A branch requires a flag. For example, a kernel can produce a token and a separate gate can test for the end of a sequence. Testing the token directly fails. A custom value type implements `BooleanValue` by identifying its two flags. See the [vector and token examples](../../security/Proofs/Examples/Scan.lean).

Use `p.unroll a` to recover the circuit and a partial trace without supplying an evaluator or inputs. Supply one bit per reached test. Repeated tests of one wire must agree. The partial trace assigns only the tested flags. A branch-free program needs no advice and leaves every wire unassigned.

Both traversals use `runWith`. [Lean proves](../../security/Proofs/Unroll.lean) that reading the advice from an execution recovers the exact circuit, including calls, tests and outputs. Conversely, every agreeing trace satisfying the gate equations on the given inputs is an execution. A successful unrolling alone need not have such a completion.

## Looking up a call

The [static index](Index.lean), execution and unrolling
share [`Call Tag Wire`](Description.lean). Each call has a tag, a path, a gate
interval `[start, stop)` and two ordered [families](../Family.lean) of wires.
A call that only permutes wires has an empty interval and can still have
billions of outputs.

On a branch-free NAND program, `p.inspect` returns the index and
`p.calls "matmul"` selects the matching calls. Both return an error for a
branch. An empty family means indexing succeeded and found no matches.
The [proofs](../../security/Proofs/Index.lean) compare the index with direct
evaluation and gate recording.

The index uses names and symbolic wires. Its gate numbers start at the first
operation. In a realized circuit, `recordAnnotations` uses numeric tags and
the gate table includes inputs. Compare calls in the same numbering.
`Call.reindex` maps gate positions and source wires separately so a forwarded
input can refer to a wire outside the call.

| Query | Result |
| --- | --- |
| `call.inputs.count` | Number of declared input positions, including unused ones |
| `call.outputs.get? j` | Source wire of output `j`, or `none` past the end |
| `call.outputs.toList` | All output wires in order, including repetitions |

Recording a family stores its length and the function that selects a wire.
A lookup follows the routing for that position. Long chains of routing can
still be expensive. See the [routing tests](../../security/Proofs/Examples/Scan.lean)
for forwarding, aliases and a 256 × 80 × 131072 interface.

Full equality can visit every position. Use indexed lookups for wide calls.

## Saving a program

[Program files](Serialization.lean) describe a graph before the inputs, branch decisions or evaluator are known. The caller fixes a `File.Basis Op` with a numeric ID and a lookup from arity and code to an operation. Use a new ID if the operation meanings, arities or annotation convention change.

```lean
open Verity.Program

def save {Op : Nat → Type} (basis : File.Basis Op) (defs : List File.Def) :
    Option ByteArray :=
  match File.build basis defs with
  | some p => some (serialize p)
  | none => none
```

`deserialize basis bytes` returns the checked file or `none`. Lean proves `deserialize basis (serialize p) = some p`. This recovers every definition, including shared references, wire order and annotations. The input to the writer is a numbered description. The format has no way to recover source code from arbitrary Lean functions.

Use `p.root.graph` for the linked graph. Use `p.program ports` to record calls and emit selected results in order. Pass `List.finRange p.root.outputs` for all results on a small interface or `[]` to inspect calls alone. Run `execute` or `unroll` on that same program. Fix the result selection too if it is part of a registered claim.

### Binary format, version 1

Write the version, basis ID, definition count and definitions in order. All numbers use [Program.number](ProgramCode.lean). Encode zero as a single zero bit. For a positive integer, subtract one, write a one bit and the low bit of the difference, then encode the difference divided by two, rounding down. Fill each byte from its least significant bit. Zero-fill the last byte. A complete extra byte is invalid.

Definitions are numbered from zero. References must point backwards. The last definition is the root. Each row starts with its numeric tag, followed by these fields in order.

| Tag | Form and fields | Meaning |
| --- | --- | --- |
| 0 | `prim arity code` | One operation with one result. |
| 1 | `ret inputs wires` | Select result wires from the given input width. |
| 2 | `let body args rest` | Feed the selected inputs to body. Rest receives the original inputs followed by the results. |
| 3 | `branch test yes no` | Test the indicated input. Both arms have identical input and output widths. |
| 4 | `scan count carry step` | The first carry ports of the step are state on both sides. Remaining ports are grouped by iteration, in order. |
| 5 | `annotate tag body` | Attach a numeric annotation to a definition. |

Each wire list (`wires` or `args`) starts with its slice count. Each slice contains `first, count, stride` and selects source $\mathit{first} + j \cdot \mathit{stride}$ for $0 \le j < \mathit{count}$. Counts inside slices must be positive. Stride zero broadcasts. The reader checks both endpoints without expanding the slice.

The [compatibility tests](../../security/Proofs/Examples/Serialization.lean) pin the bytes of a one-wire identity and a three-step scan. With basis ID 17 the identity `[.ret 1 [⟨0,1,1⟩]]` is `e9 92 24 12` in hex. A separate 33-byte example rotates 256 groups of 80 × 131072 wires. The file describes the wiring only. Execution costs and the values on those wires are separate.

## Saving a circuit

[`d.encode code`](Codec.lean) keeps the original JSON formats. Versions 1–3
write every gate and wire reference explicitly. For large interfaces,
use `d.encode code (some packing)`. A `Compact d` supplies the number of
leading inputs and proofs that the chosen blocks represent the original
wire families. The writer never has to infer a pattern from a Lean function.

Version 4 stores `[4, inputCount, remainingGates, outputs, parts, tests, calls]`.
Gate sources, outputs and call bindings can use an explicit list or
`[width, starts]`. Each start contributes `width` consecutive wires in order.
Starts may repeat. The reader checks positive widths and every block end
against the scope at that point. It never runs an address program from JSON.
Tests, parts and the remaining gate records stay explicit.

In the [cache rotation](../../security/Proofs/Examples/Wiring.lean), a
93-bit [address program](Wiring.lean) selects the next request. The writer
uses one block per request, each covering 80 × 131072 slots. The resulting
2,792-byte file describes one named call over 2,684,354,560 inputs. It
contains neither the input values nor the address program itself.

## Bit programs

[Closed descriptions](ProgramCode.lean) encode NANDs, input and output ports, conditionals and scans. They fix the two initial constants. `F.execute x` and `F.unroll a` specialize the program operations above. A unit charge per NAND, test and output bit applies to this Boolean model. A word or kernel operation needs its own cost or a lowering to Boolean gates.

## What a proof exposes

[Append](Growth.lean) grows a circuit and keeps all earlier outputs. [Compose](Composition.lean) uses the same wiring and exposes only the second circuit’s outputs. Either can use the same gate several times. The first inputs of the second circuit are wired directly to the chosen gates of the first. Its other inputs remain available, for example for private randomness.

For a circuit and a requested output vector, `Satisfiable` asks whether any input produces that vector. `compose_iff` proves that a composed circuit is satisfiable exactly when both circuits have evaluations agreeing on every shared wire and the second produces the requested vector. The construction must fix the wiring and requested outputs. Privacy of the proof transcript is a separate property.

## Reached annotations

An annotation records a call even when its body only forwards wires. The circuit lists calls in entry order. Each carries a numeric tag, a path, a half-open gate range and ordered input and output bindings. Repeated inputs, unused arguments and forwarded results survive. Recording a boundary adds no gate, test or output bit.

For a typed graph, `Program.recordAnnotations tag p` uses the interface order of each annotation. Choose stable tag codes. The [matrix example](../../evidence/Foundations.lean) compares paths and bindings with the static index across nested scans. For a binary description, `.annotate tag body args k` runs the referenced definition with those arguments and appends its results to the scope of `k`. The branch and scan [examples](../../security/Proofs/Examples/Scan.lean) check repeated names, aliases, empty ranges and the zero-iteration case.

Calls describe the executed program. Proofs can select a different set of gates through the parts tree.

## How a path gets its meaning

A circuit description gives each gate its operation and ordered sources. Its optional `parts` tree groups selected operations and outputs. A [query](Query.lean) chooses a child at each level and must end at a leaf. Core checks the selection and derives its external inputs from the wires, retaining every repeated read. The author supplies no input list or custom lookup procedure.

Map and scan use [one layout](Repeat.lean). With $u$ primary inputs, operation $j$ has path `[j]` and result gate $u+j$. A query returns its operands in port order and that result, even if the enclosing circuit never returns it.

[Appending](Growth.lean) puts the earlier circuit under `[0]` and the later one under `[1]`. For instance, in [Projection](../../evidence/Examples/Projection.lean), `[1,0]` and `[1,1]` are distinct products whose right inputs refer to the same gates. Changing a sampling partition leaves those references alone.

## How SPOT selects a block

A [partition](Partition.lean) assigns a gate to a stage-one block and a stage-two block within it. A gate outside the assessed portion has no assignment. The union of a parent's children gives the parent. Each gate has at most one assignment, so the children are disjoint. Coverage of the intended work is a separate claim.

For consecutive groups of $w$ operations, child $k$ of parent $b$ is exactly operation $bw+k$ by [`Repeat.grouped_child`](Repeat.lean). [`Names.operation`](../../security/Proofs/Protocols/SPOTSoundness.lean) proves that a statement naming this path and the intended commitments exposes every required input and output. The [test](../../evidence/Examples/Rounds/Batch.lean) queries the last operation of a two-million-operation scan directly. A general partition may need a separate index for efficient lookup.

## Moving a declaration between languages

[CircuitCodec](Codec.lean) writes a description directly as compact UTF-8 JSON with no whitespace. Circuits without calls use `[1,gates,outputs,parts]` when there are no tests. With tests they use `[2,gates,outputs,parts,tests]`, where `tests` is a nonempty list of wire indices in test order. Positions start at zero. An input gate is `null`. An operation is `[code,sources]`, with each source strictly earlier than the gate. The construction fixes the numeric codes and valid arities. Renaming Lean declarations leaves the encoding unchanged.

Circuits with calls use `[3,gates,outputs,parts,tests,calls]`. Each entry is `[tag,path,start,stop,inputs,outputs]`. The decoder checks ranges and wire addresses. Establish correspondence with the source by unrolling the program. An arbitrary declaration can supply its own labels.

The parts tree uses `null` for an empty position, `[operations,outputs]` for a leaf and `[children]` for a group. Each list contains gate IDs. The decoder checks addresses and canonical bytes. The protocol must still check which operations and wires those addresses name.

All three encodings expand every gate and leaf. Descriptions without calls retain their original bytes. Adding annotations changes the declaration and its commitment.

The [simulated vLLM example](../../evidence/vllm/epoch.py) exports four steps of the toy attention computation. The operation codes are 1 for a rotation table read, 2 for a cache copy and 3 for the toy attention sum. The latter takes a query and one or two cache words and adds the query to the first cache word modulo 65536. Each root call retains its node position. Lean [derives the replay requests](../../evidence/vllm/Run.lean) from this declaration before reading values. The example covers the declared slice only. It supplies no evidence about unrelated kernels or the origin of the input table.

## A shared example with Training

From the directory containing `check.sh`, run this with Python 3.10+ and its standard library.

    python3 evidence/check-weights.py < evidence/weights.json

To regenerate this file and compare it with the checked-in example, run `TRAINING_PAGE=1 bash check.sh` with Lean 4.34.0, Node.js and Python.

## What the two sides must agree on

The [circuit](../../security/Proofs/Examples/WeightCircuit.lean) uses one bit per gate. Wires refer to earlier gates by zero-based index. A multiply-accumulate (MAC) here uses AND (code 1) for multiplication and XOR (code 2) for addition over GF(2). There are three input bits, five computed gates and four gates implementing MACs.

| Gate | Value | Role |
|---|---|---|
| 0, 1, 2 | θ, x, a | Starting weight and two raw inputs |
| 3 | θ XOR x | Updated weight |
| 4, 5 | θ AND x, then XOR a | First MAC uses weight 0 |
| 6, 7 | gate 3 AND a, then XOR gate 5 | Second MAC uses weight 3 |

Choose the cheapest whole MACs reaching the specified share of MAC gates. One decoder must recover their weight bits on all eight input triples. It can read θ, x, a and constants freely. Any extra bits may depend on the input. Reusing a recovered bit is free.

| Decoder gates | Half the MAC gates | All MAC gates |
|---|---|---|
| 0 | 0 extra bits | 1 extra bit |
| 1 | 0 extra bits | 0 extra bits |

At zero gates a decoder can only copy a wire. Choosing the first MAC alone hides the update. At full coverage the extra bit can supply the updated weight. One XOR removes the need for advice. The Python checker enumerates the attainable truth tables in this example. It also checks every gate value against Lean.

## Bring one real candidate across

1. Pin a task, initial information, data family, success criterion and Boolean gate costing convention. Record how the computation treats randomness. Give a circuit or expansion recipe for the smallest candidate with a frozen and an updated operand.
2. Identify the operations in each MAC, the bit positions of each operand and repeated uses. Include non-MAC work in the total. Record shared operations once. Keep left, right and accumulator positions available even if the first measurement uses only weights. Establish a consistent rule for assigning the weight role.
3. Compare outputs, gate counts, weight reuse and a proposed joint reconstruction with Core. A successful decoder gives an upper bound on required advice. Failure to find one gives no lower bound. Distinguish measured costs, estimates and exact checks.
4. Keep large runs compact. [Repeat](Repeat.lean) shows map and scan. [Growth](Growth.lean) handles wiring into earlier computation. Expand only small cases to check agreement. The JSON here is a single example of expanded gates. It does not prescribe a storage format for large circuits.
