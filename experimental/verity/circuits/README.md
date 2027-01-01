# Circuits and programs

A [circuit](Description.lean) lists its gates in dependency order. An input gate has no predecessors. Each computation gate specifies a function and an ordered tuple of earlier gates. A trace assigns one value to each gate. [Evaluation](Evaluation.lean) proves that the inputs determine a unique correct trace.

A [subcircuit](Subcircuit.lean) keeps the original gate names. Its computation gates inherit their equations. The minimal subcircuit on a set of computation gates takes their external predecessors as inputs. It exposes every result required outside the set or returned by the circuit. Agreement on those inputs forces agreement inside whenever both traces satisfy the local equations.

A [partition](Partition.lean) specifies which gates belong together. On a decision tree a gate is introduced at one decision prefix. `Partition.consistent_iff` characterizes when partitions of individual paths extend to the tree. The theorem requires agreement on every shared prefix and gives the finest extension. A part has no intrinsic name. Use `Partition.byKey` when particular block names are useful.

[Determination](../math/Determination.lean) connects these definitions. `Determines f g` means that whenever two cases agree on `f`, they also agree on `g`. Equivalently, `g` factors uniquely through the image of `f`. The theorem `Subcircuit.determines` applies this to the input and output values of a subcircuit. For disjoint blocks, `common_completion` gives one trace satisfying every locally correct block with the specified boundary values.

## Writing a circuit program

Use [`Verity.Circuit.Program Op I O`](Structured.lean) for a finite dataflow graph with input shape $I$ and output shape $O$. An axis names a range of positions. A sum separates two bundles. A product gives coordinates within an array, with the right coordinate varying fastest. Shape equality matters even when two interfaces have the same width.

Use `BoolGate` for Boolean circuits and `BoolGate.eval` to run them. Each computation gate costs one, including each constant. Each reached test costs one. Inputs, wiring and returning results are free. To share a result, bind it once and reuse its wires.

| Gate | Inputs | Family 1 code |
| --- | --- | --- |
| `const false` | 0 | 0 |
| `const true` | 0 | 1 |
| `not` | 1 | 2 |
| `and` | 2 | 3 |
| `xor` | 2 | 4 |

```lean
import verity.circuits.Notation
import verity.circuits.Serialization
import verity.circuits.Traversal

open Verity.Circuit
open scoped Verity.Circuit.Program

abbrev Bit := Shape.axis 1

def invert : Program BoolGate Bit Bit :=
  .annotate 7 (.prim .not)

def twice := invert ≫ invert

def share : Program BoolGate Bit (.sum Bit Bit) :=
  program x do
    let y ← invert x
    return (y, y)

example : Program.deserialize twice.serialize = some twice :=
  Program.deserialize_serialize twice
```

`twice` stores one definition of the annotated inverter and calls it twice. `share` calls it once and returns the same wire twice. [Definition sharing](Definitions.lean) checks the entire row, including tags and child references. A shared name alone says nothing about equality.

[Named wiring](../Named.lean) uses the same tuple syntax in inputs, call arguments, bindings and returns. `(a, b, c)` groups to the right. `((a, b), c)` keeps the first pair together. Grouping selects wires directly and introduces no call.

Use [`Program.run_call`](Combinators.lean) once per call in a value proof. It matches an annotated call to its underlying value equation. The [projection laws](../../security/Proofs/Structured.lean) still use placement to determine which deliveries occur.

Named wiring selects [slices](Shape.lean) of bundles. Use `Wiring.reshape I O h` to change coordinates given equal widths. The flat wire number stays fixed (`index_reshape`). Use `Wiring.transpose A B` to swap product coordinates. Its output at $(j,i)$ reads the input at $(i,j)$ (`get_transpose`). Each uses at most one slice and introduces no gate. Compose these as ordinary returns.

To route whole records, use [`Program.bundles w k`](Combinators.lean). For a flag and a 32-bit word take `k := (Shape.axis 1).sum (.axis 32)`. At output `(j,b)`, `run_bundles` selects input `(w.get j,b)`. This uses only fixed wiring. Selection by a live value, including a public challenge, belongs in the program as a test or gates.

The explicit fallback `Wiring.ofFn` enumerates the output positions. Use `Wiring.update i` to replace one position with a new wire in at most three slices. Use `Wiring.rotate` for an outer rotation of an array, which needs at most two slices. The theorem `get_rotate` identifies the source at every coordinate.

| Operation | Guarantee |
| --- | --- |
| `p ≫ q` | `graph_seq` gives ordinary composition on the underlying graphs. |
| `p.expand rule` | `run_expand` reduces value correctness to each gate replacement. Substitution traverses stored definitions. Work and communication require separate arguments. |
| `p.project? location src dst` | `location` selects placement tags. On success, `project_correct` gives the ordered deliveries and local outputs of each endpoint. |
| `p.execute eval ports x` | Return the realized circuit and trace with the selected outputs in order. |
| `p.unroll ports decisions` | Recover the circuit, including the gate tested at each decision, in order. |
| `p.serialize` | `deserialize_serialize` recovers the entire program at the expected operation family and shapes. |

## Sharing inputs across iterations

Choose [`scanWith`](Combinators.lean) when a loop reads a fixed input and updates state. For example, a step takes `(weights, state, token)` and returns `(next, output)`. The whole scan takes `(weights, initial, tokens)` and returns `(last, outputs)`. The wrapper threads the original weight wires through an ordinary scan. The step has no output through which it can replace them.

`run_scanWith` proves the value equation for every length, including zero. Delivery counts and runtime memory use require separate arguments. Use `mapWith` when there is no changing state.

[Projection laws](../../security/Proofs/Structured.lean) let you check one step at a time. `Projectable.scan` and `Projectable.mapWith` lift a projectable step to any batch size. For `mapWith`, prove the route of each item with the shared inputs at their original locations. `route_mapWith` concatenates these delivery lists in array order. An empty array contributes no deliveries. A step that sends a shared input still sends it once per item.

## Executing and unrolling a program

The [traversal](Traversal.lean) records a call only when reached. Its results agree with first recording all boundaries on the graph and then using the [reference evaluator](Program.lean). Select `[0]` for the output of `twice` or `[]` to record calls alone. Each wiring captures its input and output numberings once when building the graph. Execution and unrolling return the state after each instruction. They collect outputs and tests in one backward pass and replay call boundaries in order. The theorems `execute_eq` and `unroll_eq` compare the complete results with the reference evaluator.

For a small interface of shape $O$, `List.ofFn O.order.name` selects every position. The output selection is external to the saved program. Use `d.computedGates.length` for the number of computation gates or `index.gates.count` for a static program before execution. `d.unitWork` adds one per reached test. Repeating a test costs another unit. Returning a result twice is free.

Use `p.traverse` for a custom traversal, such as recovering test outcomes from compressed advice. The theorem `traverse_eq` equates it to traversing the closed program. The evaluator caches selected bundles up to 65,536 positions and looks up wider ones on demand. This threshold has no effect on the result.

Use `Bool` for bits or `Bool ⊕ α` for flags and other data. A branch requires a flag. Testing a token directly fails. A custom value type supplies `BooleanValue` to identify its flags.

[Unrolling](../../security/Proofs/Structured.lean) consumes exactly one bit per reached test and evaluates no gates. By `unroll_leaf`, a complete decision sequence has no proper extension that also reaches a leaf. Missing or trailing decisions fail. Both branches remain inspectable even when one is impossible. For example, two tests of the same gate admit the path `[true, false]`. No trace justifies both decisions. [`verify_iff`](../../security/Proofs/Structured.lean) checks the input, every gate equation and all decisions on the specified path. Use `Unroll.assign` to turn consistent decisions into a partial trace when one is needed.

For interactive replay, the underlying evaluator also supports external input streams. `executeEvents` checks the channel of each delivery and can stop at a prefix. See the [vector and token examples](../../security/Proofs/Examples/Scan.lean).

## Structural queries

For a circuit `d`, read `d.gate` for the gate and its ordered sources, `d.output` for the source of each returned result and `d.tests` for the successive decision gates. These lookups apply to the same [circuit](Description.lean) after either execution or unrolling.

Gate numbers are local to a path. To compare paths, use `p.gateNames ports decisions`. It returns the same circuit as `unroll` together with a map from each gate to its decision prefix at creation and its local index. Inputs have the empty prefix. Distinct arms can use the same index for different gates. For a partition given by a key on those names, use `Partition.byKey (key ∘ name)` on the returned circuit.

Given a decidable partition of the realized gates, [`d.part π g`](Query.lean) returns the minimal subcircuit for the part containing `g`. Its `gates.length` counts computation gates and its boundary lists each gate once. Use `d.query path` for an explicitly selected operation list. It preserves repeated operand uses and returns only the requested outputs. `query_inputs` identifies the set of those input gates with the minimal input boundary.

## Looking up a call

The [static index](Index.lean), execution and unrolling
share [`Call Tag Wire`](Description.lean). Each call has a tag, a path, a gate
interval `[start, stop)` and two ordered [families](../Family.lean) of wires.
A call that only permutes wires has an empty interval and can still have
billions of outputs.

To look up a call before execution, use `p.calls 7` to select calls with tag 7.
For repeated queries over gates, calls and outputs, build the index once
with `p.buildIndex`. Both work on branch-free programs over any operation family. Each indexed gate retains its operation and ordered operands. For example,
the [read batch](../../constructions/examples/ReadCircuit.lean) looks up the
millionth read without running the previous reads.

[Scan lookup](Jump.lean) resolves a repeated rotation of the full state with one modular offset when the body returns the corresponding slices directly, including through annotations. For other state maps that forward every state wire from the previous state, the index caches powers of two for scans longer than 32 steps with at most 4,096 state wires. Other cases follow the original dependencies. `indexScan_eq` proves the same index in all cases.

Indexing is optional. Execution, unrolling and serialization work independently.
A branch yields `.error .branch`. Use the calls recorded by `execute` or
`unroll` for a particular path. An empty family means a successful query
found no matches. `buildIndex_eq` gives the same index as the underlying graph.
The [proofs](../../security/Proofs/Index.lean) compare the index with direct
evaluation and gate recording.

The index uses the program’s tags and symbolic wires. Its gate numbers start at the first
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

[`serialize`](Serialization.lean) takes a program. `Program.deserialize bytes` returns a program of the expected type or `none`. The theorem `deserialize_serialize` recovers the program itself, so all queries and executions agree after a round trip. The size in bits is `8 * p.serialize.size`, including final padding. The reader validates every definition, including unused ones. Each operation family provides one `GateCodec` with an identifier, a numeric code at each arity and a proof that decoding recovers the operation. Boolean circuits use family 1 with the codes above. The separate NAND complexity model uses family 0 and code 0 at arity 2. The evaluator is supplied separately.

### Binary format, version 2

Write the version (2), operation family ID, definition count and definitions in order. All numbers use [`Program.number`](ProgramCode.lean). Zero is a single zero bit. For a positive integer, subtract one, write a one bit and the low bit of the difference, then encode the difference divided by two, rounding down. Fill each byte from its least significant bit. Zero-fill the last byte. A complete extra byte is invalid.

Shape codes use prefix order. An axis is a zero bit followed by its length as a number. A sum starts with the bits 1, 0 and a product with 1, 1. Both continue with the left and right shape codes.

Definitions are numbered from zero. Every reference points backwards. The last definition is the root. Each row starts with its numeric tag.

| Tag | Fields | Interface |
| --- | --- | --- |
| 0 | `prim arity code` | An axis of the given arity to an axis of length one. |
| 1 | `ret I O wires` | Two shapes and the source of each result. |
| 2 | `let body args rest` | For a body $A → B$, the continuation consumes $I + B$. The arguments select $A$ from $I$. |
| 3 | `branch test yes no` | Both arms have identical input and output shapes. The test indexes the input. |
| 4 | `scan count step` | A step $S + X → S + Y$ fixes the carry $S$. The two item bundles are indexed by iteration. |
| 5 | `annotate tag body` | The body determines both shapes. |

Each wire list starts with its slice count. Each slice selects one or more rows in row-major order. In row $r$ at column $j$, the source is

$$
\mathit{first} + r \cdot \mathit{rowStride} + j \cdot \mathit{stride}.
$$

| Form | Numbers | Meaning |
| --- | --- | --- |
| One run | `first, count, stride` | One row with row stride zero. |
| Repeated run | `first, 0, count, stride, rows, rowStride` | The zero in the count slot introduces the extended form. |

Both dimensions must be positive. Either stride may be zero for broadcast. Use the short form whenever `rows = 1` and `rowStride = 0`. The reader rejects an extended spelling of that same slice. It checks the last source against the input width and the sum of the slice areas against the output width without enumerating positions. An empty wiring has zero slices.

Ordinary runs keep their original encoding. Writers can adopt the extended form after upgrading their readers. For example, reading two heads together at each of $n$ positions takes one slice `0, 0, 2, n, n, 1` for $n>0$. The complete standalone NAND-family program is 22 bytes at $n=131072$.

The [checked fixtures](../../security/Proofs/Examples/Serialization.lean) pin the bytes of a one-wire identity and a three-step scan. With family ID 17 the identity is `eb 92 88 44 02` in hex. A 42-byte program rotates 256 groups of 80 × 131072 wires.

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

[Closed descriptions](ProgramCode.lean) specialize the same traversal to the NAND machine used for input complexity. That machine starts with two fixed inputs, zero and one. `History.workWithOutputs` adds one per emitted bit to ordinary work. A word or kernel operation needs its own cost or a lowering to Boolean gates.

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
