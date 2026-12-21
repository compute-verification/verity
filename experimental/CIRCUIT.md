# Core and Training · a shared example

Training can keep its own search and measurement code. Before comparing results, both sides should agree on one expanded circuit, the cost of its operations and the identity of reused values. The example below has no dependency on the Verity protocols, GPU runtime or training data.

## How a path gets its meaning

A [CircuitDescription](Circuit.lean) gives each gate its operation and ordered sources. Its optional `parts` tree groups selected operations and outputs. A path chooses a child at each level and must end at a leaf. Core checks the selection and derives its external inputs from the wires, retaining every repeated read. The author supplies no input list or custom lookup procedure.

[Map and scan](Repeat.lean) give iteration `i` the path `[i]`. [Appending](Growth.lean) puts the earlier circuit under `[0]` and the later one under `[1]`. For instance, in [Projection](Examples/Projection.lean), `[1,0]` and `[1,1]` are distinct products whose right inputs refer to the same gates. Changing a sampling partition leaves those references alone.

## Moving a declaration between languages

[CircuitCodec](CircuitCodec.lean) writes a description directly as compact UTF-8 JSON with no whitespace. Version 1 is the array `[1,gates,outputs,parts]`. Positions start at zero. An input gate is `null`. An operation is `[code,sources]`, with each source strictly earlier than the gate. The construction fixes the numeric codes and valid arities. Renaming Lean declarations leaves the encoding unchanged.

The parts tree uses `null` for an empty position, `[operations,outputs]` for a leaf and `[children]` for a group. Each list of operations or outputs contains gate IDs. The decoder checks addresses and re-encodes the result to check canonical bytes. Query checks the requested leaf against its gates. The protocol still has to check that the operations and wires at those addresses are the ones its claim requires.

The [simulated vLLM example](evidence/vllm/epoch.py) exports four steps of the toy attention computation. The operation codes are 1 for a rotation table read, 2 for a cache copy and 3 for the toy attention sum. The latter takes a query and one or two cache words and adds the query to the first cache word modulo 65536. Each root call retains its node position. Lean [derives the replay requests](evidence/vllm/Run.lean) from this declaration before reading values. The example covers the declared slice only. It supplies no evidence about unrelated kernels or the origin of the input table.

## Run it

From `experimental/` with Python 3.10+ and its standard library, run

    python3 evidence/check-weights.py < evidence/weights.json

To regenerate the same file from the Lean circuit, use Lean 4.34.0 and Bash.

    set -eu
    export LEAN_PATH="$(mktemp -d)"
    mkdir "$LEAN_PATH/Examples"
    for f in Circuit CircuitCodec Repeat Growth Examples/Boolean Examples/WeightCircuit
    do
      lean -j1 -DwarningAsError=true -o "$LEAN_PATH/$f.olean" "$f.lean"
    done
    lean -j1 -DwarningAsError=true --stdin < evidence/weights.lean > "$LEAN_PATH/weights.json"
    cmp evidence/weights.json "$LEAN_PATH/weights.json"

## What the two sides must agree on

The [circuit](security/Proofs/Examples/WeightCircuit.lean) uses one bit per gate. Wires refer to earlier gates by zero-based index. A multiply-accumulate (MAC) here uses AND (code 1) for multiplication and XOR (code 2) for addition over GF(2). There are three input bits, five computed gates and four gates implementing MACs.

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
