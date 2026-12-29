# Two products, one digest

For public inputs `x = (a,b,d)` and a verifier challenge `c = (s,t,u)`, the prover computes two rows over F₂.

| | First column | Second column |
| --- | --- | --- |
| Useful output | ab | ad |
| Response before hashing | (a+s)(b+t) | (a+s)(d+u) |

One challenge bit shifts the shared operand. One digest covers both response bits, in order. The verifier knows the inputs and recomputes the expected digest.

## Build and import

From the repository root with Lean 4.34.0, run

```sh
cd experimental/evidence/Examples/TwoProducts
lake build
```

This builds the example and its Core dependencies. To use it from another file, run `lake env lean /path/to/YourFile.lean` from this directory. For example, the following proves the specification of the full hashed computation.

```lean
import evidence.Examples.TwoProducts

open Demo
open Verity.Example.TinyMul.Shared (products)

example {w : Nat} (H : Triple → Row → Digest w) (x c : Triple) :
    hashed H x c = (multiply x, H c (products x c)) := by
  rw [hashed_spec, target_eq]
```

The [entry point](../TwoProducts.lean) imports the construction and its theorems. The executable tests stay separate. The repository's `experimental/check.sh --proofs` also builds and audits these modules.

## Construction

[Construction.lean](Construction.lean) starts from one program. Its two output wires are named false and true.

```lean
def two : Program (Fin 3) Bool :=
  (mulRow 2).pipe (.ret fun j => if j then 1 else 0)

def multiply (x : Triple) := evaluate two (bits x)
def challenged (x c : Triple) := force two (bits x) (bits c)

variable {w : Nat} (H : Triple → Row → Digest w)

def hashed := challenged |> mapResponse H
def audit := hashed H |> digestRound

def protocol := finish (audit H)
def twice := finish ((audit H).pipe (audit H))
```

[Arithmetic.lean](Arithmetic.lean) builds a row by mapping scalar multiplication across columns. [Lower.lean](Lower.lean) replaces each operation with a graph. Each arithmetic wire carries its perturbed value and a correction. [ArithmeticProofs.lean](ArithmeticProofs.lean) proves that lowering commutes with `pipe`, that local correctness lifts through branches and loops, and that each column has the displayed response for arbitrary row width.

[Exchange.lean](Exchange.lean) gives the interaction control of challenge issuance. A round keeps the public statement and the running verdict. `finish` initializes that verdict once and returns it at the end. Only the digest crosses the reply channel. `twice` repeats the entire check with a second challenge.

## What acceptance establishes

* [Security.lean](Security.lean) proves that a single live check accepts a typed reply exactly when it equals the expected digest. [ExchangeProofs.lean](ExchangeProofs.lean) and [Opening.lean](Opening.lean) give the corresponding normalized, replay and supplied-opening statements.
* [Replay.lean](Replay.lean) proves that replay consumes the two rounds in order and accepts exactly when both replies are correct. Their digest widths may differ. The provider controls freshness and independence.
* [IdealHash.lean](IdealHash.lean) bounds guessing in a fresh ideal hash experiment with at most one query. [HashedProducts.lean](HashedProducts.lean) combines that bound with the [joint argument](TinyMulBounds.lean) for both products. The theorem `Demo.end_to_end` counts the actual single-round verifier verdicts.

Fix the public input, the other randomness and two ordered query sources. With N possible digests, either success is at most 3/4 + 1/(4N), or on at least seven of eight challenges both sources match the products and supplying those products saves at least two units of combined gate and extra input cost in reconstructing the pre-query trace. Refusals count as failures. The saving concerns that family of runs. Extending it to repeated rounds, adaptive Merkle queries or physical work requires additional arguments.

## Executable checks

[Example.lean](Example.lean) tests all 64 input and challenge pairs against live, normalized and recursively wrapped execution. For `x = (1,1,0)` and `c = (0,1,1)`, the useful output is `(1,0)`, the response is `(0,1)` and the example checksum is `1`. The test commitment and outer proof deliberately disclose replies.

A separate enumeration checks all 16 one-bit hash tables over eight challenges. The exact pair wins 128 of 128 trials. Copying the first product into both positions wins 112. [Repeated.lean](Repeated.lean) checks all 64 ordered pairs of challenges at one input, refusals, rejection in either round and a mixed-width interaction.
