# Learning on enwik8

How does sharing weights across depth change the amount of text needed to reach
4 validation bits per byte? Compare six applications of one block (shared),
three applications of a two-block sequence (alternating), six independent blocks
with identical starting values (cloned) and six independently initialized blocks.
The primary comparison is shared minus cloned loss at fixed exposure. Record
the first observed hit at or below the target and keep misses. Compare seeds
within a device profile. Neither parameter count nor bytes seen measures gates.

~~~sh
verity calibrate learning weight-sharing --dry-run
verity calibrate learning weight-sharing --seed 7101
~~~

Supply the two pinned split files via --data or REPO_RUN_DATA. Only the first
72 million training bytes are sampled. Use the fixed development windows for
all arms. The final holdout is outside the loader. Every seed pairs the same
text and initialization across treatments and shuffles execution order.
Train from scratch using clipped AdamW, learning rate 0.001, no dropout.

| Profile | Width | Batch | Context | Updates | Validation targets |
|---|---:|---:|---:|---:|---:|
| CPU FP32 | 64 | 4 | 64 | 256 | 2048 |
| ROCm BF16 autocast | 256 | 32 | 256 | 512 | 131072 |

CPU runs create a new directory under runs/learning. Use --output to choose
a new private directory. A run appends evaluations.jsonl as each arm finishes,
including misses and errors. Traces are compressed, content-addressed PyTorch
FX graphs of one full update, with explicit state and bias correction inputs.
They share storage when only initial values differ. Each trace is compared
with eager execution at capture. These are operation graphs, not Boolean gate
counts or operand hardness certificates. ROCm without --output emits only a
compact result on stdout. Retain it together with the source revision.

The experiment in learning/experiments/weight_sharing.py owns the algorithm.
The task owns text windows and scoring. Shared contains the byte decoder and
device checks also used by the earlier continuation experiments. Keep all raw
data, captures and run records private.

Use `verity calibrate learning fixtures --list` for the small exact circuit
[fixtures](FIXTURES.md). These test the measurement tools separately.

## Compile and inspect a byte update

~~~sh
verity calibrate learning byte-update --output runs/learning/one
verity calibrate learning inspect runs/learning/one --column 97
~~~

The first command needs the same pinned development splits and CPU PyTorch.
The second needs only the saved directory. Select any next-byte class from 0
through 255. Use the checkout's Torch adapter and its numerical definitions.

The [byte predictor](learning/experiments/byte_update.py) takes the eight
little-endian bits of the current byte as features. Starting at zero, it
updates an 8 by 256 FP32 matrix by SGD with step size 0.25 on the first four
adjacent next-byte pairs. The objective is mean cross-entropy. The final
matrix product reads the updated weights on the same features so we can
inspect their use. Its count is reported separately. Feature extraction,
the post-update loss and evaluation on the first 4,096 validation pairs
are outside the circuit. This small instance checks the compiler path.
It cannot establish generalization or Transformer coverage.

[compiler.py](learning/compiler.py) passes a live, flattened FX graph and
explicit initial weight positions to derive_graph with reference training
rules. Refusals stop compilation. On this small instance the word evaluator
streams the gates and temporarily holds their values, comparing every returned
FP32 bit pattern with eager execution. The corpus saves the compressed Verity
descriptor by SHA256 and a separate evaluation row. No Boolean expansion,
training inputs or value transcript is needed for inspection.

Inspection decodes the descriptor, counts exact two-input gates from its
Boolean definitions, and follows the first example's selected logit back
through its eight MACs. Its block comprises the eight SGD subtractions,
eight scales and eight four-term gradient dots. Initial weights, training
inputs and constants are free. Each other distinct incoming wire is charged
once at its declared bit width. The result upper-bounds the joint advice
for these eight updated words at the reported block cost. It does not
certify the minimum or characterize other programs.
