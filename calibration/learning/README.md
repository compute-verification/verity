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
