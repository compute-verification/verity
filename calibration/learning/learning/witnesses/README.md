# What do all three MAC operands cost?

[Training calibration](../../README.md) · [Cost conjecture](../../../../experimental/security/README.md#what-counts-as-training) · [Lean packing argument](../../../../experimental/security/Proofs/Training/README.md)

The [lower bound](#why-the-naive-bound-is-large) assumes joint prices for
incoming words. The [constructive cover](#cover-all-three-projection-operands)
and [state replay](#replay-from-a-small-forward-state) test those assumptions.
The two directions can meet only under the same arithmetic, free inputs and
block constraints.

## Why the naive bound is large

A classical multiply-accumulate (MAC) updates a running sum
$S_{ij,t+1}=S_{ij,t}+A_{it}W_{tj}$. A weight can serve many tokens. Each of
those tokens also needs an activation and a running sum. How much work can a
block do when all three compete for the same input budget?

| Operand | Where a block can reuse it | Naive price per distinct incoming word |
|---|---|---:|
| Updated weight $W_{tj}$ | Across token rows $i$ | 16 bits (BF16) |
| Activation $A_{it}$ | Across output columns $j$ | 16 bits (BF16) |
| Accumulator $S_{ij,t}$ | Within one dot product, by continuing its chain | 32 bits (FP32) |

The assumed rates $(\beta_w,\beta_a,\beta_s)=(16,16,32)$ are in
bits per word. After accounting for free inputs, the block needs the sum of
these prices even with joint compression. This example assumes every indexed
weight and activation is chargeable once per block. Initial zeros are free.
Charge a partial sum only when it enters from outside. A block may recompute
a prefix from zero using its own operands and gates. Assume fixed dot order
and whole MACs. A block may expose any number of intermediate results.

The illustrative reference policy charges $c=5.367\times10^{14}$ gates per
block and allows $k=65{,}536$ extra input bits. At 12,615 Boolean gates per
reference fused multiply-add, that capacity ordinarily fits **42.5 billion
MACs**. Now consider a block continuing existing dots. Write $w,a,s$ for its
three incoming word counts and $M$ for its MAC count. The three index
projections of a MAC set give the Loomis–Whitney inequality. Together,

$$
16w+16a+32s\le k,\qquad M^2\le was
\quad\Longrightarrow\quad
M\le\sqrt{\frac{k^3}{27\cdot16\cdot16\cdot32}}\approx35{,}673.
$$

A block starting many dots at zero can exceed this count. Across the whole
multiplication each dot needs only one free start. For dot length 8,192,
accounting for that exception gives **at least 1,188,250×** for the matrix work.

| Assumed share of each word price still required | Matrix capacity ratio, lower bound |
|---:|---:|
| 100% | 1,188,250× |
| 50% | 419,470× |
| 25% | 147,985× |
| 10% | 37,277× |
| 1% | 1,148× |

These are sensitivity calculations with all three prices scaled together.
If the argument applies to one third of ordinary training gates, that part
alone would require about **396,000×** the ordinary total at full prices,
provided those charges remain valid when work shares blocks. The fraction
is illustrative. No GPU timing or end-to-end slowdown follows from this table.

<details>
<summary>Derivation including free starts and reproducible arithmetic</summary>

Assign each required MAC once. For each dot, assign the longest prefix
computed from zero in any one block to a block computing it. Assign remaining
MACs to blocks computing them. Any other block assigned work on this dot
must have needed an incoming sum to reach beyond that prefix.

Let $z$ count dots whose free starts are assigned to a block. The number of
distinct dots among its assigned MACs is at most $s+z$. Thus

$$
M\le\sqrt{wa(s+z)}\le(2048-s)\sqrt{s+z}\le35{,}673.28+30z.
$$

To check the last inequality, put $x=\sqrt{s+z}$. Subtract $30z$ from the bound.

* If $x\le30$, then $(2048-x^2)x+(x-30)z\le(2048-x^2)x$.
  The right side has maximum $2(2048/3)^{3/2}<35{,}673.28$.
* If $x\ge30$, use $z\le x^2$. The same expression is at most
  $2048x-30x^2\le2048^2/120<35{,}673.28$.

For $Q$ required MACs of dot length $d$, the sum of $z$ over all blocks is
at most $Q/d$. At a common price multiplier $r>0$, apply the inequality to
$rw,ra,rs,rz$ and divide by $r^{3/2}$. Sum over $n$ blocks and compare
charged capacity $nc$ to ordinary cost $fQ$, where $f=12{,}615$ gates per MAC.

$$
\rho=\frac{nc}{fQ}\ge
\frac{c\,r^{3/2}}{35{,}673.28\,f}
\left(1-\frac{30}{d\sqrt{r}}\right).
$$

Round down after division to reproduce the table.

~~~python
from math import floor, sqrt

c, d, fma = 536_700_000_000_000, 8192, 12_615
for r in (1, 0.5, 0.25, 0.1, 0.01):
    bound = c * r**1.5 / (fma * 35_673.28) * (1 - 30 / (d * sqrt(r)))
    print(f"{r:.0%}  {floor(bound):,}×")
~~~

**Capacity versus occupied gates.** With a flat input allowance per block,
this prices full blocks even when partly empty. To charge actual occupied
gates $g\le c$ instead, it suffices to limit imports to $kg/c$ per block.
Then the constant term scales by $(g/c)^{3/2}\le g/c$ and the coefficient of
$z$ can only decrease. Without either constraint the conversion is unjustified.

</details>

### How to interpret the rates

The calculation prices incoming words. The
[Lean joint rate](../../../../experimental/security/Definitions/Models/Training.lean) prices
distinct source bits. Translating between them requires a packing argument.
A rate per internal Boolean gate is yet another hypothesis. The reference
curves estimate task difficulty only. The [joint hardness conjecture](../../../../experimental/security/Proofs/Training/Conjecture.md)
requires its own evidence for the rate and the amount of work it covers.

The [first-sum witness](#cover-all-three-projection-operands) illustrates
why full pricing is a useful stress test. A block can reconstruct a particular
32-bit running sum using only 25 bits and 17 gates. For an end-to-end bound
we must also handle split MACs, shared work and any operations left uncovered.

### Unrestricted gates

The [training conjecture](../../../../experimental/security/README.md#the-all-operand-conjecture)
imposes no block structure. In the matrix calculation above, an outside gate
can read **any intermediate bit** of a block. No step counts block outputs.
If the result of that gate enters a block, it counts against the receiving
block's input budget unless it is already a free input. A wire can be free
while its source still counts as one imported bit.

An argument based on **exports** would need extra care. If every gate
belongs to one of $n$ blocks, every source read across blocks appears among
at most $nk$ imports. An outside gate reading two internal bits need not
consume any of those imports. With $u$ outside gates of fan-in at most $f$,
the corresponding upper bound on distinct sources crossing between parts is
$nk+fu$, treating the outside gates as one part.

For the **matrix calculation**, let $Q$ be the total MAC count and let
$Q_{\mathrm{in}}$ count only the required whole MACs assigned to priced
blocks under the same word prices and dot order. Summing the per-block
inequality still gives

$$
Q_{\mathrm{in}}\le 35{,}673.28\,n+30Q/d.
$$

There are at most $Q/d$ free dot starts in the entire product. The quoted
capacity ratio uses $Q_{\mathrm{in}}=Q$. If outside gates implement part
of the product or a MAC straddles the boundary, justify the remaining
count before applying the bound.

For the **joint hardness conjecture**, count actual gates. Suppose

* the conjecture covers at least $G$ gates and there are $u$ unrestricted gates,
* the remaining $N$ gates lie in blocks of at most $c$ gates, each importing
  at most $\alpha$ nonfree source bits per occupied gate, and
* apart from $L$ exceptions, each block's covered work is at most $r$ times
  the number of distinct source bits of selected hard words visible there in
  full. Count a source again in each block where it is used.

Write $V$ for the sum of these bit counts. Joint hardness at rate $\beta$
applied separately to each block gives $\beta V\le\alpha N$. Counting covered
gates gives $G\le u+L+rV$. Hence

$$
\beta(G-u-L)\le r\alpha N.
$$

This extension needs the stated packing and import hypotheses on the **actual**
circuit. If $u\ge G$, the inequality forces no work inside blocks. A restriction
on the declared circuit alone cannot exclude this case.

## Cover all three projection operands

~~~sh
verity calibrate learning projection-cover catalog > covers.jsonl
~~~

Run this on a [saved build](../../PROTOCOL.md#prepare-a-continuation-without-data). The [search](blocks.py)
checks the reference dot wiring, then covers every forward projection FMA
with independent decoders. Defaults use the reference policy above. Set
`--c` and `--k` to change the per-block gate and advice limits. This gives
a constructive **upper bound** on the required number of blocks. It covers
the MACs only. Output rounding, nonmatrix operations, attention products,
backward work and optimizer updates remain outside this cover.

Each profile lists consecutive dot segments as
`[length, token rows, output columns, incoming bits per sum]`. Repeat its
rectangular tile across the matrix, clipping the final row and column tiles.
A tile gets its two BF16 panels and one entering FP32 state per dot. Initial
checkpoint weights and starting zeros are free. Charge every other weight
and activation again in each block that uses it. The search minimizes the
count over regular grids and depth splits, allowing a new grid at each split.
It makes no claim about arbitrary partitions or alternative decoders.

* `blocks` counts this cover. `all_paid_blocks` reruns it charging even
  checkpoint weights. `literal_blocks` keeps initial weights free and uses
  32 bits for every incoming partial sum. A null comparison means no grid
  in that class fit the budgets.
* The first partial sum admits a **25-bit witness**. A product of two BF16
  significands has at most 16 significant bits. Normal FP32 results have
  eight trailing zero bits. Subnormals have a zero exponent. Keep the sign,
  high 15 fraction bits, a selector and eight bits for either the exponent
  or the low fraction. Sixteen AND gates and one inversion restore the word.
  This also handles zero, infinity and the reference FMA's canonical NaN.
  Subsequent sums can need both fields. This exception to full pricing matters
  only for a cut immediately after the first MAC.

For a scale check, use the same full-price assumptions as the lower bound
and a 4096 × 8192 by 8192 × 8192 multiplication. Start with 56 terms on
36 × 37 tiles, continue with 165 segments of 49 terms on 25 × 29 tiles,
then finish with 51 terms on 24 × 29 tiles. This costs 7,731,681 blocks,
or **1,196,681.10×** ordinary FMA work. The [exact arithmetic and tile check](../../../../tests/calibration/learning/test_blocks.py)
places this upper bound within 0.71% of the lower bound. The interval concerns the stated matrix
and assumptions. It says nothing about how much work a learner must do
with fully priced operands.

## Replay from a small forward state

`scale-norm-4bit` keeps projection matrices fixed during continuation.
It updates 13 LayerNorms and the input gains of 12 frozen linear maps.
Each scalar offset is a signed four-bit integer divided by 64 in the forward
pass. AdamW updates full-precision latent offsets with straight-through
gradients. Fold the gains into the predictor once for evaluation.

At width 256, the state has $13(2\cdot256)+6(256+1024)=14{,}336$ entries.
The [decoder](replay.py) packs them in **57,344 bits**
per forward pass. At any single update, give it the starting checkpoint,
this payload and the batch from the free training text. It can rerun any
whole sequence and recover the projection operands, including intermediate
sums under fixed arithmetic. Each independent replay pays for the payload
and the computation again. This needs finite offsets, per-sequence execution
and the same arithmetic. It covers neither optimizer history nor the
latent state needed to resume training. Count all arithmetic before claiming
that a replay fits a policy block.
