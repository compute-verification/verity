module

public import security.Proofs.Task
public import security.Proofs.Transfer.Profile
public import security.Proofs.Transfer.Dataflow
public import security.Proofs.Transfer.Joint
public import security.Proofs.Transfer.Columns
public import security.Proofs.Transfer.Sampling
public import security.Proofs.Transfer.ReadSampling
public import security.Proofs.Transfer.Batch
public import security.Proofs.Transfer.Offsets
public import security.Proofs.Transfer.Choices
public import security.Proofs.Transfer.Rates
public import security.Proofs.Transfer.Survivors
public import security.Proofs.Transfer.Inspections
public import security.Proofs.Transfer.ShortMasks
public import security.Proofs.Transfer.Sources
public import security.Proofs.Transfer.Stages
public import security.Proofs.Transfer.Completion
public import security.Proofs.Transfer.Marginal
public import security.Proofs.Transfer.Cost
public import security.Proofs.Transfer.Imports
public import security.Proofs.Transfer.TwoBits
public import security.Proofs.Transfer.Checkpoints
public import security.Proofs.Transfer.Products
public import security.Proofs.Transfer.Layer
public import security.Proofs.Transfer.Groups
public import security.Proofs.Transfer.External
public import security.Proofs.Transfer.Varying
public import security.Proofs.Transfer.FixedInputs
public import security.Proofs.Transfer.Subsets
public import security.Proofs.Transfer.FixedOutputs
public import security.Proofs.Transfer.ProbedGroups
public import security.Proofs.Transfer.Overlap
public import security.Proofs.Transfer.LeafTests
public import security.Proofs.Transfer.LocalTests
public import security.Proofs.Transfer.AllInputs
public import security.Proofs.Transfer.ProductInputs
public import security.Proofs.Transfer.Literals
public import security.Proofs.Transfer.Tradeoff
public import security.Proofs.Transfer.Robust
public import security.Proofs.Transfer.DenseProducts
public import security.Proofs.Transfer.SmallFunctions
public import security.Proofs.Transfer.MaskedReplay
public import security.Proofs.Transfer.MaskedProjection

/-!
# Properties and transfer theorems

Import `security.Definitions.Transfer` for the properties alone. See
security/README.md for the hypotheses and budgets of each proof.

A transfer theorem uses properties of the declaration and evidence
linking it to the prover to establish a property of the actual computation.

* `Matches.project` identifies actual wires using a declared equation.
* `SizeLowerBound.actual` lower bounds the prover's gate count.
* `limited_iff_gap` measures the exact loss on the declaration alone.
  Compare gate cost to the minimum bits supplied at zero gates over
  the full domain. `LimitedReuse.sources` turns gate hardness L and
  this gap Δ into a source bound L−Δ.
* `completion_iff` also identifies Δ with the smallest number of
  additional outputs needed for zero loss at the same gate budget.
  `LimitedReuse.prefix_bound` describes every intermediate choice.
  `joint_completion_iff` characterizes feasible second answers as
  projections of inputs and a completion within the gate budget.
* `LimitedReuse` bounds the gain from sharing work beyond having the
  first answer. `limited_iff_trace` proves equivalence to recovering
  the entire trace of every matching circuit. `LimitedReuse.witness`
  produces an answer attaining the bound. `LimitedReuse.zero_iff`
  gives equality of joint and sequential costs at zero loss.
* `SourceBound.compose` and `LimitedReuse.compose` treat earlier
  checked answers as inputs to later problems. `LimitedReuse.parallel`
  permits separate implementations of the two declarations.
* `SourceBound.residual` and `LimitedReuse.residual` bound the cost of
  computing g given the checked f. Combine either with
  `DistributionalComm.recover` to bound communication. When f depends
  only on independent randomness, `Size.standalone` gives a circuit
  for the task from its own input alone.
* `Parents.Tests.transfer` and `Parents.Probes.transfer` use the NAND
  structure to bound the full trace or just the selected wires.
* `Parents.dense_products` supplies probes after discarding a bounded
  number of checked coordinates. `Probes.subset_transfer` uses them
  to reproduce private wires on the original matching family.
* `layer_transfer` uses pairwise zero witnesses to recover q private
  wires on every draw. `Parents.Probes.all_inputs` does the same for
  outputs with private parents. Both need simplicity of the inputs alone.
* `probed_groups` uses local tests to isolate groups of actual NANDs.
  Direct dependencies inside a group are unrestricted. The recovery
  cost depends on group size and on how many gates lie outside.
* `overlap` limits the actual output gates that two approximate
  answers can share, using local tests against constant bits.
* `FixedGates.of_check` and `FixedGates.of_hardness` use a gate bound
  on the challenge problem at each task input and a distributional
  bound on those inputs. Both bound external inputs to the whole trace.
* `FixedGates.determined` and `FixedGates.unblocked` use the same
  hardness without a task distribution hypothesis. Different sets of
  task inputs may need different comparisons. `zero_budget` and
  `tradeoff` account for that choice in the security bound.
* `Allocation.stable_inputs` counts the inputs to gates outside the
  reported outputs that stay fixed on probes. `Allocation.input_bound`
  uses them to reproduce the whole trace on agreement in one block.
* `shared_transfer` finds at least L different computed functions.
  `disjoint_subsets` bounds the sum over groups of actual gates.
  `joint_by_subset` applies the bound to tasks with several valid answers.
* `predictable_outputs` bounds actual computed sources with constant
  values on the successful challenges. `joint_by_outputs` applies this
  to a private task with many prescribed outputs.
* `varying.count` counts new functions up to negation when varying
  challenges. `varying.whole` bounds the external inputs to the
  entire actual computation when the challenges are held fixed.
  For q selected outputs, `varying.selected` improves the bound
  from 2s to s + q when fewer outputs than spare gates are needed.
* `cone_transfer` bounds the external inputs of any additional
  readout from challenge input requirements. `Sensitivity.transfer`
  obtains those requirements by testing one pivotal bit at a time.
* `joint_choices` separates the possible report values for each draw
  from the possible circuit layouts for each inspection.
* `Inspections.necessary` lower bounds cell reads for any perfectly
  complete inspection satisfying the stated visibility condition.
  `Inspections.optimal` gives equality for a uniform subset.
* `Batch.audit` turns random parities of a fixed table into a bound
  on accepted reports with too many erroneous rows. `Offsets.coverage`
  provides the required sample from an origin and random shifts.
* `many_accurate` bounds the number of errors from the inspection rate.
  `varying.small_functions` applies to reports of distinct functions
  up to negation on small sets of operands. `FixedGates.support` then
  bounds the task inputs consumed on every draw.
* `frequent_slice` and `reliable` give local tests even if the reported
  errors move between draws. `audit` converts such a transfer to security
  for exact checks of a random sample of a fixed report.
* `ShortMasks.short` supplies the bounded independence needed for
  those tests with fewer fresh bits than the number of operands.

* `Low.imports_of_range` lower bounds the total incoming bits for
  a task using the number of output patterns each block must distinguish.
  `Low.two_imports` gives a sharp bound at width two by counting the
  first appearance of each output in either polarity.

Security corollaries apply task hardness after the transfer.
`Correspondence.by_size` and `Dataflow.by_unrolling` take the same
transfer from joint Size to DistributionalComm for the actual output.
`Correspondence.joint` also admits proofs inspecting circuit structure.
`Correspondence.conditional` applies a task bound given the checked
values. `DistributionalComm.conditional` derives such a bound
from a communication budget. `joint_from_survivors` covers varying
sets of correct positions. `audit_subsets` specializes this bound to
sampling with replacement with an explicit exponent. Each subset can
use `on_wirings`, the same lemma as `Dataflow.across`. Only the bound
within the subset scales with the number of wirings. The protocol
error is added once.
-/

@[expose] public section
