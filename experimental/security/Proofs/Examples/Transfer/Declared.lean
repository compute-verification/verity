module

public import security.Proofs.Examples.Transfer.TwoReads
public import security.Proofs.Examples.Transfer.Stacking
public import security.Proofs.Examples.Transfer.SharedSeed
public import security.Proofs.Examples.Transfer.LogicalReads
public import security.Proofs.Examples.Transfer.TwoMul
public import security.Proofs.Examples.Transfer.RowScale

/-! Complexity of the declared function f, independent of the developer's task.

* Stacking.frontier and Stacking.beforeSeeds price XOR receipts for every
  covering read schedule, with the auxiliary string chosen at two different times.
  Both lower bounds hold for joint success above one half on uniform draws.
* Chosen.saved bounds saved bits when the circuit chooses and emits
  the addresses. Chosen.work and Chosen.zeroGates give the sharp
  threshold for forcing one gate per receipt under that choice.
* SharedSeed.scheduled prices given schedules on one fixed snapshot.
  SharedSeed.frontier minimizes over live address choices with a
  single public seed bit and one saved bit.
* Reads.passiveFrontier and Reads.frontier characterize two receiver models.
  TwoReads.optimal describes every exact two-gate circuit for two responses.
* Read.exact prices logical NAND reads, including repeated addresses.
* TwoMul.prepared extends TwoMul.hardness to arbitrary precomputed bits.
  TwoMul.sources and TwoMul.simplicity fix one axis of
  the masked product at a time.
* LongDot.sources counts checkpoint gates. LongDot.Shared.tests verifies
  its hypotheses for shared masks. LongDot.Shared.honest prices the table
  together with the ordinary product. Shared.Example.hardness gives a
  matching lower bound up to the factor in Shared.Example.fraction.

Each individual module can also be imported on its own. -/
