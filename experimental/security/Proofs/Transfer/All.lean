import security.Proofs.Task
import security.Proofs.Transfer.Profile
import security.Proofs.Transfer.Dataflow
import security.Proofs.Transfer.Structural
import security.Proofs.Transfer.Checkpoints
import security.Proofs.Transfer.Products
import security.Proofs.Transfer.MaskedReplay
import security.Proofs.Transfer.MaskedProjection

/-!
# Transfer to private task success

Import `security.Definitions.Transfer` for the statements alone.
This module collects the proofs without picking a task or a construction.

* `Verity.Task.Joint` bounds acceptance and private success on the same draw.
* `Verity.Task.of_comparison` compares success counts using `Verity.Task.Hard`.
  `Verity.Task.of_enforcement` bounds private success inside an enforced set.
* `Verity.Transfer.Correspondence.joint` and `Verity.Transfer.on_matches`
  reduce the fixed-circuit argument to reproducing the private answer.
* `Verity.Transfer.by_limited_reuse`, `Verity.Transfer.Parents.by_exact_replay`
  and `Verity.Transfer.Parents.by_projection` give different sufficient conditions.
* `Verity.Transfer.Parents.by_masked_projection` permits a separate tail bound.
  `Verity.Transfer.Dataflow.by_unrolling` counts possible realized circuits.
* `Verity.InputComplexity.profile.excludes` uses a fixed program directly.
  `Verity.Transfer.hard_of_profile` requires an explicit change of cost model.

See the section on transfer to a private task in security/README.md.
-/
