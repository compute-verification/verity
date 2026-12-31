module

public section
namespace Verity.Dataflow.Program

/-- Closed programs assembled from standard bundles supply these automatically. -/
macro "deriveOrders" : tactic =>
  `(tactic| repeat' first | exact () | refine Prod.mk ?_ ?_ | infer_instance)

end Verity.Dataflow.Program
