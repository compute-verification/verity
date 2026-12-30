module

public meta import Lean.Elab.SyntheticMVars
public meta import Lean.Meta.Transform

@[expose] public section

set_option autoImplicit false
namespace Verity.Flock

/-- `inlined% f o x` elaborates `f o x` and unfolds it in place: f's body, at
    the fields of the operations o. TEMPORARY. It exists only so that a proof
    written against a plain definition unfolds it to the same term as before
    the masked profile shared its body. Each definition that uses it has a
    `rfl` bridge to the shared one. Once the proofs are about the shared
    ones, delete it and the definitions that use it. -/
elab "inlined% " t:term : term <= expected => do
  let e ← Lean.Elab.Term.elabTermEnsuringType t expected
  Lean.Elab.Term.synthesizeSyntheticMVarsNoPostponing
  let some body ← Lean.Meta.unfoldDefinition? (← Lean.instantiateMVars e)
    | throwError "not the application of a definition"
  -- a field of a constant structure is its value
  let body ← Lean.Meta.transform body (pre := fun e => do
    let .const f _ := e.getAppFn | return .continue
    let some i ← Lean.getProjectionFnInfo? f | return .continue
    let args := e.getAppArgs
    unless !i.fromClass && i.numParams < args.size && args[i.numParams]!.isConst do return .continue
    let some s ← Lean.Meta.unfoldDefinition? args[i.numParams]! | return .continue
    unless s.isAppOf i.ctorName do return .continue
    return .visit (Lean.mkAppN s.getAppArgs[i.numParams+i.i]! (args.extract (i.numParams+1) args.size)).headBeta)
  Lean.Core.betaReduce body

end Verity.Flock
