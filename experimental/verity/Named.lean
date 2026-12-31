module

public import verity.Program
public meta import Lean

/-! Named bundles use the same tree for patterns, arguments and results.
    (x,y,z) groups to the right. ((x,y),z) retains the left pair. -/
public meta section
set_option autoImplicit false
namespace Verity.Dataflow
open Lean
namespace Named

private abbrev Names := List (Name × List Bool)
private def fields (t : Term) : MacroM (List Term) := do
  match t with
  | `(($x, $xs,*)) => return x :: xs.getElems.toList
  | _ => Macro.throwErrorAt t "expected a bundle name or tuple"

private partial def bindNames (ctx : Names) (pat : Term) (into : List Bool) : MacroM Names := do
  if pat.raw.isIdent then
    let n := pat.raw.getId
    if (ctx.lookup n).isSome then Macro.throwErrorAt pat "duplicate bundle name"
    return (n, into) :: ctx
  let mut env := ctx
  let mut rest := into
  let xs ← fields pat
  for x in xs, i in [:xs.length] do
    let path := if i+1 == xs.length then rest else rest ++ [false]
    env ← bindNames env x path
    rest := rest ++ [true]
  return env

private def inject : List Bool → MacroM Term
  | [] => `(id)
  | false::p => do `(Sum.inl ∘ $(← inject p))
  | true::p => do `(Sum.inr ∘ $(← inject p))

private partial def resolve (select : List Bool → MacroM Term) (pair : Term)
    (ctx : Names) (t : Term) : MacroM Term := do
  if t.raw.isIdent then
    let some f := ctx.lookup t.raw.getId | Macro.throwErrorAt t "unknown bundle"
    return ← select f
  let fs ← (← fields t).mapM (resolve select pair ctx)
  let last :: rest := fs.reverse | Macro.throwErrorAt t "expected a nonempty bundle"
  rest.foldlM (fun r l => `($pair $l $r)) last

private def expand (select : List Bool → MacroM Term) (pair bind ret : Term)
    (ctx : Names) : List (TSyntax `doElem) → MacroM Term
  | [] => Macro.throwError "expected a final return"
  | st :: tail => do
    match st with
    | `(doElem| return $out:term) =>
      unless tail.isEmpty do Macro.throwErrorAt st "return must be last"
      `($ret $(← resolve select pair ctx out))
    | _ =>
      let (pat, call) ← match st with
        | `(doElem| let $x:ident ← $p:term) => pure ((⟨x.raw⟩ : Term),p)
        | `(doElem| let $xs:term ← $p:term) => pure (xs,p)
        | _ => Macro.throwErrorAt st "expected a program application or return"
      let `($f $xs*) := call | Macro.throwErrorAt call "expected a trailing input bundle"
      let some args := xs.back? | Macro.throwErrorAt call "missing input bundle"
      let callee ← if xs.size == 1 then pure f else `($f $(xs.pop)*)
      let refs ← resolve select pair ctx args
      let old := ctx.map fun (n,g) => (n,false::g)
      let next ← bindNames old pat [true]
      `($bind $callee $refs $(← expand select pair bind ret next tail))

/-- Parse one sequence of named wires. Only the terms used to select
    and combine bundles differ for ordinary and compact wiring. -/
def programTerm (select : List Bool → MacroM Term) (pair bind ret inputs : Term)
    (steps : TSyntax ``Lean.Parser.Term.doSeq) : MacroM Term := do
  let ctx ← bindNames [] inputs []
  let seq := steps.raw
  let items := if seq.getKind == ``Lean.Parser.Term.doSeqBracketed then seq[1] else seq[0]
  expand select pair bind ret ctx (items.getArgs.toList.map fun i => ⟨i[0]⟩)

scoped macro "program " inputs:term:arg " do " steps:doSeq : term => do
  programTerm inject (← `(Sum.elim)) (← `(Program.let)) (← `(Program.ret)) inputs steps

end Named
end Verity.Dataflow
