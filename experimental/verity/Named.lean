module

public import verity.Program
public meta import Lean

/-! Named bundles for Verity's existing Program. A pattern (x,y,z) describes
   the right-associated sum of the three disjoint sets of ports. -/
public meta section
set_option autoImplicit false
namespace Verity.Dataflow
open Lean
namespace Named

private abbrev Names := List (Name × Term)

private def fields (t : Term) : MacroM (List Term) := do
  match t with
  | `(($x, $xs,*)) => return x :: xs.getElems.toList
  | _ => return [t]

-- Give each bundle a map into the current context. No port is enumerated.
private def bindNames (ctx : Names) (pat : Term) (into : Term) : MacroM Names := do
  let mut env := ctx
  let mut rest := into
  let xs ← fields pat
  for x in xs, i in [:xs.length] do
    unless x.raw.isIdent do Macro.throwErrorAt x "expected a bundle name"
    let n := x.raw.getId
    if (env.lookup n).isSome then Macro.throwErrorAt x "duplicate bundle name"
    let f ← if i+1 == xs.length then pure rest else `($rest ∘ Sum.inl)
    env := (n,f) :: env
    rest ← `($rest ∘ Sum.inr)
  return env

private def resolve (ctx : Names) (t : Term) : MacroM Term := do
  let fs ← (← fields t).mapM fun (x : Term) => do
    unless x.raw.isIdent do Macro.throwErrorAt x "expected a bundle name"
    let some f := ctx.lookup x.raw.getId | Macro.throwErrorAt x "unknown bundle"
    return f
  let last :: rest := fs.reverse | Macro.throwErrorAt t "expected a nonempty bundle"
  rest.foldlM (fun r l => `(Sum.elim $l $r)) last

private def expand (ctx : Names) : List (TSyntax `doElem) → MacroM Term
  | [] => Macro.throwError "expected a final return"
  | st :: tail => do
    match st with
    | `(doElem| return $out:term) =>
      unless tail.isEmpty do Macro.throwErrorAt st "return must be last"
      `(Program.ret $(← resolve ctx out))
    | _ =>
      let (pat, call) ← match st with
        | `(doElem| let $x:ident ← $p:term) => pure ((⟨x.raw⟩ : Term),p)
        | `(doElem| let $xs:term ← $p:term) => pure (xs,p)
        | _ => Macro.throwErrorAt st "expected a program application or return"
      let `($f $xs*) := call | Macro.throwErrorAt call "expected a trailing input bundle"
      let some args := xs.back? | Macro.throwErrorAt call "missing input bundle"
      let callee ← if xs.size == 1 then pure f else `($f $(xs.pop)*)
      let refs ← resolve ctx args
      let old ← ctx.mapM fun (n,g) => do return (n, ← `(Sum.inl ∘ $g))
      let next ← bindNames old pat (← `(Sum.inr))
      `(Program.let $callee $refs $(← expand next tail))

scoped macro "program " inputs:term:arg " do " steps:doSeq : term => do
  let ctx ← bindNames [] inputs (← `(id))
  let seq := steps.raw
  let items := if seq.getKind == ``Lean.Parser.Term.doSeqBracketed then seq[1] else seq[0]
  expand ctx (items.getArgs.toList.map fun i => ⟨i[0]⟩)

end Named
end Verity.Dataflow
