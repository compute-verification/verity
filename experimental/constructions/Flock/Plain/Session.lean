module

public import constructions.Flock.Plain.Program

@[expose] public section

/- The public statement and arithmetic parameters are fixed when the caller
   supplies the functions. No witness value or challenge is a parameter. -/
set_option autoImplicit false
namespace Constructions.Flock.Plain
open Verity.Dataflow Party
open scoped Verity.Dataflow.Named
local infixr:25 " ⟶ " => Flow

variable {Table Salt Cap Links Request Pending : Type}
  [Layout Table] [Layout Salt] [Layout Cap] [Layout Links] [Layout Request] [Layout Pending]

/-- Each reduction produces the two parties' local results and a verifier
    check. The opening leaves a private query request and a verifier state.
    Queries are answered only after both repetitions. -/
def repetition {Z L R O Evaluations Claim Batch : Type}
    [Layout Z] [Layout L] [Layout R] [Layout O]
    [Layout Evaluations] [Layout Claim] [Layout Batch]
    (zerocheck : (Table × Z) ⟶ (Evaluations × Evaluations × Bool))
    (lincheck : (Table × Evaluations × Evaluations × L) ⟶ (Claim × Claim × Bool))
    (ringSwitch : (Table × Evaluations × Evaluations × Claim × Claim × Links × Links × R)
      ⟶ (Batch × Batch × Bool))
    (opening : (Table × Salt × Cap × Batch × Batch × O) ⟶ (Request × Pending × Bool)) :
    (Table × Salt × Cap × Links × Links × Z × L × R × O) ⟶ (Request × Pending × Bool) :=
  named "repetition" <|
  program (table, salt, cap, pl, vl, z, l, r, o) do
    let (pe, ve, product) ← zerocheck (table, z)
    let (pc, vc, linear) ← lincheck (table, pe, ve, l)
    let (pb, vb, switchOk) ← ringSwitch (table, pe, ve, pc, vc, pl, vl, r)
    let (request, pending, openOk) ← opening (table, salt, cap, pb, vb, o)
    let ok ← atParty verifier (compute fun (a,b,c,d) => a && b && c && d)
      (product, linear, switchOk, openOk)
    return (request, pending, ok)

variable {Witness Tape Points Challenges Answer : Type}
  [Layout Witness] [Layout Tape] [Layout Points] [Layout Challenges] [Layout Answer]

/-- One table, one cap, two local salt slices. The cap is received before
    either link point is released. Points are delivered once to the prover.
    The verifier consumes the two answers in order and keeps the verdict. -/
def plain (commit : Witness × Tape → Table × Salt × Salt × Cap)
    (link : Points → Links)
    (repeatProof : (Table × Salt × Cap × Links × Links × Challenges) ⟶ (Request × Pending × Bool))
    (answer : Table × Salt × Request → Answer)
    (verify : Cap × Pending × Answer → Bool) :
    (Witness × Tape × Points × Challenges × Challenges) ⟶ Bool :=
  named "plain" <|
  program (witness, tape, points, first, second) do
    let (table, s₁, s₂, cap) ← atParty prover (named "commit" (compute commit)) (witness, tape)
    let (root, issued, vl) ← atParty verifier (compute (A := Cap × Points) fun (c, p) => (c, p, link p)) (cap, points)
    let pl ← atParty prover (named "link" (compute link)) issued
    let (q₁, t₁, ok₁) ← repeatProof (table, s₁, root, pl, vl, first)
    let (q₂, t₂, ok₂) ← repeatProof (table, s₂, root, pl, vl, second)
    let a₁ ← atParty prover (named "answer" (compute answer)) (table, s₁, q₁)
    let a₂ ← atParty prover (named "answer" (compute answer)) (table, s₂, q₂)
    let result ← atParty verifier (named "verify" (compute fun (c, u, v, b, d, x, y) =>
      b && d && verify (c,u,x) && verify (c,v,y))) (root, t₁, t₂, ok₁, ok₂, a₁, a₂)
    return result

def owners : Wires (Witness × Tape × Points × Challenges × Challenges) → Party :=
  Sum.elim (fun _ => prover) (Sum.elim (fun _ => prover) (fun _ => verifier))

def verdict : Wires Bool → Party := fun _ => verifier

end Constructions.Flock.Plain
