module

public import constructions.Common.MerkleExchange
public import security.Proofs.Structured

/-! Placement and communication of a single adaptive read. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.Common.Merkle
open Verity Verity.Circuit Verity.Dataflow.Projection Endpoint
open Shape (axis)
open Program (Projectable route route_let route_ret route_annotate)
variable {Op : Nat → Type} [GateCodec Op] {D R P Q : Shape}
    (leaf : Program Op R D) (hash : Program Op (D.sum D) D)
    (equal : Program Op (D.sum D) (axis 1)) {c k : Nat}
    (produce : Program Op P (Rows R c k))
    (select : Program Op ((Cap D c).sum Q) (axis (c+k)))
    (prover verifier : Nat)

theorem exchange_projects
    (build : localTo prover ((commitTable leaf hash produce).graph.filterMapAnnotations some) = true)
    (choose : localTo verifier ((request select).graph.filterMapAnnotations some) = true)
    (send : localTo prover ((answerProgram (Op := Op) R D c k).graph.filterMapAnnotations some) = true)
    (check : localTo verifier ((checkAnswer leaf hash equal c k).graph.filterMapAnnotations some) = true) :
    Projectable some (exchange leaf hash equal produce select prover verifier) := by
  unfold exchange
  exact Projectable.let (Projectable.annotate _ rfl build)
    (Projectable.let (Projectable.annotate _ rfl choose)
      (Projectable.let (Projectable.annotate _ rfl send)
        (Projectable.let (Projectable.annotate _ rfl check) Projectable.ret)))

variable {V : Type} (eval : ∀ {n}, Op n → (Fin n → V) → V) (test : V → Bool)

def sendBundle (I : Shape) (a b : Nat) (x : I.Pos → V) :=
  @deliveries _ _ _ _ I.order (fun _ => a) (fun _ => b) x

theorem exchange_route (x : P.Pos → V) (q : Q.Pos → V) :
    let built := (commitTable leaf hash produce).run eval test x
    let cap := built ∘ Sum.inr
    let choice := (request select).run eval test (Sum.elim cap q)
    let index := choice ∘ Sum.inr
    let answer := (answerProgram (Op := Op) R D c k).run eval test (Sum.elim
      (built ∘ Sum.inl ∘ Sum.inl) (Sum.elim (built ∘ Sum.inl ∘ Sum.inr) index))
    route some eval test (exchange leaf hash equal produce select prover verifier)
      (Sum.elim (fun _ => prover) (fun _ => verifier)) (Sum.elim x q) =
      some ((fun _ => verifier),sendBundle (Cap D c) prover verifier cap ++
        sendBundle (axis (c+k)) verifier prover index ++ sendBundle (Proof R D k) prover verifier answer) := by
  simp only [exchange,route_let,route_annotate,route_ret,Program.run_annotate,pure,
    Bind.bind,Option.bind,Pure.pure]
  have compose {W X Y Z : Type} (f : Y → Z) (g : X → Y) (h : W → X) : f ∘ (g ∘ h) = (f ∘ g) ∘ h := rfl
  simp -index only [Wiring.get_append,Wiring.get_left_eq,Wiring.get_right_eq,Wiring.get_id_eq,
    Function.comp_id,compose,Sum.comp_elim,Sum.elim_comp_inl,Sum.elim_comp_inr,
    deliveries_self,List.nil_append,List.append_nil]

  letI := P.order
  letI := Q.order
  letI := (Rows R c k).order
  letI := (Layers D c k).order
  letI := (Cap D c).order
  letI := (axis (c+k)).order
  letI := (Proof R D k).order
  erw [deliveries_sum,deliveries_sum,deliveries_sum,deliveries_sum,deliveries_sum]
  simp only [Function.comp_def,deliveries_self,List.nil_append,List.append_nil,List.append_assoc]
  rfl

end Constructions.Common.Merkle
