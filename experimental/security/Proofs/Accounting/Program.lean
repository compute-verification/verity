import security.Proofs.Computation
import security.Proofs.Accounting.Enforced

/- Changing the circuit does not change the channel alphabet. It can
   change which function is applied to the received bits. -/
set_option autoImplicit false
namespace Verity.Matrix
open Party Accounting Program

/-- The initial data of the other parties. P supplies its own program
    and receives only the bits specified by the experiment. -/
def others (data : Store.Data) :
    ∀ p, p ≠ prover → Both (Parties Registration Private) Store.Input p
  | prover, h => False.elim (h rfl)
  | verifier, _ => (register data,())
  | attester j, _ => ((),Store.inputs data data (attester j))

variable {Op : Nat → Type} {n : Nat} {L : Type}
    {eval : ∀ {k}, Op k → Bits k → Bool} {P : Program Op n}
    {initial : Fin n → Initial × Bool} {fresh : Nat → List Program.Fresh}
    {child : Child} {data : Store.Data} {t : (system child).order.Tape Obs}
    {m : (system child).order.Messages} {q : State eval}

/-- Every hardware hypothesis is about the circuit and values unrolled
    from the prover that sent these messages. No cross-run premise. -/
theorem program_enforces {a b : L} {space : L → Nat} {rate : L → L → Nat}
    (devices : L → Prop) (ticks : Std.Rco Nat) {p : Placement (unroll q) L} (copies : Pebbling p)
    (read : Readout (p.block devices ticks)) (sound : proves child)
    (h : Realizes eval P initial fresh (system child) (others data) t m q)
    (one : (system child).verify (register data,())
      ((system child).order.visible verifier m) = true)
    (fits : copies.Fits space rate) (cut : Mediated devices rate a b)
    (tap : sees copies q.history.value a b ticks.lower (Period.messages t).network)
    (duration : ticks.upper = ticks.lower + 32)
    (produced : let msg := Period.messages m
                read ((unroll q).values (p.block devices ticks) q.history.value) = Store.answers (Net := Net) (msg.storage,msg.bandwidth)) :
    Security.enforced (Requirements devices ticks copies read data) q.history.value :=
  ⟨_,enforces devices ticks copies read data q.history.value child sound t m
    (h.2 (attester 0) (by decide)) (h.2 (attester 1) (by decide))
    fits cut tap duration produced one⟩

end Verity.Matrix
