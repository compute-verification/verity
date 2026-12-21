import security.Proofs.Examples.Memory
import verity.Semantics.Laws

namespace Verity.Memory
open Party
variable {Net : Type}

abbrev checks := (storage (Net := Net) 2).keepInput.andThen bandwidth

variable (registered : Store) (a : Audit)

/-- What the attester checked on the messages actually exchanged.
    The prover can answer differently even if a query repeats. -/
def inspected (t : (checks (Net := Net)).order.Tape (Obs Net)) (m : (checks (Net := Net)).order.Messages) : Prop :=
  let (((i,r),(j,u)),_) := m.1
  let (s,root,q,v,_) := m.2
  let clocks := t.1.2
  i.get = a.query 0 ∧ j.get = a.query 1 ∧
    a.rtt ≤ 354000 ∧
    clocks.elapsed 0 ≤ 500000 + a.rtt ∧ r.get 0 = registered i.get ∧
    clocks.elapsed 1 ≤ 500000 + a.rtt ∧ u.get 0 = registered j.get ∧
    s.get 0 = a.seed ∧ q.get 0 = a.position ∧
    checkPass registered t.2.2.2.2.2 s.get root.get q.get v.get = true

/-- A positive report means exactly that the observed responses passed.
    Only the attester needs to follow its sending functions. -/
theorem measurements (t : (checks (Net := Net)).order.Tape (Obs Net))
    (m : (checks (Net := Net)).order.Messages)
    (sent : (checks (Net := Net)).order.sent (attester 0) ((checks (Net := Net)).sends (attester 0) (registered,a))
      t ((checks (Net := Net)).order.visible (attester 0) m)) :
    (checks (Net := Net)).verify () ((checks (Net := Net)).order.visible verifier m) = true ↔ inspected registered a t m := by
  obtain ⟨⟨⟨⟨i,r⟩,⟨j,u⟩⟩,space⟩,⟨s,root,q,v,reads⟩⟩ := m
  let valid := checkResponse registered a t.1.2
  have query := sent.1.1.1.1 rfl
  have second := sent.1.1.2.1 rfl
  have seed := sent.2.1 rfl
  have position := sent.2.2.2.1 rfl
  have memory := sent.1.2 rfl
  have readsOK := sent.2.2.2.2.2 rfl
  clear sent
  change i.get = a.query 0 at query
  change j.get = a.query 1 at second
  change s.get = fun _ => a.seed at seed
  change q.get = fun _ => a.position at position
  change space.get = fun _ => valid 0 i.get r.get && valid 1 j.get u.get at memory
  change reads.get = fun _ => checkPass registered t.2.2.2.2.2 s.get root.get q.get v.get at readsOK
  change (space.get 0 && reads.get 0) = true ↔ _
  rw [memory,readsOK]
  simp only [valid,checkResponse,Bool.and_eq_true,decide_eq_true_eq,beq_iff_eq]
  exact ⟨fun ⟨⟨⟨⟨rtt,d⟩,good⟩,⟨⟨_,e⟩,ok⟩⟩,b⟩ => ⟨query,second,rtt,d,good,e,ok,congrFun seed 0,congrFun position 0,b⟩,
    fun ⟨_,_,rtt,d,good,e,ok,_,_,b⟩ => ⟨⟨⟨⟨rtt,d⟩,good⟩,⟨⟨rtt,e⟩,ok⟩⟩,b⟩⟩

end Verity.Memory
