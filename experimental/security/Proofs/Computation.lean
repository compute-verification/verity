import security.Properties.Computation
import security.Proofs.Unroll

namespace Verity.Program
open Exchange (verifier)
variable {I : Exchange.Inputs}

theorem round_count (a : Exchange.Protocol I verifier) (sent : Exchange.History) :
    (rounds a sent).length = a.rounds := by simp [rounds]

variable {Op : Nat → Type} {n : Nat}
    {eval : ∀ {k}, Op k → Bits k → Bool}
    {P : Program Op n} {initial : Fin n → Initial × Bool} {fresh : Nat → List Fresh}
    {a : Exchange.Protocol I verifier} {names : List Exchange.Party}
    {x : ∀ p, Nat → I p} {t : Exchange.Party → Exchange.Fresh} {m : Exchange.Run}
    {h : Σ k, History Op k}

theorem Realizes.path (ok : Realizes eval P initial fresh a names x t m h) :
    (∃ q : State eval, run (start eval P initial) (events (rounds a m.sent) fresh) = some q ∧
      (⟨_,q.history⟩ : Σ k, History Op k) = h) ∧
    h.2.sent = (rounds a m.sent).flatMap Round.outgoing := by
  have played := ok.1
  unfold replay at played
  split at played <;> try contradiction
  simp only [Option.filter] at played
  split at played
  · split at played
    · rename_i actual good
      cases Option.some.inj played
      exact ⟨execute_path eval P initial _ actual,eq_of_beq good⟩
    · contradiction
  · contradiction

theorem Realizes.outputs (ok : Realizes eval P initial fresh a names x t m h) :
    List.ofFn (h.2.circuit.evaluate eval h.2.inputs ∘ h.2.circuit.output) =
      (rounds a m.sent).flatMap Round.outgoing := by
  obtain ⟨⟨q,_,rfl⟩,same⟩ := ok.path
  exact (execution q).trans same

/-- Compare two transcripts of the same program. All transmissions up
    to a shared local input prefix agree, regardless of future traffic. -/
theorem Realizes.before {other : Exchange.Run} {later : Σ k, History Op k}
    {x' : ∀ p, Nat → I p} {t' : Exchange.Party → Exchange.Fresh} {fresh' : Nat → List Fresh}
    (l : Realizes eval P initial fresh a names x t m h)
    (r : Realizes eval P initial fresh' a names x' t' other later)
    (past : List Event)
    (left : past <+: events (rounds a m.sent) fresh)
    (right : past <+: events (rounds a other.sent) fresh') :
    ((rounds a m.sent).flatMap Round.outgoing).take (sends past) =
    ((rounds a other.sent).flatMap Round.outgoing).take (sends past) := by
  obtain ⟨u,hu⟩ := left
  obtain ⟨v,hv⟩ := right
  obtain ⟨⟨_,a1,rfl⟩,b1⟩ := l.path
  obtain ⟨⟨_,a2,rfl⟩,b2⟩ := r.path
  rw [← hu] at a1
  rw [← hv] at a2
  obtain ⟨mid,h,_,_⟩ := causal_prefix a1 a2
  dsimp only at b1 b2
  rw [← b1,← b2,Program.before h a1,Program.before h a2]

end Verity.Program
