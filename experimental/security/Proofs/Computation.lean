import security.Properties.Computation
import security.Proofs.Unroll

namespace Verity.Program
open Exchange (verifier)
variable {I : Exchange.Inputs}

theorem round_count (a : Exchange.Protocol I verifier) (sent : Exchange.History) :
    (rounds a sent).length = a.rounds := by simp [rounds]

/-- Appending later packets, including aborts, cannot change the
    reconstructed history at an earlier decision. -/
theorem replay_before {Op : Nat → Type} {n : Nat} (eval : ∀ {k}, Op k → Bits k → Bool)
    (P : Program Op n) (initial : Fin n → Initial × Bool) (fresh : Nat → List Fresh)
    (a : Exchange.Protocol I verifier) (cut : Nat) (m later : Exchange.History)
    (after : ∀ p ∈ later, cut ≤ p.round) :
    replay eval P initial fresh a (m ++ later) (some cut) =
      replay eval P initial fresh a m (some cut) := by
  have same : (rounds a (m ++ later)).take cut = (rounds a m).take cut := by
    simp only [rounds, ← List.map_take]
    apply List.map_congr_left
    intro i hi
    have lt : i < cut := by
      simp at hi
      omega
    have no : later.filter (·.round == i) = [] := by
      apply List.filter_eq_nil_iff.mpr
      intro p hp
      have := after p hp
      simp
      omega
    simp only [List.filter_append,no,List.append_nil]
  have ok : later.all (fun p => p.data.isSome || (some cut).any
      (fun t => p.round ≥ t || !p.visible Exchange.prover)) = true := by
    exact List.all_eq_true.mpr fun p hp => by simp [after p hp]
  simp only [replay,Option.getD,List.all_append,ok,Bool.and_true,same]

variable {Op : Nat → Type} {n : Nat}
    {eval : ∀ {k}, Op k → Bits k → Bool}
    {P : Program Op n} {initial : Fin n → Initial × Bool} {fresh : Nat → List Fresh}
    {a : Exchange.Protocol I verifier} {names : List Exchange.Party}
    {x : ∀ p, Nat → I p} {t : Exchange.Party → Exchange.Fresh} {m : Exchange.Run} {cut : Nat}
    {h : Σ k, History Op k}

theorem Realizes.path (ok : Realizes eval P initial fresh a names x t m cut h) :
    (∃ q : State eval, run (start eval P initial) (events ((rounds a m.sent).take cut) fresh) = some q ∧
      (⟨_,q.history⟩ : Σ k, History Op k) = h) ∧
    h.2.sent = ((rounds a m.sent).take cut).flatMap Round.outgoing := by
  have played := ok.1
  dsimp only [replay,Option.getD,Option.isNone] at played
  split at played <;> try contradiction
  simp only [Option.filter] at played
  split at played
  · split at played
    · rename_i actual good
      cases Option.some.inj played
      exact ⟨execute_path eval P initial _ actual,eq_of_beq good⟩
    · contradiction
  · contradiction

theorem Realizes.outputs (ok : Realizes eval P initial fresh a names x t m cut h) :
    List.ofFn (h.2.circuit.evaluate eval h.2.inputs ∘ h.2.circuit.output) =
      ((rounds a m.sent).take cut).flatMap Round.outgoing := by
  obtain ⟨⟨q,_,rfl⟩,same⟩ := ok.path
  exact (execution q).trans same

/-- Replaying two decisions of the same exchange can only extend the
    earlier circuit. Its gates, values and sends survive unchanged. -/
theorem Realizes.grows {stop : Nat} {later : Σ k, History Op k}
    (l : Realizes eval P initial fresh a names x t m cut h)
    (r : Realizes eval P initial fresh a names x t m stop later) (order : cut ≤ stop) :
    h.2.Extends later.2 := by
  obtain ⟨⟨_,first,rfl⟩,_⟩ := l.path
  obtain ⟨⟨_,last,rfl⟩,_⟩ := r.path
  have earlier := List.take_prefix cut ((rounds a m.sent).take stop)
  rw [List.take_take,Nat.min_eq_left order] at earlier
  obtain ⟨rest,hrest⟩ := earlier
  rw [← hrest, events, List.zipIdx_append, List.flatMap_append, resume] at last
  unfold events at first
  rw [first] at last
  exact preserves last

/-- Compare two transcripts of the same program. All transmissions up
    to a shared local input prefix agree, regardless of future traffic. -/
theorem Realizes.before {other : Exchange.Run} {cut' : Nat} {later : Σ k, History Op k}
    {x' : ∀ p, Nat → I p} {t' : Exchange.Party → Exchange.Fresh} {fresh' : Nat → List Fresh}
    (l : Realizes eval P initial fresh a names x t m cut h)
    (r : Realizes eval P initial fresh' a names x' t' other cut' later)
    (past : List Event)
    (left : past <+: events ((rounds a m.sent).take cut) fresh)
    (right : past <+: events ((rounds a other.sent).take cut') fresh') :
    (((rounds a m.sent).take cut).flatMap Round.outgoing).take (sends past) =
    (((rounds a other.sent).take cut').flatMap Round.outgoing).take (sends past) := by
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
