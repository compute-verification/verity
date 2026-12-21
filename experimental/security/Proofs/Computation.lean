import security.Proofs.Interaction

/-! The actual circuit is unroll q. P determines its gates as inputs arrive.
    Its trace τ is evaluated from those inputs. Values claimed for the
    declared circuit D are separate and may be incorrect. -/
set_option autoImplicit false
namespace Verity.Program
open Party

variable {Op : Nat → Type} {n : Nat} (eval : ∀ {k}, Op k → Bits k → Bool)
    (P : Program Op n) (initial : Fin n → Initial × Bool) (fresh : Nat → List Fresh)
    {O X Y : Inputs} (a : Protocol O X Y) (x : ∀ p, p ≠ prover → X p) (t : a.order.Tape O)
    (m : a.order.Messages)

/-- No use of the reference prover's functions. The experiment must tie
    initial data and local deliveries to the allowed sources. -/
def Realizes (q : State eval) : Prop :=
  replay eval P initial fresh a m = some q ∧
  ∀ p (other : p ≠ prover), a.order.sent p (a.sends p (x p other)) t (a.order.visible p m)

variable {eval P initial fresh a x t m} {q : State eval}

theorem Realizes.path (h : Realizes eval P initial fresh a x t m q) :
    run (start eval P initial) (events (rounds a.order m) fresh) = some q ∧
      q.history.sent = (rounds a.order m).flatMap Round.outgoing := by
  have ok := h.1
  simp only [replay,Option.filter] at ok
  split at ok
  · split at ok
    · rename_i good
      cases Option.some.inj ok
      exact ⟨by assumption,eq_of_beq (Bool.and_eq_true_iff.mp good).2⟩
    · contradiction
  · contradiction

/-- The completed transcript yields exactly the history in the definition,
    even for a prover that uses none of the reference message functions. -/
theorem Realizes.execute (h : Realizes eval P initial fresh a x t m q) :
    Program.execute eval P (.start initial) (events (rounds a.order m) fresh) =
      some ⟨_, q.history⟩ := by
  apply execute_eq eval P initial _ h.path.1
  have ok := h.1
  simp only [replay, Option.filter] at ok
  split at ok
  · split at ok
    · rename_i good
      cases Option.some.inj ok
      exact (Bool.and_eq_true_iff.mp good).1
    · contradiction
  · contradiction

theorem Realizes.outputs (h : Realizes eval P initial fresh a x t m q) :
    List.ofFn ((unroll q).evaluate eval q.history.inputs ∘ (unroll q).output) =
      (rounds a.order m).flatMap Round.outgoing := by
  exact (execution q).trans h.path.2

/-- Compare two transcripts of the same program. All transmissions up
    to a shared local input prefix agree, regardless of future traffic. -/
theorem Realizes.before {other : a.order.Messages} {later : State eval}
    {x' : ∀ p, p ≠ prover → X p} {t' : a.order.Tape O} {fresh' : Nat → List Fresh}
    (l : Realizes eval P initial fresh a x t m q)
    (r : Realizes eval P initial fresh' a x' t' other later)
    (past : List Event)
    (left : past <+: events (rounds a.order m) fresh)
    (right : past <+: events (rounds a.order other) fresh') :
    ((rounds a.order m).flatMap Round.outgoing).take (sends past) =
    ((rounds a.order other).flatMap Round.outgoing).take (sends past) := by
  obtain ⟨u,hu⟩ := left
  obtain ⟨v,hv⟩ := right
  obtain ⟨a1,b1⟩ := l.path
  obtain ⟨a2,b2⟩ := r.path
  rw [← hu] at a1
  rw [← hv] at a2
  obtain ⟨mid,h,_,_⟩ := causal_prefix a1 a2
  rw [← b1,← b2,Program.before h a1,Program.before h a2]

variable (eval P initial fresh a x t)

/-- A successful path witnesses a property of C with its unique evaluation.
    The experiment also includes runs for which no such path exists. -/
def violation (prohibited : (C : CircuitDescription Op) → C.Trace → Prop) : Prop :=
  ∃ (m : a.order.Messages) (q : State eval), Realizes eval P initial fresh a x t m q ∧
    a.verify (x verifier (by decide)) (a.order.visible verifier m) = true ∧
    prohibited (unroll q) ((unroll q).evaluate eval q.history.inputs)

end Verity.Program
