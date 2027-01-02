module

public import Proofs.Constructions.FlockTyped.Framing

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Rounds

namespace Draws

def Exact {α : Type} (r : Draws α) (w : Nat) : Prop := Format.Suffix r (Frame.skipFixed w)

variable {α β γ : Type} {i j : Nat} {r : Draws α} {s : Draws β}

theorem exact_pure (x : α) : Exact (pure x) 0 := by
  intro m
  simp [Frame.skipFixed, pure, StateT.pure]

theorem Exact.bind {k : α → Draws β} (hr : Exact r i) (h : ∀ x, Exact (k x) j) :
    Exact (r >>= k) (i+j) := by
  intro m
  rw [← Format.chain_fixed,← hr m]
  change ((r m).bind fun p => k p.1 p.2).map Prod.snd = _
  cases r m with
  | none => rfl
  | some p => exact h p.1 p.2

theorem Exact.map (hr : Exact r i) (f : α → β) : Exact (do pure (f (← r))) i :=
  hr.bind fun x => exact_pure (f x)

theorem Exact.join (hr : Exact r i) (hs : Exact s j) (f : α → β → γ) :
    Exact (do pure (f (← r) (← s))) (i+j) :=
  hr.bind fun x => hs.map (f x)

theorem Exact.vector (hr : Exact r i) (n : Nat) : Exact (vectorM r n) (n*i) := by
  induction n with
  | zero => rw [Nat.zero_mul]; exact exact_pure _
  | succ n ih =>
    rw [Nat.succ_mul,Nat.add_comm (n*i) i]
    exact hr.join ih prepend

theorem Exact.all_iff (h : Exact r i) (m : Message) :
    (r.all m).isSome = true ↔ m.length = i := by
  have rest : (r.all m).isSome = true ↔ (r m).map Prod.snd = some [] := by
    unfold Draws.all
    cases r m with
    | none => simp
    | some x =>
      obtain ⟨_, t⟩ := x
      cases t <;> simp
  rw [rest, h m]
  unfold Frame.skipFixed
  split <;> simp [List.drop_eq_nil_iff] <;> omega

end Draws

section
variable {R C : Type} {draws : Draws C} {replies : Replies R}
  {bits : Nat} {tests : List Frame.Check}

/-- A single fixed-width challenge tape followed by the reply frames.
No assumption on the order of delivery is needed to validate the inputs. -/
def Frame.inputChecks (bits : Nat) (tests : List Frame.Check) : List Frame.Check :=
  Frame.checkWidth bits :: tests

theorem Replies.Checks.input_eq (x : replies.Checks tests) (h : draws.Exact bits) (drawn : Message) (ms : List Message) :
    Frame.validate (Frame.inputChecks bits tests) (drawn :: ms) =
      ((draws.all drawn).isSome && (replies.all ms).isSome) := by
  rw [Frame.inputChecks, Frame.validate_cons, Frame.validate_eq, ← x.all, Frame.checkWidth_eq _ _ _ (Nat.le_refl _)]
  have width := h.all_iff drawn
  apply Bool.eq_iff_iff.mpr
  simp only [Bool.and_eq_true, decide_eq_true_eq, width]

theorem Replies.Checks.decision_iff (x : replies.Checks tests) (h : draws.Exact bits)
    (drawn : Message) (ms : List Message) (body : Bool) (test : R → C → Bool) :
    (Frame.validate (Frame.inputChecks bits tests) (drawn :: ms) && body) =
      decideBy draws replies test drawn ms ↔
      ∀ r, replies.all ms = some r → ∀ c, draws.all drawn = some c → body = test r c := by
  rw [x.input_eq h, decideBy]
  cases draws.all drawn <;> cases replies.all ms <;> simp

open Verity.Circuit

/-- The continuation receives the same wires as the parser. Its behaviour
on malformed inputs is immaterial. -/
theorem Replies.Checks.program_iff (x : replies.Checks tests) (h : draws.Exact bits)
    (drawn : Message) (ms : List Message)
    (body : Program BoolGate (Frame.buffers ((drawn :: ms).map List.length)) (Shape.axis 1))
    (test : R → C → Bool) :
    Frame.runCheck (Program.guardThen
      (Frame.checkAll (Frame.inputChecks bits tests) ((drawn :: ms).map List.length)) body)
      (Frame.deliveries (drawn :: ms)) = decideBy draws replies test drawn ms ↔
      ∀ r, replies.all ms = some r → ∀ c, draws.all drawn = some c →
        body.run @BoolGate.eval id (Frame.deliveries (drawn :: ms)) 0 = test r c := by
  rw [Frame.runCheck_guardThen, Frame.runCheck_eq body]
  exact x.decision_iff h drawn ms _ test

def replayFields (draws : Draws C) (replies : Replies R) (test : R → C → Bool)
    (drawn : Message) (ms : List Message) : Bool :=
  (draws drawn).any fun c => (replies ms).any fun r => test r.1 c.1

def decideFramed (bits : Nat) (tests : List Frame.Check) (draws : Draws C) (replies : Replies R)
    (test : R → C → Bool) (drawn : Message) (ms : List Message) : Bool :=
  Frame.validate (Frame.inputChecks bits tests) (drawn :: ms) && replayFields draws replies test drawn ms

theorem decideFramed_eq (h : draws.Exact bits) (x : replies.Checks tests)
    {f g : R → C → Bool} {drawn : Message} {ms : List Message}
    (same : ∀ r, replies.all ms = some r → ∀ c, f r c = g r c) :
    decideFramed bits tests draws replies f drawn ms = decideBy draws replies g drawn ms := by
  apply (x.decision_iff h drawn ms _ g).mpr
  intro r hr c hc
  rw [← same r hr c]
  unfold Replies.all at hr
  unfold Draws.all at hc
  unfold replayFields
  split at hr <;> simp_all only [Option.some.injEq, reduceCtorEq]
  split at hc <;> simp_all

/-- When the challenges are already known, only the replies need to be parsed. -/
theorem decideFramed_of_read (h : draws.Exact bits) (x : replies.Checks tests)
    {drawn : Message} {c : C} (read : draws.all drawn = some c) (ms : List Message) (f : R → C → Bool) :
    decideFramed bits tests draws replies f drawn ms = (replies.all ms).any fun r => f r c := by
  rw [decideFramed_eq h x (g := f) (fun _ _ _ => rfl)]
  unfold decideBy
  rw [read]
  cases replies.all ms <;> rfl

end

end Constructions.FlockTyped
