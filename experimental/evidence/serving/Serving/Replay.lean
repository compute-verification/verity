module

public import security.Proofs.Unroll
public import Std.Data.HashMap

/-! Check a run one block at a time, from a record of the values that cross between blocks.

    The circuit's gates are divided into blocks. A block is replayed alone: it computes its own gates, reads every
    other value from the record, and must reproduce whatever the record and the advice say about its gates.
    `replay_sound`: when every block passes, the record belongs to a valid trace, so it is the program's execution.
    So a record of anything else has a block that fails, and sampling blocks looks for it. -/
@[expose] public section
set_option autoImplicit false
namespace Verity.Serving
open Program
variable {Op : Nat → Type} {V : Type} [BooleanValue V]

/-- A record of a run of `d`, whose advice settled the tests in `f`. `block` numbers the block of each gate. -/
structure Recorded (d : CircuitDescription Op) (V : Type) where
  settled : d.PartialTrace
  value : Nat → Option V
  block : Nat → Nat

namespace Recorded
variable {d : CircuitDescription Op} (r : Recorded d V) (eval : ∀ {k}, Op k → (Fin k → V) → V)

/-- What block `b` sees, once it has computed `mine`: its own values, and the record of all others. -/
def sees (b : Nat) (mine : Nat → Option V) (g : Nat) : Option V :=
  if r.block g = b then mine g else r.value g

/-- The value a gate should have. The record supplies the circuit's inputs. -/
def next (see : Nat → Option V) (g : d.Gate) : Option V :=
  match d.gate g with
  | .input => r.value g
  | .apply (arity := k) op src =>
    if h : ∀ i : Fin k, (see (src i)).isSome then some (eval op fun i => (see (src i)).get (h i)) else none

def passesAt [DecidableEq V] (b : Nat) (mine : Nat → Option V) (g : d.Gate) : Bool :=
  (mine g).any fun v => r.next eval (r.sees b mine) g == some v &&
    (r.value g).all (· == v) && (r.settled g).all (BooleanValue.flag · == v)

/-- Compute a block's own values, given its gates in circuit order. -/
def compute (b : Nat) (gates : Array d.Gate) : Std.HashMap Nat V :=
  gates.foldl (init := ∅) fun m g =>
    match r.next eval (r.sees b (m[·]?)) g with | some v => m.insert g v | none => m

def replay [DecidableEq V] (b : Nat) (gates : Array d.Gate) : Bool :=
  let mine := r.compute eval b gates
  gates.all (r.passesAt eval b (mine[·]?))

variable [DecidableEq V]

/-- If each gate passes in the replay of its own block, the record belongs to one valid trace with these tests. -/
theorem passes_sound (mine : Nat → Nat → Option V)
    (ok : ∀ g : d.Gate, r.passesAt eval (r.block g) (mine (r.block g)) g = true) :
    ∃ τ : d.Trace V, (⟨d, τ⟩ : Computation Op V).Valid eval ∧ d.agrees r.settled τ ∧
      ∀ (g : d.Gate) (v : V), r.value g = some v → τ g = v := by
  have found (g : d.Gate) : ∃ v, mine (r.block g) g = some v ∧ r.next eval (r.sees (r.block g) (mine (r.block g))) g = some v ∧
      (∀ w, r.value g = some w → w = v) ∧ ∀ b, r.settled g = some b → BooleanValue.flag b = v := by
    have h := ok g
    simp only [passesAt, Option.any_eq_true, Bool.and_eq_true, beq_iff_eq, Option.all_eq_true] at h
    obtain ⟨v, a, ⟨b, c⟩, e⟩ := h
    exact ⟨v, a, b, c, e⟩
  let τ (g : d.Gate) := (found g).choose
  have own (g) := (found g).choose_spec.1
  have step (g) := (found g).choose_spec.2.1
  have noted (g) := (found g).choose_spec.2.2.1
  have settled (g) := (found g).choose_spec.2.2.2
  refine ⟨τ, fun g => ?_, fun g b h => (settled g b h).symm, fun g v h => (noted g v h).symm⟩
  -- Any value a block sees is the trace's, whether it computed the value or read it.
  have seen (g h : d.Gate) (v : V) (s : r.sees (r.block g) (mine (r.block g)) h = some v) : v = τ h := by
    unfold sees at s
    split at s
    · next same => rw [← same, own h] at s; exact (Option.some.inj s).symm
    · exact noted h v s
  have st := step g
  have read (h : Nat) (lt : h < g.val) := seen g ⟨h, Nat.lt_trans lt g.isLt⟩
  show d.correctAt eval τ g
  change r.next eval (r.sees (r.block g) (mine (r.block g))) g = some (τ g) at st
  generalize r.sees (r.block g) (mine (r.block g)) = see at st read
  unfold next at st
  unfold CircuitDescription.correctAt
  generalize d.gate g = G at st ⊢
  cases G with
  | input => trivial
  | apply op src =>
    simp only at st ⊢
    split at st
    · next all =>
      refine (Option.some.inj st).symm.trans ?_
      congr 1
      funext i
      exact read (src i) (src i).isLt _ (Option.some_get (all i)).symm
    · contradiction

/-- When every block passes, the record is the program's execution on the recorded inputs. -/
theorem replay_sound {n : Nat} {p : Program Op n} {a : Word} (built : unroll p a = some ⟨d, r.settled⟩)
    (blocks : Nat → Array d.Gate) (cover : ∀ g : d.Gate, g ∈ blocks (r.block g))
    (ok : ∀ g : d.Gate, r.replay eval (r.block g) (blocks (r.block g)) = true) :
    ∃ τ : d.Trace V, (∀ (g : d.Gate) (v : V), r.value g = some v → τ g = v) ∧
      ∀ x : Fin n → V, (⟨d, τ⟩ : Computation Op V).inputs = List.ofFn x → execute eval p x = some ⟨d, τ⟩ := by
  obtain ⟨τ, valid, agree, same⟩ := r.passes_sound eval (fun b => ((r.compute eval b (blocks b))[·]?)) fun g => by
    have h := ok g
    unfold replay at h
    exact Array.all_eq_true_iff_forall_mem.mp h g (cover g)
  exact ⟨τ, same, fun x inputs => execute_of_unroll (c := ⟨d, τ⟩) built (by simpa using inputs) valid agree⟩

end Recorded
end Verity.Serving
