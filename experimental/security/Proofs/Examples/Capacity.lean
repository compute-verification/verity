import security.Proofs.Training.Adaptive

set_option autoImplicit false
namespace Verity.Learning
open Accounting Matrix

/-- A memory limit and a bound on the other inputs suffice for the
    adaptive prediction theorem, given a common receiver rule. -/
theorem device_from_program {Op : Nat → Type} {L A Y : Type} {n K : Nat}
    (eval : ∀ {k}, Op k → Bits k → Bool) (P : Program Op n)
    (initial : Trial 184 → Fin n → Program.Initial × Bool)
    (fresh : Trial 184 → Nat → List Program.Fresh)
    (child : Child) (sound : proves child)
    (t : Trial 184 → (system child).order.Tape Obs)
    (m : Trial 184 → (system child).order.Messages)
    (q : Trial 184 → Program.State eval) (E : Trial 184 → Prop)
    (real : ∀ w, E w → Program.Realizes eval P (initial w) (fresh w) (system child)
      (others w.1) (t w) (m w) (q w))
    (one : ∀ w, E w → (system child).verify (register w.1,())
      ((system child).order.visible .verifier (m w)) = true)
    {a b : L} (p : ∀ w, Placement (Program.unroll (q w)) L) (ticks : Std.Rco Nat)
    (copies : ∀ w, Pebbling (p w)) (read : ∀ w, Readout ((p w).block (· = b) ticks))
    {space : L → Nat} {rate : L → L → Nat}
    (fits : ∀ w, E w → (copies w).Fits space rate)
    (cut : Mediated (· = b) rate a b)
    (tap : ∀ w, E w → sees (copies w) (q w).history.value a b ticks.lower
      (Period.messages (t w)).network)
    (duration : ticks.upper = ticks.lower + 32)
    (produced : ∀ w, E w → let msg := Period.messages (m w)
      read w ((Program.unroll (q w)).values ((p w).block (· = b) ticks) (q w).history.value) =
        Store.answers (Net := Net) (msg.storage,msg.bandwidth))
    (extra : Trial 184 → Fin 32 → A) (out : Trial 184 → Fin 32 → Y)
    (step : Fin 32 → List Bool → List Bool → A → List Bool × Y)
    (runs : ∀ w, E w → (copies w).follows (· = b) ticks.lower (q w).history.value
      (extra w) (out w) step)
    (localInputs : possibilities E extra K)
    (answers : (Fin 32 → Y) → Fin 5 → Bits 8)
    (reads : ∀ w, E w →
      read w ((Program.unroll (q w)).values ((p w).block (· = b) ticks) (q w).history.value) =
        answers (out w))
    (model : Store.Data → (Fin 32 → Y) → Bits 184 → Bool) :
    2^22 * hits (trials 184) (fun w => E w ∧ learned w.2 (model w.1 (out w))) ≤
      ((2^(space b+1)-1)*K) * (trials 184).length := by
  have cap := initial_inputs (p := p) b ticks.lower copies
    (fun w => (q w).history.value) fits localInputs
  apply from_program eval P initial fresh child sound t m q E real one p (· = b) ticks
    copies read fits cut tap duration produced _ cap (fun w => model w.1 (out w))
  exact local_observations (p := p) (· = b) ticks.lower copies (fun w => (q w).history.value)
    extra out step runs answers model (reply := fun w =>
      read w ((Program.unroll (q w)).values ((p w).block (· = b) ticks) (q w).history.value))
    (predict := fun w => model w.1 (out w)) reads (fun _ _ => rfl)

variable {Op : Nat → Type} {I L Y : Type} {N M B d n c k r : Nat} {E : Trial d → Prop}

/-- On trials with the same choice, the actual and declared circuits,
    placement, source attribution and readout must be fixed. Only count
    credit supported on those trials. Take the tighter of the work and
    receiver bounds on the very same observation. -/
theorem controlled (index : Trial d → I) (choices : possibilities E index N)
    (seen : Trial d → Y) (receiver : possibilities E seen M)
    (devices : L → Prop) (ticks : Std.Rco Nat)
    (eval : ∀ {j}, Op j → Bits j → Bool)
    (C D : I → CircuitDescription Op) (p : ∀ i, Placement (C i) L)
    (x : ∀ i, Trial d → (C i).Trace) (provided : ∀ i, Trial d → (D i).Trace)
    (reg : ∀ i, (D i).Gate → Bool) (group : ∀ i, (D i).Gate → Fin n)
    (credit : ∀ i, List (D i).Gate)
    (read : ∀ i, ({g // (p i).block devices ticks g} → Bool) → Y)
    (localFacts : ∀ i, (∃ w, E w ∧ index w = i) →
      let F := fun w => E w ∧ index w = i
      (D i).policy (reg i) (group i) c k = true ∧
      possibilities F (fun w => fun g : {g // (D i).computed g = false ∧ reg i g = true} =>
        provided i w g.val) (2^r) ∧
      (∀ j ∈ credit i, (D i).computed j = true) ∧
      PoUW.Matches F (fun w => (C i).evaluate eval (x i w))
        (fun w => (D i).evaluate eval (provided i w)) ((p i).block devices ticks) (· ∈ credit i) ∧
      PoUW.DistinctOn F (fun w => (D i).evaluate eval (provided i w)) (credit i) ∧
      (∀ w, F w → seen w = read i ((C i).values ((p i).block devices ticks)
        ((C i).evaluate eval (x i w)))) ∧
      (C i).work ((p i).block devices ticks) (fun _ => 1) - (credit i).length + (r+k*n) ≤ B)
    (answers : Y → Fin 5 → Bits 8)
    (correct : ∀ w, E w → answers (seen w) = Store.selected w.1)
    (model : Store.Data → Y → Bits d → Bool) :
    hits (trials d) (fun w => E w ∧ learned w.2 (model w.1 (seen w))) ≤
      (min M (N*2^B) * 2^24) * 2^d := by
  refine five (seen := seen) ?_ answers correct model
  rw [Nat.min_def]
  split
  · exact receiver
  apply choices.by_choice
  intro i hit
  obtain ⟨ok,prior,ops,supply,different,observed,budget⟩ := localFacts i hit
  have cap := matched_bound (p i) devices ticks eval (x i) (D i) (provided i)
    (reg i) (group i) ok prior (credit i) ops supply different
  obtain ⟨xs,len,mem⟩ := cap.map (g := seen) (read i) observed
  exact ⟨xs,Nat.le_trans len (Nat.pow_le_pow_right (by decide) budget),mem⟩

end Verity.Learning

namespace Verity.Matrix
open Accounting Party
variable {Op : Nat → Type} {L W A Y : Type} [Nonempty Y]
  {space : L → Nat} {rate : L → L → Nat} {a b : L} {n r K : Nat}
  {circuit : W → CircuitDescription Op} {place : ∀ w, Placement (circuit w) L}

/-- One registration and one starting state for n contiguous periods. -/
theorem period_outputs (firstTick : Nat) (E : W → Prop)
    (run : ∀ w, Pebbling (place w)) (τ : ∀ w, (circuit w).Trace)
    (child : Child) (reg : W → Registration) (cost : possibilities E reg (2^r))
    (t : W → Fin n → (system child).order.Tape Obs) (m : W → Fin n → (system child).order.Messages)
    (net : ∀ w, E w → ∀ i, (system child).order.sent (attester 1)
      ((system child).sends (attester 1) ((),())) (t w i)
      ((system child).order.visible (attester 1) (m w i)))
    (ok : ∀ w, E w → ∀ i, (system child).verify (reg w,())
      ((system child).order.visible verifier (m w i)) = true)
    (fits : ∀ w, E w → (run w).Fits space rate)
    (cut : Mediated (· = b) rate a b)
    (tap : ∀ w, E w → ∀ i : Fin n, sees (run w) (τ w) a b (firstTick + 32*i.val)
      (Period.messages (t w i)).network)
    (extra : W → Fin (32*n) → A) (aux : possibilities E extra K)
    (out : W → Fin (32*n) → Y)
    (step : Fin (32*n) → List Bool → List Bool → A → List Bool × Y)
    (runs : ∀ w, E w → (run w).follows (· = b) firstTick (τ w) (extra w) (out w) step) :
    possibilities E (fun w => (out w,(run w).stored (· = b) (firstTick+32*n) (τ w)))
      (((2^(space b+1)-1)*K)*2^(r+192*n)) := by
  have cap := ingress_bound (place := place) (· = b) firstTick E run τ child reg cost t m net ok fits cut tap
  exact observations (p := place) (· = b) firstTick run τ extra out step runs
    (initial_inputs (p := place) b firstTick run τ fits aux)
    (consecutive (place := place) (· = b) firstTick E run τ cap)
end Verity.Matrix
