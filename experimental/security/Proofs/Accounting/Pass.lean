import security.Proofs.Protocols.Pass
import security.Proofs.Accounting.Tradeoff

/-! From accepted passes to traffic on one placed circuit. Two routes.
    Counting: seeds are probes of one store, so only deliveries produced
    after the seed's release can be answered anew for each seed. Work: a
    receipt `Produced` from the operands locates them, and a regeneration
    bound prices recomputing them inside the window. -/
set_option autoImplicit false
namespace Verity.PoUB
open Accounting Properties Properties.PoUB
open Rounds (Inputs Protocol)

variable {Op : Nat → Type} {C : CircuitDescription Op} {L : Type} {p : Placement C L}
  (q : Pebbling p) (chips : L → Prop) (ticks : Std.Rco Nat)
  (eval : ∀ {k}, Op k → Bits k → Bool)

/-- Fix the placed circuit and its legal pebbling. Vary the store w, and
    for each store the seed i, holding every input before the window
    fixed. If the receipt for each seed is read off the chips' block and
    the receipts jointly take 2^M values, those M bits are resident at the
    start, arrive, or are fresh local inputs. A delivery produced after
    the seed's release is charged once per further seed. -/
theorem seeds_required {W : Type} {m c M : Nat} (legal : q.Legal)
    (x : W → Fin (m+1) → C.Trace) (side : W → Bits c)
    (past : ∀ w g, C.computed g = false → p.tick g < ticks.lower → ∀ i, x w i g = x w 0 g)
    (fresh : ∀ u v, side u = side v → ∀ i g, p.supplied chips ticks g → x u i g = x v i g)
    (publish : Fin (m+1) → ({g // p.block chips ticks g} → Bool) → Rounds.Message)
    (table : W → Fin (m+1) → Rounds.Message)
    (emitted : ∀ w i,
      table w i = publish i (C.values (p.block chips ticks) (C.evaluate eval (x w i))))
    (many : ∀ {N}, possibilities (fun _ => True) table N → 2^M ≤ N) :
    M ≤ (q.resident chips ticks.lower).length + q.delivered chips ticks +
      (q.later chips ticks).length*m + c := by
  have cap := q.probes chips ticks (m := m) legal eval x (fun _ => True) side
    (fun w _ => past w) (fun u v _ _ => fresh u v)
  exact (Nat.pow_le_pow_iff_right (by decide : 1 < 2)).mp
    (many (cap.map (fun v i => publish i (v i)) (fun w _ => funext (emitted w))))

variable {I : Inputs} {n : Nat} {X Y Z : Type} {a : Pass I X Y Z} {g : Protocol I}
  {slot : Nat → Nat}

/-- The same bound from Core's verdict. For every store, seed and listed
    position some run of Core's runtime accepts the pass, against any
    prover replies, with the receipt in its history read off the chips'
    block. The executable check commits the receipt to the store's table. -/
theorem pass_requires {W : Type} {m c M : Nat} (legal : q.Legal)
    (x : W → Fin (m+1) → C.Trace) (side : W → Bits c)
    (past : ∀ w g, C.computed g = false → p.tick g < ticks.lower → ∀ i, x w i g = x w 0 g)
    (fresh : ∀ u v, side u = side v → ∀ i g, p.supplied chips ticks g → x u i g = x v i g)
    (publish : Fin (m+1) → ({g // p.block chips ticks g} → Bool) → Rounds.Message)
    (placed : a.Placed g slot) (attester : a.attester ≠ a.prover)
    (verifier : a.verifier ≠ a.prover)
    (store : W → Rounds.Message) (seed : Fin (m+1) → Rounds.Message)
    (positions : List Rounds.Message)
    (table : Rounds.Message → Rounds.Message → Rounds.Message)
    (commits : a.Commits positions table)
    (accepted : ∀ w i, ∀ position ∈ positions, ∃ (t : RunInputs I n) (h : Rounds.History),
      a.Accepts g slot t h ∧ ∃ o, Pass.read slot h = some ⟨⟨store w,seed i,
        publish i (C.values (p.block chips ticks) (C.evaluate eval (x w i))),position⟩,o⟩)
    (many : ∀ {N}, possibilities (fun _ => True) (fun w i => table (store w) (seed i)) N →
      2^M ≤ N) :
    M ≤ (q.resident chips ticks.lower).length + q.delivered chips ticks +
      (q.later chips ticks).length*m + c := by
  apply seeds_required q chips ticks eval legal x side past fresh publish _ _ many
  intro w i
  refine (commits _ _ _ fun position listed => ?_).symm
  obtain ⟨t,h,yes,o,read⟩ := accepted w i position listed
  obtain ⟨x',_,_,run⟩ := accepted_pass placed attester verifier yes
  have same : x' = _ := Option.some.inj (run.read.symm.trans read)
  subst same
  exact ⟨o,run.opened⟩

/-- The measured window. On one accepted run the check bounds the
    attester's reading. If that reading covers the ticks the placement
    assigns to the window, the single link into the chips carried at
    most `limit` ticks of traffic. -/
theorem window_traffic {t : RunInputs I n} {h : Rounds.History} {o : Opened} {y : Y} {z : Z}
    {elapsed : Z → Nat} {limit : Nat} {space : L → Nat} {rate : L → L → Nat} {src dst : L}
    (run : a.Run slot t h o y z) (timed : a.Timed elapsed limit)
    (clock : ticks.upper - ticks.lower ≤ elapsed z)
    (fits : q.Fits space rate) (cut : Mediated chips rate src dst) :
    q.delivered chips ticks ≤ limit * rate src dst :=
  Nat.le_trans (q.link_limit chips ticks fits cut)
    (Nat.mul_le_mul_right _ (Nat.le_trans clock (timed z _ run.check)))

/-- The receipt was computed from the actual operands. `Produced` on every
    run locates the store's bits at fixed wires entering the chip's block.
    If no circuit within the window's work regenerates the store from the
    local wires A and k further bits, more than k bits arrived. -/
theorem produced_traffic {W K J O : Type} [Nonempty K] {b : L} {k : Nat}
    {operations space : L → Nat} {rate : L → L → Nat}
    (ok : q.feasible operations space rate) (x : W → C.Trace) (E : W → Prop)
    (nonempty : ∃ w, E w) (A : W → K → Bool)
    (localWire : ∀ g, g ∈ q.resident (· = b) ticks.lower ∨ p.supplied (· = b) ticks g →
      ∃ i, ∀ w, E w → A w i = C.evaluate eval (x w) g)
    (src : J → Option C.Gate) (out : O → C.Gate) (commit : (J → Bool) → O → Bool)
    (store : W → J → Bool) (receipt : W → O → Bool)
    (seen : ∀ w, E w → Commitment.Produced C (p.block (· = b) ticks) src out commit
      (C.evaluate eval (x w)) (store w) (receipt w))
    (regeneration : A ↛[eval, E, (ticks.upper - ticks.lower) * operations b, k] store) :
    k < q.delivered (· = b) ticks := by
  have located := (Commitment.correspondence nonempty seen).project Sum.inl
    (target := store) (keep := fun _ => True) (fun _ _ => trivial) (fun _ _ _ _ => rfl)
  exact PoUB.traffic ⟨_,q.receiver (· = b) ticks ok.1 x localWire located⟩ regeneration
    (q.work_limit b ticks ok)

end Verity.PoUB
