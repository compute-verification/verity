module

public import Proofs.Constructions.FlockTyped.ChannelView
public import Proofs.Constructions.FlockTyped.CausalTurns

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Phase
open Verity Rounds Rounds.Execution Common

/-- Once a prefix is fixed, any later replies can be discarded. The
reply list may already be short because the prover refused a challenge. -/
theorem transcript_take_replies (ts : List Move) (ms ds : List Message) (k n : ℕ)
    (enough : sendCount (ts.take k) ≤ n) :
    (transcript ts ms ds).take k = (transcript ts (ms.take n) ds).take k := by
  unfold transcript
  induction ts generalizing k n ms ds with
  | nil => simp
  | cons t ts ih =>
    cases k with
    | zero => rfl
    | succ k =>
      rw [List.take_succ_cons] at enough
      cases t with
      | send =>
        rw [sendCount_send] at enough
        cases n with
        | zero => omega
        | succ n =>
          cases ms with
          | nil => rfl
          | cons m ms =>
            simp only [List.map_cons, List.take_succ_cons, weave, List.zip_cons_cons]
            exact congrArg (List.cons _) (ih ms ds k n (by omega))
      | draw w =>
        rw [sendCount_draw] at enough
        cases ds with
        | nil => rfl
        | cons d ds =>
          simp only [List.map_cons, weave, List.zip_cons_cons, List.take_succ_cons]
          exact congrArg (List.cons _) (ih ms ds k n enough)

theorem transcript_agrees {ts : List Move} {ms ms' ds ds' : List Message}
    (ag : Agrees ts ds ds' ms ms') {k : ℕ}
    (same : ds.take (drawsIn ts k) = ds'.take (drawsIn ts k)) :
    (transcript ts ms ds).take k = (transcript ts ms' ds').take k := by
  unfold transcript
  induction ts generalizing k ms ms' ds ds' with
  | nil => simp
  | cons t ts ih =>
    cases k with
    | zero => rfl
    | succ k =>
      cases t with
      | send =>
        have eq := ag 0 rfl
        cases ms <;> cases ms' <;> simp at eq
        · rfl
        subst_vars
        simp only [List.map_cons, weave, List.zip_cons_cons, List.take_succ_cons]
        refine congrArg (List.cons _) (ih (fun j h => ag (j+1) h) ?_)
        simpa only [drawsIn, List.take_succ_cons, List.countP_cons, Move.isDraw, Bool.false_eq_true,
          ↓reduceIte, Nat.add_zero] using same
      | draw w =>
        have len : drawsIn (.draw w :: ts) (k+1) = drawsIn ts k + 1 := by
          simp [drawsIn, List.countP_cons, Move.isDraw]
        rw [len] at same
        cases ds <;> cases ds'
        · rfl
        · simp at same
        · simp at same
        simp only [List.take_succ_cons, List.cons.injEq] at same
        obtain ⟨rfl, same⟩ := same
        simp only [List.map_cons, weave, List.zip_cons_cons, List.take_succ_cons]
        refine congrArg (List.cons _) (ih (fun j h => ag j ?_) same)
        rw [drawsBeforeSend, Nat.add_comm, List.take_succ_cons, List.take_succ_cons, h]

end Constructions.FlockTyped.Phase
