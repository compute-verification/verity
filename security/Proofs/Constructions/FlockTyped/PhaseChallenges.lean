module

public import Proofs.Constructions.FlockTyped.PhaseLaw

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Phase
open Verity Rounds

/-- Can each draw format write the given message for its width? -/
def CanDraw (msg : ℕ → Message) {R C : Type} : Phase R C → Prop
  | .send _ => True
  | .draw bits f => ∃ c, f.write c = msg bits
  | .append p q => p.CanDraw msg ∧ q.CanDraw msg
  | .each _ p | .via p .. => p.CanDraw msg
  | .list xs p => ∀ x ∈ xs, (p x).CanDraw msg

/-- A single typed value witnesses the local format tests simultaneously. -/
theorem canDraw_exists {R C : Type} (p : Phase R C) (msg : ℕ → Message) (h : p.CanDraw msg) :
    ∃ c, p.Fits c ∧ p.draws c = (drawWidths p.turns).map msg := by
  induction p with
  | send => exact ⟨(), trivial, rfl⟩
  | draw =>
    obtain ⟨c, eq⟩ := h
    exact ⟨c, trivial, congrArg (fun x => [x]) eq⟩
  | append p q hp hq =>
    obtain ⟨x, fx, ex⟩ := hp h.1
    obtain ⟨y, fy, ey⟩ := hq h.2
    exact ⟨(x, y), ⟨fx, fy⟩, by rw [draws, turns_append, drawWidths_append, List.map_append, ex, ey]⟩
  | each n p hp =>
    obtain ⟨x, fx, ex⟩ := hp h
    refine ⟨fun _ => x, fun _ => fx, ?_⟩
    simp only [draws, turns_each, List.ofFn_const]
    induction n with
    | zero => rfl
    | succ n ih => rw [List.replicate_succ, List.replicate_succ, List.flatten_cons,
        List.flatten_cons, drawWidths_append, List.map_append, ih h, ex]
  | list xs p hp =>
    induction xs with
    | nil => exact ⟨[], ⟨rfl, by simp⟩, rfl⟩
    | cons x xs ih =>
      obtain ⟨a, fa, ea⟩ := hp x (h x List.mem_cons_self)
      obtain ⟨b, fb, eb⟩ := ih (fun y hy => h y (List.mem_cons_of_mem _ hy))
      rw [Fits] at fb
      rw [draws, turns_list] at eb
      refine ⟨a :: b, ?_, ?_⟩
      · simp only [Fits, List.zip_cons_cons, List.forall_mem_cons, List.length_cons]
        exact ⟨congrArg Nat.succ fb.1, fa, fb.2⟩
      · rw [draws, turns_list, List.zip_cons_cons, List.flatMap_cons, List.flatMap_cons,
          drawWidths_append, List.map_append, eb, ea]
  | via p _ _ c _ _ same hp =>
    obtain ⟨x, fx, ex⟩ := hp h
    exact ⟨c x, ⟨by rwa [same], by rw [same]⟩, by rw [draws, same, turns_via, ex]⟩

end Constructions.FlockTyped.Phase
