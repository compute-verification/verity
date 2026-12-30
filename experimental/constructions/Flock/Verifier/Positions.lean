module

public import Flock.Ligerito

/-! How many queries a level has: its strata fix it, and the coins do not
    change it. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Flock.Argument.Verifier
open _root_.Flock

/-- One query for each point of each stratum. -/
def queryCount (lv : Level) : Nat := (lv.strata.toList.map (2 ^ ·)).sum

/-- A fold whose steps grow the first component by known amounts. -/
theorem grown {ι α β : Type} (f : Array α × β → ι → Array α × β) (k : ι → Nat)
    (each : ∀ s i, (f s i).1.size = s.1.size + k i) (l : List ι) (s : Array α × β) :
    (l.foldl f s).1.size = s.1.size + (l.map k).sum := by
  induction l generalizing s with
  | nil => rfl
  | cons i l ih => rw [List.foldl_cons,ih,each,List.map_cons,List.sum_cons,Nat.add_assoc]

theorem positions_size (lv : Level) (coins : Array F128) : (positions lv coins).size = queryCount lv := by
  unfold positions queryCount
  simp only [Std.Legacy.Range.forIn_eq_forIn_range',← Array.forIn_toList,List.forIn_pure_yield_eq_foldl,pure_bind]
  refine (grown _ (fun c => 2 ^ c) (fun s c => ?_) _ _).trans (Nat.zero_add _)
  refine (grown _ (fun _ => 1) (fun s i => ?_) _ _).trans ?_
  · exact Array.size_push ..
  · simp [List.map_const']

end Verity.Flock.Argument.Verifier
