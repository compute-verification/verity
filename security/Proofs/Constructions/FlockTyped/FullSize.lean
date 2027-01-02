module
public import Proofs.Constructions.FlockTyped.OpeningQueryDraws
public import Proofs.Constructions.FlockTyped.ChallengeWidth

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Common

/-- There are exactly as many distinct choices as strings of this width. -/
def FullSize {α : Type} (xs : List α) (bits : Nat) : Prop :=
  xs.Nodup ∧ xs.length = 2^bits

namespace FullSize

variable {A B C : Type} {xs : List A} {ys : List B} {m n : Nat}

theorem pair (left : FullSize xs m) (right : FullSize ys n) (f : A → B → C)
    (inj : ∀ a b c d, f a b = f c d → a = c ∧ b = d) :
    FullSize (xs.flatMap fun x => ys.map (f x)) (m+n) := by
  refine ⟨nodup_product f inj right.1 left.1,?_⟩
  rw [length_product,left.2,right.2,pow_add]

theorem product (left : FullSize xs m) (right : FullSize ys n) :
    FullSize (Transfer.pairs xs ys) (m+n) :=
  left.pair right Prod.mk (by simp)

theorem map (left : FullSize xs m) (f : A → B) (inj : Function.Injective f) :
    FullSize (xs.map f) m := ⟨left.1.map inj,by rw [List.length_map,left.2]⟩

theorem draws_count (h : FullSize xs m) (k : Nat) : FullSize (draws xs k) (k*m) := by
  induction k with
  | zero => simp [FullSize,draws]
  | succ k ih =>
    rw [Nat.succ_mul, Nat.add_comm (k*m) m]
    refine h.pair ih (fun a t => (Fin.cons a t : Fin (k+1) → A)) ?_
    intro a t b u e
    exact ⟨by simpa using congrFun e 0,funext fun i => by simpa using congrFun e i.succ⟩

theorem sequences (h : FullSize xs m) (k : Nat) : FullSize (seqs xs k) (k*m) := by
  exact ⟨nodup_seqs h.1 _,by rw [length_seqs,h.2,← pow_mul,Nat.mul_comm m k]⟩

theorem wides_count (h : FullSize xs m) : FullSize (wides xs) (2*m) := by
  rw [two_mul]
  exact (h.product h).map _ (by rintro ⟨a,b⟩ ⟨c,d⟩ e;cases e;rfl)

/-- Independent draws may have different widths. The parser consumes
exactly as many bits as the product of their sample spaces requires. -/
theorem many {I : Type} (f : I → List A) (read : I → Draws A) (is : List I)
    (each : ∀ i ∈ is, ∃ w, FullSize (f i) w ∧ (read i).Exact w) :
    ∃ w, FullSize (vectors (is.map f)) w ∧ (is.mapM read).Exact w := by
  induction is with
  | nil => exact ⟨0,by simp [FullSize,vectors],by rw [List.mapM_nil]; exact Draws.exact_pure _⟩
  | cons i is ih =>
    obtain ⟨_,a,ha⟩ := each i List.mem_cons_self
    obtain ⟨_,b,hb⟩ := ih (fun j hj => each j (List.mem_cons_of_mem _ hj))
    rw [List.mapM_cons]
    exact ⟨_,a.pair b List.cons (by simp),ha.join hb List.cons⟩

end FullSize
end Constructions.FlockTyped
