import constructions.PearlPlus.Open

/-! A sample within no source of uniform (`Within` at η = 0): the t digits in base W of the source,
    over the W^t sources below W^t (`within_digits`). So `sound`'s `within` is not empty at η = 0:
    the open item `SampleUniform` asks the same of a sample derived by a hash, which this is not. -/
set_option autoImplicit false
namespace Constructions.PearlPlus
open Verity

/-- The t digits of c in base W, the highest first. -/
def digits (W : Nat) : Nat → Nat → List Nat
  | 0, _ => []
  | t+1, c => c / W ^ t % W :: digits W t (c % W ^ t)

private theorem flatMap_congr {α β : Type} {f g : α → List β} : ∀ {l : List α}, (∀ a ∈ l, f a = g a) →
    l.flatMap f = l.flatMap g
  | [], _ => rfl
  | a :: l, h => by
    rw [List.flatMap_cons, List.flatMap_cons, h a List.mem_cons_self,
      flatMap_congr fun b m => h b (List.mem_cons_of_mem _ m)]

theorem range_mul (M : Nat) : ∀ W : Nat,
    List.range (W * M) = (List.range W).flatMap fun n => (List.range M).map (n * M + ·)
  | 0 => by simp
  | W+1 => by
    rw [Nat.succ_mul, List.range_add, range_mul M W, List.range_succ, List.flatMap_append]
    simp

theorem digits_cons (W t n c : Nat) (hn : n < W) (hc : c < W ^ t) :
    digits W (t+1) (n * W ^ t + c) = n :: digits W t c := by
  have hp : 0 < W ^ t := Nat.lt_of_le_of_lt (Nat.zero_le c) hc
  have hd : (n * W ^ t + c) / W ^ t = n := by
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ hp, Nat.div_eq_of_lt hc, Nat.zero_add]
  have hm : (n * W ^ t + c) % W ^ t = c := by
    rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hc]
  simp only [digits, hd, hm, Nat.mod_eq_of_lt hn]

/-- **The sources below W^t give each sequence of t tickets once.** -/
theorem map_digits (W : Nat) : ∀ t, (List.range (W ^ t)).map (digits W t) = seqs W t
  | 0 => rfl
  | t+1 => by
    rw [Nat.pow_succ, Nat.mul_comm, range_mul, List.map_flatMap, seqs, ← map_digits W t]
    refine flatMap_congr fun n hn => ?_
    rw [List.map_map, List.map_map]
    exact List.map_congr_left fun c hc =>
      digits_cons W t n c (List.mem_range.1 hn) (List.mem_range.1 hc)

/-- **A sample within no source of uniform.** The digits of the source, over the sources below W^t:
    `Within` at η = 0. -/
theorem within_digits (W t : Nat) : Within (digits W t) t (List.range (W ^ t)) W 0 := by
  intro E
  have h : hits (List.range (W ^ t)) (fun c => E (digits W t c)) = hits (seqs W t) E := by
    unfold hits
    rw [← map_digits W t, List.countP_map]
    rfl
  rw [h, List.length_range, Nat.zero_mul, Nat.add_zero]
  exact Nat.le_refl _

end Constructions.PearlPlus
