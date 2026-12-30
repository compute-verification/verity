module

public import security.Proofs.Finite

@[expose] public section

namespace Verity.Example.Audits

/-- All four branches have equal weight at every step. Both the history
    and the remaining choices are written in chronological order. -/
def sequences : Nat → List (List (Fin 4))
  | 0 => [[]]
  | n+1 => [0,1,2,3].flatMap fun i => (sequences n).map (i :: ·)

theorem length {n : Nat} {xs : List (Fin 4)} (h : xs ∈ sequences n) : xs.length = n := by
  induction n generalizing xs with
  | zero => simp [sequences] at h; simp [h]
  | succ n ih =>
    obtain ⟨i,_,mem⟩ := List.mem_flatMap.mp h
    obtain ⟨ys,hy,rfl⟩ := List.mem_map.mp mem
    simp [ih hy]

theorem size (n : Nat) : (sequences n).length = 4^n := by
  induction n with
  | zero => rfl
  | succ n ih => simp [sequences,ih,Nat.pow_succ]; omega

variable (M : List (Fin 4) → Fin 4 → Prop)

def avoids : List (Fin 4) → List (Fin 4) → Prop
  | _, [] => True
  | h, i :: xs => ¬ M h i ∧ avoids (h ++ [i]) xs

theorem avoids_iff (history xs : List (Fin 4)) :
    avoids M history xs ↔ ∀ i j, xs[i]? = some j → ¬ M (history ++ xs.take i) j := by
  induction xs generalizing history with
  | nil => simp [avoids]
  | cons a xs ih =>
    rw [avoids, ih]
    constructor
    · rintro ⟨now,later⟩ (_|i) j eq
      · simp at eq; simpa [← eq] using now
      · simpa using later i j eq
    · intro ok
      exact ⟨by simpa using ok 0 a rfl,fun i j eq => by simpa using ok (i+1) j eq⟩

open Classical in
noncomputable def affected : List (Fin 4) → List (Fin 4) → Nat
  | _, [] => 0
  | h, i :: xs => affected (h ++ [i]) xs + if ∃ j, M h j then 1 else 0

theorem affected_of (history xs : List (Fin 4)) (i : Nat) (hi : i < xs.length)
    (j : Fin 4) (err : M (history ++ xs.take i) j) : 1 ≤ affected M history xs := by
  induction xs generalizing history i with
  | nil => contradiction
  | cons a xs ih =>
    rw [affected]
    cases i with
    | zero =>
      have now : ∃ j, M history j := ⟨j,by simpa using err⟩
      simp [now]
    | succ i =>
      refine Nat.le_trans (ih (history ++ [a]) i (by simpa using hi) ?_) (Nat.le_add_right ..)
      simpa using err

/-- Some prefix has accumulated d affected periods without detecting a
    single incorrect block. Later samples may detect one. -/
def reached (history : List (Fin 4)) (d : Nat) (xs : List (Fin 4)) :=
  ∃ ys, ys <+: xs ∧ d ≤ affected M history ys ∧ avoids M history ys

/-- If any index is incorrect at a prefix, at most three branches can
    survive there. The incorrect set may change after every choice.
    The event includes every possible stopping point at once. -/
theorem bound (history : List (Fin 4)) (n d : Nat) :
    hits (sequences n) (reached M history d) * 4^d ≤
      3^d * 4^n := by
  induction n generalizing history d with
  | zero =>
    cases d <;> simp [sequences,hits,reached,affected,avoids]
  | succ n ih =>
    cases d with
    | zero =>
      simp only [Nat.pow_zero, Nat.mul_one, Nat.one_mul, hits]
      exact Nat.le_trans List.countP_le_length (Nat.le_of_eq (size _))
    | succ d =>
      let event := reached M history (d+1)
      let branch := fun i => hits (sequences n) (fun xs => event (i :: xs))
      have split : hits (sequences (n+1)) event =
          branch 0 + (branch 1 + (branch 2 + branch 3)) := by
        simp [hits,sequences,List.countP_map,branch,Function.comp_def]
      rw [split, Nat.pow_succ 4 n, ← Nat.mul_assoc]
      classical
      let rest := if ∃ j, M history j then d else d+1
      have step (i xs) : event (i::xs) → ¬ M history i ∧ reached M (history ++ [i]) rest xs := by
        rintro ⟨(_|⟨a,ys⟩),le,many,miss⟩
        · simp [affected] at many
        obtain ⟨tail,eq⟩ := le
        obtain ⟨rfl,append⟩ := List.cons.inj eq
        rw [avoids] at miss
        rw [affected] at many
        refine ⟨miss.1,ys,⟨tail,append⟩,?_,miss.2⟩
        by_cases h : ∃ j, M history j <;> simpa [rest,h] using many
      have small (i) : branch i * 4^rest ≤ 3^rest * 4^n := by
        apply Nat.le_trans _ (ih (history ++ [i]) rest)
        apply Nat.mul_le_mul_right
        apply hits.mono
        exact fun xs ok => (step i xs ok).2
      have h0 := small 0
      have h1 := small 1
      have h2 := small 2
      have h3 := small 3
      by_cases active : ∃ j, M history j
      · simp only [rest, active, ↓reduceIte] at h0 h1 h2 h3
        obtain ⟨j,incorrect⟩ := active
        have never (xs) : ¬ event (j::xs) := fun e => (step j xs e).1 incorrect
        have zero : branch j * 4^d = 0 := by simp [branch,hits,never]
        rw [Nat.pow_succ 4 d, Nat.pow_succ 3 d, ← Nat.mul_assoc, Nat.mul_right_comm (3^d)]
        simp only [Nat.add_mul]
        have four : j = 0 ∨ j = 1 ∨ j = 2 ∨ j = 3 := by omega
        rcases four with rfl | rfl | rfl | rfl <;> omega
      · simp only [rest, active, ↓reduceIte] at h0 h1 h2 h3
        simp only [Nat.add_mul]
        omega

end Verity.Example.Audits
