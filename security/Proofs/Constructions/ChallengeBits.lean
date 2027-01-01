module
public import constructions.Common.Count

public section
set_option autoImplicit false
namespace Constructions.Common
open Verity

private theorem bit_cases (n : Nat) (P : List Bool → Prop) :
    hits (seqs [false,true] (n+1)) P =
      hits (seqs [false,true] n) (fun l => P (false :: l)) +
      hits (seqs [false,true] n) (fun l => P (true :: l)) := by
  rw [seqs_succ,List.flatMap_cons,List.flatMap_cons,List.flatMap_nil,List.append_nil,
    hits_append,hits_map,hits_map]

theorem hits_start (word : List Bool) (n : Nat) :
    hits (seqs [false,true] (word.length+n)) (fun l => l.take word.length = word) = 2^n := by
  induction word with
  | nil =>
    rw [hits.all _ (by simp),length_seqs]
    simp
  | cons b word ih =>
    have never : hits (seqs [false,true] (word.length+n)) (fun _ => False) = 0 :=
      hits.zero _ (by simp)
    rw [List.length_cons,Nat.succ_add,bit_cases]
    cases b <;> simp [never,ih]

/-- After any event determined by the first n bits, each k-bit guess
succeeds on exactly one in 2^k continuations. The guess can depend on
the observed prefix. This count also covers impossible events. -/
theorem hits_predict {A : Type} (n k total : Nat) (space : n+k ≤ total)
    (view : List Bool → A) (causal : ∀ xs ys : List Bool, xs.length = total → ys.length = total →
      xs.take n = ys.take n → view xs = view ys)
    (event : A → Prop) (guess : A → List Bool) (width : ∀ a, (guess a).length = k) :
    2^k * hits (seqs [false,true] total) (fun xs =>
      event (view xs) ∧ (xs.drop n).take k = guess (view xs)) =
      hits (seqs [false,true] total) (fun xs => event (view xs)) := by
  induction n generalizing total view with
  | zero =>
    let a := view (List.replicate total false)
    have const (xs : List Bool) (hx : xs ∈ seqs [false,true] total) : view xs = a :=
      causal xs _ ((mem_seqs _).mp hx).1 (by simp) rfl
    by_cases h : event a
    · have all : hits (seqs [false,true] total) (fun xs => event (view xs)) =
          (seqs [false,true] total).length := hits.all _ (fun x hx => by rw [const x hx];exact h)
      rw [all,
        hits_congr _ (F := fun xs => xs.take (guess a).length = guess a)
          (fun x hx => by simp [const x hx,h,width]),length_seqs]
      have start := hits_start (guess a) (total-k)
      rw [show (guess a).length + (total-k) = total by rw [width];omega] at start
      rw [start,← Nat.pow_add,Nat.add_sub_of_le (by omega : k ≤ total)]
      rfl
    · rw [hits.zero _ (fun x hx => by simp [const x hx,h]),
        hits.zero _ (fun x hx => by simp [const x hx,h]),Nat.mul_zero]
  | succ n ih =>
    cases total with
    | zero => omega
    | succ t =>
      have step (b : Bool) := ih t (by omega) (fun l => view (b :: l))
        (fun xs ys hx hy same => causal _ _ (by simp [hx]) (by simp [hy]) (by simp [same]))
      rw [bit_cases,bit_cases,Nat.mul_add]
      exact (congrArg (· + _) (step false)).trans (congrArg (_ + ·) (step true))

end Constructions.Common
