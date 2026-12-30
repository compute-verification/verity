module

public import evidence.Proofs.Accounting.Bandwidth

@[expose] public section
set_option backward.privateInPublic true
set_option backward.privateInPublic.warn false

namespace Verity.Store

/- Interpret the existing signed sketch via the low byte of its first
    32-bit sum. Each coefficient is +1 or −1 modulo 256. -/
private def unsigned {n : Nat} (x : Bits n) : Int :=
  ((List.finRange n).map fun i => if x i then 2^i.val else (0 : Int)).sum

private theorem shift {n : Nat} (x : Bits (n+1)) :
    unsigned x = (if x 0 then 1 else 0) + 2 * unsigned (x ∘ Fin.succ) := by
  unfold unsigned
  rw [List.finRange_succ,List.map_cons,List.sum_cons,List.map_map]
  simp only [Fin.val_zero,Int.pow_zero,Function.comp_apply]
  apply congrArg (fun v : Int => (if x 0 then 1 else 0) + v)
  induction List.finRange n with
  | nil => simp
  | cons i xs ih =>
    simp only [List.map_cons,List.sum_cons,ih,Int.mul_add,Function.comp_apply,Fin.val_succ,Int.pow_succ]
    split <;> omega

private theorem bounds {n : Nat} (x : Bits n) : 0 ≤ unsigned x ∧ unsigned x < 2^n := by
  induction n with
  | zero => simp [unsigned]
  | succ n ih =>
    have := ih (x ∘ Fin.succ)
    rw [shift,Int.pow_succ]
    split <;> omega

private theorem unique {n : Nat} (x y : Bits n) (h : unsigned x = unsigned y) : x = y := by
  induction n with
  | zero => exact funext fun i => Fin.elim0 i
  | succ n ih =>
    rw [shift,shift y] at h
    funext i
    cases i using Fin.cases with
    | zero => cases h1 : x 0 <;> cases h2 : y 0 <;> simp [h1,h2] at h ⊢ <;> omega
    | succ i =>
      exact congrFun (ih (x ∘ Fin.succ) (y ∘ Fin.succ) (by split at h <;> split at h <;> omega)) i

private def asInt (b : Bits 8) := if b 7 then unsigned b - 256 else unsigned b

private theorem byte_unique (x y : Bits 8) (h : asInt x % 256 = asInt y % 256) : x = y := by
  have := bounds x
  have hy := bounds y
  apply unique
  unfold asInt at h
  split at h <;> split at h <;> omega

private theorem lowByte {x y : Int}
    (h : ∀ i : Fin 32, (x % 2^32).toNat.testBit i.val = (y % 2^32).toNat.testBit i.val) :
    x % 256 = y % 256 := by
  have eq : ((x % 2^32).toNat % 2^8) = ((y % 2^32).toNat % 2^8) := by
    apply Nat.eq_of_testBit_eq
    intro i
    rw [Nat.testBit_mod_two_pow,Nat.testBit_mod_two_pow]
    by_cases hi : i < 8
    · rw [h ⟨i,by omega⟩]
    · simp [hi]
  omega

private def line (s : Bits 8) (x : Data) (g : Fin 2) (j : Fin 4) :=
  if s (block 0 j) then -asInt (x (block g j)) else asInt (x (block g j))

private def total (s : Bits 8) (x : Data) (g : Fin 2) :=
  ((List.finRange 4).map (line s x g)).sum

private theorem low {x y : Data} {s : Bits 8}
    (eq : (receipts x s).get = (receipts y s).get) (g : Fin 2) :
    total s x g % 256 = total s y g % 256 := by
  let p := plan s g
  have inv : plan s p = g := by
    unfold p plan
    cases h : s 0 <;> simp
    revert g
    decide
  have table := congrArg (fun b => word (n := 2) (w := 73) b p) eq
  simp only [receipts,word_pack,inv] at table
  have rows : (pack (sketch s (opening x g).get)).get =
      (pack (sketch s (opening y g).get)).get := by
    funext i
    have r := congrFun table ⟨9+i.val,by omega⟩
    simp only [receipt,get_ofFn] at r
    have h : ¬ 9+i.val < 8 := by omega
    have hh : ¬ 9+i.val = 8 := by omega
    simp only [dite_eq_right h,ite_eq_right hh] at r
    have same : (⟨9+i.val-9,by omega⟩ : Fin 64) = i := by ext; simp
    rw [same] at r
    exact r
  have first := congrArg (fun b => word (n := 2) (w := 32) b 0) rows
  simp only [word_pack,sketch,get_ofFn,opening] at first
  exact lowByte (fun i => congrFun first i)

/-- For any fixed seed, one receipt for each of the two positions, plus
    three bytes from each, specifies the whole registered store. -/
theorem sketch_identifies {x y : Data} {s : Bits 8}
    (eq : (receipts x s).get = (receipts y s).get)
    (known : ∀ g : Fin 2, ∀ j : Fin 3, x (block g j.succ) = y (block g j.succ)) :
    x = y := by
  have head (g : Fin 2) : x (block g 0) = y (block g 0) := by
    have h := low eq g
    have tail : line s x g ∘ Fin.succ = line s y g ∘ (Fin.succ (n := 3)) := by
      funext j
      simp only [Function.comp_apply,line,known]
    unfold total at h
    rw [List.finRange_succ,List.map_cons,List.map_cons,List.sum_cons,List.sum_cons,
      List.map_map,List.map_map,tail] at h
    apply byte_unique
    unfold line at h
    split at h <;> omega
  have all (g : Fin 2) (j : Fin 4) : x (block g j) = y (block g j) := by
    cases j using Fin.cases with
    | zero => exact head g
    | succ j => exact known g j
  funext i
  let g : Fin 2 := ⟨i.val/4,by omega⟩
  let j : Fin 4 := ⟨i.val%4,by omega⟩
  have e : block g j = i := Fin.ext (Nat.div_add_mod i.val 4)
  exact e ▸ all g j

end Verity.Store
