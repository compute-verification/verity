module

public import constructions.PoUS.Headline

/-! Parameter points of the headline. Powers of 2^16448 stay symbolic: nothing here evaluates one. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.PoUS
open Common Verity Verity.Accounting

variable {Γ : Type}

theorem code_le {n a w : Nat} (h : n < 2^a) : n * 2^w + 1 ≤ 2^(a+w) :=
  calc n * 2^w + 1 ≤ n * 2^w + 2^w := Nat.add_le_add_left Nat.one_le_two_pow _
    _ = (n+1) * 2^w := (Nat.succ_mul _ _).symm
    _ ≤ 2^a * 2^w := Nat.mul_le_mul_right _ h
    _ = 2^(a+w) := (Nat.pow_add ..).symm

set_option exponentiation.threshold 16448 in
/-- **A parameter point at which the bound means something**: 2^19 words of 16,448 bits, 105 probes.
    COUNT over all the memories, the headline's value at g = 128, e = 27,594 and s = 128. A device that
    retains 93.95% of the memory's bits before each probe passes on a share under 1% + 2^-128
    (`point_error`), and κ pairs more, those on which `findBreak` returns a break. -/
theorem point (Sch : Scheme Nat) (D : List (Fin (2^19)) → Device (2^19) (2^16448) 8101957840 Γ) {κ : Nat}
    (limit : ∀ pre i, possibilities (fun _ : Memory (2^19) (2^16448) => True) (fun M => (D pre).got M i) (2^128))
    (worlds : List (Memory (2^19) (2^16448))) (unique : worlds.Nodup) (whole : 2^(2^19 * 16448) ≤ worlds.length)
    (clock : Memory (2^19) (2^16448) → List (Fin (2^19)) → Fin (2^19) → Nat × Nat)
    (succeeds : hits (runs worlds 105) (Finder.Finds (findBreak Sch D clock)) ≤ κ) :
    2^128 * (worlds.map fun M =>
        audits (fun M pre => tested Sch (D pre) (fun M i => clock M pre i) M) M 105 []).sum ≤
      (2^128 * (2^19 - (27594+1))^105 + 1) * worlds.length + 2^128 * κ :=
  headline Sch D 128 (20+16448) 20 27594 128 105 limit (code_le (by decide)) (by decide) worlds unique
    ((show 8101957840 + 2^19*128 + 27594*(20+16448) + (20*105 + 20*105) + 128 = 2^19*16448 from by decide) ▸ whole)
    clock succeeds

/-- (1 − 27,595/2^19)^105 ≤ 1%. -/
theorem point_error : (2^19 - (27594+1))^105 * 100 ≤ (2^19)^105 := by decide

set_option exponentiation.threshold 16448 in
/-- **The deployed list's parameters**: 9 words of 16,448 bits, 8 probes. COUNT, the headline's value at
    e = 0: for a device that retains 146,688 of the memory's 148,032 bits the bound is a share
    (8/9)^8 + 2^-128/9^8, over 38% (`point_listed_error`), and κ pairs more, as in `point`. -/
theorem point_listed (Sch : Scheme Nat) (D : List (Fin 9) → Device 9 (2^16448) 146688 Γ) {κ : Nat}
    (limit : ∀ pre i, possibilities (fun _ : Memory 9 (2^16448) => True) (fun M => (D pre).got M i) (2^128))
    (worlds : List (Memory 9 (2^16448))) (unique : worlds.Nodup) (whole : 2^(9 * 16448) ≤ worlds.length)
    (clock : Memory 9 (2^16448) → List (Fin 9) → Fin 9 → Nat × Nat)
    (succeeds : hits (runs worlds 8) (Finder.Finds (findBreak Sch D clock)) ≤ κ) :
    2^128 * (worlds.map fun M =>
        audits (fun M pre => tested Sch (D pre) (fun M i => clock M pre i) M) M 8 []).sum ≤
      (2^128 * (9 - (0+1))^8 + 1) * worlds.length + 2^128 * κ :=
  headline Sch D 128 (4+16448) 4 0 128 8 limit (code_le (by decide)) (by decide) worlds unique
    ((show 146688 + 9*128 + 0*(4+16448) + (4*8 + 4*8) + 128 = 9*16448 from by decide) ▸ whole) clock succeeds

/-- (8/9)^8 > 38%. -/
theorem point_listed_error : 38 * 9^8 ≤ 100 * (9 - (0+1))^8 := by decide

end Constructions.PoUS
