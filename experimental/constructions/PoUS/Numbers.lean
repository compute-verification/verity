import constructions.PoUS.Headline

/-! Parameter points of the headline. Powers of 2^16448 stay symbolic: nothing here evaluates one. -/
set_option autoImplicit false
namespace Constructions.PoUS
open Verity Verity.Accounting

variable {Γ : Type}

theorem code_le {n a w : Nat} (h : n < 2^a) : n * 2^w + 1 ≤ 2^(a+w) :=
  calc n * 2^w + 1 ≤ n * 2^w + 2^w := Nat.add_le_add_left Nat.one_le_two_pow _
    _ = (n+1) * 2^w := (Nat.succ_mul _ _).symm
    _ ≤ 2^a * 2^w := Nat.mul_le_mul_right _ h
    _ = 2^(a+w) := (Nat.pow_add ..).symm

/-- **A point at which the bound means something**: 2^19 words of 16,448 bits and 105 probes, the
    deployed shape. COUNT, the headline's value at g = 128, e = 27,594 (a share 1/19 of the
    addresses), s = 128. A device that before each probe retains 8,101,957,840 bits, 93.95% of the
    memory's 8,623,489,024, and obtains 128 bits after each address passes all 105 probes on a share
    at most (1 − 27,595/2^19)^105 + 2^-128/2^1995 of (memory, addresses) pairs, which is under
    1% + 2^-128 (`valley_error`): over a family of all 2^(2^19 · 16,448) memories. -/
theorem valley (Sch : Scheme Nat) (D : List (Fin (2^19)) → Device (2^19) (2^16448) 8101957840 Γ)
    (limit : ∀ pre i, possibilities (fun _ : Memory (2^19) (2^16448) => True) (fun M => (D pre).got M i) (2^128))
    (worlds : List (Memory (2^19) (2^16448))) (unique : worlds.Nodup) (whole : 2^(2^19 * 16448) ≤ worlds.length)
    (clock : Memory (2^19) (2^16448) → List (Fin (2^19)) → Fin (2^19) → Nat × Nat) :
    2^128 * (worlds.map fun M =>
        audits (fun M pre => tested Sch (D pre) (fun M i => clock M pre i) M) M 105 []).sum ≤
      (2^128 * (2^19 - (27594+1))^105 + 1) * worlds.length :=
  headline Sch D 128 (20+16448) 20 27594 128 105 limit (code_le (by decide)) (by decide) worlds unique
    ((show 8101957840 + 2^19*128 + 27594*(20+16448) + (20*105 + 20*105) + 128 = 2^19*16448 from by decide) ▸ whole)
    clock

/-- (1 − 27,595/2^19)^105 ≤ 1%. -/
theorem valley_error : (2^19 - (27594+1))^105 * 100 ≤ (2^19)^105 := by decide

/-- **The deployed list's point**: 9 words of 16,448 bits and 8 probes. COUNT, the headline's value at
    e = 0. A device that retains 146,688 of the memory's 148,032 bits passes the audit on a share at
    most (8/9)^8 + 2^-128/9^8 of pairs, and (8/9)^8 is over 38% (`list_error`): a device short of one
    word is caught less than two times in three. The deployed check publishes no certificate at this
    point. -/
theorem list_point (Sch : Scheme Nat) (D : List (Fin 9) → Device 9 (2^16448) 146688 Γ)
    (limit : ∀ pre i, possibilities (fun _ : Memory 9 (2^16448) => True) (fun M => (D pre).got M i) (2^128))
    (worlds : List (Memory 9 (2^16448))) (unique : worlds.Nodup) (whole : 2^(9 * 16448) ≤ worlds.length)
    (clock : Memory 9 (2^16448) → List (Fin 9) → Fin 9 → Nat × Nat) :
    2^128 * (worlds.map fun M =>
        audits (fun M pre => tested Sch (D pre) (fun M i => clock M pre i) M) M 8 []).sum ≤
      (2^128 * (9 - (0+1))^8 + 1) * worlds.length :=
  headline Sch D 128 (4+16448) 4 0 128 8 limit (code_le (by decide)) (by decide) worlds unique
    ((show 146688 + 9*128 + 0*(4+16448) + (4*8 + 4*8) + 128 = 9*16448 from by decide) ▸ whole) clock

/-- (8/9)^8 > 38%. -/
theorem list_error : 38 * 9^8 ≤ 100 * (9 - (0+1))^8 := by decide

end Constructions.PoUS
