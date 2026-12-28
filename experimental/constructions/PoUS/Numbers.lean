import constructions.PoUS.Headline

/-! Parameter points of the headline. Powers stay symbolic: nothing here evaluates one. -/
set_option autoImplicit false
namespace Constructions.PoUS
open Verity Verity.Accounting

variable {Γ : Type}

theorem code_le {n a w : Nat} (h : n < 2^a) : n * 2^w + 1 ≤ 2^(a+w) :=
  calc n * 2^w + 1 ≤ n * 2^w + 2^w := Nat.add_le_add_left Nat.one_le_two_pow _
    _ = (n+1) * 2^w := (Nat.succ_mul _ _).symm
    _ ≤ 2^a * 2^w := Nat.mul_le_mul_right _ h
    _ = 2^(a+w) := (Nat.pow_add ..).symm

/-- **A point at which the bound means something**: 2^19 words of 16,448 bits, the deployed shape.
    COUNT, the headline's value at g = 128, e = 27,594 (a share 1/19 of the addresses), s = 128. A
    device that retains 8,101,962,040 bits, 93.95% of the memory's 8,623,489,024, and obtains 128
    bits after the address passes a fresh address on a share at most 1 − 27,595/2^19 · (1 − 2^-128)
    of (memory, address) pairs, under 18.05/19: over a family of all 2^(2^19 · 16,448) memories. -/
theorem valley (Sch : Scheme Nat) (D : Device (2^19) (2^16448) 8101962040 Γ)
    (limit : ∀ i, possibilities (fun _ : Memory (2^19) (2^16448) => True) (fun M => D.got M i) (2^128))
    (worlds : List (Memory (2^19) (2^16448))) (unique : worlds.Nodup)
    (whole : 2^(2^19 * 16448) ≤ worlds.length) (clock : Memory (2^19) (2^16448) → Fin (2^19) → Nat × Nat) :
    2^128 * passes worlds (tested Sch D clock) ≤ (2^128 * (2^19 - (27594+1)) + (27594+1)) * worlds.length :=
  headline Sch D 128 (20+16448) 27594 128 limit (code_le (by decide)) worlds unique
    ((show 8101962040 + 2^19*128 + 27594*(20+16448) + 128 = 2^19*16448 from by decide) ▸ whole) clock

/-- **The deployed list's point**: 9 words of 16,448 bits. COUNT, the headline's value at e = 0. A
    device that retains 146,752 of the memory's 148,032 bits passes a fresh address on a share at
    most 8/9 + 2^-128/9: all the bound says there is that a device short of one word misses one
    address in nine. The deployed check publishes no certificate at this point. -/
theorem list_point (Sch : Scheme Nat) (D : Device 9 (2^16448) 146752 Γ)
    (limit : ∀ i, possibilities (fun _ : Memory 9 (2^16448) => True) (fun M => D.got M i) (2^128))
    (worlds : List (Memory 9 (2^16448))) (unique : worlds.Nodup)
    (whole : 2^(9 * 16448) ≤ worlds.length) (clock : Memory 9 (2^16448) → Fin 9 → Nat × Nat) :
    2^128 * passes worlds (tested Sch D clock) ≤ (2^128 * (9 - (0+1)) + (0+1)) * worlds.length :=
  headline Sch D 128 (4+16448) 0 128 limit (code_le (by decide)) worlds unique
    ((show 146752 + 9*128 + 0*(4+16448) + 128 = 9*16448 from by decide) ▸ whole) clock

end Constructions.PoUS
