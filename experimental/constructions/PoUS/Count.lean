import security.Proofs.Accounting.Space

/-! The count: how often a device that retains too little answers a fresh address.

    A COUNT over (memory, address): the memories of a family, each once, and every address. The payload
    and the salt are fixed outside the count and may be known to the device; the family is what the
    encoding leaves undetermined (one member once the encoding is a function: `Whole.lean`'s
    idealization makes it large). Three things are kept apart: the MEMORY M; the STATE the device
    retains before the address, `keep M`, any function of the memory with S bits; and what it OBTAINS
    between the address and the deadline, `got M i`, any function of the memory and the address with
    at most G values. Its reply is any function of the state, the address and what it obtained.

    This file imports Core's count (`Verity.Storage.fresh`) and nothing of the protocol. -/
set_option autoImplicit false
namespace Constructions.PoUS
open Verity Verity.Accounting Verity.Storage Verity.PoUS

/-- A memory: n words, each below q. -/
abbrev Memory (n q : Nat) := Fin n → Fin q

/-- A device. `keep`: the S bits it retains before the address. `got`: what it obtains after the
    address and before the deadline, a value in Γ: bits received, outcomes of decode tests, anything
    that varies with the memory. `answer`: its reply. Each is any function. -/
structure Device (n q S : Nat) (Γ : Type) where
  keep : Memory n q → Bits S
  got : Memory n q → Fin n → Γ
  answer : Bits S → Fin n → Γ → Fin q

variable {n q S : Nat} {Γ : Type}

/-- The device's reply at an address. -/
def Device.reply (D : Device n q S Γ) (M : Memory n q) (i : Fin n) : Fin q :=
  D.answer (D.keep M) i (D.got M i)

/-- The (memory, address) pairs that pass, over a family of memories and every address. -/
def passes (worlds : List (Memory n q)) (pass : Memory n q → Fin n → Bool) : Nat :=
  (worlds.map fun M => (List.finRange n).countP (pass M)).sum

/-- **A fresh address.** COUNT over a family of memories, each once, and every address. `pass` is any
    test that passes only replies equal to the memory's word (it may also ask for a deadline). If after
    each address the device obtains one of at most G values, then for every e the passing pairs are at
    most (n − (e+1)) for each memory, and e+1 for each of at most 2^S · G^n · (n·q+1)^e memories: those
    the state, what is obtained and e corrected words determine. No assumption. -/
theorem fresh_address (D : Device n q S Γ) (G : Nat)
    (limit : ∀ i, possibilities (fun _ : Memory n q => True) (fun M => D.got M i) G)
    (worlds : List (Memory n q)) (unique : worlds.Nodup) (pass : Memory n q → Fin n → Bool)
    (sound : ∀ M i, pass M i = true → D.reply M i = M i) (e : Nat) :
    passes worlds pass ≤ (n - (e+1)) * worlds.length + (e+1) * (2^S * G^n * (n*q+1)^e) := by
  have key := fresh (X := Unit) (K := Bits S × (Fin n → Γ)) (N := 2^S * G^n)
    (worlds.map fun M => (M,())) (unique.map _ fun a b ne h => ne (congrArg Prod.fst h))
    (fun w => (D.keep w.1,D.got w.1)) (fun k i => D.answer k.1 i (k.2 i)) (fun w => pass w.1) e
    (fun w i ok => sound w.1 i ok)
    ((bits _ _).pair (patterns _ _ G fun i =>
      let ⟨xs,few,mem⟩ := limit i
      ⟨xs,few,fun w _ => mem w.1 trivial⟩))
    (fun _ _ _ _ _ _ => rfl)
  rw [List.length_map] at key
  refine Nat.le_trans (Nat.le_of_eq ?_) key
  simp [passes,List.countP_flatMap,List.countP_map,List.map_map,Function.comp_def]

/-- The same in bits. With words of w bits, what is obtained within g bits, n·q + 1 ≤ 2^c and a
    family of at least 2^(S + n·g + e·c + s) memories, the passing pairs are at most a share
    1 − (e+1)/n · (1 − 2^-s) of all pairs, as `2^s · passing ≤ (2^s·(n − (e+1)) + (e+1)) · family`. -/
theorem fresh_address_bits (D : Device n q S Γ) (g c e s : Nat)
    (limit : ∀ i, possibilities (fun _ : Memory n q => True) (fun M => D.got M i) (2^g))
    (code : n*q+1 ≤ 2^c) (worlds : List (Memory n q)) (unique : worlds.Nodup)
    (large : 2^(S + n*g + e*c + s) ≤ worlds.length) (pass : Memory n q → Fin n → Bool)
    (sound : ∀ M i, pass M i = true → D.reply M i = M i) :
    2^s * passes worlds pass ≤ (2^s * (n - (e+1)) + (e+1)) * worlds.length := by
  have count := fresh_address D (2^g) limit worlds unique pass sound e
  have few : 2^s * (2^S * (2^g)^n * (n*q+1)^e) ≤ worlds.length := by
    refine Nat.le_trans ?_ large
    have a : (n*q+1)^e ≤ 2^(e*c) :=
      Nat.le_trans (Nat.pow_le_pow_left code e) (Nat.le_of_eq (by rw [← Nat.pow_mul,Nat.mul_comm]))
    have b : (2^g)^n = 2^(n*g) := by rw [Nat.mul_comm,Nat.pow_mul]
    calc 2^s * (2^S * (2^g)^n * (n*q+1)^e) ≤ 2^s * (2^S * 2^(n*g) * 2^(e*c)) := by
          rw [b]; exact Nat.mul_le_mul_left _ (Nat.mul_le_mul_left _ a)
      _ = 2^(S + n*g + e*c + s) := by simp [Nat.pow_add,Nat.mul_comm]
  calc 2^s * passes worlds pass
      ≤ 2^s * ((n - (e+1)) * worlds.length + (e+1) * (2^S * (2^g)^n * (n*q+1)^e)) :=
        Nat.mul_le_mul_left _ count
    _ = 2^s * (n - (e+1)) * worlds.length + (e+1) * (2^s * (2^S * (2^g)^n * (n*q+1)^e)) := by
        rw [Nat.mul_add,← Nat.mul_assoc (2^s) (n - (e+1)),Nat.mul_left_comm (2^s) (e+1)]
    _ ≤ 2^s * (n - (e+1)) * worlds.length + (e+1) * worlds.length :=
        Nat.add_le_add_left (Nat.mul_le_mul_left _ few) _
    _ = (2^s * (n - (e+1)) + (e+1)) * worlds.length := (Nat.add_mul _ _ _).symm

end Constructions.PoUS
