import constructions.PoUS.Sound
import constructions.PoUS.Audit

/-! The headline: the count of `Audit.lean` for the attester's test of `Protocol.lean`, which `checks`
    runs on every probe of an accepted run (`accepted`). -/
set_option autoImplicit false
namespace Constructions.PoUS
open Verity Verity.Accounting

variable {n q S : Nat} {Γ : Type}

/-- A memory as the checks read it. -/
def Memory.words (M : Memory n q) : List Nat := List.ofFn fun i => (M i).val

/-- The attester's test passes the device's reply at an address against the memory's digests, on the
    clock readings of that execution, and the reply and the memory's word are no collision of the
    digest. -/
def tested (Sch : Scheme Nat) (D : Device n q S Γ) (clock : Memory n q → Fin n → Nat × Nat)
    (M : Memory n q) (i : Fin n) : Bool :=
  probeOk Sch (M.words.map Sch.digest) i.val (D.reply M i).val (clock M i) &&
    !(decide (D.reply M i ≠ M i) && Sch.digest (D.reply M i).val == Sch.digest (M i).val)

/-- ONE execution; no assumption: a tested reply is the memory's word. -/
theorem tested_sound (Sch : Scheme Nat) (D : Device n q S Γ) (clock : Memory n q → Fin n → Nat × Nat)
    (M : Memory n q) (i : Fin n) (ok : tested Sch D clock M i = true) : D.reply M i = M i := by
  simp only [tested,probeOk,Memory.words,Bool.and_eq_true,beq_iff_eq,decide_eq_true_eq,List.getElem?_map,
    List.getElem?_ofFn,i.isLt,dite_true,Option.map_some,Option.some.injEq,Bool.not_eq_true',
    Bool.and_eq_false_iff,decide_eq_false_iff_not,Decidable.not_not] at ok
  rcases ok.2 with eq | ne
  · exact eq
  · exact absurd ok.1.1.1.symm (by simpa using ne)

theorem geom_le (n : Nat) : ∀ k, geom n k ≤ (n+1)^k
  | 0 => Nat.zero_le _
  | k+1 => by
    rw [geom,Nat.pow_succ,Nat.mul_comm ((n+1)^k),Nat.succ_mul,Nat.add_comm]
    exact Nat.add_le_add (Nat.mul_le_mul_left _ (geom_le n k)) (Nat.pow_pos (Nat.succ_pos n))

/-- **THE HEADLINE.** COUNT over a family of memories, each once, and every sequence of k addresses,
    each fresh and uniform; the payload and the salt are fixed and may be known to the device. Before
    each probe the device retains S bits (any function of the memory and the addresses so far); between
    the probe's address and the deadline it obtains at most g bits (any function of the memory and the
    addresses); it replies by any function. Against a family of at least
    2^(S + n·g + e·c + 2·a·k + s) memories of n words below q, with n·q + 1 ≤ 2^c and n + 1 ≤ 2^a: the
    (memory, addresses) pairs on which the attester's test passes every probe with no collision of the
    digest are at most a share (1 − (e+1)/n)^k + 2^-s / n^k of all pairs. The clock readings are any
    function of the execution. One fresh address is k = 1. -/
theorem headline (Sch : Scheme Nat) (D : List (Fin n) → Device n q S Γ) (g c a e s k : Nat)
    (limit : ∀ pre i, possibilities (fun _ : Memory n q => True) (fun M => (D pre).got M i) (2^g))
    (code : n*q+1 ≤ 2^c) (addr : n+1 ≤ 2^a) (worlds : List (Memory n q)) (unique : worlds.Nodup)
    (large : 2^(S + n*g + e*c + (a*k + a*k) + s) ≤ worlds.length)
    (clock : Memory n q → List (Fin n) → Fin n → Nat × Nat) :
    2^s * (worlds.map fun M => audits (fun M pre => tested Sch (D pre) (fun M i => clock M pre i) M) M k []).sum ≤
      (2^s * (n - (e+1))^k + 1) * worlds.length := by
  have count := audit D (2^g) limit worlds unique _
    (fun M pre i => tested_sound Sch (D pre) (fun M i => clock M pre i) M i) e k
  have h1 : n^k ≤ 2^(a*k) :=
    Nat.le_trans (Nat.pow_le_pow_left (Nat.le_of_succ_le addr) k) (Nat.le_of_eq (Nat.pow_mul ..).symm)
  have h2 : geom n k ≤ 2^(a*k) := Nat.le_trans (geom_le n k)
    (Nat.le_trans (Nat.pow_le_pow_left addr k) (Nat.le_of_eq (Nat.pow_mul ..).symm))
  have h3 : 2^S * (2^g)^n * (n*q+1)^e ≤ 2^(S + n*g + e*c) := by
    have x : (n*q+1)^e ≤ 2^(e*c) :=
      Nat.le_trans (Nat.pow_le_pow_left code e) (Nat.le_of_eq (by rw [← Nat.pow_mul,Nat.mul_comm]))
    have y : (2^g)^n = 2^(n*g) := by rw [← Nat.pow_mul,Nat.mul_comm]
    rw [y,Nat.pow_add,Nat.pow_add]
    exact Nat.mul_le_mul_left _ x
  have few : 2^s * (n^k * (geom n k * (2^S * (2^g)^n * (n*q+1)^e))) ≤ worlds.length := by
    refine Nat.le_trans ?_ large
    refine Nat.le_trans (Nat.mul_le_mul_left _ (Nat.mul_le_mul h1 (Nat.mul_le_mul h2 h3))) ?_
    rw [← Nat.pow_add,← Nat.pow_add,← Nat.pow_add]
    exact Nat.pow_le_pow_right (by decide) (by omega)
  calc 2^s * _ ≤ 2^s * ((n - (e+1))^k * worlds.length + n^k * (geom n k * (2^S * (2^g)^n * (n*q+1)^e))) :=
        Nat.mul_le_mul_left _ count
    _ = 2^s * (n - (e+1))^k * worlds.length + 2^s * (n^k * (geom n k * (2^S * (2^g)^n * (n*q+1)^e))) := by
        rw [Nat.mul_add,← Nat.mul_assoc (2^s)]
    _ ≤ 2^s * (n - (e+1))^k * worlds.length + worlds.length := Nat.add_le_add_left few _
    _ = (2^s * (n - (e+1))^k + 1) * worlds.length := by rw [Nat.add_mul,Nat.one_mul]

end Constructions.PoUS
