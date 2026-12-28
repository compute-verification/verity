import constructions.PoUS.Sound
import constructions.PoUS.Count

/-! The headline: the count of `Count.lean` for the attester's test of `Protocol.lean`, which `checks`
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

/-- **THE HEADLINE.** COUNT over a family of memories, each once, and a fresh uniform address; the
    payload and the salt are fixed and may be known to the device. A device that retains S bits
    before the address (any function of the memory), obtains at most g bits between the address and
    the deadline (any function of the memory and the address) and replies by any function, against a
    family of at least 2^(S + n·g + e·c + s) memories of n words below q, n·q + 1 ≤ 2^c: the pairs on
    which the attester's test passes with no collision of the digest are at most a share
    1 − (e+1)/n · (1 − 2^-s) of all pairs. The clock readings are any function of the execution. -/
theorem headline (Sch : Scheme Nat) (D : Device n q S Γ) (g c e s : Nat)
    (limit : ∀ i, possibilities (fun _ : Memory n q => True) (fun M => D.got M i) (2^g))
    (code : n*q+1 ≤ 2^c) (worlds : List (Memory n q)) (unique : worlds.Nodup)
    (large : 2^(S + n*g + e*c + s) ≤ worlds.length) (clock : Memory n q → Fin n → Nat × Nat) :
    2^s * passes worlds (tested Sch D clock) ≤ (2^s * (n - (e+1)) + (e+1)) * worlds.length :=
  fresh_address_bits D g c e s limit code worlds unique large _ (tested_sound Sch D clock)

end Constructions.PoUS
