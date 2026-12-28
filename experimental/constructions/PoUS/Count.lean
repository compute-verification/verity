import security.Proofs.Accounting.Space

/-! The count: the device, and how many memories it can answer at nearly every address. Three things
    are kept apart: the memory M; the state the device retains before the address, `keep M`, S bits;
    and what it obtains between the address and the deadline, `got M i`, at most G values. -/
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

/-- **Few memories are answered nearly everywhere.** COUNT over a family of memories, each once; no
    assumption. The memories on which all but e addresses pass are at most 2^S · G^n · (n·q+1)^e: those
    the state, what is obtained and e corrected words determine. -/
theorem high_few (D : Device n q S Γ) (G : Nat)
    (limit : ∀ i, possibilities (fun _ : Memory n q => True) (fun M => D.got M i) G)
    (worlds : List (Memory n q)) (unique : worlds.Nodup) (pass : Memory n q → Fin n → Bool)
    (sound : ∀ M i, pass M i = true → D.reply M i = M i) (e : Nat) :
    worlds.countP (fun M => high e (pass M)) ≤ 2^S * G^n * (n*q+1)^e := by
  have key := space (X := Unit) (K := Bits S × (Fin n → Γ)) (N := 2^S * G^n)
    (worlds.map fun M => (M,())) (unique.map _ fun a b ne h => ne (congrArg Prod.fst h))
    (fun w => (D.keep w.1,D.got w.1)) (fun k i => D.answer k.1 i (k.2 i)) (fun w => pass w.1) e
    (fun w i ok => sound w.1 i ok)
    ((bits _ _).pair (patterns _ _ G fun i =>
      let ⟨xs,few,mem⟩ := limit i
      ⟨xs,few,fun w _ => mem w.1 trivial⟩))
    (fun _ _ _ _ _ _ => rfl)
  simpa [List.countP_map,Function.comp_def] using key

end Constructions.PoUS
