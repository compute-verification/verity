import constructions.PoUS.Numbers

/-! What is open, each as an exact statement with what is proved toward it and the theorem that would
    use it. -/
set_option autoImplicit false
namespace Constructions.PoUS
open Verity Verity.Accounting Verity.PoUS

variable {n q S : Nat} {Γ : Type}

/-! 1. The bound for THIS encoding. A payload and a salt have one encoded memory (`one_memory`), so the
    family the headline counts over has one member and its `large` fails: no count over memories says
    anything about the deployed encoding. What would is a statement about one memory and the devices
    a stated machine can be within the deadline. Core has no machine, so the set of devices is a
    parameter here; it is a restriction on the adversary's computation and belongs in no headline. -/

/-- To prove, for the deployed encoding's memory M of a payload under a salt and the set `feasible` of
    devices that retain S bits and that a stated machine runs between an address and the deadline:
    no feasible device answers all but e addresses. -/
def Applies (feasible : Device n q S Γ → Prop) (M : Memory n q) (e : Nat) : Prop :=
  ∀ D : Device n q S Γ, feasible D → ∀ pass : Fin n → Bool, (∀ i, pass i = true → D.reply M i = M i) →
    high e pass = false

theorem never_high (e : Nat) (pass : Memory n q → List (Fin n) → Fin n → Bool) (M : Memory n q)
    (low : ∀ pre, high e (pass M pre) = false) : ∀ (k : Nat) (pre : List (Fin n)), highs e pass M k pre = 0
  | 0, _ => rfl
  | k+1, pre => by
    rw [highs,low pre]
    simp [never_high e pass M low k,sum_const]

/-- The caller. ONE memory, a COUNT over its address sequences: under `Applies`, a device that is
    feasible before every probe passes k probes on at most (n − (e+1))^k of the n^k sequences. -/
theorem applies (feasible : Device n q S Γ → Prop) (M : Memory n q) (e k : Nat) (open_ : Applies feasible M e)
    (D : List (Fin n) → Device n q S Γ) (ok : ∀ pre, feasible (D pre))
    (pass : Memory n q → List (Fin n) → Fin n → Bool)
    (sound : ∀ pre i, pass M pre i = true → (D pre).reply M i = M i) :
    audits pass M k [] ≤ (n - (e+1))^k := by
  have split := audits_split e pass M k []
  rwa [never_high e pass M (fun pre => open_ (D pre) (ok pre) _ (sound pre)) k [],Nat.mul_zero,Nat.add_zero] at split

/-! 2. Decode tests at their true price. `high_few` charges what a device obtains after the address at
    its number of values: T tests of "is this the word at that address", each chosen from the
    outcomes before it, are 2^T values, T bits an address. A test that fails tells almost nothing,
    and one that succeeds is named by its position among the T: the price should be near
    2·log2(T+1) bits an address. -/

/-- A device whose steps after the address are T decode tests, each chosen from its state, the
    address and the outcomes so far. -/
structure Tester (n q S T : Nat) where
  keep : Memory n q → Bits S
  test : Bits S → Fin n → List Bool → Fin n × Fin q
  answer : Bits S → Fin n → List Bool → Fin q

/-- The outcomes of a tester's first t tests. -/
def Tester.outcomes {T : Nat} (D : Tester n q S T) (M : Memory n q) (i : Fin n) : Nat → List Bool
  | 0 => []
  | t+1 => D.outcomes M i t ++
      [decide (M (D.test (D.keep M) i (D.outcomes M i t)).1 = (D.test (D.keep M) i (D.outcomes M i t)).2)]

def Tester.reply {T : Nat} (D : Tester n q S T) (M : Memory n q) (i : Fin n) : Fin q :=
  D.answer (D.keep M) i (D.outcomes M i T)

/-- To prove: the memories a tester answers at all but e addresses are at most
    2^S · (T+1)^(2n) · (n·q+1)^e. -/
def SharpTests (n q S T e : Nat) : Prop :=
  ∀ (D : Tester n q S T) (worlds : List (Memory n q)), worlds.Nodup → ∀ pass : Memory n q → Fin n → Bool,
    (∀ M i, pass M i = true → D.reply M i = M i) →
    worlds.countP (fun M => high e (pass M)) ≤ 2^S * (T+1)^(2*n) * (n*q+1)^e

/-- The caller: the audit's count with (T+1)^(2n) in place of G^n. -/
theorem sharp_audit {T : Nat} (e k : Nat) (sharp : SharpTests n q S T e) (D : List (Fin n) → Tester n q S T)
    (worlds : List (Memory n q)) (unique : worlds.Nodup) (pass : Memory n q → List (Fin n) → Fin n → Bool)
    (sound : ∀ M pre i, pass M pre i = true → (D pre).reply M i = M i) :
    (worlds.map fun M => audits pass M k []).sum ≤
      (n - (e+1))^k * worlds.length + n^k * (geom n k * (2^S * (T+1)^(2*n) * (n*q+1)^e)) :=
  audit_of e pass worlds _ (fun pre => sharp (D pre) worlds unique (fun M => pass M pre) (fun M => sound M pre)) k

end Constructions.PoUS
