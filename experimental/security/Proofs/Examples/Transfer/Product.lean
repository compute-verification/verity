module

public import security.Proofs.Transfer.Finite
public import verity.circuits.Program

/-! One independently salted tile computes a two-bit row times an
arbitrary number of two-bit columns over the binary field. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Transfer.FullHash
open Verity
variable {t m n : Nat}

abbrev Salt (m : Nat) := Bool ⊕ (Fin m × Bool)
abbrev Tape (t m : Nat) := Fin t → Salt m → Bool
abbrev Slot (m : Nat) := Fin m × Fin 6
abbrev Index (t m : Nat) := Fin t × Slot m
abbrev Row (t n : Nat) := Fin t → Bool → Fin n
abbrev Port (t m n : Nat) := (Fin n ⊕ Bool) ⊕ (Fin t × Salt m)

def raw (x : Bits n) := Sum.elim x (id : Bool → Bool)
def inputs (x : Bits n) (r : Tape t m) : Port t m n → Bool :=
  Sum.elim (raw x) fun p => r p.1 p.2

/-- XOR the private row into the two left mask bits. The same map
converts original challenges into effective operands and back. -/
def shift (row : Row t n) (x : Bits n) (r : Tape t m) : Tape t m :=
  fun i => Sum.elim (fun b => x (row i b) ^^ r i (.inl b)) (fun p => r i (.inr p))

theorem cancel (row : Row t n) (x : Bits n) (r : Tape t m) :
    shift row x (shift row x r) = r := by
  funext i k
  rcases k with b|p
  · simp [shift]
  · rfl

def nand (a b : Bool) := !(a && b)

/-- Two product leaves and the four NANDs of their parity. -/
def six (w z v u : Bool) (k : Fin 6) : Bool :=
  let a := nand w v
  let b := nand z u
  let h := nand a b
  let c := nand a h
  let d := nand b h
  if k = 0 then a else if k = 1 then b else if k = 2 then h else
  if k = 3 then c else if k = 4 then d else nand c d

theorem dot : ∀ w z v u, six w z v u 5 = ((w && v) ^^ (z && u)) := by decide

def tile (s : Salt m → Bool) (p : Slot m) :=
  six (s (.inl false)) (s (.inl true)) (s (.inr (p.1,false))) (s (.inr (p.1,true))) p.2

def required (r : Tape t m) (i : Index t m) := tile (r i.1) i.2

abbrev Probe := Bool × Bool × Bool × Bool
def bits := [false,true]
def probes : List Probe := pairs bits (pairs bits (pairs bits bits))
theorem num_probes : probes.length = 16 := by decide
theorem probes_all (p : Probe) : p ∈ probes := by
  obtain ⟨a,b,c,d⟩ := p
  cases a <;> cases b <;> cases c <;> cases d <;> simp [bits,probes]

def alter (s : Salt m → Bool) (j : Fin m) (p : Probe) : Salt m → Bool :=
  Sum.elim (fun b => s (.inl b) ^^ (if b then p.2.1 else p.1))
    (fun k => if k.1 = j then s (.inr k) ^^ (if k.2 then p.2.2.2 else p.2.2.1)
              else s (.inr k))

def move (i : Fin t) (j : Fin m) (p : Probe) (r : Tape t m) : Tape t m :=
  fun k => if k = i then alter (r k) j p else r k

theorem move_twice (i : Fin t) (j : Fin m) (p : Probe) (r : Tape t m) :
    move i j p (move i j p r) = r := by
  funext k b
  by_cases eq : k = i
  · subst k
    rcases b with a|a
    · simp [move,alter]
    · by_cases h : a.1 = j <;> simp [move,alter,h]
  · simp [move,eq]

def probeAt (s : Salt m → Bool) (j : Fin m) (a b c d : Bool) : Probe :=
  (s (.inl false) ^^ a, s (.inl true) ^^ b,
   s (.inr (j,false)) ^^ c, s (.inr (j,true)) ^^ d)

def setFour (s : Salt m → Bool) (j : Fin m) (a b c d : Bool) :=
  alter s j (probeAt s j a b c d)

@[simp] theorem test_six (s : Salt m → Bool) (j : Fin m) (a b c d : Bool) (k : Fin 6) :
    tile (setFour s j a b c d) (j,k) = six a b c d k := by
  simp [tile,setFour,alter,probeAt]

private theorem varies : ∀ k : Fin 6, ∀ z : Bool,
    ¬ ∀ c d, six true true c d k = z := by decide
private theorem differ : ∀ k l : Fin 6, (∀ a b c d, six a b c d k = six a b c d l) → k = l :=
  by decide
private theorem not_column : ∀ k : Fin 6, ∀ e : Bool,
    ¬ ∀ a b c d, six a b c d k = (if e then d else c) := by decide

/-- A slot varies on its four-bit test even if the two effective
row bits are held at one. -/
theorem changing (s : Salt m → Bool) (j : Fin m) (k : Fin 6) (v : Bool) :
    ¬ ∀ p, tile (alter s j p) (j,k) = v := by
  intro eq
  apply varies k v
  intro c d
  rw [← test_six s j]
  exact eq _

theorem distinguish (s : Salt m → Bool) (j : Fin m) (k : Fin 6) (q : Slot m)
    (eq : ∀ p, tile (alter s j p) (j,k) = tile (alter s j p) q) : (j,k) = q := by
  obtain ⟨l,h⟩ := q
  by_cases same : l = j
  · subst l
    refine Prod.ext rfl (differ k h ?_)
    intro a b c d
    rw [← test_six s j,← test_six s j]
    exact eq _
  · exfalso
    apply varies k (six true true (s (.inr (l,false))) (s (.inr (l,true))) h)
    intro c d
    rw [← test_six s j]
    exact (eq (probeAt s j true true c d)).trans (by simp [tile,alter,probeAt,same])

/-- No slot can come from an original challenge bit. The two mask
bits in the original experiment may each have either polarity. -/
theorem differs_raw (s : Salt m → Bool) (j : Fin m) (k : Fin 6)
    (q : Salt m) (x : Bool → Bool) :
    ¬ ∀ p, tile (alter s j p) (j,k) =
      Sum.elim (fun b => x b ^^ alter s j p (.inl b)) (fun v => alter s j p (.inr v)) q := by
  intro eq
  rcases q with b|⟨l,b⟩
  · apply varies k (x b ^^ true)
    intro c d
    rw [← test_six s j]
    exact (eq (probeAt s j true true c d)).trans (by cases b <;> simp [alter,probeAt])
  · by_cases same : l = j
    · subst l
      apply not_column k b
      intro a z c d
      rw [← test_six s j]
      exact (eq (probeAt s j a z c d)).trans (by cases b <;> simp [alter,probeAt])
    · apply changing s j k (s (.inr (l,b)))
      intro p
      exact (eq p).trans (by simp [alter,same])

end Verity.Transfer.FullHash
