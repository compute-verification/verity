module

public import security.Proofs.Examples.Transfer.LongLaws

/-! Give each row and column a unique address consisting of two labels.
    Its mask is the XOR of two random vectors, one for each label.
    Within any pair of rows we can change their masks independently
    by editing only one component of the address. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Transfer.LongDot.Shared
open Verity Program Classical
open FullHash (raw)
variable {t m n b h : Nat}

abbrev Code (m b : Nat) := Fin m → Bool → Fin b
abbrev Source (t n b : Nat) := Fin t × Bool × Bool × Fin b × (Fin n ⊕ Unit)
abbrev Seed (t n b : Nat) := Source t n b → Bool

instance instListedUnit : FullHash.Listed Unit := ⟨[()],by simp⟩

/-- Explicit labels for all m ≤ b². -/
def label (fits : m ≤ b*b) (i : Fin m) (part : Bool) : Fin b :=
  have pos := Nat.pos_of_mul_pos_left (Nat.lt_of_le_of_lt (Nat.zero_le i.val)
    (Nat.lt_of_lt_of_le i.isLt fits))
  if part then ⟨i.val / b,(Nat.div_lt_iff_lt_mul pos).mpr (Nat.lt_of_lt_of_le i.isLt fits)⟩
  else ⟨i.val % b,Nat.mod_lt _ pos⟩

theorem labels (fits : m ≤ b*b) : Function.Injective (label fits) := by
  intro i j eq
  have a : i.val / b = j.val / b := congrArg Fin.val (congrFun eq true)
  have c : i.val % b = j.val % b := congrArg Fin.val (congrFun eq false)
  exact Fin.ext (by rw [← Nat.mod_add_div i.val b,a,c,Nat.mod_add_div])

variable (code : Code m b)

def axis (i : Cell t m) (side : Bool) := if side then i.2.2 else i.2.1

/-- For any two distinct cells in a matrix, choose an axis on
    which they differ. -/
def axisFor (i j : Cell t m) := decide (i.2.1 = j.2.1)

theorem apart (i j : Cell t m) (h : axis i (axisFor i j) = axis j (axisFor i j)) :
    i.2 = j.2 := by
  by_cases e : i.2.1 = j.2.1
  · exact Prod.ext e (by simpa [axis,axisFor,e] using h)
  simp [axis,axisFor,e] at h

def project (sel : Bool → Bool) (d : Bool) (v : Coin t m n) : Source t n b :=
  (v.1,match v.2 with
    | .inl (s,i,k) => (s,sel s,code i (sel s),.inl k)
    | .inr ij => (d,sel d,code (axis (v.1,ij) d) (sel d),.inr ()))

def line (z : Seed t n b) (r : Fin t) (s : Bool) (i : Fin m) (k : Fin n ⊕ Unit) :=
  z (r,s,false,code i false,k) ^^ z (r,s,true,code i true,k)

def startBit (z : Seed t n b) (i : Cell t m) :=
  line code z i.1 false i.2.1 (.inr ()) ^^ line code z i.1 true i.2.2 (.inr ())

def expand (z : Seed t n b) : Tape t m n := fun v =>
  match v.2 with
  | .inl (side,i,k) => line code z v.1 side i (.inl k)
  | .inr ij => startBit code z (v.1,ij)

def tape (port : Layout t m n h) (x : Bits h) (z : Seed t n b) :=
  applyMask port x (expand code z)

def output (port : Layout t m n h) (w : EdgeProducts.Draw (Source t n b) h) :=
  table (tape code port w.1 w.2)

def visible (i j : Cell t m) (v : Coin t m n) : Prop :=
  match v.2 with
  | .inl (s,r,_) => r = axis i s ∨ r = axis j s
  | .inr a => (v.1,a) = i ∨ (v.1,a) = j

theorem choose_axis (inj : Function.Injective code) (i j : Cell t m) :
    ∃ sel : Bool → Bool, ∀ s,
      code (axis i s) (sel s) = code (axis j s) (sel s) → axis i s = axis j s := by
  have each (s) : ∃ a, code (axis i s) a = code (axis j s) a → axis i s = axis j s := by
    by_cases same : axis i s = axis j s
    · exact ⟨false,fun _ => same⟩
    obtain ⟨a,diff⟩ := not_forall.mp (mt (fun h => inj (funext h)) same)
    exact ⟨a,fun e => False.elim (diff e)⟩
  exact ⟨fun s => (each s).choose,fun s => (each s).choose_spec⟩

theorem injective (i j : Cell t m) (sel : Bool → Bool)
    (sep : ∀ s, code (axis i s) (sel s) = code (axis j s) (sel s) → axis i s = axis j s)
    {u v : Coin t m n} (hu : visible i j u) (hv : visible i j v)
    (eq : project code sel (axisFor i j) u = project code sel (axisFor i j) v) : u = v := by
  rcases u with ⟨a,⟨s,r,k⟩|p⟩ <;> rcases v with ⟨a',⟨s',r',k'⟩|p'⟩ <;>
    simp [project] at eq ⊢
  · obtain ⟨rfl,rfl,_,e,rfl⟩ := eq
    simp [visible] at hu hv
    have := sep s
    grind
  obtain ⟨e,tag⟩ := eq
  change (a,p) = i ∨ (a,p) = j at hu
  change (a',p') = i ∨ (a',p') = j at hv
  have same : (a,p) = (a',p') := by
    rcases hu with hi|hi <;> rcases hv with hj|hj <;> rw [hi,hj] at tag ⊢
    · exact Prod.ext (by rw [← hi,← hj]; exact e) (apart i j (sep _ tag))
    · exact Prod.ext (by rw [← hi,← hj]; exact e) (apart i j (sep _ tag.symm)).symm
  exact Prod.mk.inj same

theorem values {z w : Tape t m n} {i j : Cell t m} {a : Slot n}
    (same : ∀ v, visible i j v → z v = w v) :
    value z i a = value w i a ∧ value z j a = value w j a := by
  have one (p : Cell t m) (h : p = i ∨ p = j) : value z p a = value w p a := by
    have l (k) := same (left p k) (by rcases h with rfl|rfl <;> simp [visible,left,axis])
    have r (k) := same (right p k) (by rcases h with rfl|rfl <;> simp [visible,right,axis])
    have e := sum_eq (i := p) a.1.val (fun k _ => ⟨l k,r k⟩)
    unfold value state prod
    rw [e,same (bias p) (by simp [visible,bias,h]),l,r]
  exact ⟨one i (.inl rfl),one j (.inr rfl)⟩

end Verity.Transfer.LongDot.Shared
