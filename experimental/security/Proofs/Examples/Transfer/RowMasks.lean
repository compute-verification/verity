import security.Proofs.Examples.Transfer.LongLaws

/-! Give each row and column a unique address consisting of two labels.
    Its mask is the XOR of two random vectors, one for each label.
    Within any pair of rows we can change their masks independently
    by editing only one component of the address. -/
set_option autoImplicit false
namespace Verity.Transfer.LongDot.Shared
open Verity Program Classical
open FullHash (raw)
variable {t m n b h : Nat}

abbrev Code (m b : Nat) := Fin m → Bool → Fin b
abbrev Source (t m n b : Nat) :=
  Fin t × ((Bool × Bool × Fin b × Fin n) ⊕ Fin m × Fin m)
abbrev Seed (t m n b : Nat) := Source t m n b → Bool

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

def project (sel : Bool → Bool) (v : Coin t m n) : Source t m n b :=
  (v.1,match v.2 with
    | .inl (side,i,k) => .inl (side,sel side,code i (sel side),k)
    | .inr cell => .inr cell)

def expand (z : Seed t m n b) : Tape t m n := fun v =>
  match v.2 with
  | .inl (side,i,k) =>
    z (v.1,.inl (side,false,code i false,k)) ^^ z (v.1,.inl (side,true,code i true,k))
  | .inr ij => z (v.1,.inr ij)

def tape (port : Layout t m n h) (x : Bits h) (z : Seed t m n b) :=
  applyMask port x (expand code z)

def output (port : Layout t m n h) (w : EdgeProducts.Draw (Source t m n b) h) :=
  table (tape code port w.1 w.2)

def axis (i : Cell t m) (side : Bool) := if side then i.2.2 else i.2.1

def visible (i j : Cell t m) (v : Coin t m n) : Prop :=
  match v.2 with
  | .inl (s,r,_) => r = axis i s ∨ r = axis j s
  | .inr _ => True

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
    (eq : project code sel u = project code sel v) : u = v := by
  rcases u with ⟨a,⟨s,r,k⟩|p⟩ <;> rcases v with ⟨a',⟨s',r',k'⟩|p'⟩ <;>
    simp [project] at eq ⊢
  · obtain ⟨rfl,rfl,_,e,rfl⟩ := eq
    simp [visible] at hu hv
    have := sep s
    grind
  exact eq

theorem values {z w : Tape t m n} {i j : Cell t m} {a : Slot n}
    (same : ∀ v, visible i j v → z v = w v) :
    value z i a = value w i a ∧ value z j a = value w j a := by
  have one (p : Cell t m) (h : p = i ∨ p = j) : value z p a = value w p a := by
    have l (k) := same (left p k) (by rcases h with rfl|rfl <;> simp [visible,left,axis])
    have r (k) := same (right p k) (by rcases h with rfl|rfl <;> simp [visible,right,axis])
    have e := sum_eq (i := p) a.1.val (fun k _ => ⟨l k,r k⟩)
    unfold value state prod
    rw [e,same (bias p) (by simp [visible,bias]),l,r]
  exact ⟨one i (.inl rfl),one j (.inr rfl)⟩

end Verity.Transfer.LongDot.Shared
