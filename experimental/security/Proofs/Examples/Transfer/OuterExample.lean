module

public import security.Proofs.Transfer.Joint
public import security.Proofs.Transfer.LimitedReuse
public import security.Proofs.Examples.Transfer.Correspondence
public import security.Proofs.Examples.Transfer.Tiles
public import security.Proofs.Examples.Transfer.Support
public import security.Proofs.Examples.Transfer.ParityCircuit
public import security.Proofs.Examples.Transfer.Populated

/-! Every NAND of every outer product is hashed. The parties may share
arbitrary wires across the checked and private computations. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Transfer
open Verity Program InputComplexity Classical FullHash Outer
variable {t m n d num den h : Nat} {Y Z : Type} {C : CircuitDescription BitOp}

theorem hardness_at {ws : List (Draw t m n)} (u : Uniform ws)
    (tail : den * 15^(d+1) ≤ num * 16^(d+1)) :
    SizeLowerBound ws X T (t*(m*m) - d*(m*m+2*m)) num den := by
  intro E a fit small
  have lo := (outer_separated u d).hardness E a fit small
  apply Nat.le_of_mul_le_mul_left _ (Nat.pow_pos (by decide : 0 < 16) (n := d+1))
  rw [Nat.mul_left_comm]
  refine Nat.le_trans (Nat.mul_le_mul_left den lo) ?_
  rw [← Nat.mul_assoc,← Nat.mul_assoc,Nat.mul_comm _ num]
  exact Nat.mul_le_mul_right _ tail

/-- One proof for the actual function g. Both fixed and dynamic provers
    supply the same joint size premise on each family of draws. -/
theorem outer_transfer {ws : List (Draw t m n)} (u : Uniform ws)
    (tail : den * 15^(d+1) ≤ num * 16^(d+1))
    {G B : Nat} (room : G ≤ t*(m*m) - d*(m*m+2*m) + B)
    {b : Cost} (hc : 1 ≤ b.cLoc) (hk : 2 ≤ b.kLoc)
    (size : m*m ≤ b.cLoc) (ports : 2*m ≤ b.kLoc)
    (work : t*(m*m)+B ≤ b.cTot) (bits : t*(2*m)+2*B ≤ b.kTot)
    ⦃E : Draw t m n → Prop⦄ ⦃g : Draw t m n → Y → Bool⦄
    (run : Size X (Complexity.joint T g) G E)
    (large : num * ws.length < den * hits ws E) :
    DistributionalComm ws id ws X b E g :=
  (outer_reuse t m n).transfer (hardness_at u tail)
    (outer_simple (List.length_pos_of_mem (u.full ((fun _ => false),fun _ _ => false))) size ports)
    (B := B) (by simpa using room) hc hk work bits run large

/-- G is the actual cap. The low-communication comparator may use
additional gates. B is an upper bound on the remainder. -/
theorem hash_everything {ws : List (Draw t m n)} (u : Uniform ws)
    (tail : den * 15^(d+1) ≤ num * 16^(d+1))
    {B : Nat} (room : C.computedGates.length ≤ t*(m*m) - d*(m*m+2*m) + B)
    {b : Cost} (hc : 1 ≤ b.cLoc) (hk : 2 ≤ b.kLoc)
    (size : m*m ≤ b.cLoc) (ports : 2*m ≤ b.kLoc)
    (work : t*(m*m)+B ≤ b.cTot) (bits : t*(2*m)+2*B ≤ b.kTot)
    {Q : Draw t m n → (Y → Bool) → Prop}
    (ban : Task.Hard ws (Comm X · b) Q num den)
    (zs : List Z) {us : List (Tags (Addr t m) h)} (fresh : Uniform us)
    (tags : Z → Tags (Addr t m) h)
    (feed : Z → C.Gate → Input t m n) (pin : Z → Addr t m → C.Gate)
    (read : Z → Y → C.Gate) (reply : Z → Draw t m n → Tags (Addr t m) h) :
    Task.Joint (pairs ws (pairs zs us)) Prod.fst
      (fun p => let (w,z,u) := p
                verified (trace C (feed z) X w ∘ pin z) (T w) (tags z) u (reply z w))
      (fun p => trace C (feed p.2.1) X p.1 ∘ read p.2.1)
      Q (num*2^h + den) (den * 2^h) := by
  have corr := interactive_correspondence (C := C) ws X T zs fresh tags feed pin reply
  have result := corr.by_size (α := num) (task := id) read (Nat.le_refl _)
    (outer_transfer u tail room hc hk size ports work bits) ban
  rw [Nat.max_self, Nat.one_mul] at result
  exact result

namespace Example
abbrev rows := 1048576
abbrev side := 4096
abbrev groups := 64
abbrev widthQ := 34359738368
abbrev dataBits := widthQ * groups
abbrev cap := rows * (side * side)
abbrev remainder := 699 * (side * side + 2*side)
abbrev budget : Cost := ⟨side*side,2*side,cap+remainder,rows*(2*side)+2*remainder⟩
abbrev InputData := Draw rows side dataBits
abbrev Queries := Addr rows side
abbrev Challenge := Tags Queries 128
def Q (w : InputData) (y : Bits groups) := y = parity widthQ groups w.1

theorem prohibited {xs : List InputData} (u : Uniform xs) :
    Task.Hard xs (Comm X · budget) Q 1 (2^groups) := by
  let ix : Input rows side dataBits → Option (Fin dataBits) :=
    Sum.elim (Sum.elim some (fun _ => none)) (fun _ => none)
  refine parity_prohibited (w := widthQ) (r := groups) Prod.fst
    (fun i p => (flip i p.1,p.2)) ix ?_ (fun _ _ => rfl) ?_ u (by decide)
  · intro i p
    simp [FullHash.twice]
  · rintro i x ((j|b)|p) ne
    · have h : j ≠ i := by simpa [ix] using ne
      simp [X,raw,FullHash.flip,h]
    · rfl
    · rfl

theorem honest_fits : (@X rows side dataBits) ⟶[BitOp.eval,fun _ => True,cap] T :=
  select (tiles (c := side*side) (k := 2*side) (by decide) (by decide)).fits Sum.inr

theorem task_fits : (@X rows side dataBits) ⟶[BitOp.eval,fun _ => True,cap]
    (fun w => parity widthQ groups w.1) := by
  obtain ⟨D,b,f,r,ok⟩ := parity_alone widthQ groups
  exact ⟨D,Nat.le_trans b (by decide),Sum.inl ∘ f,r,fun w _ => ok w.1 trivial⟩

theorem end_to_end {xs : List InputData} (data : Uniform xs) (fits : C.computedGates.length ≤ cap)
    (zs : List Z) {us : List Challenge} (fresh : Uniform us) (tags : Z → Challenge)
    (feed : Z → C.Gate → Input rows side dataBits) (pin : Z → Queries → C.Gate)
    (read : Z → Fin groups → C.Gate) (reply : Z → InputData → Challenge) :
    Task.Joint (pairs xs (pairs zs us)) Prod.fst
      (fun p => let (w,z,u) := p
                verified (trace C (feed z) X w ∘ pin z) (T w) (tags z) u (reply z w))
      (fun p => trace C (feed p.2.1) X p.1 ∘ read p.2.1)
      Q (2^128 + 2^64) (2^64 * 2^128) := by
  have r := hash_everything (C := C) (B := remainder) data threshold
    (Nat.le_trans fits (by decide)) (by decide : 1 ≤ budget.cLoc) (by decide : 2 ≤ budget.kLoc)
    (by decide) (by decide) (by decide) (by decide)
    (prohibited data) zs fresh tags feed pin read reply
  simpa only [Nat.one_mul] using r

end Example
end Verity.Transfer
