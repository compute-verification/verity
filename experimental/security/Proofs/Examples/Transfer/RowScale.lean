module

public import security.Proofs.Examples.Transfer.LongHardness
public import security.Proofs.Examples.Transfer.RowCost
public import security.Proofs.Examples.Transfer.RowTests

/-! The gate cost of the two-bank construction. Compare the cost of the
    honest circuit with the checkpoint lower bound. Then ask how small
    the table can be for this particular sufficient inequality. -/

@[expose] public section
set_option autoImplicit false

namespace Verity.Transfer.LongDot.Shared.Example
open Program EdgeProducts

abbrev tiles := 2^13
abbrev side := 2^18
abbrev terms := 256
abbrev tags := 512
abbrev rate := 2^15
abbrev cells := tiles*(side*side)
abbrev cap := cost tiles side terms tags
abbrev errors := cells/rate
abbrev retained (r : Nat) := cells - (2*4*(89*64-1)*(tags*side) + 256*(cells/r))
abbrev retain := retained rate
abbrev V := Source tiles terms tags
abbrev J := Cell tiles side

theorem grid : side ≤ tags*tags := by decide

/-- One matrix uses fewer than one fresh bit per 130,000 cells. -/
theorem seed : 130000 * (4*tags*(terms+1)) < side*side := by decide

theorem fits {h : Nat} (port : Layout tiles side terms h) :
    (@X V h) ⟶[BitOp.eval,fun _ => True,cap] answer (label grid) port := honest _ port

/-- At any fixed operands, a circuit for the entire declaration must supply
    its checkpoints. Count the sources of those checkpoints alone. -/
theorem checkpoint_bound {h a d e keep : Nat} (port : Layout tiles side terms h) (x : Bits h)
    {rs : List (V → Bool)} (coins : Uniform rs)
    (depth : d + 1 = 89*a) (room : keep + 2*4*d*(tags*side) + 256*e ≤ cells) :
    SizeLowerBound rs (fun z => X (x,z)) (fun z => answer (label grid) port (x,z))
      (keep * (terms * 5)) 1 (2^a) := by
  rintro E c ⟨C,cost,feed,read,ok⟩ small
  apply Nat.le_of_not_gt
  intro often
  let pin := read ∘ Sum.inl
  have high : rs.length < 2^a * hits rs (fun z =>
      near (output (label grid) port) e x z (trace C feed X (x,z) ∘ pin)) := by
    rw [Nat.one_mul] at often
    refine Nat.lt_of_lt_of_le often (Nat.mul_le_mul_left _ (hits.mono _ ?_))
    intro z hz
    have eq : trace C feed X (x,z) ∘ pin = output (label grid) port (x,z) :=
      congrArg (· ∘ Sum.inl) (ok z hz)
    unfold near
    rw [eq]
    exact Nat.le_trans (Nat.le_of_eq (List.countP_eq_zero.mpr (by simp [wrong]))) (Nat.zero_le _)
  have lower := LongDot.sources
    (output (label grid) port) (tests (labels grid) port) coins
    depth room x feed pin high
  exact Nat.not_le_of_gt small (Nat.le_trans lower (Nat.le_trans (List.length_filter_le _ _) cost))

theorem hardness {h : Nat} (port : Layout tiles side terms h) (x : Bits h)
    {rs : List (V → Bool)} (coins : Uniform rs) :
    SizeLowerBound rs (fun z => X (x,z)) (fun z => answer (label grid) port (x,z))
      (retain * (terms * 5)) 1 (2^64) :=
  checkpoint_bound (d := 89*64-1) (e := errors) port x coins (by decide) (by decide)

/-- Exact agreement permits zero checkpoint errors. -/
abbrev floorF := (cells - 2*4*88*(tags*side))*(terms*5)

theorem exact_hardness {h : Nat} (port : Layout tiles side terms h)
    {rs : List (V → Bool)} (coins : Uniform rs) {F : Nat}
    (run : Size (@X V h) (answer (label grid) port) F) : floorF ≤ F := by
  obtain ⟨C,l,feed,p,ok⟩ := run
  let x : Bits h := fun _ => false
  have lower := checkpoint_bound (d := 88) (a := 1) (e := 0)
    (keep := cells - 2*4*88*(tags*side)) port x coins (by decide) (by decide)
  apply Nat.le_of_not_gt
  intro small
  have bound := lower (fun _ => True) F ⟨C,l,feed,p,fun z _ => ok (x,z) trivial⟩ small
  have pos := List.length_pos_of_mem (coins.full (fun _ => false))
  have eq : hits rs (fun _ => True) = rs.length :=
    List.countP_eq_length.mpr (by simp)
  rw [eq] at bound
  omega

/-- Over 95% of the entire cap, conditional on frequent agreement. -/
theorem fraction : 95 * cap ≤ 100 * (retain * (terms * 5)) := by decide

end Verity.Transfer.LongDot.Shared.Example

namespace Verity.Transfer.LongDot.Shared.Scale

private theorem two (x y : Nat) : 4*x*y ≤ (x+y)^2 := by
  rcases Nat.le_total x y with h|h
  · obtain ⟨z,rfl⟩ := Nat.exists_eq_add_of_le h
    grind
  · obtain ⟨z,rfl⟩ := Nat.exists_eq_add_of_le h
    grind

private theorem four (x y z w : Nat) :
    4^4*(x*y*z*w) ≤ (x+y+z+w)^4 := by
  calc
    _ = 4*(4*x*y)*(4*z*w)*4 := by grind
    _ ≤ 4*(x+y)^2*(z+w)^2*4 :=
      Nat.mul_le_mul_right _ (Nat.mul_le_mul (Nat.mul_le_mul_left _ (two x y)) (two z w))
    _ = (4*(x+y)*(z+w))^2 := by grind
    _ ≤ _ := by
      have := Nat.pow_le_pow_left (two (x+y) (z+w)) 2
      grind

/-- Split the middle term in three and apply AM–GM to five terms. -/
private theorem five (x y z : Nat) : 5^5*x*y^3*z ≤ 27*(x+y+z)^5 := by
  let s := 3*(x+y+z)
  by_cases hs : s = 0
  · have : x = 0 := by omega
    simp [this]
  have aux (a b c d e f g h : Nat) :
      8^8 * ((a*b*c*d)*(e*f*g*h)) ≤ ((a+b+c+d)+(e+f+g+h))^8 := by
    let l := a+b+c+d
    let r := e+f+g+h
    calc
      _ = 4^4 * ((4^4*(a*b*c*d))*(4^4*(e*f*g*h))) := by grind
      _ ≤ 4^4 * (l^4*r^4) := Nat.mul_le_mul_left _ (Nat.mul_le_mul (four ..) (four ..))
      _ = (4*l*r)^4 := by rw [Nat.mul_pow,Nat.mul_pow,Nat.mul_assoc]
      _ ≤ ((l+r)^2)^4 := Nat.pow_le_pow_left (two l r) _
      _ = _ := (Nat.pow_mul (l+r) 2 4).symm
  have key := aux (15*x) (5*y) (5*y) (5*y) (15*z) s s s
  rw [show 15*x+5*y+5*y+5*y+(15*z+s+s+s) = 8*s by omega] at key
  apply Nat.le_of_mul_le_mul_left (c := 8^8 * 9 * s^3) _ (by
    exact Nat.mul_pos (by decide) (Nat.pow_pos (Nat.pos_of_ne_zero hs)))
  refine Nat.le_trans (Nat.le_of_eq ?_) (Nat.le_trans key (Nat.le_of_eq ?_))
  · grind
  · rw [Nat.mul_pow,show s^8 = s^3*s^5 from Nat.pow_add s 3 5]
    have h : s^5 = 3^5*(x+y+z)^5 := Nat.mul_pow ..
    rw [h,show (3:Nat)^5 = 9*27 by decide]
    ac_rfl

def slots (t m n : Nat) := 5*n*(t*(m*m))

/-- For a target fraction u/v of the honest cap, set w/v to the
    remaining slack after subtracting the error allowance. No choice
    of dimensions can push the number of checked bits below this bound
    while satisfying both the retention and the fraction inequalities. -/
theorem minimum {t m n b d e keep u v f w : Nat}
    (pos : 0 < slots t m n) (grid : m ≤ b*b)
    (retain : keep + 2*4*d*(b*m) + 256*e ≤ t*(m*m))
    (fraction : u*cost t m n b ≤ v*(keep*(n*5)))
    (loss : f*(t*(m*m)) ≤ v*(256*e)) (slack : v ≤ u+f+w) :
    5^5*(8*d*v)*(4*u)^3*(24*u) ≤ 27*w^5*slots t m n := by
  let S := slots t m n
  let x := v*(8*d*b*m)*(5*n)
  let y := u*(20*t*m*b*n)
  let z := u*(24*t*m*m)
  have cost_le : u*S + y + z ≤ u*cost t m n b := by
    unfold S slots y z cost
    grind
  have count : v*(keep*(n*5)) + x + f*S ≤ v*S := by
    have a := Nat.mul_le_mul_left (v*(5*n)) retain
    have c := Nat.mul_le_mul_right (5*n) loss
    unfold x S slots
    grind
  have total : x+y+z ≤ w*S := by
    have : v*S ≤ u*S + f*S + w*S := by
      rw [← Nat.add_mul,← Nat.add_mul]
      exact Nat.mul_le_mul_right S slack
    omega
  have product : (8*d*v)*(4*u)^3*(24*u)*S^5 ≤ x*y^3*z*S := by
    let A := (8*d*v)*(4*u)^3*(24*u)*(5*n*t)^5*m^8
    have h := Nat.mul_le_mul_left A (Nat.mul_le_mul grid grid)
    refine Nat.le_trans (Nat.le_of_eq ?_) (Nat.le_trans h (Nat.le_of_eq ?_))
    · unfold A S slots
      grind
    · unfold A x y z S slots
      grind
  apply Nat.le_of_mul_le_mul_right (c := S^5) _ (Nat.pow_pos pos)
  calc
    _ = 5^5*((8*d*v)*(4*u)^3*(24*u)*S^5) := by ac_rfl
    _ ≤ 5^5*(x*y^3*z*S) := Nat.mul_le_mul_left _ product
    _ = (5^5*x*y^3*z)*S := by ac_rfl
    _ ≤ (27*(w*S)^5)*S := Nat.mul_le_mul_right _ (Nat.le_trans (five ..)
      (Nat.mul_le_mul_left _ (Nat.pow_le_pow_left total 5)))
    _ = _ := by rw [Nat.mul_pow]; unfold S; ac_rfl

/-- At least one error per 32768 cells allowed. Use the same depth
    89*64 as LongDot.sources. The bounds here count slots in
    the whole table, even though an audit reads only a sample. -/
theorem floor95 {t m n b e keep : Nat}
    (pos : 0 < slots t m n) (grid : m ≤ b*b)
    (retain : keep + 2*4*(89*64-1)*(b*m) + 256*e ≤ t*(m*m))
    (fraction : 95*cost t m n b ≤ 100*(keep*(n*5)))
    (allow : t*(m*m) ≤ 32768*e) :
    49366991209893101 ≤ slots t m n := by
  have a := Nat.mul_le_mul_left 32 fraction
  have h := minimum (u := 3040) (v := 3200) (w := 135) (f := 25)
    pos grid retain (by rw [← Nat.mul_assoc,← Nat.mul_assoc] at a; exact a)
    (by omega) (by decide)
  omega

/-- For each entry check all inequalities, including rounding up the
    allowed errors. The first two arguments are a percentage and a
    lower bound for the minimum number of checked slots. -/
abbrev point (p lower t b n : Nat) :=
  let m := b*b
  let N := t*(m*m)
  let e := (N+32767)/32768
  let loss := 2*4*(89*64-1)*(b*m) + 256*e
  let u := p*32
  let w := 3175-u
  0 < n ∧ 0 < N ∧ N ≤ 32768*e ∧ loss ≤ N ∧
    p*cost t m n b ≤ 100*((N-loss)*(n*5)) ∧
    27*w^5*(lower-1) < 5^5*(8*(89*64-1)*3200)*(4*u)^3*(24*u) ∧ u ≤ 3175

theorem sizes :
    point 50 17526221938 52964 8 22 ∧
    point 75 3075725839813 41315 22 71 ∧
    point 90 798125226929511 37278 66 234 ∧
    point 95 49366991209893101 35732 151 540 ∧
    point 99 155332259106225690533707 34460 3019 10861 := by decide

theorem within_two_percent :
    slots 35732 (151*151) 540 = 50156691196316400 ∧
    100*slots 35732 (151*151) 540 < 102*49366991209893101 := by decide

end Verity.Transfer.LongDot.Shared.Scale
