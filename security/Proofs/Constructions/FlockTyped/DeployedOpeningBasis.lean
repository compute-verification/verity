import Proofs.Constructions.FlockTyped.DeployedOpeningResidual
import Proofs.Constructions.FlockTyped.DeployedRingSwitch

/-! The deployed opening's basis (`Flock.basis` of the switched claims) against the typed one: at a point of K whose
coordinates are the original point's and then y's bits, entry y of the deployed basis is the library's `basisAt` of the
typed batched basis (`checkRingSwitch`'s, zero past its end) there, through `Deployed.basis_at` (`basis_bridge`); in the
form `ResidualDeployed` takes, its `width` and `basis` (`basis_residual`). -/
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open FlockSoundness
open FlockSoundness.Refine (gOf gOf_add gOf_mul gOf_smul gOf_one gOf_zero gOf_foldl_add bit_eq origE)
open _root_.Flock (F128 F256 Round Switched)

/-- The switched claims the deployed ring switch hands its opening, their coins read from the record's rounds from
    round k₀. -/
def switched (S : Constraints) (claims : Array _root_.Flock.Claim) (rounds : Array Round) (k₀ : ℕ) : Array Switched :=
  (Array.range S.claims).map fun k =>
    { gamma := (rounds[k₀ + S.claims]!).coins[k]!, rpp := (rounds[k₀ + k]!).coins,
      z := claims[k]!.x.extract 1 claims[k]!.x.size }

/-- The typed batched basis of the ring switch's check, as a table that is zero past its end. -/
def basisTable (S : Constraints) (cs : Fin S.claims → Claim F128 F128 S) (rounds : Array Round) (k₀ : ℕ) : ℕ → F128 :=
  fun w => if h : w < 2 ^ (S.m - 7) then
    (checkRingSwitch packing packing.coordinate S cs (ringSwitchResponse S #[]) (ringSwitchCoins S rounds k₀)).1.basis
      ⟨w, h⟩ else 0

theorem wides_eq (l : List (Wide F128)) : wides l = l.toArray.map wide := by simp [wides]

theorem basis_size (sws : Array Switched) (q : Array F256) (e : ℕ) : (_root_.Flock.basis sws q e).size = 2 ^ e := by
  unfold _root_.Flock.basis
  rw [← Array.foldl_toList]
  suffices h : ∀ (l : List Switched) (acc : Array F256), acc.size = 2 ^ e →
      (l.foldl (fun acc sw => (Array.range (2 ^ e)).map fun y =>
        acc[y]! + ((_root_.Flock.basisForClaim sw q e)[y]!).smul sw.gamma) acc).size = 2 ^ e from h _ _ (by simp)
  intro l
  induction l with
  | nil => intro acc h; exact h
  | cons sw l ih => intro acc _; exact ih _ (by simp)

/-- The library's basis at a point of K, read in the deployed field, is the deployed side's `basisAt`. -/
theorem gOf_basisAt (n : ℕ) (b : ℕ → F128) (point : List (Wide F128)) :
    gOf (wide (Constructions.FlockTyped.basisAt n b point)) = Deployed.basisAt n b (point.map (gOf ∘ wide)) := by
  unfold Constructions.FlockTyped.basisAt Deployed.basisAt
  rw [wide_foldl_add (fun y => eqList point y * b y) (fun y => wide (eqList point y * b y)) _ _ fun _ _ => rfl,
    gOf_foldl_add, foldl_add_eq]
  congr 1
  · exact gOf_zero
  · refine congrArg List.sum (List.map_congr_left fun y _ => ?_)
    rw [wide_smul, gOf_smul,
      show gOf (wide (eqList point y)) = (gOf ∘ wide) (eqList point y) from rfl,
      eqList_map (gOf ∘ wide) (fun a b => by simp [wide_add, gOf_add]) (fun a b => by simp [wide_mul, gOf_mul])
        (by simp [wide_one, gOf_one])]
    rfl

theorem bits_map (e y : ℕ) : (bitsT e y).map (gOf ∘ wide) = Model.bitsK e y := by
  unfold bitsT Model.bitsK
  rw [List.map_map]
  refine List.map_congr_left fun j _ => ?_
  have hb : ((y >>> j) % 2 = 1) ↔ y.testBit j = true := by rw [← bit_eq, beq_iff_eq]
  by_cases h : (y >>> j) % 2 = 1
  · simp only [Function.comp_apply, h, hb.mp h, ↓reduceIte]
    exact (congrArg gOf wide_one).trans gOf_one
  · have h' : ¬ y.testBit j = true := fun h' => h (hb.mpr h')
    simp only [Function.comp_apply, h, h', ↓reduceIte]
    exact (congrArg gOf wide_zero).trans gOf_zero

/-- **The deployed basis is the typed one.** For the switched claims `ringSwitch_accepts` gives and an original point
`orig` of K with |orig| + e = m − 7, the deployed basis at it has 2^e entries, and its entry y < 2^e is the library's
`basisAt` of the typed batched basis at `orig` ‖ y's bits, lowest first. -/
theorem basis_bridge (S : Constraints) (claims : Array _root_.Flock.Claim) (cs : Fin S.claims → Claim F128 F128 S)
    (same : ∀ k : Fin S.claims, IsClaim S claims[k.val]! (cs k)) (rounds : Array Round) (k₀ : ℕ)
    (seven : ∀ k : Fin S.claims, (rounds[k₀ + k.val]!).coins.size = 7) (orig : List (Wide F128)) (e : ℕ)
    (hqe : orig.length + e = S.m - 7) :
    (_root_.Flock.basis (switched S claims rounds k₀) (orig.toArray.map wide) e).size = 2 ^ e ∧
      ∀ y < 2 ^ e, (_root_.Flock.basis (switched S claims rounds k₀) (orig.toArray.map wide) e)[y]! =
        wide (Constructions.FlockTyped.basisAt (S.m - 7) (basisTable S cs rounds k₀) (orig ++ bitsT e y)) := by
  refine ⟨basis_size _ _ _, fun y hy => gOf_inj ?_⟩
  rw [switched, basis_at S claims cs same rounds k₀ seven _ e (by simpa using hqe) y hy, gOf_basisAt, List.map_append,
    bits_map]
  congr 2
  simp

/-- **The basis in the form the weights take**: the deployed basis at the original point of the typed levels' coins
has 2^ext entries and is the typed basis there (`ResidualDeployed`'s `width` and `basis`). -/
theorem basis_residual (S : Constraints) (claims : Array _root_.Flock.Claim) (cs : Fin S.claims → Claim F128 F128 S)
    (same : ∀ k : Fin S.claims, IsClaim S claims[k.val]! (cs k)) (rounds : Array Round) (k₀ : ℕ)
    (seven : ∀ k : Fin S.claims, (rounds[k₀ + k.val]!).coins.size = 7) (initial : List (Wide F128))
    (levels : List (List (Wide F128))) (ext : ℕ) (hqe : (origT initial levels).length + ext = S.m - 7) :
    (_root_.Flock.basis (switched S claims rounds k₀) (origE (wides initial) (levelArrays levels)) ext).size = 2 ^ ext ∧
      ∀ y < 2 ^ ext, (_root_.Flock.basis (switched S claims rounds k₀) (origE (wides initial) (levelArrays levels)) ext)[y]! =
        wide (Constructions.FlockTyped.basisAt (S.m - 7) (basisTable S cs rounds k₀) (origT initial levels ++ bitsT ext y)) := by
  rw [origE_eq, wides_eq]
  exact basis_bridge S claims cs same rounds k₀ seven _ ext hqe

end Constructions.FlockTyped.Deployed
