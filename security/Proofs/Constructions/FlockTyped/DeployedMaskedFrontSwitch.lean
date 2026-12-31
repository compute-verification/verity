module

public import Proofs.Constructions.FlockTyped.DeployedMaskedFrontSeam
public import Proofs.Constructions.FlockTyped.DeployedOpeningBasis
public import Proofs.Constructions.FlockTyped.DeployedRepetition
public import Proofs.Constructions.FlockTyped.MaskedFrontLaw

/-! The deployed ring switch on the two masked claims (`switchSpan`) against the typed one: the deployed program sets
each masked claim's value to its slices' weighted sum, so those two claims' checks always pass (`span_holds_iff`), and
it runs exactly where the link claims' equations hold in the clear (`switchSpan_run`, `switchSpan_runs`). What the
masked claims owe is a row each (`switchRow_is`). -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open FlockSoundness FlockSoundness.Refine _root_.Flock.Transcript
open _root_.Flock (F128 Round Switched)
open _root_.Flock.Zk (Lin)

/-- The switched claims read the claims' points alone. -/
theorem switched_points (S : Constraints) {claims claims' : Array _root_.Flock.Claim}
    (same : ∀ k < S.claims, claims[k]!.x = claims'[k]!.x) (rounds : Array Round) (k₀ : ℕ) :
    switched S claims rounds k₀ = switched S claims' rounds k₀ :=
  Array.map_congr_left fun k hk => by rw [same k (by simpa using hk)]

/-- A claim with the value v in the clear. -/
def valued {A : Type} {S : Constraints} (c : Claim F128 A S) (v : F128) : Claim F128 F128 S := ⟨v, c.skip, c.point⟩

theorem ClaimAt.valued {A : Type} {S : Constraints} {out : _root_.Flock.Claim} {c : Claim F128 A S}
    (h : ClaimAt S out c) (v : F128) : IsClaim S { out with value := v } (valued c v) := ⟨rfl, h.skip_size, h.skip, h.size, h.point⟩

/-- The deployed weighted sum of a claim's slices, whatever the claim's value. -/
theorem weights_sum (S : Constraints) (hm : 7 ≤ S.m) {A : Type} {out : _root_.Flock.Claim} {cl : Claim F128 A S}
    (at_ : ClaimAt S out cl) (s : Array F128) :
    read (_root_.Flock.Zk.claimCheck out s) = ∑ v : Fin 128, read s[v.val]! * read (switchWeight cl v) :=
  weights_eq S hm (at_.valued 0) s

/-- A masked claim's ring-switch row: its value's form and its slices' value are its equation's two sides. -/
theorem switchRow_is (S : Constraints) (hm : 7 ≤ S.m) {out : _root_.Flock.Claim} {k : ℕ}
    {cl : Claim F128 (Affine F128 k) S} (at_ : ClaimAt S out cl) {v : Lin} (value : FormIs v cl.value) (s : Array F128) :
    FormIs (v.addConst (_root_.Flock.Zk.claimCheck out s))
      ((switchEquation cl (fun v : Fin 128 => s[v.val]!)).1 + (switchEquation cl (fun v : Fin 128 => s[v.val]!)).2) := by
  have weights : read (_root_.Flock.Zk.claimCheck out s) =
      ∑ v : Fin 128, read s[v.val]! * read (switchWeight cl v) :=
    weights_sum S hm at_ s
  have sum : _root_.Flock.Zk.claimCheck out s =
      (List.finRange 128).foldl (fun acc v => acc + s[v.val]! * switchWeight cl v) 0 := by
    refine read.injective ?_
    rw [weights, finRange_foldl, zero_add, map_sum]
    simp only [map_mul]
  have form := value.addConst (_root_.Flock.Zk.claimCheck out s)
  refine ⟨form.const.trans ?_, form.size, fun i => (form.coeff i).trans ?_⟩
  · rw [sum]
    change cl.value.const + _ = 0 + _ + cl.value.const
    rw [zero_add, add_comm]
  · change cl.value.coeff i = 0 + cl.value.coeff i
    rw [zero_add]


/-- The link claims' equations, in the clear. -/
def linkEquations (S : Constraints) (links : Fin (2 * S.regions.length) → Claim F128 F128 S) (rs : Array (Array F128)) :
    List (Equation F128) :=
  (List.finRange (2 * S.regions.length)).map fun i =>
    switchEquation (links i).lift ((ringSwitchResponse S rs).slices (linkClaim S i))

section span
variable (S : Constraints) (hm : 7 ≤ S.m) {A : Type} (cab cc : Claim F128 A S)
  (links : Fin (2 * S.regions.length) → Claim F128 F128 S) (ab c : _root_.Flock.Claim)
    (extras : Array _root_.Flock.Claim)
  (hab : ClaimAt S ab cab) (hc : ClaimAt S c cc) (hx : extras.size = 2 * S.regions.length)
  (hl : ∀ i, IsClaim S extras[i.val]! (links i)) (rs : Array (Array F128))

/-- The claims the deployed ring switch takes. -/
def spanClaims : Array _root_.Flock.Claim :=
  #[{ ab with value := _root_.Flock.Zk.claimCheck ab rs[0]! }, { c with value := _root_.Flock.Zk.claimCheck c rs[1]! }] ++
    extras

/-- The typed claims beside them. -/
def spanTyped : Fin S.claims → Claim F128 F128 S :=
  gather (valued cab (_root_.Flock.Zk.claimCheck ab rs[0]!)) (valued cc (_root_.Flock.Zk.claimCheck c rs[1]!)) links

include hab hc hx hl in
/-- The claims the deployed ring switch takes are the typed ones. -/
theorem spanClaims_are : (spanClaims ab c extras rs).size = S.claims ∧
    ∀ k : Fin S.claims, IsClaim S (spanClaims ab c extras rs)[k.val]! (spanTyped S cab cc links ab c rs k) := by
  have h := gather_isClaim S #[{ ab with value := _root_.Flock.Zk.claimCheck ab rs[0]! },
    { c with value := _root_.Flock.Zk.claimCheck c rs[1]! }] extras _ _ links rfl (hab.valued _) (hc.valued _) hx hl
  exact h

include hm hab hc in
/-- **The masked claims' own equations hold of themselves**: the ring switch's equations are the link claims'. -/
theorem span_holds_iff (coins : RingSwitchCoins F128 S) :
    Hold (checkRingSwitch packing S (spanTyped S cab cc links ab c rs) (ringSwitchResponse S rs) coins).2 ↔
      Hold (linkEquations S links rs) := by
  have own : ∀ {out : _root_.Flock.Claim} {cl : Claim F128 A S} (at_ : ClaimAt S out cl) (s : Array F128),
      (switchEquation (valued cl (_root_.Flock.Zk.claimCheck out s)) (fun v : Fin 128 => s[v.val]!)).1 =
        (switchEquation (valued cl (_root_.Flock.Zk.claimCheck out s)) (fun v : Fin 128 => s[v.val]!)).2 := fun at_ s =>
    (equation_iff S hm (at_.valued _) s).mpr rfl
  have link : ∀ i, spanTyped S cab cc links ab c rs (linkClaim S i) = links i := fun i => by
    unfold spanTyped gather linkClaim
    rw [dite_eq_right (by simp)]
    exact congrArg links (Fin.ext (by simp))
  have lift : ∀ i, (links i).lift = links i := fun i => by simp only [Claim.lift, Sent.zero, zero_add]
  simp only [checkRingSwitch_eq, linkEquations, Hold, List.forall_mem_map, List.mem_finRange, forall_const, lift]
  constructor
  · intro h i
    have := h (linkClaim S i)
    rwa [link] at this
  · intro h k
    have hk := k.isLt
    unfold Constraints.claims at hk
    by_cases h₂ : 2 ≤ k.val
    · have e : k = linkClaim S ⟨k.val - 2, by omega⟩ := Fin.ext (by simp only [linkClaim]; omega)
      rw [e, link]
      exact h _
    · obtain h₀ | h₁ : k.val = 0 ∨ k.val = 1 := by omega
      · have e : spanTyped S cab cc links ab c rs k = valued cab (_root_.Flock.Zk.claimCheck ab rs[0]!) := by
          unfold spanTyped gather; rw [dite_eq_left (by omega), ite_eq_left h₀]
        have r : (ringSwitchResponse S rs).slices k = fun v : Fin 128 => (rs[0]!)[v.val]! := by
          funext v; simp only [ringSwitchResponse, h₀]
        rw [e, r]
        exact own hab _
      · have e : spanTyped S cab cc links ab c rs k = valued cc (_root_.Flock.Zk.claimCheck c rs[1]!) := by
          unfold spanTyped gather; rw [dite_eq_left (by omega), ite_eq_right (by omega)]
        have r : (ringSwitchResponse S rs).slices k = fun v : Fin 128 => (rs[1]!)[v.val]! := by
          funext v; simp only [ringSwitchResponse, h₁]
        rw [e, r]
        exact own hc _

/-- The switched claims do not read the masked claims' values. -/
theorem span_switched (rounds : Array Round) (k₀ : ℕ) :
    switched S (spanClaims ab c extras rs) rounds k₀ = switched S (#[ab, c] ++ extras) rounds k₀ :=
  switched_points S (fun k _ => by
    unfold spanClaims
    simp only [getElem!_def, Array.getElem?_append, List.size_toArray, List.length_cons, List.length_nil]
    rcases k with _ | _ | k <;> simp) rounds k₀

end span
/-- **An accepting deployed ring switch on the masked claims, read by the typed front**: the link claims' equations hold,
    the total is the typed one, the switched claims are those of the claims' points, and the record is past its rounds. -/
theorem switchSpan_run (S : Constraints) (hm : 7 ≤ S.m) {A : Type} (cab cc : Claim F128 A S)
    (links : Fin (2 * S.regions.length) → Claim F128 F128 S) (ab c : _root_.Flock.Claim)
    (extras : Array _root_.Flock.Claim)
    (hab : ClaimAt S ab cab) (hc : ClaimAt S c cc) (hx : extras.size = 2 * S.regions.length)
    (hl : ∀ i, IsClaim S extras[i.val]! (links i)) (rs : Array (Array F128)) (t t' : _root_.Flock.Transcript)
    (wf : RoundsWF t.rounds) (T : F128) (sws : Array Switched)
    (h : switchSpan S.m ab c extras rs t = .ok ((T, sws), t')) :
    Hold (linkEquations S links rs) ∧
      T = switchTotal packing S (ringSwitchResponse S rs) (ringSwitchCoins S t.rounds t.k) ∧
      sws = switched S (#[ab, c] ++ extras) t.rounds t.k ∧
      (∀ k < S.claims, (t.rounds[t.k + k]!).coins.size = 7) ∧
      t'.rounds = t.rounds ∧ t'.k = t.k + S.claims + 1 := by
  have pos : 0 < S.claims := by unfold Constraints.claims; omega
  obtain ⟨size, same⟩ := spanClaims_are S cab cc links ab c extras hab hc hx hl rs
  obtain ⟨holds, total, sw⟩ := ringSwitch_accepts S hm _ _ size same rs t t' T sws wf h
  obtain ⟨checks, -, -, rounds, at_, -⟩ := ringSwitch_out S.m (spanClaims ab c extras rs) rs (by rw [size]; exact pos) h
  rw [size] at checks at_
  refine ⟨(span_holds_iff S hm cab cc links ab c hab hc rs _).mp holds, ?_, ?_, fun k hk => ?_, rounds, at_⟩
  · rw [total, checkRingSwitch_eq]
    exact zero_add _
  · rw [← span_switched S ab c extras rs]
    exact sw
  · exact coins_size wf (checks k hk).2 (by decide)

/-- **The deployed ring switch runs where the link claims' equations hold**, on slices of 128 numbers and a record that
    answers its rounds. -/
theorem switchSpan_runs (S : Constraints) (hm : 7 ≤ S.m) {A : Type} (cab cc : Claim F128 A S)
    (links : Fin (2 * S.regions.length) → Claim F128 F128 S) (ab c : _root_.Flock.Claim)
    (extras : Array _root_.Flock.Claim)
    (hab : ClaimAt S ab cab) (hc : ClaimAt S c cc) (hx : extras.size = 2 * S.regions.length)
    (hl : ∀ i, IsClaim S extras[i.val]! (links i)) (rs : Array (Array F128)) (count : rs.size = S.claims)
    (slices : ∀ k < S.claims, (rs[k]!).size = 128) (t : _root_.Flock.Transcript)
    (answered : RsRounds t rs S.claims (fun k => (t.rounds[t.k + k]!).coins) (t.rounds[t.k + S.claims]!).coins)
    (holds : Hold (linkEquations S links rs)) :
    ∃ out, switchSpan S.m ab c extras rs t = .ok (out, ⟨t.rounds, t.k + S.claims + 1, ByteArray.empty⟩) := by
  have pos : S.claims ≠ 0 := by unfold Constraints.claims; omega
  obtain ⟨size, same⟩ := spanClaims_are S cab cc links ab c extras hab hc hx hl rs
  have all := (span_holds_iff S hm cab cc links ab c hab hc rs (ringSwitchCoins S t.rounds t.k)).mpr holds
  have run := ringSwitch_run S.m (spanClaims ab c extras rs) rs t _ _ (by rw [size]; exact pos) (by rw [size]; exact count)
    (fun k hk => by
      have h := same ⟨k, by omega⟩
      exact ⟨slices k (by omega), h.skip_size, h.size⟩)
    (fun k hk => by
      refine (equation_iff S hm (same ⟨k, by omega⟩) rs[k]!).mp (all _ ?_)
      simp only [checkRingSwitch_eq, List.mem_map, List.mem_finRange, true_and]
      exact ⟨⟨k, by omega⟩, rfl⟩)
    (by rw [size]; exact answered)
  rw [size] at run
  exact ⟨_, run⟩

end Constructions.FlockTyped.Deployed
