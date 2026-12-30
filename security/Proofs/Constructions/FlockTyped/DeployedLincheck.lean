import Proofs.Constructions.FlockTyped.DeployedFold

/-! The deployed lincheck (`Flock.lincheck`) against the typed check on the same proof and the same recorded coins, from
the same evaluations: the batched claim, the rounds, the row, the last coin and the claim handed on are the same with
no relabelling, where the deployed circuit fold realizes the constraints (`FoldRealizes c S.model`), as a deployed
statement's does at the constraints read off it (`constraints_fold`). -/
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open FlockSoundness FlockSoundness.Refine
open _root_.Flock (F128 Round ZcOut LcOut CircuitFold abcClaims)

/-- The proof's lincheck numbers, as the typed response. -/
def lincheckResponse (S : Constraints) (p : _root_.Flock.LincheckProof) : LincheckResponse F128 S where
  rounds i := p.rounds[i.val]!
  row s := p.zPartial[s.val]!

/-- The coins the deployed lincheck reads from the record's rounds, from round k: α, β, one for each round, the last. -/
def lincheckCoins (S : Constraints) (rounds : Array Round) (k : ℕ) : LincheckCoins F128 S where
  α := (rounds[k]!).coins.getD 0 0
  β := (rounds[k + 1]!).coins.getD 0 0
  rounds i := (rounds[k + 2 + i.val]!).coins.getD 0 0
  last := (rounds[k + 2 + (S.kLog - 6)]!).coins.getD 0 0

/-- A claim the deployed verifier hands to its opening is this claim: the same words, entry i of the point its
coordinate i. -/
structure IsClaim (S : Constraints) (out : _root_.Flock.Claim) (c : Claim F128 F128 S) : Prop where
  value : out.value = c.value
  skip_size : out.skip.size = 64
  skip : ∀ s : Fin 64, out.skip[s.val]! = c.skip s
  size : out.x.size = S.m - 6
  point : ∀ i : Fin (S.m - 6), out.x[i.val]! = c.point i

/-! ## The same numbers -/

theorem lincheck_step_eq (rounds : Array (F128 × F128)) (j : ℕ) (s : F128 × Array F128) (c : Array F128) :
    (lStep rounds j s c).1 = update s.1 rounds[j]! (c.getD 0 0) := by
  refine fOf_injective ?_
  change fOf (rounds[j]!.2 * c.getD 0 0 * c.getD 0 0 + (s.1 + rounds[j]!.1 + rounds[j]!.1 + rounds[j]!.2) * c.getD 0 0 +
    (s.1 + rounds[j]!.1)) = fOf (rounds[j]!.2 * (c.getD 0 0 * c.getD 0 0) +
      (s.1 + rounds[j]!.1 + rounds[j]!.1 + rounds[j]!.2) * c.getD 0 0 + (s.1 + rounds[j]!.1))
  simp only [fOf_add, fOf_mul]
  ring

theorem lincheck_rounds_eq (rounds : Array (F128 × F128)) (C : ℕ → Array F128) (s : F128 × Array F128) :
    ∀ n, ((List.range' 0 n).foldl (fun s j => lStep rounds j s (C j)) s).1 =
      Fin.foldl n (fun claim i => update claim rounds[i.val]! ((C i.val).getD 0 0)) s.1
  | 0 => rfl
  | n + 1 => by
    rw [List.range'_concat, List.foldl_append, Fin.foldl_succ_last]
    simp only [List.foldl_cons, List.foldl_nil, lincheck_step_eq, Nat.zero_add, Nat.one_mul]
    exact congrArg (fun c => update c rounds[n]! ((C n).getD 0 0)) (lincheck_rounds_eq rounds C s n)

theorem dot_sum (a b : Array F128) (ha : a.size = 64) :
    _root_.Flock.dot a b = ∑ i : Fin 64, b[i.val]! * a[i.val]! :=
  (dot_row a b ha).trans ((rowDot_eq _ _).trans (Finset.sum_congr rfl fun _ _ => mul_comm _ _))

section run
variable (S : Constraints) (c : CircuitFold) (zc : ZcOut) (ev : Evaluations F128 F128 S)
  (p : _root_.Flock.LincheckProof) (t : _root_.Flock.Transcript)

/-- The rounds of the deployed lincheck on the record's coins: the claim and the challenges. -/
def lincheckEnd : F128 × Array F128 :=
  (List.range' 0 (S.kLog - 6)).foldl (fun s j => lStep p.rounds j s (t.rounds[t.k + 2 + j]!).coins)
    ((t.rounds[t.k]!).coins.getD 0 0 * zc.vA + zc.vB + (t.rounds[t.k + 1]!).coins.getD 0 0, #[])

theorem lincheckEnd_coins : (lincheckEnd S zc p t).2.size = S.kLog - 6 ∧
    ∀ j : Fin (S.kLog - 6), (lincheckEnd S zc p t).2[j.val]! = (lincheckCoins S t.rounds t.k).rounds j := by
  have h := lStep_fold p.rounds (fun j => (t.rounds[t.k + 2 + j]!).coins) (List.range' 0 (S.kLog - 6))
    ((t.rounds[t.k]!).coins.getD 0 0 * zc.vA + zc.vB + (t.rounds[t.k + 1]!).coins.getD 0 0, #[])
  change (lincheckEnd S zc p t).2 = _ at h
  rw [h]
  refine ⟨by simp, fun j => ?_⟩
  rw [getElem!_pos _ _ (by simp), Array.getElem_append_right (by simp)]
  simp [lincheckCoins]

/-- **The deployed check of the 64 entries is the typed equation.** -/
theorem lincheck_equation_iff (realizes : FoldRealizes c S.model) (same : Outputs S zc ev) {w : Array F128}
    (hw : c.folded ((t.rounds[t.k]!).coins.getD 0 0) ((t.rounds[t.k + 1]!).coins.getD 0 0)
      (_root_.Flock.skipWeights zc.z) (zc.rho.extract 0 (S.kLog - 6)) (lincheckEnd S zc p t).2 = .ok w) :
    _root_.Flock.dot w p.zPartial = (lincheckEnd S zc p t).1 ↔
      Hold (checkLincheck lagrange S ev (lincheckResponse S p) (lincheckCoins S t.rounds t.k)).2 := by
  obtain ⟨size, coins⟩ := lincheckEnd_coins S zc p t
  have entries := folded_eq S c realizes _ _ _ _ _ w ev.ρ (lincheckCoins S t.rounds t.k).rounds same.ρ_size same.ρ size
    coins hw
  have left : _root_.Flock.dot w p.zPartial = dot (lincheckResponse S p).row (fold 64 (S.kLog - 6)
      (lincheckCoins S t.rounds t.k).rounds (lincheckCircuit lagrange S ev.z ev.ρ (lincheckCoins S t.rounds t.k).α
        (lincheckCoins S t.rounds t.k).β)) := by
    refine (dot_sum w _ (folded_size S c realizes size hw)).trans (Eq.trans ?_ (dot_fin _ _).symm)
    refine Finset.sum_congr rfl fun s _ => ?_
    rw [entries s s.isLt, same.z]
    rfl
  have right : (lincheckEnd S zc p t).1 = Fin.foldl (S.kLog - 6) (fun claim i => update claim
      ((lincheckResponse S p).rounds i) ((lincheckCoins S t.rounds t.k).rounds i))
      (ev.a * (lincheckCoins S t.rounds t.k).α + ev.b + (lincheckCoins S t.rounds t.k).β) := by
    refine (lincheck_rounds_eq _ _ _ _).trans ?_
    rw [← same.a, ← same.b, mul_comm zc.vA]
    rfl
  rw [left, right, checkLincheck_eq]
  constructor
  · intro h e he
    obtain rfl := List.mem_singleton.mp he
    exact h
  · intro h
    exact h _ (List.mem_singleton.mpr rfl)

/-- **The claims handed on are the typed claims**, at the same coordinates. -/
theorem claims_eq (same : Outputs S zc ev) :
    IsClaim S (abcClaims S.m S.kLog zc
        { w := _root_.Flock.dot (_root_.Flock.skipWeights ((t.rounds[t.k + 2 + (S.kLog - 6)]!).coins.getD 0 0)) p.zPartial,
          rPrime := (t.rounds[t.k + 2 + (S.kLog - 6)]!).coins.getD 0 0,
          rIn := (lincheckEnd S zc p t).2.reverse })[0]!
        (checkLincheck lagrange S ev (lincheckResponse S p) (lincheckCoins S t.rounds t.k)).1 ∧
      ∀ lc, IsClaim S (abcClaims S.m S.kLog zc lc)[1]! (ev.cClaim lagrange) := by
  obtain ⟨size, coins⟩ := lincheckEnd_coins S zc p t
  have hkm : S.kLog ≤ S.m := by unfold Constraints.m; omega
  have six := S.six
  constructor
  · refine ⟨?_, skipWeights_size _, fun _ => rfl, ?_, fun i => ?_⟩
    · refine (dot_sum _ _ (skipWeights_size _)).trans (Eq.trans ?_ (dot_fin _ _).symm)
      exact Finset.sum_congr rfl fun s _ => by simp [skipWeights, lagrange, lincheckResponse, lincheckCoins]
    · show ((lincheckEnd S zc p t).2.reverse ++ zc.rho.extract (S.kLog - 6) (S.m - 6)).size = _
      simp [size, same.ρ_size]
      omega
    · show ((lincheckEnd S zc p t).2.reverse ++ zc.rho.extract (S.kLog - 6) (S.m - 6))[i.val]! =
        lincheckPoint S (lincheckCoins S t.rounds t.k).rounds ev.ρ i
      have hi := i.isLt
      rw [getElem!_pos _ i.val (by simp [size, same.ρ_size]; omega), Array.getElem_append]
      unfold lincheckPoint
      by_cases h : i.val < S.kLog - 6
      · rw [dite_eq_left (by simpa [size] using h), dite_eq_left h, ← coins, Array.getElem_reverse, getElem!_pos _ _ (by rw [size]; dsimp only; omega)]
        simp only [size]
      · rw [dite_eq_right (by simpa [size] using h), dite_eq_right h, ← same.ρ, Array.getElem_extract, getElem!_pos _ _ (by rw [same.ρ_size]; exact hi)]
        congr 1
        simp only [Array.size_reverse, size]
        omega
  · intro lc
    exact ⟨same.c, skipWeights_size _, fun s => by
      show (_root_.Flock.skipWeights zc.z)[s.val]! = lagrange ev.z s
      rw [same.z]; rfl, same.outer_size, same.outer⟩

/-! ## The same verdict -/

/-- **An accepting deployed lincheck, read by the typed check**, from the same evaluations: the typed equation holds,
the two claims handed to the opening are the typed ones, and the record has moved past the lincheck's rounds. -/
theorem lincheck_run (realizes : FoldRealizes c S.model) (same : Outputs S zc ev) (t' : _root_.Flock.Transcript)
    (out : LcOut) (h : _root_.Flock.lincheck c zc p t = .ok (out, t')) :
    let r := checkLincheck lagrange S ev (lincheckResponse S p) (lincheckCoins S t.rounds t.k)
    Hold r.2 ∧ IsClaim S (abcClaims S.m S.kLog zc out)[0]! r.1 ∧
      IsClaim S (abcClaims S.m S.kLog zc out)[1]! (ev.cClaim lagrange) ∧
      t'.rounds = t.rounds ∧ t'.k = t.k + 3 + (S.kLog - 6) := by
  intro r
  unfold _root_.Flock.lincheck at h
  obtain ⟨t₁, k₁, h⟩ := label_bind h
  obtain ⟨-, -, t₂, r₂, kk₂, h⟩ := sample_bind h
  obtain ⟨-, -, t₃, r₃, kk₃, h⟩ := sample_bind h
  obtain ⟨s, t₅, loop, h⟩ := bind_ok h
  dsimp only at h
  have e₂ : t₂.rounds = t.rounds ∧ t₂.k = t.k + 1 := ⟨by rw [r₂, k₁.2], by rw [kk₂, k₁.1]⟩
  have e₃ : t₃.rounds = t.rounds ∧ t₃.k = t.k + 2 := ⟨by rw [r₃, e₂.1], by rw [kk₃, e₂.2]⟩
  have kLog : c.kLog = S.kLog := realizes.kLog
  rw [forIn_range_eq] at loop
  obtain ⟨r₅, k₅, -, hs⟩ := forIn_rounds _ (lStep p.rounds) 1 (by
      intro j st tt b tt' hb
      obtain ⟨tt₁, kk₁, hb⟩ := absorbF_bind hb
      obtain ⟨tt₂, kk₂, hb⟩ := absorbF_bind hb
      obtain ⟨-, nn, tt₃, rr₃, kk₃, hb⟩ := sample_bind hb
      obtain ⟨rfl, rfl⟩ := pure_ok hb
      have e1 : tt₂.rounds = tt.rounds := by rw [kk₂.2, kk₁.2]
      have e2 : tt₂.k = tt.k := by rw [kk₂.1, kk₁.1]
      refine ⟨by rw [← e1, ← e2]; exact nn, by rw [rr₃, e1], by rw [kk₃, e2], ?_⟩
      rw [← e1, ← e2]
      rfl) (c.kLog - 6) 0 t₃.k _ t₃ t₅ s (by omega) loop
  rw [e₃.1, e₃.2, e₂.1, e₂.2, k₁.1, k₁.2, kLog] at hs
  change s = lincheckEnd S zc p t at hs
  rw [e₂.1, e₂.2, k₁.1, k₁.2, kLog, hs] at h
  rcases hw : c.folded ((t.rounds[t.k]!).coins.getD 0 0) ((t.rounds[t.k + 1]!).coins.getD 0 0)
      (_root_.Flock.skipWeights zc.z) (zc.rho.extract 0 (S.kLog - 6)) (lincheckEnd S zc p t).2 with err | w
  · rw [hw] at h
    obtain ⟨_, _, h₀, _⟩ := bind_ok h
    cases h₀
  · rw [hw] at h
    simp only [pure_bind] at h
    obtain ⟨-, h⟩ := check_bind h
    obtain ⟨t₆, k₆, h⟩ := absorbSlice_bind h
    obtain ⟨final, h⟩ := check_bind h
    obtain ⟨-, -, t₇, r₇, kk₇, h⟩ := sample_bind h
    obtain ⟨rfl, rfl⟩ := pure_ok h
    have e₆ : t₆.rounds = t.rounds ∧ t₆.k = t.k + 2 + (S.kLog - 6) :=
      ⟨by rw [k₆.2, r₅, e₃.1], by rw [k₆.1, k₅, e₃.2, kLog]⟩
    rw [e₆.1, e₆.2]
    exact ⟨(lincheck_equation_iff S c zc ev p t realizes same hw).mp (eq_of_beq final),
      (claims_eq S zc ev p t same).1, (claims_eq S zc ev p t same).2 _, by rw [r₇, e₆.1], by rw [kk₇, e₆.2]; omega⟩

/-- **The two linchecks accept the same messages.** From the same evaluations, on a record that answers them and where
the circuit fold returns at the record's coins, the deployed lincheck accepts exactly when the typed equation holds. -/
theorem lincheck_accepts_iff (realizes : FoldRealizes c S.model) (same : Outputs S zc ev)
    (answered : LcAnswered t c.kLog p)
    (returns : ∃ w, c.folded ((t.rounds[t.k]!).coins.getD 0 0) ((t.rounds[t.k + 1]!).coins.getD 0 0)
      (_root_.Flock.skipWeights zc.z) (zc.rho.extract 0 (S.kLog - 6)) (lincheckEnd S zc p t).2 = .ok w) :
    (∃ out t', _root_.Flock.lincheck c zc p t = .ok (out, t')) ↔
      Hold (checkLincheck lagrange S ev (lincheckResponse S p) (lincheckCoins S t.rounds t.k)).2 := by
  constructor
  · rintro ⟨out, t', h⟩
    exact (lincheck_run S c zc ev p t realizes same t' out h).1
  · intro h
    obtain ⟨w, hw⟩ := returns
    have kLog : c.kLog = S.kLog := realizes.kLog
    refine ⟨_, _, lincheck_of_checks c zc p t answered (ts := (lincheckEnd S zc p t).2) (comb := w) ?_ ?_
      (folded_size S c realizes (lincheckEnd_coins S zc p t).1 hw)⟩
    · rw [kLog]
      exact Prod.ext ((lincheck_equation_iff S c zc ev p t realizes same hw).mpr h).symm rfl
    · rw [kLog]
      exact hw

end run

end Constructions.FlockTyped.Deployed
