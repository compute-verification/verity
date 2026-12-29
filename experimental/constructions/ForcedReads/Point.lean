import constructions.ForcedReads.Resealed

/-! The parameter point: `headline_rules`' value at the sizes of the least of the grid at 5 minutes. -/
set_option autoImplicit false
namespace Constructions.ForcedReads
open Verity Common
open Verity.PoUS

private theorem errors {G c S P W D Zc T m1 m p p' : Nat}
    (h : G*(D*p*Zc) ≤ ((c*(D*p) + (m1*D + m*p)*S)*Zc + T*(D*p)*S)*(P*W))
    (sample : c*(4*p') ≤ 2*S) (union : m1*(8*p') ≤ p) (digest : m*(8*p') ≤ D) (seeds : T*(4*p') ≤ Zc)
    (pos : 0 < D) (ppos : 0 < p) (zpos : 0 < Zc) : G*p' ≤ S*(P*W) := by
  have d1 : c*(8*p') = 2*(c*(4*p')) := by rw [show 8*p' = 2*(4*p') by omega,Nat.mul_left_comm]
  have d4 : T*(8*p') = 2*(T*(4*p')) := by rw [show 8*p' = 2*(4*p') by omega,Nat.mul_left_comm]
  have t1 : c*(8*p')*(D*p*Zc*(P*W)) ≤ 4*S*(D*p*Zc*(P*W)) := Nat.mul_le_mul_right _ (by omega)
  have t2 : m1*(8*p')*(D*S*Zc*(P*W)) ≤ p*(D*S*Zc*(P*W)) := Nat.mul_le_mul_right _ union
  have t3 : m*(8*p')*(p*S*Zc*(P*W)) ≤ D*(p*S*Zc*(P*W)) := Nat.mul_le_mul_right _ digest
  have t4 : T*(8*p')*(D*p*S*(P*W)) ≤ 2*Zc*(D*p*S*(P*W)) := Nat.mul_le_mul_right _ (by omega)
  have e0 : D*p*Zc*(8*(G*p')) = G*(D*p*Zc)*(8*p') := by ac_rfl
  have e1 : ((c*(D*p) + (m1*D + m*p)*S)*Zc + T*(D*p)*S)*(P*W)*(8*p') =
      c*(8*p')*(D*p*Zc*(P*W)) + (m1*(8*p')*(D*S*Zc*(P*W)) + m*(8*p')*(p*S*Zc*(P*W))) + T*(8*p')*(D*p*S*(P*W)) := by
    simp only [Nat.add_mul]
    congr 1
    · congr 1
      · ac_rfl
      · congr 1 <;> ac_rfl
    · ac_rfl
  have e2 : 4*S*(D*p*Zc*(P*W)) = 4*(D*p*Zc*(S*(P*W))) := by ac_rfl
  have e3 : p*(D*S*Zc*(P*W)) = D*p*Zc*(S*(P*W)) := by ac_rfl
  have e4 : D*(p*S*Zc*(P*W)) = D*p*Zc*(S*(P*W)) := by ac_rfl
  have e5 : 2*Zc*(D*p*S*(P*W)) = 2*(D*p*Zc*(S*(P*W))) := by ac_rfl
  have e6 : D*p*Zc*(8*(S*(P*W))) = 8*(D*p*Zc*(S*(P*W))) := by ac_rfl
  have h' := Nat.mul_le_mul_right (8*p') h
  have : D*p*Zc*(8*(G*p')) ≤ D*p*Zc*(8*(S*(P*W))) := by
    rw [e0,e6]; rw [e1] at h'; rw [e2] at t1; rw [e3] at t2; rw [e4] at t3; rw [e5] at t4
    omega
  have := Nat.le_of_mul_le_mul_left this (Nat.mul_pos (Nat.mul_pos pos ppos) zpos)
  omega

/-- If the failing reads are at least one in k and t = k·j reads are sampled, all sampled reads pass on
    at most a share 2^-j of the coins, given (1 − 1/k)^k ≤ 1/2. -/
private theorem thin {m c k j t : Nat} (reads : t = k*j) (share : c*k ≤ m*(k-1)) (half : (k-1)^k * 2 ≤ k^k)
    (pos : 0 < k) : c^t * 2^j ≤ m^t := by
  subst reads
  refine Nat.le_of_mul_le_mul_right ?_ (Nat.pow_pos pos : 0 < k^(k*j))
  calc c^(k*j) * 2^j * k^(k*j) = (c*k)^(k*j) * 2^j := by rw [Nat.mul_pow]; ac_rfl
    _ ≤ (m*(k-1))^(k*j) * 2^j := Nat.mul_le_mul_right _ (Nat.pow_le_pow_left share _)
    _ = m^(k*j) * ((k-1)^k * 2)^j := by rw [Nat.mul_pow m,Nat.mul_pow _ 2,Nat.pow_mul (k-1),Nat.mul_assoc]
    _ ≤ m^(k*j) * (k^k)^j := Nat.mul_le_mul_left _ (Nat.pow_le_pow_left half _)
    _ = m^(k*j) * k^(k*j) := by rw [← Nat.pow_mul k]

private theorem total {A c f p Y : Nat} (y : Y = A * (A * c)) :
    c * ((p+1) * Y^p * f * A * A) = (p+1) * (f * Y^(p+1)) := by
  rw [Nat.pow_succ,y]; ac_rfl

/-- A count less the κ charged apart, and back. -/
theorem less {G X A κ : Nat} (h : G * X ≤ A + κ * X) : (G - κ) * X ≤ A := by
  rw [Nat.sub_mul]; exact Nat.sub_le_of_le_add h
theorem charge {G X A κ : Nat} (h : (G - κ) * X ≤ A) : G * X ≤ A + κ * X := by
  rw [Nat.sub_mul] at h; exact Nat.le_add_of_sub_le h

/-- **The parameter point**, `headline_rules`' value at the sizes of the least of the grid at 5 minutes, over every memory,
    with nothing evaluated: P passes, each of any declared events with at most 3·2^20 reads of K-bit
    blocks (96 GiB is 3·2^20 blocks of K = 2^18 bits), 256-bit digests and seeds, 4096·128 reads opened
    by the pass's sample coin of any range that holds R^(4096·128), any device of fewer than 2^40 steps
    a pass, e = 767 reads missed (one in 4096 of all), s = 170, at most 2^19 pairs a pass among `opens`.
    A COUNT over executions, every memory and each pass's coins: those on which the run is short
    (`runShort`) are at most a share P·2^-126, and κ more, those on which the finder `runCollision` returns
    a break; a pass: 2^-127 for the sample and its coin's range,
    R/2^256 for H's digests, (R+1)·(2^19+1)·2^-170, under 2^-129, for the codec and R·P·(2^40 + R)/2^256,
    at most 2^-129, for the seeds. Hypotheses as in `headline_rules`, by kind. -/
theorem point {N n R k Load space b K κ : Nat} (le : R ≤ 3 * 2^20) (events : List (List Event))
    (few : events.length ≤ 2^64)
    (dev : List (Pass R (2^256) (2^256)) → Device (N*n) R (2^256) (2^K) (2^256) k Load space b)
    (H0 : Fin (2^256) × Fin (2^K) → Fin (2^256)) (commit : Nat → Nat → Nat)
    (reveal : List (Pass R (2^256) (2^256)) → Oracles (N*n) (2^K) R (2^256) → Nat → List Nat)
    (coins C O : Nat) (slots : 0 < N*n) (F : Nat)
    (sched : Nat → Timed) (scheduled : ∀ p, (sched p).map (·.2) = upTo events p)
    (sorted : ∀ p, (sched p).Pairwise fun x y => x.1 ≤ y.1) {P T : Nat} (time : Nat → Nat) (horizon : ∀ p, time p ≤ T)
    (expire : ∀ p, KeysExpire (sched p) P T)
    (hard : ∀ h, (dev h).Hardware (upTo events h.length) (keyCount (events.take h.length).flatten))
    (work : ∀ h z x, (deviceCalls (dev h) z H0 (upTo events h.length) slots x).countP isForward ≤ F)
    (count : ∀ h, (dev h).steps+1 ≤ 2^40)
    (writer : ∀ ys, RunWriter H0 events (stagesOf dev reveal ys) slots)
    (decodable : ∀ h, ∀ σ ∈ (dev h).opens, Current (sched h.length) (time h.length) n σ)
    (opened : ∀ h, (dev h).opens.length ≤ 2^19)
    (reads : ∀ es ∈ events, es.count .read = R) (room : keyCount events.flatten ≤ n)
    (starts : events.flatten.head? ≠ some .read) (wide : R^(4096*128) ≤ coins) (pos : 0 < b)
    (succeeds : hits ((tables (N*n) (2^K)).flatMap fun M => (seqs (passes R (2^256) (2^256) coins) events.length).map (Prod.mk M))
      (Finder.Finds (runCollision events dev H0 commit reveal C O slots)) ≤ κ) :
    ((tables (N*n) (2^K)).flatMap fun M => (seqs (passes R (2^256) (2^256) coins) events.length).map (Prod.mk M)).countP
        (fun w => runShort events dev H0 commit reveal (4096*128) coins C O slots (fun h => declaredCredit P n sched time h.length) K F 40 767 170 w.1 w.2) *
        2^126 ≤
      events.length * ((tables (N*n) (2^K)).length * ((2^256)^R * ((2^256)^R * coins))^events.length) + κ * 2^126 := by
  obtain ⟨S,samples⟩ : ∃ S, S = 4096*128 := ⟨_,rfl⟩
  rw [← samples] at wide ⊢
  have h := headline_rules events dev H0 commit reveal S coins C O slots K F 40 767 170 sched scheduled sorted
    time horizon expire hard work count writer decodable (2^19) opened reads room starts (Nat.le_refl _)
    (Nat.pow_pos (by decide)) (Nat.pow_pos (by decide)) pos succeeds
  replace h := less h
  refine charge ?_
  generalize events.length = P at h few ⊢
  rcases P with _ | P
  · have dp : 0 < 2^256 * 2^170 * 2^256 :=
      Nat.mul_pos (Nat.mul_pos (Nat.pow_pos (by decide)) (Nat.pow_pos (by decide))) (Nat.pow_pos (by decide))
    rcases Nat.mul_eq_zero.mp (Nat.le_zero.mp (by rw [Nat.zero_mul,Nat.zero_mul] at h; exact h)) with zero | zero
    · rw [zero]; simp
    · exact absurd zero (Nat.ne_of_gt dp)
  have half : (4096-1)^4096 * 2 ≤ 4096^4096 := by decide +kernel
  have sample : (R-(767+1))^S * 2^128 ≤ R^S := thin (k := 4096) samples (by clear h few succeeds; omega) half (by decide)
  have ranged : (coins / R^S + 1) * (R-(767+1))^S * (4 * 2^126) ≤ 2 * coins := by
    have := Nat.div_mul_le_self coins (R^S)
    calc (coins / R^S + 1) * (R-(767+1))^S * (4 * 2^126) ≤ (coins / R^S + 1) * R^S := by
          rw [Nat.mul_assoc]; exact Nat.mul_le_mul_left _ sample
      _ ≤ 2 * coins := by rw [Nat.succ_mul]; omega
  have calls : R * 2^40 * (P+1) + R * R * (P+1) ≤ 2^127 := by
    have r : R ≤ 2^22 := by omega
    calc R * 2^40 * (P+1) + R * R * (P+1) ≤ 2^22 * 2^40 * 2^64 + 2^22 * 2^22 * 2^64 :=
          Nat.add_le_add (Nat.mul_le_mul (Nat.mul_le_mul_right _ r) few) (Nat.mul_le_mul (Nat.mul_le_mul r r) few)
      _ ≤ 2^127 := by decide +kernel
  generalize hY : ((2^256)^R * ((2^256)^R * coins)) = Y at h ⊢
  have shaped : ∀ G NUM : Nat, G * (2^256 * 2^170 * 2^256) ≤ (P+1) * (Y^(P+1-1) * NUM) * ((tables (N*n) (2^K)).length * (2^256)^R * (2^256)^R) →
      G * (2^256 * 2^170 * 2^256) ≤ NUM * ((P+1) * Y^P * (tables (N*n) (2^K)).length * (2^256)^R * (2^256)^R) := fun G NUM h =>
    Nat.le_trans h (Nat.le_of_eq (by rw [Nat.add_sub_cancel]; ac_rfl))
  have := errors (shaped _ _ h) ranged
    (Nat.le_trans (Nat.mul_le_mul_right _ (Nat.mul_le_mul_right _ (by omega : R+1 ≤ 3*2^20+1))) (by decide +kernel))
    (Nat.le_trans (Nat.mul_le_mul_right _ (Nat.le_trans le (by decide) : R ≤ 2^120)) (by decide))
    (Nat.le_trans (Nat.mul_le_mul_right _ calls) (show 2^127 * (4 * 2^126) ≤ 2^256 by decide +kernel))
    (Nat.pow_pos (by decide)) (Nat.pow_pos (by decide)) (Nat.pow_pos (by decide))
  exact Nat.le_trans this (Nat.le_of_eq (total hY.symm))

end Constructions.ForcedReads
