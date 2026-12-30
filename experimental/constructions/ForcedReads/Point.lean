module

public import constructions.ForcedReads.Resealed

/-! The parameter point: `headline_rules`' value at the sizes of the least of the grid at 5 minutes. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.ForcedReads
open Verity Common
open Verity.PoUS

private theorem errors {G c S P W D Zc T m1 m p e : Nat}
    (h : G*(D*p*Zc) ≤ ((c*(D*p) + (m1*D + m*p)*S)*Zc + T*(D*p)*S)*(P*W))
    (sample : c*e ≤ 4*S) (union : m1*e ≤ p) (digest : m*e ≤ D) (seeds : T*e ≤ 2*Zc)
    (pos : 0 < D*p*Zc) : G*e ≤ 8*(S*(P*W)) := by
  have num : ((c*(D*p) + (m1*D + m*p)*S)*Zc + T*(D*p)*S)*e ≤ 8*(S*(D*p*Zc)) :=
    calc _ = c*e*(D*p*Zc) + m1*e*(D*S*Zc) + m*e*(p*S*Zc) + T*e*(D*p*S) := by simp only [Nat.add_mul]; ac_rfl
      _ ≤ 4*S*(D*p*Zc) + p*(D*S*Zc) + D*(p*S*Zc) + 2*Zc*(D*p*S) := Nat.add_le_add (Nat.add_le_add (Nat.add_le_add
          (Nat.mul_le_mul_right _ sample) (Nat.mul_le_mul_right _ union)) (Nat.mul_le_mul_right _ digest)) (Nat.mul_le_mul_right _ seeds)
      _ = _ := by
        rw [show 4*S*(D*p*Zc) = 4*(S*(D*p*Zc)) from Nat.mul_assoc ..,show p*(D*S*Zc) = S*(D*p*Zc) by ac_rfl,
          show D*(p*S*Zc) = S*(D*p*Zc) by ac_rfl,show 2*Zc*(D*p*S) = 2*(S*(D*p*Zc)) by ac_rfl]
        omega
  refine Nat.le_of_mul_le_mul_right ?_ pos
  calc G*e*(D*p*Zc) = G*(D*p*Zc)*e := Nat.mul_right_comm ..
    _ ≤ _ := Nat.mul_le_mul_right e h
    _ = _*e*(P*W) := Nat.mul_right_comm ..
    _ ≤ _ := Nat.mul_le_mul_right _ num
    _ = _ := by ac_rfl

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
    (`runShort`) are at most a share P·2^-126, and κ more, those on which the finder `findBreak` returns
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
    (succeeds : hits (product (tables (N*n) (2^K)) (seqs (passes R (2^256) (2^256) coins) events.length))
      (Finder.Finds (findBreak events dev H0 commit reveal C O slots)) ≤ κ) :
    (product (tables (N*n) (2^K)) (seqs (passes R (2^256) (2^256) coins) events.length)).countP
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
  have ranged : (coins / R^S + 1) * (R-(767+1))^S * 2^129 ≤ 4 * coins := by
    have := Nat.div_mul_le_self coins (R^S)
    have := Nat.mul_le_mul_left (coins / R^S + 1) sample
    rw [← Nat.mul_assoc,Nat.succ_mul (coins / R^S) (R^S)] at this
    rw [show 2^129 = 2^128 * 2 from rfl,← Nat.mul_assoc]; omega
  have calls : R * 2^40 * (P+1) + R * R * (P+1) ≤ 2^127 := by
    have r : R ≤ 2^22 := by omega
    calc R * 2^40 * (P+1) + R * R * (P+1) ≤ 2^22 * 2^40 * 2^64 + 2^22 * 2^22 * 2^64 :=
          Nat.add_le_add (Nat.mul_le_mul (Nat.mul_le_mul_right _ r) few) (Nat.mul_le_mul (Nat.mul_le_mul r r) few)
      _ ≤ 2^127 := by decide +kernel
  generalize hY : ((2^256)^R * ((2^256)^R * coins)) = Y at h ⊢
  have shaped : ∀ G NUM : Nat, G * (2^256 * 2^170 * 2^256) ≤ (P+1) * (Y^(P+1-1) * NUM) * ((tables (N*n) (2^K)).length * (2^256)^R * (2^256)^R) →
      G * (2^256 * 2^170 * 2^256) ≤ NUM * ((P+1) * Y^P * (tables (N*n) (2^K)).length * (2^256)^R * (2^256)^R) := fun G NUM h =>
    Nat.le_trans h (Nat.le_of_eq (by rw [Nat.add_sub_cancel]; ac_rfl))
  have := errors (e := 2^129) (shaped _ _ h) ranged
    (Nat.le_trans (Nat.mul_le_mul_right _ (Nat.mul_le_mul_right _ (by omega : R+1 ≤ 3*2^20+1))) (by decide +kernel))
    (Nat.le_trans (Nat.mul_le_mul_right _ (Nat.le_trans le (by decide) : R ≤ 2^120)) (by decide))
    (Nat.le_trans (Nat.mul_le_mul_right _ calls) (by decide +kernel)) (by decide +kernel)
  refine Nat.le_trans (Nat.le_of_mul_le_mul_right (c := 8) ?_ (by decide)) (Nat.le_of_eq (total hY.symm))
  rw [Nat.mul_assoc,Nat.mul_comm (coins * _)]; exact this

end Constructions.ForcedReads
