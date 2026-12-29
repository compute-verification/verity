import constructions.ForcedReads.Join
import constructions.ForcedReads.Passes

/-! One pass, counted (`pass`): any events and a staged device with its writer; the count over encoded
    memories (`Encoding`), the reads' seeds (`Seeds`) and the sample coin. COUNT over executions. -/
set_option autoImplicit false
namespace Constructions.ForcedReads
open Verity Common
open Verity.PoUS

private theorem kinds {Load m k Z Q : Nat} : ∀ cs : List (Asked Load m k Z Q),
    cs.countP (answered fun x => (decodeOf x).isSome) = cs.countP isLoad + cs.countP isForward
  | [] => rfl
  | c :: cs => by
    have ih := kinds cs
    rcases c with (_ | _ | _) | _ | _ <;> simp only [List.countP_cons,ih] <;>
      simp [isLoad,isForward,answered,decodeOf] <;> omega

private theorem range_fin (p : Nat → Bool) : ∀ n : Nat,
    (List.range n).countP p = (List.finRange n).countP fun i => p i.val := by
  intro n
  induction n generalizing p with
  | zero => rfl
  | succ n ih =>
    rw [List.range_succ_eq_map,List.finRange_succ,List.countP_cons,List.countP_cons,List.countP_map,
      List.countP_map,ih]
    rfl

private theorem join_counts {G A S P c X Dp : Nat} (first : G ≤ A*S + P*c) (hashed : A*Dp ≤ X*P) :
    G*Dp ≤ (c*Dp + X*S)*P :=
  calc G*Dp ≤ (A*S + P*c)*Dp := Nat.mul_le_mul_right _ first
    _ = A*Dp*S + c*Dp*P := by rw [Nat.add_mul]; congr 1 <;> ac_rfl
    _ ≤ X*P*S + c*Dp*P := Nat.add_le_add_right (Nat.mul_le_mul_right _ hashed) _
    _ = _ := (Nat.add_comm _ _).trans (by rw [Nat.add_mul (c*Dp) (X*S) P]; congr 1; ac_rfl)

section
variable {N n R Z Q D k Load space b : Nat}
variable (dev : Device (N*n) R Z Q D k Load space b) (z : Fin R → Fin Z) (H0 : Fin Z × Fin Q → Fin D)
  (samples coins : Nat) (events : List Event) (slots : 0 < N*n)

/-- Every read the pass's coin samples carries the right digest: H of the encoding the read is of. -/
def sampledRight (x : Oracles (N*n) Q R D × Nat) : Bool :=
  (baseDigits R samples x.2).all fun j => if h : j < R then dev.right z H0 events slots x.1 ⟨j,h⟩ else true

/-- The device loads in the pass fewer than K·d − space − b·F − (a·(R + #opens) + K·e + s) bits, d the
    distinct credited pairs its reads name. -/
def loadsFew (credit : Fin (N*n) → Bool) (K F a e s : Nat) (x : Oracles (N*n) Q R D) : Bool :=
  decide (b * (deviceCalls dev z H0 events slots x).countP isLoad <
    K * pairsNamed (posOf events) (slotOf events slots) credit (dev.ends z H0 events slots x) -
      space - b*F - (a*(R + dev.opens.length) + K*e + s))

/-- **A pass is short.** Every read the pass's coin samples carries the right digest although the
    device loads few bits; or two of its reads share a seed, or the device calls H at a read's seed
    before the read is named. -/
def shortPass (credit : Fin (N*n) → Bool) (K F a e s : Nat) (x : Oracles (N*n) Q R D × Nat) : Bool :=
  clash z || early z (dev.ends z H0 events slots x.1) ||
    (sampledRight dev z H0 samples events slots x && loadsFew dev z H0 events slots credit K F a e s x.1)

/-- The headline's count for one sequence of distinct seeds: over the memories, the digests and the
    sample coin. -/
private theorem given_seeds (family : List (Fin (N*n) → Fin Q)) (credit : Fin (N*n) → Bool)
    (whole : Whole (fun σ => credit σ || decide (σ ∈ dev.opens)) family)
    (fixed : ∀ M ∈ family, ∀ M' ∈ family, ∀ sent σ, credit σ = true → dev.decodes events M sent σ = dev.decodes events M' sent σ)
    {K a s : Nat} (timed : dev.Timed) {Y : Nat} (opened : dev.opens.length ≤ Y)
    (F e : Nat) (work : ∀ x, (deviceCalls dev z H0 events slots x).countP isForward ≤ F)
    (word : 2^K ≤ Q) (count : dev.steps+1 ≤ 2^a) (digests : 0 < D) (pos : 0 < b) :
    ((family.flatMap fun M => (tables R D).map (Prod.mk M)).flatMap fun w =>
        (List.range coins).map (Prod.mk w)).countP (fun x =>
          sampledRight dev z H0 samples events slots x &&
          decide (b * (deviceCalls dev z H0 events slots x.1).countP isLoad <
            K * pairsNamed (posOf events) (slotOf events slots) credit (dev.ends z H0 events slots x.1) -
              space - b*F - (a*(R + dev.opens.length) + K*e + s))) * (D * 2^s) ≤
      ((coins / R^samples + 1) * (R-(e+1))^samples * (D * 2^s) + ((R+1) * (Y+1) * D + R * 2^s) * coins) *
        (family.length * D^R) := by
  let pn (w : Oracles (N*n) Q R D) := pairsNamed (posOf events) (slotOf events slots) credit (dev.ends z H0 events slots w)
  let T (d : Nat) := (K*d - space - (a*(R + dev.opens.length) + K*e + s)) / b
  let fit (d : Nat) : Bool := decide (space + (a*(R + dev.opens.length) + K*e + s) ≤ K*d)
  let low (w : Oracles (N*n) Q R D) : Bool :=
    fit (pn w) && decide ((dev.ends z H0 events slots w).answers.length ≤ T (pn w)) && high e (dev.right z H0 events slots w)
  have rare : ∀ w, low w = false → (List.range coins).countP (fun coin =>
      sampledRight dev z H0 samples events slots (w,coin) &&
      decide (b * (deviceCalls dev z H0 events slots w).countP isLoad < K * pn w - space - b*F - (a*(R + dev.opens.length) + K*e + s))) ≤
      (coins / R^samples + 1) * (R-(e+1))^samples := by
    intro w no
    by_cases thr : b * (deviceCalls dev z H0 events slots w).countP isLoad < K * pn w - space - b*F - (a*(R + dev.opens.length) + K*e + s)
    rotate_left
    · rw [List.countP_eq_zero.mpr fun x _ => by simp [thr]]
      exact Nat.zero_le _
    have len : (dev.ends z H0 events slots w).answers.length ≤ T (pn w) := by
      have calls : (dev.ends z H0 events slots w).answers.length =
          (deviceCalls dev z H0 events slots w).countP (answered fun x => (decodeOf x).isSome) :=
        (answers_calls (fun g => dev.next (dev.held w.1) g (seen (posOf events) z g.sent.length)) (dev.tells w.1)
          (hashAt (posOf events) (slotOf events slots) w z H0) (dev.decs events w.1) (fun x => (decodeOf x).isSome)
          (fun sent x => by simp [Device.decs,decAt]) dev.steps {}).trans (Nat.zero_add _)
      have fw := Nat.mul_le_mul_left b (work w)
      refine (Nat.le_div_iff_mul_le pos).mpr ?_
      rw [calls,kinds,Nat.mul_comm,Nat.mul_add]
      omega
    let bad (j : Nat) : Bool := if h : j < R then !dev.right z H0 events slots w ⟨j,h⟩ else false
    have many : e < (List.range R).countP bad := by
      have total := count_not (dev.right z H0 events slots w) (List.finRange R)
      have fits : fit (pn w) = true := by simp only [fit,decide_eq_true_eq]; omega
      have : high e (dev.right z H0 events slots w) = false := by simpa [low,len,fits] using no
      rw [range_fin,List.length_finRange] at *
      simp only [high,decide_eq_false_iff_not] at this
      simp only [bad,Fin.is_lt,↓reduceDIte,Fin.eta]
      omega
    refine Nat.le_trans (List.countP_mono_left fun coin below ok => ?_) (sampled_any R bad e many samples coins)
    simp only [Bool.and_eq_true] at ok
    refine List.all_eq_true.mpr fun j mem => ?_
    by_cases h : j < R
    · simpa [bad,h] using List.all_eq_true.mp ok.1 j mem
    · simp [bad,h]
  have first := count_split Prod.mk (fun x : Oracles (N*n) Q R D × Nat =>
    sampledRight dev z H0 samples events slots x &&
    decide (b * (deviceCalls dev z H0 events slots x.1).countP isLoad < K * pn x.1 - space - b*F - (a*(R + dev.opens.length) + K*e + s)))
    low (List.range coins) _ (family.flatMap fun M => (tables R D).map (Prod.mk M)) fun a _ => rare a
  have small : ∀ d, fit d = true →
      2^space * ((2^b)^(T d) * ((dev.steps+1)^R * (dev.steps+1)^dev.opens.length)) * 2^s ≤ Q^(d-e) := fun d fits =>
    calc 2^space * ((2^b)^(T d) * ((dev.steps+1)^R * (dev.steps+1)^dev.opens.length)) * 2^s
        ≤ 2^space * ((2^b)^(T d) * ((2^a)^R * (2^a)^dev.opens.length)) * 2^s := Nat.mul_le_mul_right _ (Nat.mul_le_mul_left _
          (Nat.mul_le_mul_left _ (Nat.mul_le_mul (Nat.pow_le_pow_left count R) (Nat.pow_le_pow_left count _))))
      _ = 2^(space + b*(T d) + a*R + a*dev.opens.length + s) := by simp only [← Nat.pow_mul,← Nat.pow_add,Nat.add_assoc]
      _ ≤ 2^(K*(d-e)) := Nat.pow_le_pow_right (by decide) (by
        have := Nat.mul_div_le (K*d - space - (a*(R + dev.opens.length) + K*e + s)) b
        have : K*(d-e) = K*d - K*e := Nat.mul_sub K d e
        have := of_decide_eq_true fits
        have : a*(R + dev.opens.length) = a*R + a*dev.opens.length := Nat.mul_add ..
        show space + b*((K*d - space - (a*(R + dev.opens.length) + K*e + s)) / b) + a*R + a*dev.opens.length + s ≤ K*(d-e)
        omega)
      _ = (2^K)^(d-e) := Nat.pow_mul ..
      _ ≤ Q^(d-e) := Nat.pow_le_pow_left word _
  have hashed := digests_need_encodings family credit (fun σ => credit σ || decide (σ ∈ dev.opens))
    (dev.young events family credit) whole (fun _ h => by simp [h])
    (fun _ h => by simp only [Device.young,Bool.and_eq_true,decide_eq_true_eq] at h; simp [h.1.1])
    (fun _ h => by simp only [Device.young,Bool.and_eq_true,Bool.not_eq_true'] at h; exact h.1.2)
    (posOf events) (slotOf events slots)
    dev.held dev.tells decodeOf (dev.decodes events) dev.away dev.opens (fun M sent σ no => by simp [Device.decodes,no])
    (fun M m M' m' sent σ hy => by
      cases hc : credit σ
      · exact old_fixed dev events m m' sent hc hy
      · exact fixed M m M' m' sent σ hc)
    (fun M m sent σ B hy hB => decodes_lt dev events hB)
    (fun M _ M' _ sent σ _ => young_ready dev events M M' sent σ)
    (fun M m sent sent' σ B B' hy hB hB' => young_stable dev events timed hy hB hB')
    z H0 dev.next fit T dev.steps e (2^s) (Nat.pow_pos (by decide)) digests small
  have ys := Nat.le_trans (opens_le dev.opens (dev.young events family credit)) opened
  replace hashed := Nat.le_trans hashed (Nat.mul_le_mul_right _ (Nat.add_le_add_right
    (Nat.mul_le_mul_right _ (Nat.mul_le_mul_left _ (Nat.succ_le_succ ys))) _))
  rw [List.length_range,length_product,length_tables] at first
  exact join_counts first hashed

private theorem with_seeds {G G1 G2 G3 Dp Zc X LD W coins RR Rt : Nat} (tot : G ≤ G2 + G3 + G1)
    (h1 : G1 * Dp ≤ W * (X * LD)) (h2 : G2 * Zc ≤ LD * coins * (RR * W)) (h3 : G3 * Zc ≤ LD * coins * (Rt * W)) :
    G * (Dp * Zc) ≤ (X * Zc + (Rt + RR) * Dp * coins) * (LD * W) :=
  calc G * (Dp * Zc) ≤ (G2 + G3 + G1) * (Dp * Zc) := Nat.mul_le_mul_right _ tot
    _ = G2 * Zc * Dp + G3 * Zc * Dp + G1 * Dp * Zc := by simp only [Nat.add_mul]; congr 1; congr 1 <;> ac_rfl; ac_rfl
    _ ≤ LD * coins * (RR * W) * Dp + LD * coins * (Rt * W) * Dp + W * (X * LD) * Zc :=
      Nat.add_le_add (Nat.add_le_add (Nat.mul_le_mul_right _ h2) (Nat.mul_le_mul_right _ h3)) (Nat.mul_le_mul_right _ h1)
    _ = (X * Zc + (Rt + RR) * Dp * coins) * (LD * W) := by
      simp only [Nat.add_mul]
      rw [Nat.add_comm (LD * coins * (RR * W) * Dp),Nat.add_comm _ (W * (X * LD) * Zc)]
      congr 1
      · ac_rfl
      · congr 1 <;> ac_rfl

/-- **One pass, counted.** The pass's events (any writes, re-keys and reads) of N blocks and its
    credited (block, key) pairs (`credit`); a staged device with its writer, any functions (`headline`
    says what a device is). A COUNT over executions x = (z, ((M, v), coin)): z the reads' seeds, each
    uniform among Z; M the memory, of a family whole on the credited pairs; v the reads' digests, H at
    each read's seed and encoding; the sample coin, uniform below `coins`. The executions on which the
    pass is short (`shortPass`: every sampled read carries the right digest although the device loads
    few bits, or the seeds clash or are called early) are at most a share
    (1 − (e+1)/R)^samples·(1 + R^samples/coins) + R/D + (R+1)·(Y+1)·2^-s + R·(steps + R)/Z of all, Y at
    least #opens. The family is whole on the credited pairs and those of `opens` (`whole`). `fixed`: what
    a decode of a credited pair returns does not vary over the family (`under_rules` gives it and
    `whole` under both resealing rules; without them the count fails, `Toy.stackDecoderOn`); a pair of
    `opens` not credited may vary; whether a write is the writer's does not vary with the memory (`timed`). -/
theorem pass (family : List (Fin (N*n) → Fin Q)) (credit : Fin (N*n) → Bool)
    (whole : Whole (fun σ => credit σ || decide (σ ∈ dev.opens)) family)
    (fixed : ∀ M ∈ family, ∀ M' ∈ family, ∀ sent σ, credit σ = true → dev.decodes events M sent σ = dev.decodes events M' sent σ)
    {K a s : Nat} (timed : dev.Timed) {Y : Nat} (opened : dev.opens.length ≤ Y) (F e : Nat) (work : ∀ z x, (deviceCalls dev z H0 events slots x).countP isForward ≤ F)
    (word : 2^K ≤ Q) (count : dev.steps+1 ≤ 2^a) (digests : 0 < D) (pos : 0 < b) :
    ((tables R Z).flatMap fun z => (((family.flatMap fun M => (tables R D).map (Prod.mk M)).flatMap fun w =>
        (List.range coins).map (Prod.mk w))).map (Prod.mk z)).countP (fun x =>
          shortPass dev x.1 H0 samples events slots credit K F a e s x.2) * (D * 2^s * Z) ≤
      (((coins / R^samples + 1) * (R-(e+1))^samples * (D * 2^s) + ((R+1) * (Y+1) * D + R * 2^s) * coins) * Z +
        (R * dev.steps + R * R) * (D * 2^s) * coins) * (family.length * D^R * Z^R) := by
  simp only [shortPass,loadsFew]
  rcases Nat.eq_zero_or_pos Z with rfl | zpos
  · simp
  let inner := (family.flatMap fun M => (tables R D).map (Prod.mk M)).flatMap fun w => (List.range coins).map (Prod.mk w)
  let E (x : (Fin R → Fin Z) × Oracles (N*n) Q R D × Nat) : Bool :=
    sampledRight dev x.1 H0 samples events slots x.2 &&
    decide (b * (deviceCalls dev x.1 H0 events slots x.2.1).countP isLoad <
      K * pairsNamed (posOf events) (slotOf events slots) credit (dev.ends x.1 H0 events slots x.2.1) -
        space - b*F - (a*(R + dev.opens.length) + K*e + s))
  have size : inner.length = family.length * D^R * coins := by
    simp only [inner]; rw [length_product,length_product,length_tables,List.length_range]
  have dp : 0 < D * 2^s := Nat.mul_pos digests (Nat.pow_pos (by decide))
  have one := count_rows (fun (z : Fin R → Fin Z) y => (z,y)) (fun x => !clash x.1 && E x) inner
    (((coins / R^samples + 1) * (R-(e+1))^samples * (D * 2^s) + ((R+1) * (Y+1) * D + R * 2^s) * coins) *
      (family.length * D^R) / (D * 2^s)) (tables R Z) fun z _ => by
    cases hc : clash z
    · exact (Nat.le_div_iff_mul_le dp).mpr (by
        simpa [hc,E] using given_seeds dev z H0 samples coins events slots family credit whole fixed timed opened F e
          (work z) word count digests pos)
    · simp [hc]
  have two := count_cols (fun (z : Fin R → Fin Z) y => (z,y)) (fun x => clash x.1) (tables R Z)
    (R * R * (tables R Z).length / Z) inner fun y _ => (Nat.le_div_iff_mul_le zpos).mpr clash_rare
  have three := count_cols (fun (z : Fin R → Fin Z) y => (z,y))
    (fun x : (Fin R → Fin Z) × Oracles (N*n) Q R D × Nat => early x.1 (dev.ends x.1 H0 events slots x.2.1))
    (tables R Z) (R * dev.steps * (tables R Z).length / Z) inner fun y _ => (Nat.le_div_iff_mul_le zpos).mpr
      (early_rare (posOf events) (slotOf events slots) dev.held dev.tells (dev.decs events) H0 dev.next dev.steps y.1)
  have tot := Nat.le_trans (List.countP_mono_left (l := (tables R Z).flatMap fun z => inner.map (Prod.mk z))
    (p := fun x => clash x.1 || early x.1 (dev.ends x.1 H0 events slots x.2.1) || E x)
    (q := fun x => (clash x.1 || early x.1 (dev.ends x.1 H0 events slots x.2.1)) || (!clash x.1 && E x))
    fun x _ h => by cases hc : clash x.1 <;> simp_all)
    (Nat.le_trans (count_or _ _ _) (Nat.add_le_add_right (count_or _ _ _) _))
  rw [length_tables] at one two three
  rw [size] at two three
  refine with_seeds tot ?_ ?_ ?_
  · calc _ ≤ Z^R * (((coins / R^samples + 1) * (R-(e+1))^samples * (D * 2^s) + ((R+1) * (Y+1) * D + R * 2^s) * coins) *
          (family.length * D^R) / (D * 2^s)) * (D * 2^s) := Nat.mul_le_mul_right _ one
      _ ≤ _ := by rw [Nat.mul_assoc]; exact Nat.mul_le_mul_left _ (Nat.div_mul_le_self ..)
  · calc _ ≤ family.length * D^R * coins * (R * R * Z^R / Z) * Z := Nat.mul_le_mul_right _ two
      _ ≤ _ := by rw [Nat.mul_assoc]; exact Nat.mul_le_mul_left _ (Nat.div_mul_le_self ..)
  · calc _ ≤ family.length * D^R * coins * (R * dev.steps * Z^R / Z) * Z := Nat.mul_le_mul_right _ three
      _ ≤ _ := by rw [Nat.mul_assoc]; exact Nat.mul_le_mul_left _ (Nat.div_mul_le_self ..)

end

end Constructions.ForcedReads
