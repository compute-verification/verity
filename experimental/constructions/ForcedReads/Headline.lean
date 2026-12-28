import constructions.ForcedReads.Device

/-! The headline: an accepted run forces memory traffic, off a stated share of executions.

    One statement, for any declared events (writes, re-keys and reads) and a staged device, which names
    each read's block and takes every step from what it has seen. It joins the run on Core's graph
    (`Sound`, `Device`) to the count over encoded memories (`Staged`). Then the parameter point
    (`valley`). -/
set_option autoImplicit false
namespace Verity.ForcedReads
open Verity.PoUS

private theorem kinds {Load m k R Q : Nat} : ∀ cs : List (Asked Load m k R Q),
    cs.countP Sum.isLeft = cs.countP isLoad + cs.countP isForward
  | [] => rfl
  | c :: cs => by
    have := kinds cs
    simp only [List.countP_cons]
    rcases c with (_ | _) | _ <;> simp [isLoad,isForward] <;> omega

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
variable {N n R Q D k Load space b : Nat}
variable (dev : Device (N*n) R Q D k Load space b) (H0 : Fin R × Fin Q → Fin D)
  (commit : Nat → Nat → Nat) (reveal : Oracles (N*n) Q R D → Nat → List Nat)
  (samples coins : Nat) (events : List Event) (C O : Nat) (slots : 0 < N*n)

/-- **The headline.** Declared: the events (any writes, re-keys and reads: R reads, at most n keys)
    of N blocks, and which (block, key) pairs are credited (`credit`). The prover is a staged device,
    any functions: it holds `dev.held M`, one of 2^space values, when the run starts, and then takes its
    steps, each chosen from all it has seen (what it held, the memory's answers, H's answers, the words
    it put out): a load, a forward call, H, or its next word: a write's data or salt, the block a read
    names or the read's digest, put out before the next event's.
    A COUNT over executions x = ((M, v), coin): M a memory of a family whole on the credited pairs, a
    K-bit word for each (block, key) pair, the encoding under the key of the data the device committed
    to; v the reads' digests, H at each read's fresh seed; the sample coin, uniform below `coins` (2^w
    for a coin of w bits). Each is one run of Core's graph for the events against the strategy the
    device induces (`induced`). Let d be the number of distinct credited pairs the reads name on the
    execution. The executions whose run is accepted with no collision opened although the device loads
    fewer than K·d − space − b·F − (a·R + K·e + s) bits are at most a share
    (1 − (e+1)/R)^samples·(1 + R^samples/coins) + R/D + (R+1)·2^-s of all. K·d: the bits of the
    encodings of the d pairs; b·F: bits of forward answers; a·R + K·e + s: the slack, a = log2 of the
    device's steps. For a declared threshold d' the executions that name at least d' credited pairs
    and load fewer than K·d' − … bits are among these. By kind:
    idealized primitive, the codec's permutation: the family is whole on the credited pairs (`whole`:
    `whole_tables` for all pairs of every sequence of words, `whole_fixed` given the words of the pairs
    not credited), error (R+1)·2^-s, a union over d ≤ R; stacked blocks are not free (`determined`);
    idealized primitive, H a random function at each read's fresh seed, error R/D; a call at a seed
    before it is drawn (the read not yet named) is answered apart from H, its error not counted;
    no assumption, the sample of a coin read modulo R^samples, error
    (1 − (e+1)/R)^samples·(1 + R^samples/coins) (`sampled_any`); a break returned, a collision of the
    commitment opened (`collides`);
    hardware: the device learns of the memory only by loads and forward calls (`deviceCalls`), and
    at most F forward calls fit in the run (`work`). -/
theorem headline (family : List (Fin (N*n) → Fin Q)) (credit : Fin (N*n) → Bool) (whole : Whole credit family)
    {K a s : Nat} (F e : Nat) (reads : events.count .read = R) (room : keyCount events ≤ n)
    (work : ∀ x, (deviceCalls dev H0 events slots x).countP isForward ≤ F)
    (word : 2^K ≤ Q) (count : dev.steps+1 ≤ 2^a) (digests : 0 < D) (pos : 0 < b) :
    ((family.flatMap fun M => (tables R D).map (Prod.mk M)).flatMap fun w =>
        (List.range coins).map (Prod.mk w)).countP (fun x =>
          acceptedNoCollision dev H0 commit reveal samples coins events C O slots x &&
          decide (b * (deviceCalls dev H0 events slots x.1).countP isLoad <
            K * pairsNamed (posOf events) (slotOf events slots) credit (dev.ends H0 events slots x.1) -
              space - b*F - (a*R + K*e + s))) * (D * 2^s) ≤
      ((coins / R^samples + 1) * (R-(e+1))^samples * (D * 2^s) + ((R+1) * D + R * 2^s) * coins) *
        (family.length * D^R) := by
  let pn (w : Oracles (N*n) Q R D) := pairsNamed (posOf events) (slotOf events slots) credit (dev.ends H0 events slots w)
  let T (d : Nat) := (K*d - space - (a*R + K*e + s)) / b
  let fit (d : Nat) : Bool := decide (space + (a*R + K*e + s) ≤ K*d)
  let low (w : Oracles (N*n) Q R D) : Bool :=
    fit (pn w) && decide ((dev.ends H0 events slots w).answers.length ≤ T (pn w)) && high e (dev.right H0 events slots w)
  have rare : ∀ w, low w = false → (List.range coins).countP (fun coin =>
      acceptedNoCollision dev H0 commit reveal samples coins events C O slots (w,coin) &&
      decide (b * (deviceCalls dev H0 events slots w).countP isLoad < K * pn w - space - b*F - (a*R + K*e + s))) ≤
      (coins / R^samples + 1) * (R-(e+1))^samples := by
    intro w no
    by_cases thr : b * (deviceCalls dev H0 events slots w).countP isLoad < K * pn w - space - b*F - (a*R + K*e + s)
    rotate_left
    · rw [List.countP_eq_zero.mpr fun x _ => by simp [thr]]
      exact Nat.zero_le _
    have len : (dev.ends H0 events slots w).answers.length ≤ T (pn w) := by
      have calls : (dev.ends H0 events slots w).answers.length =
          (deviceCalls dev H0 events slots w).countP Sum.isLeft :=
        (answers_calls (dev.next (dev.held w.1)) (dev.tells w.1) (hashAt (posOf events) (slotOf events slots) w H0)
          dev.steps {}).trans (Nat.zero_add _)
      have fw := Nat.mul_le_mul_left b (work w)
      refine (Nat.le_div_iff_mul_le pos).mpr ?_
      rw [calls,kinds,Nat.mul_comm,Nat.mul_add]
      omega
    let bad (j : Nat) : Bool := if h : j < R then !dev.right H0 events slots w ⟨j,h⟩ else false
    have many : e < (List.range R).countP bad := by
      have total := count_not (dev.right H0 events slots w) (List.finRange R)
      have fits : fit (pn w) = true := by simp only [fit,decide_eq_true_eq]; omega
      have : high e (dev.right H0 events slots w) = false := by simpa [low,len,fits] using no
      rw [range_fin,List.length_finRange] at *
      simp only [high,decide_eq_false_iff_not] at this
      simp only [bad,Fin.is_lt,↓reduceDIte,Fin.eta]
      omega
    refine Nat.le_trans (List.countP_mono_left fun coin below ok => ?_) (sampled_any R bad e many samples coins)
    simp only [Bool.and_eq_true] at ok
    refine List.all_eq_true.mpr fun j mem => ?_
    by_cases h : j < R
    · simpa [bad,h] using join dev H0 commit reveal samples coins events C O slots reads room (w,coin)
        (List.mem_range.mp below) ok.1 ⟨j,h⟩ mem
    · simp [bad,h]
  have first := split (List.range coins) (fun x : Oracles (N*n) Q R D × Nat =>
    acceptedNoCollision dev H0 commit reveal samples coins events C O slots x &&
    decide (b * (deviceCalls dev H0 events slots x.1).countP isLoad < K * pn x.1 - space - b*F - (a*R + K*e + s)))
    low _ rare (family.flatMap fun M => (tables R D).map (Prod.mk M))
  have small : ∀ d, fit d = true → 2^space * ((2^b)^(T d) * (dev.steps+1)^R) * 2^s ≤ Q^(d-e) := fun d fits =>
    calc 2^space * ((2^b)^(T d) * (dev.steps+1)^R) * 2^s
        ≤ 2^space * ((2^b)^(T d) * (2^a)^R) * 2^s := Nat.mul_le_mul_right _ (Nat.mul_le_mul_left _
          (Nat.mul_le_mul_left _ (Nat.pow_le_pow_left count R)))
      _ = 2^(space + b*(T d) + a*R + s) := by simp only [← Nat.pow_mul,← Nat.pow_add,Nat.add_assoc]
      _ ≤ 2^(K*(d-e)) := Nat.pow_le_pow_right (by decide) (by
        have := Nat.mul_div_le (K*d - space - (a*R + K*e + s)) b
        have : K*(d-e) = K*d - K*e := Nat.mul_sub K d e
        have := of_decide_eq_true fits
        show space + b*((K*d - space - (a*R + K*e + s)) / b) + a*R + s ≤ K*(d-e)
        omega)
      _ = (2^K)^(d-e) := Nat.pow_mul ..
      _ ≤ Q^(d-e) := Nat.pow_le_pow_left word _
  have hashed := digests_need_encodings family credit whole (posOf events) (slotOf events slots) dev.held dev.tells H0
    dev.next fit T dev.steps e (2^s) (Nat.pow_pos (by decide)) digests small
  rw [List.length_range,length_product,length_tables] at first
  exact join_counts first hashed

end

/-! The parameter point. -/

private theorem errors {G c S P D m1 m p p' : Nat} (h : G*(D*p) ≤ (c*(D*p) + (m1*D + m*p)*S)*P)
    (sample : c*(4*p') ≤ 2*S) (union : m1*(4*p') ≤ p) (digest : m*(4*p') ≤ D) (pos : 0 < D) (ppos : 0 < p) :
    G*p' ≤ S*P := by
  have t1 : c*(4*p')*(D*p*P) ≤ 2*S*(D*p*P) := Nat.mul_le_mul_right _ sample
  have t2 : m1*(4*p')*(D*S*P) ≤ p*(D*S*P) := Nat.mul_le_mul_right _ union
  have t3 : m*(4*p')*(p*S*P) ≤ D*(p*S*P) := Nat.mul_le_mul_right _ digest
  have e0 : D*p*(4*(G*p')) = G*(D*p)*(4*p') := by ac_rfl
  have e1 : (c*(D*p) + (m1*D + m*p)*S)*P*(4*p') =
      c*(4*p')*(D*p*P) + (m1*(4*p')*(D*S*P) + m*(4*p')*(p*S*P)) := by
    simp only [Nat.add_mul]
    congr 1
    · ac_rfl
    · congr 1 <;> ac_rfl
  have e2 : 2*S*(D*p*P) = 2*(D*p*(S*P)) := by ac_rfl
  have e3 : p*(D*S*P) = D*p*(S*P) := by ac_rfl
  have e4 : D*(p*S*P) = D*p*(S*P) := by ac_rfl
  have e5 : D*p*(4*(S*P)) = 4*(D*p*(S*P)) := by ac_rfl
  have h' := Nat.mul_le_mul_right (4*p') h
  have : D*p*(4*(G*p')) ≤ D*p*(4*(S*P)) := by
    rw [e0,e5]; rw [e1] at h'; rw [e2] at t1; rw [e3] at t2; rw [e4] at t3
    omega
  have := Nat.le_of_mul_le_mul_left this (Nat.mul_pos pos ppos)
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

/-- **The parameter point**, the headline's value at the 5-minute valley's sizes, with nothing
    evaluated: any declared events with at most 3·2^20 reads of K-bit blocks (96 GiB is 3·2^20 blocks
    of K = 2^18 bits), 256-bit digests, 4096·128 reads opened by a sample coin of any range that holds
    R^(4096·128) (a coin of w bits: 2^w), a staged device of fewer than 2^40 steps, e = 767 reads
    missed (one in 4096 of all), s = 150. A COUNT over executions, each one run of Core's graph against
    the induced strategy: the runs accepted with no collision opened although the device loads fewer
    than K·d − space − b·F − (40·R + K·767 + 150) bits, d the credited pairs its reads name on the
    execution, are at most a share 2^-126: 2^-127 for the sample and its coin's range, R/2^256 for H
    and (R+1)·2^-150 for the permutation. Hypotheses as in `headline`. -/
theorem valley {N n R k Load space b K : Nat} (le : R ≤ 3 * 2^20)
    (dev : Device (N*n) R (2^K) (2^256) k Load space b) (H0 : Fin R × Fin (2^K) → Fin (2^256))
    (commit : Nat → Nat → Nat) (reveal : Oracles (N*n) (2^K) R (2^256) → Nat → List Nat)
    (coins : Nat) (events : List Event) (C O : Nat) (slots : 0 < N*n)
    (family : List (Fin (N*n) → Fin (2^K))) (credit : Fin (N*n) → Bool) (whole : Whole credit family) (F : Nat)
    (reads : events.count .read = R) (room : keyCount events ≤ n)
    (work : ∀ x, (deviceCalls dev H0 events slots x).countP isForward ≤ F)
    (count : dev.steps+1 ≤ 2^40) (wide : R^(4096*128) ≤ coins) (pos : 0 < b) :
    ((family.flatMap fun M => (tables R (2^256)).map (Prod.mk M)).flatMap fun w =>
        (List.range coins).map (Prod.mk w)).countP (fun x =>
          acceptedNoCollision dev H0 commit reveal (4096*128) coins events C O slots x &&
          decide (b * (deviceCalls dev H0 events slots x.1).countP isLoad <
            K * pairsNamed (posOf events) (slotOf events slots) credit (dev.ends H0 events slots x.1) -
              space - b*F - (40*R + K*767 + 150))) * 2^126 ≤
      coins * (family.length * (2^256)^R) := by
  have half : (4096-1)^4096 * 2 ≤ 4096^4096 := by decide +kernel
  obtain ⟨S,samples⟩ : ∃ S, S = 4096*128 := ⟨_,rfl⟩
  have sample : (R-(767+1))^S * 2^128 ≤ R^S := thin (k := 4096) samples (by omega) half (by decide)
  rw [← samples] at wide ⊢
  have ranged : (coins / R^S + 1) * (R-(767+1))^S * (4 * 2^126) ≤ 2 * coins := by
    have := Nat.div_mul_le_self coins (R^S)
    calc (coins / R^S + 1) * (R-(767+1))^S * (4 * 2^126) ≤ (coins / R^S + 1) * R^S := by
          rw [Nat.mul_assoc]; exact Nat.mul_le_mul_left _ sample
      _ ≤ 2 * coins := by rw [Nat.succ_mul]; omega
  exact errors (headline dev H0 commit reveal S coins events C O slots family credit whole F 767
      reads room work (Nat.le_refl _) count (Nat.pow_pos (by decide)) pos) ranged
    (Nat.le_trans (Nat.mul_le_mul_right _ (by omega : R+1 ≤ 2^22)) (by decide))
    (Nat.le_trans (Nat.mul_le_mul_right _ (Nat.le_trans le (by decide) : R ≤ 2^128)) (by decide))
    (Nat.pow_pos (by decide)) (Nat.pow_pos (by decide))

end Verity.ForcedReads
