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

private theorem join_counts {G A S P c C D Q' m p : Nat} (first : G ≤ A*S + P*c)
    (hashed : A*(D*Q') ≤ (C*D + m*Q')*P) (small : C*p ≤ Q') (qpos : 0 < Q') :
    G*(D*p) ≤ (c*(D*p) + (D + m*p)*S)*P := by
  have h1 : A*(D*p) ≤ (D + m*p)*P := by
    refine Nat.le_of_mul_le_mul_left ?_ qpos
    calc Q'*(A*(D*p)) = A*(D*Q')*p := by ac_rfl
      _ ≤ (C*D + m*Q')*P*p := Nat.mul_le_mul_right _ hashed
      _ = (C*p*D + m*p*Q')*P := by simp only [Nat.add_mul]; congr 1 <;> ac_rfl
      _ ≤ (Q'*D + m*p*Q')*P := Nat.mul_le_mul_right _ (Nat.add_le_add_right (Nat.mul_le_mul_right D small) _)
      _ = Q'*((D + m*p)*P) := by simp only [Nat.add_mul,Nat.mul_add]; congr 1 <;> ac_rfl
  calc G*(D*p) ≤ (A*S + P*c)*(D*p) := Nat.mul_le_mul_right _ first
    _ = A*(D*p)*S + c*(D*p)*P := by rw [Nat.add_mul]; congr 1 <;> ac_rfl
    _ ≤ (D + m*p)*P*S + c*(D*p)*P := Nat.add_le_add_right (Nat.mul_le_mul_right _ h1) _
    _ = _ := (Nat.add_comm _ _).trans (by rw [Nat.add_mul (c*(D*p)) ((D + m*p)*S) P]; congr 1; ac_rfl)

section
variable {N n R Q D k Load space b : Nat}
variable (dev : Device (N*n) R Q D k Load space b) (H0 : Fin R × Fin Q → Fin D)
  (commit : Nat → Nat → Nat) (reveal : Oracles (N*n) Q R D → Nat → List Nat)
  (samples coins : Nat) (events : List Event) (C O : Nat) (slots : 0 < N*n)

/-- **The headline.** Declared: the events (any writes, re-keys and reads, R reads) of N blocks. The
    prover is a staged device, any functions: it holds `dev.held M`, one of 2^space values, when the
    run starts, and then takes its steps, each chosen from all it has seen (what it held, the memory's
    answers, H's answers, the words it sent): a load, a forward call, H, or its next word, the block a
    read names or the read's digest, sent before the next read is named.
    A COUNT over executions x = ((M, v), coin): M a memory of a whole family, a K-bit word for each
    (block, key) pair, the encoding of the block's data under the key; v the reads' digests, H at each
    read's fresh seed; the sample coin, uniform below `coins` (2^w for a coin of w bits). Each is one
    run of Core's graph for the events against the strategy the device induces (`induced`). The
    executions whose run is accepted with no collision opened and whose reads name at least d distinct
    (block, key) pairs, although the device loads fewer than K·d − space − b·F − (a·R + K·e + s) bits,
    are at most a share (1 − (e+1)/R)^samples·(1 + R^samples/coins) + R/D + 2^-s of all. K·d: the bits
    of the encodings of d pairs; b·F: bits of forward answers; a·R + K·e + s: the slack, a = log2 of
    the device's steps. A device that names its blocks in a fixed order naming d pairs names d on every
    execution. By kind:
    idealized primitive, the codec's permutation: the family is whole (`whole`, which `whole_tables`
    gives for every sequence of words), error 2^-s; stacked blocks are not free (`determined`);
    idealized primitive, H a random function at each read's fresh seed, error R/D; a call at a seed
    before it is drawn (the read not yet named) is answered apart from H, its error not counted;
    no assumption, the sample of a coin read modulo R^samples, error
    (1 − (e+1)/R)^samples·(1 + R^samples/coins) (`sampled_any`); a break returned, a collision of the
    commitment opened (`collides`);
    hardware: the device learns of the memory only by loads and forward calls (`deviceCalls`), and
    at most F forward calls fit in the run (`work`). -/
theorem headline (family : List (Fin (N*n) → Fin Q)) (whole : Whole family) {K a s : Nat} (F e d : Nat)
    (reads : events.count .read = R) (room : keyCount events ≤ n)
    (work : ∀ x, (deviceCalls dev H0 events slots x).countP isForward ≤ F)
    (word : 2^K ≤ Q) (count : dev.steps+1 ≤ 2^a) (digests : 0 < D) (pos : 0 < b) :
    ((family.flatMap fun M => (tables R D).map (Prod.mk M)).flatMap fun w =>
        (List.range coins).map (Prod.mk w)).countP (fun x =>
          acceptedNoCollision dev H0 commit reveal samples coins events C O slots x &&
          decide (d ≤ pairsNamed (posOf events) (slotOf events slots) (dev.ends H0 events slots x.1)) &&
          decide (b * (deviceCalls dev H0 events slots x.1).countP isLoad <
            K*d - space - b*F - (a*R + K*e + s))) * (D * 2^s) ≤
      ((coins / R^samples + 1) * (R-(e+1))^samples * (D * 2^s) + (D + R * 2^s) * coins) *
        (family.length * D^R) := by
  let T := (K*d - space - (a*R + K*e + s)) / b
  let low (w : Oracles (N*n) Q R D) : Bool :=
    decide ((dev.ends H0 events slots w).answers.length ≤ T) &&
      decide (d ≤ pairsNamed (posOf events) (slotOf events slots) (dev.ends H0 events slots w)) && high e (dev.right H0 events slots w)
  by_cases fit : space + (a*R + K*e + s) ≤ K*d
  rotate_left
  · rw [List.countP_eq_zero.mpr fun x _ => by simp; intro _ _; omega,Nat.zero_mul]
    exact Nat.zero_le _
  have rare : ∀ w, low w = false → (List.range coins).countP (fun coin =>
      acceptedNoCollision dev H0 commit reveal samples coins events C O slots (w,coin) &&
      decide (d ≤ pairsNamed (posOf events) (slotOf events slots) (dev.ends H0 events slots w)) &&
      decide (b * (deviceCalls dev H0 events slots w).countP isLoad < K*d - space - b*F - (a*R + K*e + s))) ≤
      (coins / R^samples + 1) * (R-(e+1))^samples := by
    intro w no
    by_cases thr : d ≤ pairsNamed (posOf events) (slotOf events slots) (dev.ends H0 events slots w) ∧
      b * (deviceCalls dev H0 events slots w).countP isLoad < K*d - space - b*F - (a*R + K*e + s)
    rotate_left
    · rw [List.countP_eq_zero.mpr fun x _ => by simp; intro _ h; have := fun h' => thr ⟨h,h'⟩; omega]
      exact Nat.zero_le _
    have len : (dev.ends H0 events slots w).answers.length ≤ T := by
      have calls : (dev.ends H0 events slots w).answers.length =
          (deviceCalls dev H0 events slots w).countP Sum.isLeft :=
        (answers_calls (dev.next (dev.held w.1)) (dev.tells w.1) (hashAt (posOf events) (slotOf events slots) w H0) dev.steps {}).trans
          (Nat.zero_add _)
      have fw := Nat.mul_le_mul_left b (work w)
      refine (Nat.le_div_iff_mul_le pos).mpr ?_
      rw [calls,kinds,Nat.mul_comm,Nat.mul_add]
      omega
    let bad (j : Nat) : Bool := if h : j < R then !dev.right H0 events slots w ⟨j,h⟩ else false
    have many : e < (List.range R).countP bad := by
      have total := count_not (dev.right H0 events slots w) (List.finRange R)
      have : high e (dev.right H0 events slots w) = false := by simpa [low,len,thr.1] using no
      rw [range_fin,List.length_finRange] at *
      simp only [high,decide_eq_false_iff_not] at this
      simp only [bad,Fin.is_lt,↓reduceDIte,Fin.eta]
      omega
    refine Nat.le_trans (List.countP_mono_left fun coin below ok => ?_) (sampled_any R bad e many samples coins)
    simp only [Bool.and_eq_true] at ok
    refine List.all_eq_true.mpr fun j mem => ?_
    by_cases h : j < R
    · simpa [bad,h] using join dev H0 commit reveal samples coins events C O slots reads room (w,coin)
        (List.mem_range.mp below) ok.1.1 ⟨j,h⟩ mem
    · simp [bad,h]
  have first := split (List.range coins) (fun x : Oracles (N*n) Q R D × Nat =>
    acceptedNoCollision dev H0 commit reveal samples coins events C O slots x &&
    decide (d ≤ pairsNamed (posOf events) (slotOf events slots) (dev.ends H0 events slots x.1)) &&
    decide (b * (deviceCalls dev H0 events slots x.1).countP isLoad < K*d - space - b*F - (a*R + K*e + s)))
    low _ rare (family.flatMap fun M => (tables R D).map (Prod.mk M))
  have hashed := digests_need_encodings family whole (posOf events) (slotOf events slots) dev.held dev.tells H0 dev.next T dev.steps e d
    (Nat.pow_pos (by decide)) digests
  have qpos : 0 < Q := Nat.lt_of_lt_of_le (Nat.pow_pos (by decide)) word
  have small : 2^space * ((2^b)^T * (dev.steps+1)^R) * 2^s ≤ Q^(d-e) :=
    calc 2^space * ((2^b)^T * (dev.steps+1)^R) * 2^s
        ≤ 2^space * ((2^b)^T * (2^a)^R) * 2^s := Nat.mul_le_mul_right _ (Nat.mul_le_mul_left _
          (Nat.mul_le_mul_left _ (Nat.pow_le_pow_left count R)))
      _ = 2^(space + b*T + a*R + s) := by simp only [← Nat.pow_mul,← Nat.pow_add,Nat.add_assoc]
      _ ≤ 2^(K*(d-e)) := Nat.pow_le_pow_right (by decide) (by
        have := Nat.mul_div_le (K*d - space - (a*R + K*e + s)) b
        have : K*(d-e) = K*d - K*e := Nat.mul_sub K d e
        show space + b*((K*d - space - (a*R + K*e + s)) / b) + a*R + s ≤ K*(d-e)
        omega)
      _ = (2^K)^(d-e) := Nat.pow_mul ..
      _ ≤ Q^(d-e) := Nat.pow_le_pow_left word _
  rw [List.length_range,length_product,length_tables] at first
  exact join_counts first hashed small (Nat.pow_pos qpos)

end

/-! The parameter point. -/

private theorem errors {G c S P D m p p' : Nat} (h : G*(D*p) ≤ (c*(D*p) + (D + m*p)*S)*P)
    (sample : c*p ≤ 2*S) (digest : m*p ≤ D) (pos : 0 < D) (four : p = 4*p') : G*p' ≤ S*P := by
  have bound : G*(D*p) ≤ D*(4*(S*P)) :=
    calc G*(D*p) ≤ (c*(D*p) + (D + m*p)*S)*P := h
      _ ≤ (2*S*D + (D + D)*S)*P := Nat.mul_le_mul_right P (Nat.add_le_add
        (by rw [Nat.mul_left_comm,Nat.mul_comm D]; exact Nat.mul_le_mul_right D sample)
        (Nat.mul_le_mul_right S (Nat.add_le_add_left digest D)))
      _ = D*(4*(S*P)) := by
        rw [show 2*S*D + (D + D)*S = D*(4*S) by
          rw [Nat.add_mul,Nat.mul_assoc 2 S D,Nat.mul_comm S D,Nat.mul_left_comm D 4 S]; omega]
        simp only [Nat.mul_assoc]
  have : 4*(G*p') ≤ 4*(S*P) := by
    refine Nat.le_of_mul_le_mul_left ?_ pos
    calc D*(4*(G*p')) = G*(D*p) := by rw [four]; ac_rfl
      _ ≤ D*(4*(S*P)) := bound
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
    missed (one in 4096 of all), s = 128. A COUNT over executions, each one run of Core's graph against
    the induced strategy: the runs accepted with no collision opened whose reads name at least d
    (block, key) pairs, although the device loads fewer than K·d − space − b·F − (40·R + K·767 + 128)
    bits, are at most a share 2^-126: 2^-127 for the sample and its coin's range, R/2^256 for H and
    2^-128 for the permutation. Hypotheses as in `headline`. -/
theorem valley {N n R k Load space b K : Nat} (le : R ≤ 3 * 2^20)
    (dev : Device (N*n) R (2^K) (2^256) k Load space b) (H0 : Fin R × Fin (2^K) → Fin (2^256))
    (commit : Nat → Nat → Nat) (reveal : Oracles (N*n) (2^K) R (2^256) → Nat → List Nat)
    (coins : Nat) (events : List Event) (C O : Nat) (slots : 0 < N*n)
    (family : List (Fin (N*n) → Fin (2^K))) (whole : Whole family) (F d : Nat)
    (reads : events.count .read = R) (room : keyCount events ≤ n)
    (work : ∀ x, (deviceCalls dev H0 events slots x).countP isForward ≤ F)
    (count : dev.steps+1 ≤ 2^40) (wide : R^(4096*128) ≤ coins) (pos : 0 < b) :
    ((family.flatMap fun M => (tables R (2^256)).map (Prod.mk M)).flatMap fun w =>
        (List.range coins).map (Prod.mk w)).countP (fun x =>
          acceptedNoCollision dev H0 commit reveal (4096*128) coins events C O slots x &&
          decide (d ≤ pairsNamed (posOf events) (slotOf events slots) (dev.ends H0 events slots x.1)) &&
          decide (b * (deviceCalls dev H0 events slots x.1).countP isLoad <
            K*d - space - b*F - (40*R + K*767 + 128))) * 2^126 ≤
      coins * (family.length * (2^256)^R) := by
  have half : (4096-1)^4096 * 2 ≤ 4096^4096 := by decide +kernel
  obtain ⟨S,samples⟩ : ∃ S, S = 4096*128 := ⟨_,rfl⟩
  have sample : (R-(767+1))^S * 2^128 ≤ R^S := thin (k := 4096) samples (by omega) half (by decide)
  rw [← samples] at wide ⊢
  have ranged : (coins / R^S + 1) * (R-(767+1))^S * 2^128 ≤ 2 * coins := by
    have := Nat.div_mul_le_self coins (R^S)
    calc (coins / R^S + 1) * (R-(767+1))^S * 2^128 ≤ (coins / R^S + 1) * R^S := by
          rw [Nat.mul_assoc]; exact Nat.mul_le_mul_left _ sample
      _ ≤ 2 * coins := by rw [Nat.succ_mul]; omega
  exact errors (headline dev H0 commit reveal S coins events C O slots family whole F 767 d
      reads room work (Nat.le_refl _) count (Nat.pow_pos (by decide)) pos) ranged
    (Nat.le_trans (Nat.mul_le_mul_right _ (Nat.le_trans le (by decide) : R ≤ 2^128))
      (by rw [← Nat.pow_add]; exact Nat.le_refl _))
    (Nat.pow_pos (by decide)) (by rw [show (4 : Nat) = 2^2 from rfl,← Nat.pow_add])

end Verity.ForcedReads
