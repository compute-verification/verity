import constructions.ForcedReads.Seeds

/-! The headline: an accepted run forces memory traffic, off a stated share of executions.

    One statement, for any declared events (writes, re-keys and reads) and a staged device, which picks
    each write's data, names each read's block, decodes, and takes every step from what it has seen. It joins the
    run on Core's graph (`Sound`, `Device`) to the count over encoded memories (`Staged`) and over the
    reads' seeds (`Seeds`). Then the parameter point (`valley`). -/
set_option autoImplicit false
namespace Verity.ForcedReads
open Verity.PoUS

private theorem kinds {Load m k Z Q : Nat} : ∀ cs : List (Asked Load m k Z Q),
    cs.countP Sum.isLeft = cs.countP isLoad + cs.countP isForward
  | [] => rfl
  | c :: cs => by
    have := kinds cs
    simp only [List.countP_cons]
    rcases c with (_ | _) | _ | _ | _ <;> simp [isLoad,isForward] <;> omega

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
  (ρ : Nat × Fin Q → Nat)
  (commit : Nat → Nat → Nat) (reveal : Oracles (N*n) Q R D → Nat → List Nat)
  (samples coins : Nat) (events : List Event) (C O : Nat) (slots : 0 < N*n)

/-- The headline's count for one sequence of distinct seeds: over the memories, the digests and the
    sample coin. -/
private theorem given_seeds (family : List (Fin (N*n) → Fin Q)) (credit : Fin (N*n) → Bool) (whole : Whole credit family)
    {K a s : Nat} (F e : Nat) (reads : events.count .read = R) (room : keyCount events ≤ n)
    (settled : ∀ M M', M ∈ family → M' ∈ family → ∀ u, writeKey events u = true → dev.write M u = dev.write M' u)
    (distinct : Function.Injective z) (work : ∀ x, (deviceCalls dev z H0 ρ events slots x).countP isForward ≤ F)
    (word : 2^K ≤ Q) (count : dev.steps+1 ≤ 2^a) (digests : 0 < D) (pos : 0 < b) :
    ((family.flatMap fun M => (tables R D).map (Prod.mk M)).flatMap fun w =>
        (List.range coins).map (Prod.mk w)).countP (fun x =>
          acceptedNoCollision dev z H0 ρ commit reveal samples coins events C O slots x &&
          decide (b * (deviceCalls dev z H0 ρ events slots x.1).countP isLoad <
            K * pairsNamed (posOf events) (slotOf events slots) credit (dev.ends z H0 ρ events slots x.1) -
              space - b*F - (a*R + a*(N*n) + K*e + s))) * (D * 2^s) ≤
      ((coins / R^samples + 1) * (R-(e+1))^samples * (D * 2^s) + ((R+1) * D + R * 2^s) * coins) *
        (family.length * D^R) := by
  let pn (w : Oracles (N*n) Q R D) := pairsNamed (posOf events) (slotOf events slots) credit (dev.ends z H0 ρ events slots w)
  let T (d : Nat) := (K*d - space - (a*R + a*(N*n) + K*e + s)) / b
  let fit (d : Nat) : Bool := decide (space + (a*R + a*(N*n) + K*e + s) ≤ K*d)
  let low (w : Oracles (N*n) Q R D) : Bool :=
    fit (pn w) && decide ((dev.ends z H0 ρ events slots w).answers.length ≤ T (pn w)) && high e (dev.right z H0 ρ events slots w)
  have rare : ∀ w, low w = false → (List.range coins).countP (fun coin =>
      acceptedNoCollision dev z H0 ρ commit reveal samples coins events C O slots (w,coin) &&
      decide (b * (deviceCalls dev z H0 ρ events slots w).countP isLoad < K * pn w - space - b*F - (a*R + a*(N*n) + K*e + s))) ≤
      (coins / R^samples + 1) * (R-(e+1))^samples := by
    intro w no
    by_cases thr : b * (deviceCalls dev z H0 ρ events slots w).countP isLoad < K * pn w - space - b*F - (a*R + a*(N*n) + K*e + s)
    rotate_left
    · rw [List.countP_eq_zero.mpr fun x _ => by simp [thr]]
      exact Nat.zero_le _
    have len : (dev.ends z H0 ρ events slots w).answers.length ≤ T (pn w) := by
      have calls : (dev.ends z H0 ρ events slots w).answers.length =
          (deviceCalls dev z H0 ρ events slots w).countP Sum.isLeft :=
        (answers_calls (fun g => dev.next (dev.held w.1) g (seen (posOf events) z g.sent.length)) (dev.tells w.1)
          (decAt w.1 (dev.wr events w.1) ρ) (hashAt (posOf events) (slotOf events slots) w z H0) dev.steps {}).trans
          (Nat.zero_add _)
      have fw := Nat.mul_le_mul_left b (work w)
      refine (Nat.le_div_iff_mul_le pos).mpr ?_
      rw [calls,kinds,Nat.mul_comm,Nat.mul_add]
      omega
    let bad (j : Nat) : Bool := if h : j < R then !dev.right z H0 ρ events slots w ⟨j,h⟩ else false
    have many : e < (List.range R).countP bad := by
      have total := count_not (dev.right z H0 ρ events slots w) (List.finRange R)
      have fits : fit (pn w) = true := by simp only [fit,decide_eq_true_eq]; omega
      have : high e (dev.right z H0 ρ events slots w) = false := by simpa [low,len,fits] using no
      rw [range_fin,List.length_finRange] at *
      simp only [high,decide_eq_false_iff_not] at this
      simp only [bad,Fin.is_lt,↓reduceDIte,Fin.eta]
      omega
    refine Nat.le_trans (List.countP_mono_left fun coin below ok => ?_) (sampled_any R bad e many samples coins)
    simp only [Bool.and_eq_true] at ok
    refine List.all_eq_true.mpr fun j mem => ?_
    by_cases h : j < R
    · simpa [bad,h] using join dev z H0 ρ commit reveal samples coins events C O slots reads room distinct (w,coin)
        (List.mem_range.mp below) ok.1 ⟨j,h⟩ mem
    · simp [bad,h]
  have first := split (List.range coins) (fun x : Oracles (N*n) Q R D × Nat =>
    acceptedNoCollision dev z H0 ρ commit reveal samples coins events C O slots x &&
    decide (b * (deviceCalls dev z H0 ρ events slots x.1).countP isLoad < K * pn x.1 - space - b*F - (a*R + a*(N*n) + K*e + s)))
    low _ rare (family.flatMap fun M => (tables R D).map (Prod.mk M))
  have small : ∀ d, fit d = true →
      2^space * ((2^b)^(T d) * ((dev.steps+1)^R * (dev.steps+1)^(N*n))) * 2^s ≤ Q^(d-e) := fun d fits =>
    calc 2^space * ((2^b)^(T d) * ((dev.steps+1)^R * (dev.steps+1)^(N*n))) * 2^s
        ≤ 2^space * ((2^b)^(T d) * ((2^a)^R * (2^a)^(N*n))) * 2^s := Nat.mul_le_mul_right _ (Nat.mul_le_mul_left _
          (Nat.mul_le_mul_left _ (Nat.mul_le_mul (Nat.pow_le_pow_left count R) (Nat.pow_le_pow_left count _))))
      _ = 2^(space + b*(T d) + a*R + a*(N*n) + s) := by simp only [← Nat.pow_mul,← Nat.pow_add,Nat.add_assoc]
      _ ≤ 2^(K*(d-e)) := Nat.pow_le_pow_right (by decide) (by
        have := Nat.mul_div_le (K*d - space - (a*R + a*(N*n) + K*e + s)) b
        have : K*(d-e) = K*d - K*e := Nat.mul_sub K d e
        have := of_decide_eq_true fits
        show space + b*((K*d - space - (a*R + a*(N*n) + K*e + s)) / b) + a*R + a*(N*n) + s ≤ K*(d-e)
        omega)
      _ = (2^K)^(d-e) := Nat.pow_mul ..
      _ ≤ Q^(d-e) := Nat.pow_le_pow_left word _
  have hashed := digests_need_encodings family credit whole (posOf events) (slotOf events slots) dev.held dev.tells
    (dev.wr events) ρ (fun M M' m m' => by
      funext σ sent
      unfold Device.wr
      split
      · next h => rw [settled M M' m m' _ h.1]
      · rfl) z H0
    dev.next fit T dev.steps e (2^s) (Nat.pow_pos (by decide)) digests small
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

/-- **The headline.** Declared: the events (any writes, re-keys and reads: R reads, at most n keys)
    of N blocks, and which (block, key) pairs are credited (`credit`). The prover is a staged device,
    any functions: it holds `dev.held M`, one of 2^space values, when the run starts, and then takes its
    steps, each chosen from all it has seen (what it held, the memory's answers, H's answers, what its
    decodes returned, the words it put out, the seeds of the reads it has named): a load, a forward
    call, H at any seed and word, a decode of any pair and word (free: no bits are charged), or its
    next word: a write's two words, the block a read names or the read's digest. A write commits to
    `dev.write` of the memory and those two words: the data may be picked by a writer that reads the
    memory without loads.
    A COUNT over executions x = (z, ((M, v), coin)): z the reads' seeds, each uniform among Z; M a
    memory of a family whole on the credited pairs, a K-bit word for each (block, key) pair, the
    encoding under the key of the data committed; v the reads' digests, H at each read's seed and
    encoding; the sample coin, uniform below `coins` (2^w for a coin of w bits). Each is one run of
    Core's graph for the events against the strategy the device induces (`induced`). Let d be the
    number of distinct credited pairs the reads name on the execution. The executions whose run is
    accepted with no collision opened although the device loads fewer than
    K·d − space − b·F − (a·R + a·N·n + K·e + s) bits, or on which two reads share a seed (`clash`) or
    the device calls H at a read's seed before the read is named (`early`), are at most a share
    (1 − (e+1)/R)^samples·(1 + R^samples/coins) + R/D + (R+1)·2^-s + R·(steps + R)/Z of all. K·d: the
    bits of the encodings of the d pairs; b·F: bits of forward answers; a·R + a·N·n + K·e + s: the
    slack, a = log2 of the device's steps (a bits a read and a pair, for the places of its hashes and
    decodes). For a declared threshold d' the executions that name at least d' credited pairs and load
    fewer than K·d' − … bits are among these. By kind:
    the resealing rules, as `settled`: over the family, what each write commits to does not vary (a
    decode returns nothing of a word that varies). `settled_under_rules` gives it under both rules
    for the family that fixes the words not in use (`fixed_off_credit`); without it a decoding stacker is accepted on
    fewer bits on a whole family (`Toy.stackerDevice`);
    idealized primitive, the codec's permutation: the family is whole on the credited pairs (`whole`:
    `whole_tables`, `whole_fixed`), error (R+1)·2^-s, a union over d ≤ R; and a decode away from a
    pair's word is answered by ρ, fixed outside the count, its error not counted (`Search`);
    idealized primitive, H a random function, error R/D for its digests and R·(steps + R)/Z for its
    seeds: off `clash` and `early` every answer the device got is the value of the one function the
    verifier checks with (`answers_are_hashOf`);
    no assumption, the sample of a coin read modulo R^samples, error
    (1 − (e+1)/R)^samples·(1 + R^samples/coins) (`sampled_any`); a break returned, a collision of the
    commitment opened (`collides`);
    hardware: the device learns of the memory only by loads, forward calls and decodes
    (`deviceCalls`), and at most F forward calls fit in the run (`work`). -/
theorem headline (family : List (Fin (N*n) → Fin Q)) (credit : Fin (N*n) → Bool) (whole : Whole credit family)
    {K a s : Nat} (F e : Nat) (reads : events.count .read = R) (room : keyCount events ≤ n)
    (settled : ∀ M M', M ∈ family → M' ∈ family → ∀ u, writeKey events u = true → dev.write M u = dev.write M' u)
    (work : ∀ z x, (deviceCalls dev z H0 ρ events slots x).countP isForward ≤ F)
    (word : 2^K ≤ Q) (count : dev.steps+1 ≤ 2^a) (digests : 0 < D) (pos : 0 < b) :
    ((tables R Z).flatMap fun z => (((family.flatMap fun M => (tables R D).map (Prod.mk M)).flatMap fun w =>
        (List.range coins).map (Prod.mk w))).map (Prod.mk z)).countP (fun x =>
          clash x.1 || early x.1 (dev.ends x.1 H0 ρ events slots x.2.1) ||
          (acceptedNoCollision dev x.1 H0 ρ commit reveal samples coins events C O slots x.2 &&
          decide (b * (deviceCalls dev x.1 H0 ρ events slots x.2.1).countP isLoad <
            K * pairsNamed (posOf events) (slotOf events slots) credit (dev.ends x.1 H0 ρ events slots x.2.1) -
              space - b*F - (a*R + a*(N*n) + K*e + s)))) * (D * 2^s * Z) ≤
      (((coins / R^samples + 1) * (R-(e+1))^samples * (D * 2^s) + ((R+1) * D + R * 2^s) * coins) * Z +
        (R * dev.steps + R * R) * (D * 2^s) * coins) * (family.length * D^R * Z^R) := by
  rcases Nat.eq_zero_or_pos Z with rfl | zpos
  · simp
  let inner := (family.flatMap fun M => (tables R D).map (Prod.mk M)).flatMap fun w => (List.range coins).map (Prod.mk w)
  let E (x : (Fin R → Fin Z) × Oracles (N*n) Q R D × Nat) : Bool :=
    acceptedNoCollision dev x.1 H0 ρ commit reveal samples coins events C O slots x.2 &&
    decide (b * (deviceCalls dev x.1 H0 ρ events slots x.2.1).countP isLoad <
      K * pairsNamed (posOf events) (slotOf events slots) credit (dev.ends x.1 H0 ρ events slots x.2.1) -
        space - b*F - (a*R + a*(N*n) + K*e + s))
  have size : inner.length = family.length * D^R * coins := by
    simp only [inner]; rw [length_product,length_product,length_tables,List.length_range]
  have dp : 0 < D * 2^s := Nat.mul_pos digests (Nat.pow_pos (by decide))
  have one := count_rows (fun (z : Fin R → Fin Z) y => (z,y)) (fun x => !clash x.1 && E x) inner
    (((coins / R^samples + 1) * (R-(e+1))^samples * (D * 2^s) + ((R+1) * D + R * 2^s) * coins) *
      (family.length * D^R) / (D * 2^s)) (tables R Z) fun z _ => by
    cases hc : clash z
    · exact (Nat.le_div_iff_mul_le dp).mpr (by
        simpa [hc,E] using given_seeds dev z H0 ρ commit reveal samples coins events C O slots family credit whole F e
          reads room settled (distinct_of_no_clash hc) (work z) word count digests pos)
    · simp [hc]
  have two := count_cols (fun (z : Fin R → Fin Z) y => (z,y)) (fun x => clash x.1) (tables R Z)
    (R * R * (tables R Z).length / Z) inner fun y _ => (Nat.le_div_iff_mul_le zpos).mpr clash_rare
  have three := count_cols (fun (z : Fin R → Fin Z) y => (z,y))
    (fun x : (Fin R → Fin Z) × Oracles (N*n) Q R D × Nat => early x.1 (dev.ends x.1 H0 ρ events slots x.2.1))
    (tables R Z) (R * dev.steps * (tables R Z).length / Z) inner fun y _ => (Nat.le_div_iff_mul_le zpos).mpr
      (early_rare (posOf events) (slotOf events slots) dev.held dev.tells (dev.wr events) ρ H0 dev.next dev.steps y.1)
  have tot := Nat.le_trans (List.countP_mono_left (l := (tables R Z).flatMap fun z => inner.map (Prod.mk z))
    (p := fun x => clash x.1 || early x.1 (dev.ends x.1 H0 ρ events slots x.2.1) || E x)
    (q := fun x => (clash x.1 || early x.1 (dev.ends x.1 H0 ρ events slots x.2.1)) || (!clash x.1 && E x))
    fun x _ h => by cases hc : clash x.1 <;> simp_all)
    (Nat.le_trans (count_or _ _ _) (Nat.add_le_add_right (count_or _ _ _) _))
  rw [length_tables] at one two three
  rw [size] at two three
  refine with_seeds tot ?_ ?_ ?_
  · calc _ ≤ Z^R * (((coins / R^samples + 1) * (R-(e+1))^samples * (D * 2^s) + ((R+1) * D + R * 2^s) * coins) *
          (family.length * D^R) / (D * 2^s)) * (D * 2^s) := Nat.mul_le_mul_right _ one
      _ ≤ _ := by rw [Nat.mul_assoc]; exact Nat.mul_le_mul_left _ (Nat.div_mul_le_self ..)
  · calc _ ≤ family.length * D^R * coins * (R * R * Z^R / Z) * Z := Nat.mul_le_mul_right _ two
      _ ≤ _ := by rw [Nat.mul_assoc]; exact Nat.mul_le_mul_left _ (Nat.div_mul_le_self ..)
  · calc _ ≤ family.length * D^R * coins * (R * dev.steps * Z^R / Z) * Z := Nat.mul_le_mul_right _ three
      _ ≤ _ := by rw [Nat.mul_assoc]; exact Nat.mul_le_mul_left _ (Nat.div_mul_le_self ..)

end

/-! The parameter point. -/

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

/-- **The parameter point**, the headline's value at the 5-minute valley's sizes, with nothing
    evaluated: any declared events with at most 3·2^20 reads of K-bit blocks (96 GiB is 3·2^20 blocks
    of K = 2^18 bits), 256-bit digests and seeds, 4096·128 reads opened by a sample coin of any range
    that holds R^(4096·128) (a coin of w bits: 2^w), a staged device of fewer than 2^40 steps, e = 767
    reads missed (one in 4096 of all), s = 152. A COUNT over executions, each one run of Core's graph
    against the induced strategy: the runs accepted with no collision opened although the device loads
    fewer than K·d − space − b·F − (40·R + 40·N·n + K·767 + 152) bits, d the credited pairs its reads name on
    the execution, with those on which seeds clash or are called early, are at most a share 2^-126:
    2^-127 for the sample and its coin's range, R/2^256 for H's digests, (R+1)·2^-152 for the
    permutation and R·(2^40 + R)/2^256 for the seeds. Hypotheses as in `headline`. -/
theorem valley {N n R k Load space b K : Nat} (le : R ≤ 3 * 2^20)
    (dev : Device (N*n) R (2^256) (2^K) (2^256) k Load space b) (H0 : Fin (2^256) × Fin (2^K) → Fin (2^256))
    (ρ : Nat × Fin (2^K) → Nat) (commit : Nat → Nat → Nat) (reveal : Oracles (N*n) (2^K) R (2^256) → Nat → List Nat)
    (coins : Nat) (events : List Event) (C O : Nat) (slots : 0 < N*n)
    (family : List (Fin (N*n) → Fin (2^K))) (credit : Fin (N*n) → Bool) (whole : Whole credit family) (F : Nat)
    (reads : events.count .read = R) (room : keyCount events ≤ n)
    (settled : ∀ M M', M ∈ family → M' ∈ family → ∀ u, writeKey events u = true → dev.write M u = dev.write M' u)
    (work : ∀ z x, (deviceCalls dev z H0 ρ events slots x).countP isForward ≤ F)
    (count : dev.steps+1 ≤ 2^40) (wide : R^(4096*128) ≤ coins) (pos : 0 < b) :
    ((tables R (2^256)).flatMap fun z => (((family.flatMap fun M => (tables R (2^256)).map (Prod.mk M)).flatMap fun w =>
        (List.range coins).map (Prod.mk w))).map (Prod.mk z)).countP (fun x =>
          clash x.1 || early x.1 (dev.ends x.1 H0 ρ events slots x.2.1) ||
          (acceptedNoCollision dev x.1 H0 ρ commit reveal (4096*128) coins events C O slots x.2 &&
          decide (b * (deviceCalls dev x.1 H0 ρ events slots x.2.1).countP isLoad <
            K * pairsNamed (posOf events) (slotOf events slots) credit (dev.ends x.1 H0 ρ events slots x.2.1) -
              space - b*F - (40*R + 40*(N*n) + K*767 + 152)))) * 2^126 ≤
      coins * (family.length * (2^256)^R * (2^256)^R) := by
  have half : (4096-1)^4096 * 2 ≤ 4096^4096 := by decide +kernel
  obtain ⟨S,samples⟩ : ∃ S, S = 4096*128 := ⟨_,rfl⟩
  have sample : (R-(767+1))^S * 2^128 ≤ R^S := thin (k := 4096) samples (by omega) half (by decide)
  rw [← samples] at wide ⊢
  have ranged : (coins / R^S + 1) * (R-(767+1))^S * (4 * 2^126) ≤ 2 * coins := by
    have := Nat.div_mul_le_self coins (R^S)
    calc (coins / R^S + 1) * (R-(767+1))^S * (4 * 2^126) ≤ (coins / R^S + 1) * R^S := by
          rw [Nat.mul_assoc]; exact Nat.mul_le_mul_left _ sample
      _ ≤ 2 * coins := by rw [Nat.succ_mul]; omega
  have calls : R * dev.steps + R * R ≤ 2^63 := by
    have : R * dev.steps ≤ 2^22 * 2^40 := Nat.mul_le_mul (by omega) (by omega)
    have : R * R ≤ 2^22 * 2^22 := Nat.mul_le_mul (by omega) (by omega)
    have : 2^22 * 2^40 + 2^22 * 2^22 ≤ 2^63 := by decide
    omega
  exact errors (headline dev H0 ρ commit reveal S coins events C O slots family credit whole F 767
      reads room settled work (Nat.le_refl _) count (Nat.pow_pos (by decide)) pos) ranged
    (Nat.le_trans (Nat.mul_le_mul_right _ (by omega : R+1 ≤ 2^23)) (by decide))
    (Nat.le_trans (Nat.mul_le_mul_right _ (Nat.le_trans le (by decide) : R ≤ 2^120)) (by decide))
    (Nat.le_trans (Nat.mul_le_mul_right _ calls) (by decide))
    (Nat.pow_pos (by decide)) (Nat.pow_pos (by decide)) (Nat.pow_pos (by decide))

end Verity.ForcedReads
