import constructions.ForcedReads.Device

/-! The headline: an accepted run forces memory traffic, off a stated share of executions.

    One statement, for any declared events (writes, re-keys, and reads naming blocks in a fixed order).
    It joins the run on Core's graph (`Sound`, `Device`) to the count over encoded memories (`Count`).
    Then: when the family has every memory (`family_whole`), and the parameter point (`valley`). -/
set_option autoImplicit false
namespace Verity.ForcedReads
open Verity.PoUS

private theorem kinds {Load R k Q : Nat} : ∀ cs : List (Asked Load R k Q),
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

private theorem join_counts {G A S P c C D M m p W : Nat} (first : G ≤ A*S + P*c)
    (hashed : A*D ≤ (C*D + m*M)*W) (small : C*p ≤ M) (len : P = M*W) :
    G*(D*p) ≤ (c*(D*p) + (D + m*p)*S)*(M*W) := by
  have h1 : A*S*(D*p) ≤ (D + m*p)*S*(M*W) :=
    calc A*S*(D*p) = A*D*(S*p) := by ac_rfl
      _ ≤ (C*D + m*M)*W*(S*p) := Nat.mul_le_mul_right _ hashed
      _ = (C*p*D + m*p*M)*(W*S) := by simp only [Nat.add_mul]; congr 1 <;> ac_rfl
      _ ≤ (M*D + m*p*M)*(W*S) :=
        Nat.mul_le_mul_right _ (Nat.add_le_add_right (Nat.mul_le_mul_right D small) _)
      _ = (D + m*p)*S*(M*W) := by simp only [Nat.add_mul]; congr 1 <;> ac_rfl
  subst len
  calc G*(D*p) ≤ (A*S + M*W*c)*(D*p) := Nat.mul_le_mul_right _ first
    _ = A*S*(D*p) + c*(D*p)*(M*W) := by rw [Nat.add_mul]; congr 1; ac_rfl
    _ ≤ (D + m*p)*S*(M*W) + c*(D*p)*(M*W) := Nat.add_le_add_right h1 _
    _ = _ := (Nat.add_comm _ _).trans (Nat.add_mul _ _ _).symm

section
variable {R Q D k Load space b : Nat}
variable (held : (Fin R → Fin Q) → Fin (2^space)) (load : (Fin R → Fin Q) → Fin Load → Fin (2^b))
  (part : Fin Q → Fin k → Fin (2^b)) (H0 : Fin R × Fin Q → Fin D)
  (ask : Fin (2^space) → Had (2^b) (Fin R × Fin Q) D → Asked Load R k Q)
  (out : Fin (2^space) → Had (2^b) (Fin R × Fin Q) D → Fin R → Fin D) (t : Nat)
  (data salt : Nat → Nat) (commit : Nat → Nat → Nat) (reveal : Oracles R Q D → Nat → List Nat) (samples : Nat)
  (events : List Event) (blk : Nat → Nat) (N C O : Nat)

/-- **The device's count.** A COUNT over executions x = ((E, v), coin), for any test `accept` of
    executions that `join` ties to the device: on every execution it accepts, every sampled read has
    the right digest. The executions accepted although the device loads fewer than
    B − space − b·F − (a·R + c'·e + s) bits are at most a share (1 − (e+1)/R)^samples + R/D + 2^-s.
    `headline` is this count with `accept` the run of Core's graph, where `join` is proved. -/
theorem device_count (family : List (Fin R → Fin Q)) (unique : family.Nodup) {c' a s B : Nat}
    (samples F e : Nat) (accept : Oracles R Q D × Nat → Bool)
    (join : ∀ x, x.2 < R^samples → accept x = true → ∀ i : Fin R, i.val ∈ uniform samples x.2 R →
      digestRight held (fun E => Sum.elim (load E) fun c => part (E c.1) c.2) H0 ask out t x.1 i = true)
    (work : ∀ x, (deviceCalls held load part H0 ask t x).countP isForward ≤ F)
    (word : R*Q+1 ≤ 2^c') (steps : t+1 ≤ 2^a) (members : 2^B ≤ family.length) (some : 0 < D) (pos : 0 < b) :
    ((family.flatMap fun E => (tables R D).map (Prod.mk E)).flatMap fun w =>
        (List.range (R^samples)).map (Prod.mk w)).countP (fun x => accept x && decide
          (b * (deviceCalls held load part H0 ask t x.1).countP isLoad <
            B - space - b*F - (a*R + c'*e + s))) * (D * 2^s) ≤
      ((R-(e+1))^samples * (D * 2^s) + (D + R * 2^s) * R^samples) * (family.length * D^R) := by
  let tells (E : Fin R → Fin Q) : Fin Load ⊕ Fin R × Fin k → Fin (2^b) :=
    Sum.elim (load E) fun c => part (E c.1) c.2
  let T := (B - space - (a*R + c'*e + s)) / b
  let low (w : Oracles R Q D) : Bool :=
    decide ((endState held tells H0 ask t w).1.length ≤ T) && high e (digestRight held tells H0 ask out t w)
  by_cases fit : space + (a*R + c'*e + s) ≤ B
  rotate_left
  · rw [List.countP_eq_zero.mpr fun x _ => by simp; intro _; omega,Nat.zero_mul]
    exact Nat.zero_le _
  have rare : ∀ w, low w = false → (List.range (R^samples)).countP (fun coin => accept (w,coin) && decide
      (b * (deviceCalls held load part H0 ask t w).countP isLoad < B - space - b*F - (a*R + c'*e + s))) ≤
      (R-(e+1))^samples := by
    intro w no
    by_cases thr : b * (deviceCalls held load part H0 ask t w).countP isLoad < B - space - b*F - (a*R + c'*e + s)
    rotate_left
    · rw [List.countP_eq_zero.mpr fun x _ => by simp [thr]]
      exact Nat.zero_le _
    have len : (endState held tells H0 ask t w).1.length ≤ T := by
      have calls : (endState held tells H0 ask t w).1.length =
          (deviceCalls held load part H0 ask t w).countP Sum.isLeft :=
        (answers_calls (ask (held w.1)) (tells w.1) (hashAt w.1 w.2 H0) t ([],[])).trans (Nat.zero_add _)
      have fw := Nat.mul_le_mul_left b (work w)
      refine (Nat.le_div_iff_mul_le pos).mpr ?_
      rw [calls,kinds,Nat.mul_comm,Nat.mul_add]
      omega
    let bad (j : Nat) : Bool := if h : j < R then !digestRight held tells H0 ask out t w ⟨j,h⟩ else false
    have many : e < (List.range R).countP bad := by
      have total := count_not (digestRight held tells H0 ask out t w) (List.finRange R)
      have : high e (digestRight held tells H0 ask out t w) = false := by simpa [low,len] using no
      rw [range_fin,List.length_finRange] at *
      simp only [high,decide_eq_false_iff_not] at this
      simp only [bad,Fin.is_lt,↓reduceDIte,Fin.eta]
      omega
    refine Nat.le_trans (List.countP_mono_left fun coin below ok => ?_) (sampled R bad e many samples)
    simp only [Bool.and_eq_true] at ok
    refine List.all_eq_true.mpr fun j mem => ?_
    by_cases h : j < R
    · simpa [bad,h] using join (w,coin) (List.mem_range.mp below) ok.1 ⟨j,h⟩ mem
    · simp [bad,h]
  have first := split (List.range (R^samples)) (fun x : Oracles R Q D × Nat => accept x && decide
    (b * (deviceCalls held load part H0 ask t x.1).countP isLoad < B - space - b*F - (a*R + c'*e + s)))
    low _ rare (family.flatMap fun E => (tables R D).map (Prod.mk E))
  have hashed := digests_need_encodings family unique held tells H0 ask out T t e (Nat.pow_pos (by decide)) some
  have small : 2^space * ((2^b)^T * (t+1)^R) * (R*Q+1)^e * 2^s ≤ family.length := by
    have := family_exceeds (N := 2^space * (2^b)^T) (M := t+1) (k := R) (e := e) (s := s)
      (Nat.le_of_eq (by rw [← Nat.pow_mul,← Nat.pow_add] : 2^space * (2^b)^T = 2^(space + b*T))) steps word
      (by
        have := Nat.mul_div_le (B - space - (a*R + c'*e + s)) b
        show space + b*((B - space - (a*R + c'*e + s)) / b) + a*R + c'*e + s ≤ B
        omega)
      members
    rwa [Nat.mul_assoc (2^space)] at this
  rw [List.length_range,length_product,length_tables] at first
  exact join_counts first hashed small rfl

/-- **The headline.** Declared: the events (any writes, re-keys and reads) and the block `blk r` that
    read r names, the same on every execution; R reads, of blocks below N. A COUNT over executions
    x = ((E, v), coin): E r the encoding read r is of, a memory of a family in which reads of one block
    under one key are of one encoding (`agree`); v the digests of those encodings at the reads' fresh
    seeds; the sample coin, uniform below R^samples. Each is one run of Core's graph for the events
    against the strategy the device induces (`induced`). The device is any functions: it holds
    `held E`, one of 2^space values, when the run starts, makes t calls in any order (loads, forward
    calls, H) and sends a digest for every read. The executions whose run is accepted with no collision
    opened, although the device loads fewer than B − space − b·F − (a·R + c'·e + s) bits, are at most
    a share (1 − (e+1)/R)^samples + R/D + 2^-s of all. B: the bits of the encodings of the distinct
    (block, key) pairs read; b·F: bits of forward answers; a·R + c'·e + s: the slack. By kind:
    idealized primitive, the codec's permutation: the family has 2^B members (`members`, which
    `family_whole` gives), error 2^-s; stacked blocks are not free (`determined`);
    idealized primitive, H a random function at each read's fresh seed, error R/D;
    no assumption, the uniform sample, error (1 − (e+1)/R)^samples (`sampled`); a break returned, a
    collision of the commitment opened (`collides`);
    hardware: the device learns of the memory only by loads and forward calls (`deviceCalls`), and
    at most F forward calls fit in the run (`work`). -/
theorem headline (family : List (Fin R → Fin Q)) (unique : family.Nodup) {c' a s B : Nat} (F e : Nat)
    (reads : events.count .read = R) (inside : ∀ r, r < R → blk r < N) (agree : ∀ E ∈ family, Agrees events blk E)
    (work : ∀ x, (deviceCalls held load part H0 ask t x).countP isForward ≤ F)
    (word : R*Q+1 ≤ 2^c') (steps : t+1 ≤ 2^a) (members : 2^B ≤ family.length) (some : 0 < D) (pos : 0 < b) :
    ((family.flatMap fun E => (tables R D).map (Prod.mk E)).flatMap fun w =>
        (List.range (R^samples)).map (Prod.mk w)).countP (fun x =>
          acceptedNoCollision held load part H0 ask out t data salt commit reveal samples events blk N C O x && decide
          (b * (deviceCalls held load part H0 ask t x.1).countP isLoad <
            B - space - b*F - (a*R + c'*e + s))) * (D * 2^s) ≤
      ((R-(e+1))^samples * (D * 2^s) + (D + R * 2^s) * R^samples) * (family.length * D^R) := by
  refine Nat.le_trans (Nat.mul_le_mul_right _ (List.countP_mono_left fun x mem ok => ?_))
    (device_count held load part H0 ask out t family unique samples F e
      (fun x => decide (Agrees events blk x.1.1) &&
        acceptedNoCollision held load part H0 ask out t data salt commit reveal samples events blk N C O x)
      (fun x below ok => by
        simp only [Bool.and_eq_true,decide_eq_true_eq] at ok
        exact join held load part H0 ask out t data salt commit reveal samples events blk N C O reads inside x below
          ok.1 ok.2)
      work word steps members some pos)
  simp only [List.mem_flatMap,List.mem_map] at mem
  obtain ⟨w,⟨E,inE,v,-,rfl⟩,coin,-,rfl⟩ := mem
  simp only [Bool.and_eq_true,decide_eq_true_eq] at ok ⊢
  exact ⟨⟨agree E inE,ok.1⟩,ok.2⟩

end

/-- **The family has every memory, in the distinct (block, key) pairs read.** `place` puts each read
    at one of d places, reads of one block under one key at one place, every place taken: d is the
    number of distinct pairs. For a codec that is injective in the key at each word (one uniform point
    of each key's permutation; the rest of the permutation is not modelled) and data that does not vary
    with the keys, the memories the reads are of, over all sequences of d keys, are q^d distinct ones,
    each agreeing on the reads of one pair: `members` holds with B the bits of d encodings. For a pass,
    or reads under distinct keys, `place` is the identity. That a credited block's data does not vary
    with the keys in use is `credited_commitment_before_key` with `same_data_or_collision`. -/
theorem family_whole {R d q : Nat} (encode : Fin q → Fin q → Fin q)
    (keyed : ∀ B σ τ, encode σ B = encode τ B → σ = τ) (data : Nat → Fin q) (events : List Event) (blk : Nat → Nat)
    (place : Fin R → Fin d)
    (same : ∀ r r' : Fin R, blk r.val = blk r'.val → keyUnder events blk r.val = keyUnder events blk r'.val →
      place r = place r')
    (onto : ∀ a, ∃ r, place r = a) :
    ((tables d q).map fun κ (r : Fin R) => encode (κ (place r)) (data (blk r.val))).Nodup ∧
      ((tables d q).map fun κ (r : Fin R) => encode (κ (place r)) (data (blk r.val))).length = q^d ∧
      ∀ E ∈ (tables d q).map fun κ (r : Fin R) => encode (κ (place r)) (data (blk r.val)), Agrees events blk E := by
  refine ⟨(nodup_tables d q).map _ fun κ κ' ne eq => ne (funext fun a => ?_),
    by rw [List.length_map,length_tables],fun E mem r r' eq under => ?_⟩
  · obtain ⟨κ,-,rfl⟩ := List.mem_map.mp mem
    show encode (κ (place r)) (data (blk r.val)) = encode (κ (place r')) (data (blk r'.val))
    rw [same r r' eq under,eq]
  · obtain ⟨r,rfl⟩ := onto a
    exact keyed _ _ _ (congrFun eq r)

/-! The parameter point. -/

private theorem errors {G c S P D m p p' : Nat} (h : G*(D*p) ≤ (c*(D*p) + (D + m*p)*S)*P)
    (sample : c*p ≤ S) (digest : m*p ≤ D) (pos : 0 < D) (four : p = 4*p') : G*p' ≤ S*P := by
  have bound : G*(D*p) ≤ D*(3*(S*P)) :=
    calc G*(D*p) ≤ (c*(D*p) + (D + m*p)*S)*P := h
      _ ≤ (S*D + (D + D)*S)*P := Nat.mul_le_mul_right P (Nat.add_le_add
        (by rw [Nat.mul_left_comm,Nat.mul_comm D]; exact Nat.mul_le_mul_right D sample)
        (Nat.mul_le_mul_right S (Nat.add_le_add_left digest D)))
      _ = D*(3*(S*P)) := by
        rw [show S*D + (D + D)*S = D*(3*S) by rw [Nat.add_mul,Nat.mul_comm S D,Nat.mul_left_comm D 3 S]; omega]
        simp only [Nat.mul_assoc]
  have : 4*(G*p') ≤ 3*(S*P) := by
    refine Nat.le_of_mul_le_mul_left ?_ pos
    calc D*(4*(G*p')) = G*(D*p) := by rw [four]; ac_rfl
      _ ≤ D*(3*(S*P)) := bound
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
    of K = 2^18 bits), 256-bit digests, 4096·128 reads opened, a device of fewer than 2^40 calls,
    e = 767 reads missed (one in 4096 of all), s = 128. A COUNT over executions, each one run of Core's
    graph against the induced strategy: the runs accepted with no collision opened, although the device
    loads fewer than B − space − b·F − (40·R + (K + 23)·767 + 128) bits, are at most a share 2^-126:
    2^-128 for the sample, R/2^256 for H and 2^-128 for the permutation. Hypotheses as in `headline`. -/
theorem valley {R k Load space b K B : Nat} (le : R ≤ 3 * 2^20)
    (held : (Fin R → Fin (2^K)) → Fin (2^space))
    (load : (Fin R → Fin (2^K)) → Fin Load → Fin (2^b)) (part : Fin (2^K) → Fin k → Fin (2^b))
    (H0 : Fin R × Fin (2^K) → Fin (2^256))
    (ask : Fin (2^space) → Had (2^b) (Fin R × Fin (2^K)) (2^256) → Asked Load R k (2^K))
    (out : Fin (2^space) → Had (2^b) (Fin R × Fin (2^K)) (2^256) → Fin R → Fin (2^256)) (t : Nat)
    (data salt : Nat → Nat) (commit : Nat → Nat → Nat) (reveal : Oracles R (2^K) (2^256) → Nat → List Nat)
    (events : List Event) (blk : Nat → Nat) (N C O : Nat)
    (family : List (Fin R → Fin (2^K))) (unique : family.Nodup) (F : Nat)
    (reads : events.count .read = R) (inside : ∀ r, r < R → blk r < N) (agree : ∀ E ∈ family, Agrees events blk E)
    (work : ∀ x, (deviceCalls held load part H0 ask t x).countP isForward ≤ F)
    (steps : t+1 ≤ 2^40) (members : 2^B ≤ family.length) (pos : 0 < b) :
    ((family.flatMap fun E => (tables R (2^256)).map (Prod.mk E)).flatMap fun w =>
        (List.range (R^(4096*128))).map (Prod.mk w)).countP (fun x =>
          acceptedNoCollision held load part H0 ask out t data salt commit reveal (4096*128) events blk N C O x &&
          decide (b * (deviceCalls held load part H0 ask t x.1).countP isLoad <
            B - space - b*F - (40*R + (22+K+1)*767 + 128))) * 2^126 ≤
      R^(4096*128) * (family.length * (2^256)^R) := by
  have word : R * 2^K + 1 ≤ 2^(22+K+1) := Nat.le_trans
    (Nat.add_le_add_right (Nat.mul_le_mul_right _ (Nat.le_trans le (by decide) : R ≤ 2^22)) 1) (word_bits 22 K)
  have half : (4096-1)^4096 * 2 ≤ 4096^4096 := by decide +kernel
  obtain ⟨S,samples⟩ : ∃ S, S = 4096*128 := ⟨_,rfl⟩
  have sample : (R-(767+1))^S * 2^128 ≤ R^S := thin (k := 4096) samples (by omega) half (by decide)
  rw [← samples]
  exact errors (headline held load part H0 ask out t data salt commit reveal S events blk N C O family unique F 767
      reads inside agree work word steps members (Nat.pow_pos (by decide)) pos) sample
    (Nat.le_trans (Nat.mul_le_mul_right _ (Nat.le_trans le (by decide) : R ≤ 2^128))
      (by rw [← Nat.pow_add]; exact Nat.le_refl _))
    (Nat.pow_pos (by decide)) (by rw [show (4 : Nat) = 2^2 from rfl,← Nat.pow_add])

end Verity.ForcedReads
