import constructions.ForcedReads.Pass
import constructions.ForcedReads.Traffic

/-! The headline: an accepted pass forces memory traffic, off a stated share of executions.

    It joins the three layers: the run (`Sound`), the counts over encoded memories (`Ideal`, `Pass`,
    `Traffic`) and the cost model (`Period`, `Numbers`). The device that answers a pass is an arbitrary
    function; the strategy of the run is an arbitrary `Strategy`. The two are joined by one named
    hypothesis, `join` below, and by nothing else. -/
set_option autoImplicit false
namespace Verity.ForcedReads
open Verity.PoUS Ideal

/-! B. The sample. -/

/-- A uniform sample of t reads out of n, with repetition: the coin's t digits in base n. -/
def uniform : Nat → Nat → Nat → List Nat
  | 0, _, _ => []
  | t+1, coin, n => coin % n :: uniform t (coin / n) n

private theorem digits (n : Nat) (p p' : Nat → Bool) : ∀ m : Nat,
    (List.range (m*n)).countP (fun c => p (c % n) && p' (c / n)) =
      (List.range n).countP p * (List.range m).countP p' := by
  intro m
  induction m with
  | zero => simp
  | succ m ih =>
    have last : (List.range n).countP ((fun c => p (c % n) && p' (c / n)) ∘ fun j => m*n + j) =
        (List.range n).countP fun j => p j && p' m := List.countP_congr fun j mem => by
      have lt := List.mem_range.mp mem
      have pos : 0 < n := by omega
      simp [Nat.mod_eq_of_lt lt,Nat.mul_comm m n,Nat.mul_add_div pos,Nat.div_eq_of_lt lt]
    rw [Nat.succ_mul,List.range_add,List.countP_append,ih,List.countP_map,last,List.range_succ,
      List.countP_append,Nat.mul_add]
    cases h : p' m <;> simp [h]

private theorem count_not {A : Type} (p : A → Bool) : ∀ l : List A,
    l.countP (fun x => !p x) + l.countP p = l.length := by
  intro l
  induction l with
  | nil => rfl
  | cons x l ih => simp only [List.countP_cons,List.length_cons]; cases p x <;> simp <;> omega

/-- **B. A sample misses e + 1 failing reads on few coins.** If more than e of n reads fail, the coins
    whose t sampled reads all pass number at most (n − (e+1))^t of the n^t: a share at most
    (1 − (e+1)/n)^t. A count over the sample coin; no assumption. -/
theorem sampled (n : Nat) (bad : Nat → Bool) (e : Nat) (many : e < (List.range n).countP bad) :
    ∀ t : Nat, (List.range (n^t)).countP (fun coin => (uniform t coin n).all fun i => !bad i) ≤ (n-(e+1))^t
  | 0 => by simp [uniform]
  | t+1 => by
    have good : (List.range n).countP (fun i => !bad i) ≤ n - (e+1) := by
      have := count_not bad (List.range n)
      rw [List.length_range] at this
      omega
    have := digits n (fun i => !bad i) (fun c => (uniform t c n).all fun i => !bad i) (n^t)
    simp only [uniform,List.all_cons,Nat.pow_succ]
    rw [this,Nat.mul_comm]
    exact Nat.mul_le_mul (sampled n bad e many t) good

theorem view_append (rest : List (List Nat)) (events : List Event) (ms : List (List Nat)) (v0 v : View)
    (parsed : view events ms v0 = some (v,[])) : view events (ms ++ rest) v0 = some (v,rest) := by
  fun_induction view events ms v0 with
  | case1 ms v0 => simp only [Option.some.injEq,Prod.mk.injEq] at parsed; simp [view,parsed.1,parsed.2]
  | case2 j es c σ ms v0 ih => simpa [view] using ih parsed
  | case3 j es σ ms v0 ih => simpa [view] using ih parsed
  | case4 es j s h ms v0 ih =>
    cases hc : v0.data.lookup j with
    | none => simp [hc] at parsed
    | some c =>
      cases hk : v0.keys.lookup j with
      | none => simp [hc,hk] at parsed
      | some σ => simpa [view,hc,hk] using ih c σ (by simpa [hc,hk] using parsed)
  | case5 => simp at parsed

/-- **B, on the verifier's check.** The events' messages ms are fixed before the sample coin
    (`fixed_before`, for any strategy). If more than e of their n reads have no opening under which the
    read's relation holds, the check passes, for some openings sent after the coin, on at most
    (n − (e+1))^t of the n^t sample coins. The reads the coin does not pick are bounded through this
    count and nothing else. A count over the sample coin; no assumption. The coin is a number below
    n^t; the graph's coin turn carries it when its width (`Widths.coin`) holds n^t. -/
theorem sample_catches (S : Scheme) (t : Nat) (sample : S.sample = uniform t) (events : List Event)
    (ms : List (List Nat)) (v : View) (parsed : view events ms {} = some (v,[])) (e : Nat)
    (many : e < hits (List.range v.reads.length) fun i =>
      ¬ ∃ r B salt, v.reads[i]? = some r ∧ r.Holds S B salt) :
    hits (List.range (v.reads.length^t)) (fun coin => ∃ ws, accepts S events (ms ++ [[coin],ws]) = true) ≤
      (v.reads.length - (e+1))^t := by
  classical
  let bad (i : Nat) : Bool := decide (¬ ∃ r B salt, v.reads[i]? = some r ∧ r.Holds S B salt)
  have many' : e < (List.range v.reads.length).countP bad := by
    rwa [hits.count _ bad fun i => by simp [bad]] at many
  refine Nat.le_trans (hits.mono _ fun coin ⟨ws,ok⟩ => ?_) (Nat.le_trans (Nat.le_of_eq
    (hits.count _ (fun coin => (uniform t coin v.reads.length).all fun i => !bad i) fun _ => Iff.rfl))
    (sampled _ bad e many' t))
  obtain ⟨v',coin',ws',eq,holds⟩ := accepts_holds S events _ ok
  rw [view_append _ _ _ _ _ parsed] at eq
  cases eq
  rw [sample] at holds
  exact List.all_eq_true.mpr fun i mem => by simpa [bad] using holds i mem

/-- **What an accepted run fixes.** In an accepted run of any strategy, the messages parse into a
    view, and every read the sample coin picks carries the digest H(seed, Encode(key, B)) of data B
    that the block's commitment opens to. ONE execution; no assumption. -/
theorem run_fixes_digests (S : Scheme) (events : List Event) (σ : Rounds.Execution.Strategy) (ω : Nat → Nat)
    (ok : verdict S events σ ω = some [true]) : ∃ ms v coin ws,
      (transcript S events σ ω).mapM id = some ms ∧ view events (decs (widths S.widths events) ms) {} = some (v,[[coin],ws]) ∧
      ∀ i ∈ S.sample coin v.reads.length, ∃ r B salt, v.reads[i]? = some r ∧
        r.commitment = S.commit B salt ∧ r.digest = S.hash r.seed (S.codec.encode r.key B) := by
  obtain ⟨ms,said,pass⟩ := accepted S events σ ω ok
  obtain ⟨v,coin,ws,eq,holds⟩ := accepts_holds S events _ pass
  exact ⟨ms,v,coin,ws,said,eq,holds⟩

/-! The family is whole for blocks whose data is fixed before their keys. -/

/-- **Just enough of the permutation.** Model of a key: for each word B, the map from keys to
    Encode(key, B) is injective on q keys, so one point of each key's permutation is uniform (the
    marginal of a uniformly random permutation at one point; its other points are not modelled). Then
    for data that does not vary with the keys in use, the memories over all sequences of n keys are
    q^n distinct ones: the whole family, `whole` with B = n·log2 q. That the data of the credited
    blocks does not vary with the keys in use is `credited_commitment_before_key` (the commitment, from
    the run) with `same_data_or_collision` (the data, or a collision is returned). -/
theorem keyed_whole {n q : Nat} (encode : Fin q → Fin q → Fin q)
    (keyed : ∀ B σ τ, encode σ B = encode τ B → σ = τ) (data : Fin n → Fin q) :
    ((tables n q).map fun κ i => encode (κ i) (data i)).Nodup ∧
      ((tables n q).map fun κ i => encode (κ i) (data i)).length = q^n :=
  ⟨(nodup_tables n q).map _ fun κ κ' ne eq => ne (funext fun i => keyed _ _ _ (congrFun eq i)),
    by rw [List.length_map,length_tables]⟩

/-! C. The headline. -/

section
variable {n Q D k Load space b : Nat}

/-- A call of the device in a pass: a load, a forward call on a part of a block, or H at a read. -/
abbrev Asked (Load n k Q : Nat) := (Fin Load ⊕ Fin n × Fin k) ⊕ Fin n × Fin Q

def isLoad : Asked Load n k Q → Bool
  | .inl (.inl _) => true
  | _ => false

def isForward : Asked Load n k Q → Bool
  | .inl (.inr _) => true
  | _ => false

private theorem kinds : ∀ cs : List (Asked Load n k Q),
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

variable (seen : (Fin n → Fin Q) → Fin (2^space)) (load : (Fin n → Fin Q) → Fin Load → Fin (2^b))
  (part : Fin Q → Fin k → Fin (2^b)) (H0 : Fin n × Fin Q → Fin D)
  (ask : Fin (2^space) → Had (2^b) (Fin n × Fin Q) D → Asked Load n k Q)
  (out : Fin (2^space) → Had (2^b) (Fin n × Fin Q) D → Fin n → Fin D) (t : Nat)

/-- The device's calls in a pass, in order: `Traffic`'s device, with H. -/
def passCalls (x : Pass n Q D) : List (Asked Load n k Q) :=
  calls (ask (seen x.1)) (Sum.elim (load x.1) fun c => part (x.1 c.1) c.2) (hashAt x.1 x.2 H0) t ([],[])

/-- **C. The headline.** An execution is a memory E of the family, the digests v of the blocks'
    encodings at the pass's n fresh seeds, and the sample coin. The device is any functions: it holds
    `seen E`, one of 2^space values, when the pass starts; makes t calls in any order, each a load (b
    bits, any function of the whole memory), a forward call on a part, or H; and sends a digest for
    every read. The executions that are accepted although the bits loaded are fewer than
    B − space − b·F − (a·n + c'·e + s) are at most a share (1 − (e+1)/n)^samples + n/D + 2^-s of all:
    B the credited encodings' bits, less those held, those of forward answers and the slack (a bits a
    block for the place of its encoding among the words hashed, 2^a > t; c' bits a missed block; s).
    A count over executions. Hypotheses by kind.
    Idealized primitives: the codec's permutation (`whole`, the family has 2^B members; error 2^-s),
    and H a random function at each read's fresh seed (error n/D).
    Hardware: the device of `Traffic` (it holds `space` bits when the pass starts and learns of the
    memory only by loads and forward calls); `work`, at most F forward calls fit in a pass.
    No assumption: the sample (`sampled`, error (1 − (e+1)/n)^samples); the reads not opened are
    bounded only through it.
    A `Prop` still to be proved, `join`: on every execution counted, if the run is accepted, every sampled read
    carries the digest the device sent and that digest is H of the block's encoding. It is what joins
    the strategy of `Sound` to this device, and holds when the transcript's digests are the device's,
    read i names block i, and no commitment is opened to two data (`run_fixes_digests`,
    `same_data_or_collision`). For the credited blocks `whole` is `keyed_whole`; a block whose data
    is another's encoding is not free (`determined`). -/
theorem headline (stores : List (Fin n → Fin Q)) (unique : stores.Nodup) {c' a s B : Nat}
    (samples F e : Nat) (accept : Pass n Q D × Nat → Bool)
    (join : ∀ x, x.2 < n^samples → accept x = true → ∀ i : Fin n, i.val ∈ uniform samples x.2 n →
      right seen (fun E => Sum.elim (load E) fun c => part (E c.1) c.2) H0 ask out t x.1 i = true)
    (work : ∀ x, (passCalls seen load part H0 ask t x).countP isForward ≤ F)
    (word : n*Q+1 ≤ 2^c') (steps : t+1 ≤ 2^a) (whole : 2^B ≤ stores.length) (some : 0 < D) (pos : 0 < b) :
    ((stores.flatMap fun E => (tables n D).map (Prod.mk E)).flatMap fun w =>
        (List.range (n^samples)).map (Prod.mk w)).countP (fun x => accept x && decide
          (b * (passCalls seen load part H0 ask t x.1).countP isLoad <
            B - space - b*F - (a*n + c'*e + s))) * (D * 2^s) ≤
      ((n-(e+1))^samples * (D * 2^s) + (D + n * 2^s) * n^samples) * (stores.length * D^n) := by
  let view (E : Fin n → Fin Q) : Fin Load ⊕ Fin n × Fin k → Fin (2^b) :=
    Sum.elim (load E) fun c => part (E c.1) c.2
  let T := (B - space - (a*n + c'*e + s)) / b
  let low (w : Pass n Q D) : Bool :=
    decide ((final seen view H0 ask t w).1.length ≤ T) && high e (right seen view H0 ask out t w)
  by_cases fit : space + (a*n + c'*e + s) ≤ B
  rotate_left
  · rw [List.countP_eq_zero.mpr fun x _ => by simp; intro _; omega,Nat.zero_mul]
    exact Nat.zero_le _
  have rare : ∀ w, low w = false → (List.range (n^samples)).countP (fun coin => accept (w,coin) && decide
      (b * (passCalls seen load part H0 ask t w).countP isLoad < B - space - b*F - (a*n + c'*e + s))) ≤
      (n-(e+1))^samples := by
    intro w no
    by_cases thr : b * (passCalls seen load part H0 ask t w).countP isLoad < B - space - b*F - (a*n + c'*e + s)
    rotate_left
    · rw [List.countP_eq_zero.mpr fun x _ => by simp [thr]]
      exact Nat.zero_le _
    have len : (final seen view H0 ask t w).1.length ≤ T := by
      have calls : (final seen view H0 ask t w).1.length =
          (passCalls seen load part H0 ask t w).countP Sum.isLeft :=
        (answers_calls (ask (seen w.1)) (view w.1) (hashAt w.1 w.2 H0) t ([],[])).trans (Nat.zero_add _)
      have fw := Nat.mul_le_mul_left b (work w)
      refine (Nat.le_div_iff_mul_le pos).mpr ?_
      rw [calls,kinds,Nat.mul_comm,Nat.mul_add]
      omega
    let bad (j : Nat) : Bool := if h : j < n then !right seen view H0 ask out t w ⟨j,h⟩ else false
    have many : e < (List.range n).countP bad := by
      have total := count_not (right seen view H0 ask out t w) (List.finRange n)
      have : high e (right seen view H0 ask out t w) = false := by simpa [low,len] using no
      rw [range_fin,List.length_finRange] at *
      simp only [high,decide_eq_false_iff_not] at this
      simp only [bad,Fin.is_lt,↓reduceDIte,Fin.eta]
      omega
    refine Nat.le_trans (List.countP_mono_left fun coin below ok => ?_) (sampled n bad e many samples)
    simp only [Bool.and_eq_true] at ok
    refine List.all_eq_true.mpr fun j mem => ?_
    by_cases h : j < n
    · simpa [bad,h] using join (w,coin) (List.mem_range.mp below) ok.1 ⟨j,h⟩ mem
    · simp [bad,h]
  have first := split (List.range (n^samples)) (fun x : Pass n Q D × Nat => accept x && decide
    (b * (passCalls seen load part H0 ask t x.1).countP isLoad < B - space - b*F - (a*n + c'*e + s)))
    low _ rare (stores.flatMap fun E => (tables n D).map (Prod.mk E))
  have hashed := pass_hashed stores unique seen view H0 ask out T t e (Nat.pow_pos (by decide)) some
  have small : 2^space * ((2^b)^T * (t+1)^n) * (n*Q+1)^e * 2^s ≤ stores.length := by
    have := bits (N := 2^space * (2^b)^T) (M := t+1) (k := n) (e := e) (s := s)
      (Nat.le_of_eq (by rw [← Nat.pow_mul,← Nat.pow_add] : 2^space * (2^b)^T = 2^(space + b*T))) steps word
      (by
        have := Nat.mul_div_le (B - space - (a*n + c'*e + s)) b
        show space + b*((B - space - (a*n + c'*e + s)) / b) + a*n + c'*e + s ≤ B
        omega)
      whole
    rwa [Nat.mul_assoc (2^space)] at this
  rw [List.length_range,length_product,length_tables] at first
  exact join_counts first hashed small rfl
end

/-! D. The parameter point. -/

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

/-- **D. The 5-minute valley, the errors.** m credited blocks of K bits, at most 3·2^20 (96 GiB is
    3·2^20 blocks of K = 2^18 bits); 256-bit digests; a device of fewer than 2^40 calls a pass;
    4096·128 reads opened; e = 767 reads missed (one block in 4096 of all); s = 128. The headline's
    three errors are then at most 2^-128 (the sample), m/2^256 (H) and 2^-128 (the permutation):
    accepted executions that load fewer than m·K − space − b·F − slack bits are at most a share 2^-126,
    the slack being 40·m + (K + 23)·767 + 128 bits, under 0.04% of memory at K = 2^18. Hypotheses as
    in `headline`. -/
theorem valley_errors {m k Load space b K : Nat} (le : m ≤ 3 * 2^20)
    (seen : (Fin m → Fin (2^K)) → Fin (2^space))
    (load : (Fin m → Fin (2^K)) → Fin Load → Fin (2^b)) (part : Fin (2^K) → Fin k → Fin (2^b))
    (H0 : Fin m × Fin (2^K) → Fin (2^256))
    (ask : Fin (2^space) → Had (2^b) (Fin m × Fin (2^K)) (2^256) → Asked Load m k (2^K))
    (out : Fin (2^space) → Had (2^b) (Fin m × Fin (2^K)) (2^256) → Fin m → Fin (2^256)) (t : Nat)
    (stores : List (Fin m → Fin (2^K))) (unique : stores.Nodup) (F : Nat)
    (accept : Pass m (2^K) (2^256) × Nat → Bool)
    (join : ∀ x, x.2 < m^(4096*128) → accept x = true → ∀ i : Fin m, i.val ∈ uniform (4096*128) x.2 m →
      right seen (fun E => Sum.elim (load E) fun c => part (E c.1) c.2) H0 ask out t x.1 i = true)
    (work : ∀ x, (passCalls seen load part H0 ask t x).countP isForward ≤ F)
    (steps : t+1 ≤ 2^40) (whole : 2^(m*K) ≤ stores.length) (pos : 0 < b) :
    ((stores.flatMap fun E => (tables m (2^256)).map (Prod.mk E)).flatMap fun w =>
        (List.range (m^(4096*128))).map (Prod.mk w)).countP (fun x => accept x && decide
          (b * (passCalls seen load part H0 ask t x.1).countP isLoad <
            m*K - space - b*F - (40*m + (22+K+1)*767 + 128))) * 2^126 ≤
      m^(4096*128) * (stores.length * (2^256)^m) := by
  have word : ∀ K : Nat, m * 2^K + 1 ≤ 2^(22+K+1) := fun K => Nat.le_trans
    (Nat.add_le_add_right (Nat.mul_le_mul_right _ (Nat.le_trans le (by decide) : m ≤ 2^22)) 1) (word_bits 22 K)
  have half : (4096-1)^4096 * 2 ≤ 4096^4096 := by decide +kernel
  obtain ⟨S,samples⟩ : ∃ S, S = 4096*128 := ⟨_,rfl⟩
  have sample : (m-(767+1))^S * 2^128 ≤ m^S := thin (k := 4096) samples (by omega) half (by decide)
  rw [← samples] at join ⊢
  exact errors (headline seen load part H0 ask out t stores unique S F 767 accept join work (word K)
      steps whole (Nat.pow_pos (by decide)) pos) sample
    (Nat.le_trans (Nat.mul_le_mul_right _ (Nat.le_trans le (by decide) : m ≤ 2^128))
      (by rw [← Nat.pow_add]; exact Nat.le_refl _))
    (Nat.pow_pos (by decide)) (by rw [show (4 : Nat) = 2^2 from rfl,← Nat.pow_add])

set_option maxRecDepth 100000 in
/-- **D. The 5-minute valley, the bits.** On an execution off that share: with an encode of all
    memory taking 4.5 s and a pass 67 ms (the forward answers' bits b·F are at most the share 67/4500
    of memory's), a re-key period of 18 s and a quarter of memory dynamic with lifetime 5 minutes (the
    young blocks, not credited, at most 1/4 · 18/300 of all), the bits of memory not loaded are at most
    `space` and 3.05% of memory, the slack included: the value of `Numbers.valleys` at this point, as
    the headline gives it. ONE execution; arithmetic. `work` is the compute share β = 1 with the cost
    of forward calls, a hardware hypothesis; `dynamic` is the workload's. No codec with a 4.5 s encode
    exists; `codec_32_seconds_bits` is the same statement for the one that does. -/
theorem valley_bits (m young space loaded forward : Nat) (credited : m + young = 3 * 2^20)
    (forced : m*2^18 - space - forward - (40*m + (22+2^18+1)*767 + 128) ≤ loaded)
    (work : forward * 4500 ≤ 67 * (3 * 2^20 * 2^18)) (dynamic : young * 4 * 300000 ≤ 18000 * (3 * 2^20)) :
    (3 * 2^20 * 2^18 - loaded - space) * 2000 ≤ 61 * (3 * 2^20 * 2^18) := by
  omega

set_option maxRecDepth 100000 in
/-- The existing codec, 32 s an encode, so a re-key period of 128 s: 11% of memory, and `space`. -/
theorem codec_32_seconds_bits (m young space loaded forward : Nat) (credited : m + young = 3 * 2^20)
    (forced : m*2^18 - space - forward - (40*m + (22+2^18+1)*767 + 128) ≤ loaded)
    (work : forward * 32000 ≤ 67 * (3 * 2^20 * 2^18)) (dynamic : young * 4 * 300000 ≤ 128000 * (3 * 2^20)) :
    (3 * 2^20 * 2^18 - loaded - space) * 100 ≤ 11 * (3 * 2^20 * 2^18) := by
  omega

end Verity.ForcedReads
