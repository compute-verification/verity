import constructions.ForcedReads.Period
import security.Proofs.Accounting.Space

/-! The missing claim with the codec's permutation as an idealized primitive.

    The primitive: for each key σ, Encode(σ, ·) is a uniformly random permutation of the words. The n
    blocks have distinct keys, so their encodings E_1..E_n are independent uniform words: the encoded
    memory E is uniform over all q^n sequences of n words, given the data and everything else, and the
    rest of each permutation is fixed outside every count here. A family of memories is a list without
    repetition; the whole family is the one of length q^n.

    The prover is an arbitrary function. Before the read it retains one of N values (N = 2^space), any
    function of the memory. After the read's address it makes no forward call unless a theorem gives it
    some. Every theorem is a count over executions: over the memories of the family and the n addresses,
    so a probability under the uniform distribution on both. -/
set_option autoImplicit false
namespace Verity.ForcedReads.Ideal
open Verity.Accounting Verity.PoUS

variable {n q N r : Nat}

/-- Every read: a memory of the family and an address. -/
def reads (stores : List (Fin n → Fin q)) : List ((Fin n → Fin q) × Fin n) :=
  stores.flatMap fun E => (List.finRange n).map (Prod.mk E)

/-- Every sequence of T symbols out of r. -/
def lists (r : Nat) : Nat → List (List (Fin r))
  | 0 => [[]]
  | T+1 => (List.finRange r).flatMap fun a => (lists r T).map (a :: ·)

theorem length_lists (r T : Nat) : (lists r T).length = r^T := by
  induction T with
  | zero => rfl
  | succ T ih =>
    have sum : ∀ l : List (Fin r), (l.flatMap fun a => (lists r T).map (a :: ·)).length = l.length * r^T := by
      intro l
      induction l with
      | nil => simp
      | cons a l h => simp [h,ih,Nat.succ_mul,Nat.add_comm]
    rw [lists,sum,List.length_finRange,Nat.pow_succ,Nat.mul_comm]

theorem mem_lists {T : Nat} : ∀ l : List (Fin r), l.length = T → l ∈ lists r T := by
  induction T with
  | zero => intro l h; simp [lists,List.length_eq_zero_iff.mp h]
  | succ T ih =>
    intro l h
    match l, h with
    | a :: l, h => simp [lists,ih l (by simpa using h)]

private theorem count_reads (stores : List (Fin n → Fin q)) (P : (Fin n → Fin q) → Fin n → Bool) :
    ((stores.map fun E => (E,())).flatMap fun w => (List.finRange n).map (Prod.mk w)).countP
      (fun t => P t.1.1 t.2) = (reads stores).countP (fun t => P t.1 t.2) := by
  induction stores with
  | nil => rfl
  | cons E stores ih =>
    simp only [reads,List.map_cons,List.flatMap_cons,List.countP_append,List.countP_map] at ih ⊢
    rw [ih]; rfl

/-- **The interface with Core.** The prover's answer to every address is a function of its retained
    value, one of N, and of an advice, one of the values `advs`; both are any functions of the memory.
    Then (1) the memories on which all but e addresses are answered number at most
    N·#advs·(n·q+1)^e (Core's `Storage.space`), and (2) the reads answered, over the memories and the n
    addresses, at most (n − (e+1))·#memories + (e+1)·N·#advs·(n·q+1)^e (Core's `Storage.fresh`). The
    worlds are the memories; what Core calls seen is the retained value with the advice. -/
theorem advised {A : Type} (stores : List (Fin n → Fin q)) (unique : stores.Nodup)
    (seen : (Fin n → Fin q) → Fin N) (advice : (Fin n → Fin q) → A) (advs : List A)
    (all : ∀ E, advice E ∈ advs) (predict : Fin N → A → Fin n → Fin q) (e : Nat) :
    stores.countP (fun E => high e fun i => predict (seen E) (advice E) i == E i) ≤
      N * advs.length * (n*q+1)^e ∧
    (reads stores).countP (fun t => predict (seen t.1) (advice t.1) t.2 == t.1 t.2) ≤
      (n-(e+1)) * stores.length + (e+1) * (N * advs.length * (n*q+1)^e) := by
  let pass (w : (Fin n → Fin q) × Unit) (i : Fin n) : Bool := predict (seen w.1) (advice w.1) i == w.1 i
  have limit : possibilities (fun w => high e (pass w) = true)
      (fun w : (Fin n → Fin q) × Unit => (seen w.1,advice w.1)) (N * advs.length) :=
    possibilities.pair ⟨List.finRange N,by simp,fun _ _ => List.mem_finRange _⟩
      ⟨advs,Nat.le_refl _,fun _ _ => all _⟩
  have nodup : (stores.map fun E => (E,())).Nodup :=
    List.Pairwise.map _ (fun _ _ h eq => h (congrArg Prod.fst eq)) unique
  have sound : Reads Prod.fst ((fun k : Fin N × A => predict k.1 k.2) ∘ fun w => (seen w.1,advice w.1)) pass :=
    fun _ _ ok => beq_iff_eq.mp ok
  have one := Storage.space _ nodup _ _ pass e sound limit (fun _ _ _ _ _ _ => rfl)
  have two := Storage.fresh _ nodup _ _ pass e sound limit (fun _ _ _ _ _ _ => rfl)
  rw [count_reads stores (fun E i => predict (seen E) (advice E) i == E i),List.length_map] at two
  rw [List.countP_map] at one
  exact ⟨one,two⟩

/-- **Candidates.** A prover that names, for each retained value and address, at most m candidate
    words: the reads whose word is among the candidates number at most
    (n − (e+1))·#memories + (e+1)·N·m^n·(n·q+1)^e. The advice is which candidate is right, for each
    address. -/
theorem listed (stores : List (Fin n → Fin q)) (unique : stores.Nodup)
    (seen : (Fin n → Fin q) → Fin N) (cand : Fin N → Fin n → List (Fin q)) (m : Nat)
    (short : ∀ k i, (cand k i).length ≤ m) (e : Nat) :
    (reads stores).countP (fun t => (cand (seen t.1) t.2).contains (t.1 t.2)) ≤
      (n-(e+1)) * stores.length + (e+1) * (N * m^n * (n*q+1)^e) := by
  match stores, m with
  | [], _ => simp [reads]
  | _ :: _, 0 =>
    have none : ∀ k i, cand k i = [] := fun k i => List.length_eq_zero_iff.mp (Nat.le_zero.mp (short k i))
    simp [none]
  | E0 :: rest, m+1 =>
    let pick (E : Fin n → Fin q) (i : Fin n) : Fin (m+1) :=
      if h : (cand (seen E) i).idxOf (E i) < m+1 then ⟨_,h⟩ else 0
    let predict (k : Fin N) (l : List (Fin (m+1))) (i : Fin n) : Fin q :=
      match l[i.val]? with
      | some a => (cand k i)[a.val]?.getD (E0 i)
      | none => E0 i
    have := (advised (E0 :: rest) unique seen (fun E => List.ofFn (pick E)) (lists (m+1) n)
      (fun _ => mem_lists _ (by simp)) predict e).2
    rw [length_lists] at this
    refine Nat.le_trans (List.countP_mono_left fun t _ ok => ?_) this
    have mem : t.1 t.2 ∈ cand (seen t.1) t.2 := by simpa using ok
    have lt := List.idxOf_lt_length_of_mem mem
    have small : (cand (seen t.1) t.2).idxOf (t.1 t.2) < m+1 := Nat.lt_of_lt_of_le lt (short _ _)
    simp [predict,pick,small,List.getElem?_eq_getElem lt]

/-- **A. No call after the seed.** The prover retains one of N values, any function of the memory, and
    answers address i with `predict` of the retained value. Over the memories of a family and the n
    addresses, the reads answered with the block's encoding number at most
    (n − (e+1))·#memories + (e+1)·N·(n·q+1)^e, for every e. A count over executions. Hypothesis: the
    idealized permutation (the family); nothing about the prover. -/
theorem retained (stores : List (Fin n → Fin q)) (unique : stores.Nodup)
    (seen : (Fin n → Fin q) → Fin N) (predict : Fin N → Fin n → Fin q) (e : Nat) :
    (reads stores).countP (fun t => predict (seen t.1) t.2 == t.1 t.2) ≤
      (n-(e+1)) * stores.length + (e+1) * (N * (n*q+1)^e) := by
  have := listed stores unique seen (fun k i => [predict k i]) 1 (fun _ _ => Nat.le_refl _) e
  simp only [Nat.one_pow,Nat.mul_one] at this
  refine Nat.le_trans (List.countP_mono_left fun t _ ok => ?_) this
  simp [beq_iff_eq.mp ok]

/-- **After the seed, T adaptive calls with one of r answers each.** The prover's next call is a
    function of the answers so far. -/
def run {Call : Type} (ask : List (Fin r) → Call) (oracle : Call → Fin r) : Nat → List (Fin r)
  | 0 => []
  | T+1 => run ask oracle T ++ [oracle (ask (run ask oracle T))]

theorem length_run {Call : Type} (ask : List (Fin r) → Call) (oracle : Call → Fin r) (T : Nat) :
    (run ask oracle T).length = T := by
  induction T with
  | zero => rfl
  | succ T ih => simp [run,ih]

/-- **B and D. Calls after the seed.** After the address the prover makes T adaptive calls, each
    answered by one of r values, any function `view` of the call and the whole memory, and answers from
    the retained value and the answers. The reads answered with the block's encoding number at most
    (n − (e+1))·#memories + (e+1)·N·(r^T)^n·(n·q+1)^e: every call is charged log2 r bits for every
    block. A count over executions. Hypothesis: the idealized permutation; nothing about the prover
    beyond the number of calls. -/
theorem called {Call : Type} (stores : List (Fin n → Fin q)) (unique : stores.Nodup)
    (seen : (Fin n → Fin q) → Fin N) (view : (Fin n → Fin q) → Call → Fin r)
    (ask : Fin N → Fin n → List (Fin r) → Call) (out : Fin N → Fin n → List (Fin r) → Fin q) (T e : Nat) :
    (reads stores).countP
        (fun t => out (seen t.1) t.2 (run (ask (seen t.1) t.2) (view t.1) T) == t.1 t.2) ≤
      (n-(e+1)) * stores.length + (e+1) * (N * (r^T)^n * (n*q+1)^e) := by
  refine Nat.le_trans (List.countP_mono_left fun t _ ok => ?_)
    (listed stores unique seen (fun k i => (lists r T).map (out k i)) (r^T)
      (fun _ _ => by simp [length_lists]) e)
  simp only [List.contains_eq_mem,List.mem_map,decide_eq_true_eq]
  exact ⟨_,mem_lists _ (length_run ..),by simpa using ok⟩

/-! From counts to shares, in bits. -/

/-- A count (n − (e+1))·L + (e+1)·C with C at most L / 2^s is a share at most 1 − (e+1)/n · (1 − 2^-s). -/
theorem share {answered n e L C s : Nat} (count : answered ≤ (n-(e+1)) * L + (e+1) * C)
    (few : C * 2^s ≤ L) (le : e+1 ≤ n) : answered * 2^s + (e+1) * (2^s-1) * L ≤ n * 2^s * L := by
  obtain ⟨d,rfl⟩ := Nat.exists_eq_add_of_le' le
  obtain ⟨p,hp⟩ : ∃ p, 2^s = p+1 := ⟨2^s-1,by have := Nat.pow_pos (n := s) (show 0 < 2 by decide); omega⟩
  rw [hp] at few ⊢
  have a := Nat.mul_le_mul_right (p+1) count
  have b := Nat.mul_le_mul_left (e+1) few
  simp only [Nat.add_sub_cancel] at a ⊢
  calc answered * (p+1) + (e+1) * p * L
      ≤ (d * L + (e+1) * C) * (p+1) + (e+1) * p * L := Nat.add_le_add_right a _
    _ = d * L * (p+1) + (e+1) * (C * (p+1)) + (e+1) * p * L := by rw [Nat.add_mul,Nat.mul_assoc (e+1)]
    _ ≤ d * L * (p+1) + (e+1) * L + (e+1) * p * L := Nat.add_le_add_right (Nat.add_le_add_left b _) _
    _ = (d + (e+1)) * (p+1) * L := by
      simp only [Nat.add_mul,Nat.mul_add,Nat.mul_one,Nat.one_mul]; ac_rfl

/-- Retained values at most 2^space, at most 2^a answers after the seed for a read, and a correction
    of at most 2^c values (c = log2 n + log2 q + 1): together below a family of 2^B memories by s bits. -/
theorem bits {N M k n q e space a c s B L : Nat} (retain : N ≤ 2^space) (answers : M ≤ 2^a)
    (word : n*q+1 ≤ 2^c) (sum : space + a*k + c*e + s ≤ B) (whole : 2^B ≤ L) :
    N * M^k * (n*q+1)^e * 2^s ≤ L :=
  calc N * M^k * (n*q+1)^e * 2^s
      ≤ 2^space * (2^a)^k * (2^c)^e * 2^s := Nat.mul_le_mul_right _ (Nat.mul_le_mul
        (Nat.mul_le_mul retain (Nat.pow_le_pow_left answers k)) (Nat.pow_le_pow_left word e))
    _ = 2^(space + a*k + c*e + s) := by simp only [← Nat.pow_mul,← Nat.pow_add]
    _ ≤ L := Nat.le_trans (Nat.pow_le_pow_right (by decide) sum) whole

/-- **A as a share.** Memory of 2^B equally likely contents (B = n·log2 q for the whole family) and a
    prover that retains `space` bits and makes no call after the seed: if space + c·e + s ≤ B, with
    2^c ≥ n·q+1, the answered share of reads is at most 1 − (e+1)/n · (1 − 2^-s). With space at most
    (1 − δ)·B that is about 1 − δ·log2 q / (log2 q + log2 n + 1): Core's correction code spends
    log2 n + log2 q + 1 bits on a missed word where log2 q and the choice of which words would do, so
    the bound is near 1 − δ for long words and weak for short ones (below, a bit a word). A count over
    executions. Hypothesis: the idealized permutation. -/
theorem retained_share (stores : List (Fin n → Fin q)) (unique : stores.Nodup) {space c s B : Nat}
    (seen : (Fin n → Fin q) → Fin (2^space)) (predict : Fin (2^space) → Fin n → Fin q) (e : Nat)
    (word : n*q+1 ≤ 2^c) (sum : space + c*e + s ≤ B) (whole : 2^B ≤ stores.length) (le : e+1 ≤ n) :
    (reads stores).countP (fun t => predict (seen t.1) t.2 == t.1 t.2) * 2^s +
      (e+1) * (2^s-1) * stores.length ≤ n * 2^s * stores.length :=
  share (retained stores unique seen predict e) (by
    have := bits (M := 1) (a := 0) (k := 0) (Nat.le_refl (2^space)) (Nat.le_refl _) word
      (by omega : space + 0*0 + c*e + s ≤ B) whole
    simpa using this) le

/-- **B and D as a share**: every bit of answer after the seed counts as a bit retained for every
    block. With 2^a ≥ r^T: if space + a·n + c·e + s ≤ B, the answered share is at most
    1 − (e+1)/n · (1 − 2^-s). -/
theorem called_share {Call : Type} (stores : List (Fin n → Fin q)) (unique : stores.Nodup)
    {space a c s B : Nat} (seen : (Fin n → Fin q) → Fin (2^space)) (view : (Fin n → Fin q) → Call → Fin r)
    (ask : Fin (2^space) → Fin n → List (Fin r) → Call) (out : Fin (2^space) → Fin n → List (Fin r) → Fin q)
    (T e : Nat) (answers : r^T ≤ 2^a) (word : n*q+1 ≤ 2^c) (sum : space + a*n + c*e + s ≤ B)
    (whole : 2^B ≤ stores.length) (le : e+1 ≤ n) :
    (reads stores).countP
        (fun t => out (seen t.1) t.2 (run (ask (seen t.1) t.2) (view t.1) T) == t.1 t.2) * 2^s +
      (e+1) * (2^s-1) * stores.length ≤ n * 2^s * stores.length :=
  share (called stores unique seen view ask out T e)
    (bits (Nat.le_refl (2^space)) answers word sum whole) le

/-- **B. Inverse calls after the seed.** The decode is idealized with the permutation: on a block's
    encoding it returns the block, and on any other word a value fixed outside the count, so a call on
    block j and word y tells the prover one bit, whether y = E_j. With t such calls the reads answered
    are bounded as in `called` with r = 2: a decode call is charged as one retained bit a block
    (`called_share` with a = t). It is not free: a prover holding all but log2 t bits of each encoding
    answers every read with t calls, so its price is between log2 t and t bits a block. A count over
    executions. Hypothesis: the idealized permutation with this decode; for a uniform permutation the
    value off the encoding is a decode of the same permutation, and that it tells no more is not proved
    here. -/
theorem decoded (stores : List (Fin n → Fin q)) (unique : stores.Nodup) (seen : (Fin n → Fin q) → Fin N)
    (ask : Fin N → Fin n → List (Fin 2) → Fin n × Fin q) (out : Fin N → Fin n → List (Fin 2) → Fin q)
    (t e : Nat) :
    (reads stores).countP (fun u => out (seen u.1) u.2
        (run (ask (seen u.1) u.2) (fun c => if c.2 = u.1 c.1 then 1 else 0) t) == u.1 u.2) ≤
      (n-(e+1)) * stores.length + (e+1) * (N * (2^t)^n * (n*q+1)^e) :=
  called stores unique seen (fun E c => if c.2 = E c.1 then 1 else 0) ask out t e

/-- **D. Blocks with parts.** A block is k parts of b bits, each its own forward call (a k-th of an
    encode's work). After the seed the prover makes c forward calls, each returning a part of a block
    of its choice, and must answer the whole block. If space + b·c·n + c'·e + s ≤ B (B = n·k·b bits of
    encodings, 2^c' ≥ n·Q+1), the answered share is at most 1 − (e+1)/n · (1 − 2^-s): to answer every
    read, the held share space/(n·k·b) and the recomputed share c/k reach one, up to (c' + s)/B. This
    is the linear tradeoff, held + recomputed ≥ answered. `wordwise` (held / (1 − recomputed)) is
    smaller, is what the prover that holds k − c parts of some blocks achieves, and has the same
    boundary for answering every read; it is the bound to expect, and the count that gives it charges
    the answers after the seed only for the blocks answered, where Core's `Storage.fresh` charges
    them for every block. A count over executions. Hypothesis: the idealized permutation, a part. -/
theorem parts {Q k : Nat} (stores : List (Fin n → Fin Q)) (unique : stores.Nodup) {space b c' s B : Nat}
    (seen : (Fin n → Fin Q) → Fin (2^space)) (part : Fin Q → Fin k → Fin (2^b))
    (ask : Fin (2^space) → Fin n → List (Fin (2^b)) → Fin n × Fin k)
    (out : Fin (2^space) → Fin n → List (Fin (2^b)) → Fin Q) (c e : Nat) (word : n*Q+1 ≤ 2^c')
    (sum : space + b*c*n + c'*e + s ≤ B) (whole : 2^B ≤ stores.length) (le : e+1 ≤ n) :
    (reads stores).countP (fun u => out (seen u.1) u.2
        (run (ask (seen u.1) u.2) (fun x => part (u.1 x.1) x.2) c) == u.1 u.2) * 2^s +
      (e+1) * (2^s-1) * stores.length ≤ n * 2^s * stores.length :=
  called_share stores unique seen (fun E x => part (E x.1) x.2) ask out c e
    (Nat.le_of_eq (Nat.pow_mul 2 b c).symm) word sum whole le

/-- **Many reads sharing work.** A pass reads every block once. The prover makes T calls in the whole
    pass, adaptively, in any order with its answers, and its answers are functions of its retained value
    and the calls' answers. The memories on which it answers all but e blocks number at most
    N·r^T·(n·q+1)^e: the calls of a pass are charged once, not once a block. A count over executions. -/
theorem pass {Call : Type} (stores : List (Fin n → Fin q)) (unique : stores.Nodup)
    (seen : (Fin n → Fin q) → Fin N) (view : (Fin n → Fin q) → Call → Fin r)
    (ask : Fin N → List (Fin r) → Call) (out : Fin N → List (Fin r) → Fin n → Fin q) (T e : Nat) :
    stores.countP (fun E => high e fun i => out (seen E) (run (ask (seen E)) (view E) T) i == E i) ≤
      N * r^T * (n*q+1)^e := by
  have := (advised stores unique seen (fun E => run (ask (seen E)) (view E) T) (lists r T)
    (fun _ => mem_lists _ (length_run ..)) out e).1
  rwa [length_lists] at this

/-- **A pass in bits**: with k parts of b bits a block and C forward calls in the pass, if
    space + b·C + c'·e + s ≤ B the pass answers all but e blocks on at most a share 2^-s of the
    memories. So off that share, a pass that answers all but e blocks has
    n·k·b < space + b·C + c'·e + s: the blocks neither held nor missed cost k calls each, an encode. -/
theorem pass_share {Q k : Nat} (stores : List (Fin n → Fin Q)) (unique : stores.Nodup)
    {space b c' s B : Nat} (seen : (Fin n → Fin Q) → Fin (2^space)) (part : Fin Q → Fin k → Fin (2^b))
    (ask : Fin (2^space) → List (Fin (2^b)) → Fin n × Fin k)
    (out : Fin (2^space) → List (Fin (2^b)) → Fin n → Fin Q) (C e : Nat) (word : n*Q+1 ≤ 2^c')
    (sum : space + b*C + c'*e + s ≤ B) (whole : 2^B ≤ stores.length) :
    stores.countP (fun E => high e fun i =>
      out (seen E) (run (ask (seen E)) (fun x => part (E x.1) x.2) C) i == E i) * 2^s ≤ stores.length := by
  have := bits (k := 1) (Nat.le_refl (2^space)) (Nat.le_of_eq (Nat.pow_mul 2 b C).symm) word
    (by omega : space + b*C*1 + c'*e + s ≤ B) whole
  rw [Nat.pow_one] at this
  exact Nat.le_trans (Nat.mul_le_mul_right _ (pass stores unique seen _ ask out C e)) this

/-- **What a pass costs.** Off the share 2^-s of `pass_share`, a pass that answers all but e of n
    blocks of `block` bits with `held` blocks' bits retained and `calls` bits of forward answers has
    n·block < held·block + calls + c'·e + s. Then the blocks answered and not held, n − held − e, each
    cost a block's bits of forward answers, an encode, up to log2 n + 1 bits a missed block and s. -/
theorem encodes_cost {n held e block calls c' s : Nat}
    (short : n*block < held*block + calls + c'*e + s) :
    (n - held - e) * block ≤ calls + (c' - block) * e + s := by
  rw [Nat.sub_mul,Nat.sub_mul,Nat.sub_mul,Nat.mul_comm block e]
  omega

/-- 2^a blocks of b-bit words: a correction is a + b + 1 bits. -/
theorem word_bits (a b : Nat) : 2^a * 2^b + 1 ≤ 2^(a+b+1) := by
  rw [← Nat.pow_add,Nat.pow_succ]
  have := Nat.pow_pos (n := a+b) (show 0 < 2 by decide)
  omega

/-- A toy size: 4 blocks of 4-bit words and 4 bits retained answer at most 34 of 64 reads. -/
theorem toy (stores : List (Fin 4 → Fin 16)) (unique : stores.Nodup) (whole : 2^16 ≤ stores.length)
    (seen : (Fin 4 → Fin 16) → Fin (2^4)) (predict : Fin (2^4) → Fin 4 → Fin 16) :
    (reads stores).countP (fun t => predict (seen t.1) t.2 == t.1 t.2) * 2^4 +
      (1+1) * (2^4-1) * stores.length ≤ 4 * 2^4 * stores.length :=
  retained_share (c := 7) stores unique seen predict 1 (by decide) (by decide) whole (by decide)

/-- A realistic size: 2^20 blocks of 2^10-bit words, so 2^30 bits of encodings, and half of them
    retained (2^29 bits). With e + 1 = 513752 and s = 10 the answered share is at most
    1 − 513752/2^20 · (1 − 2^-10), under 51.1%; the correction code costs a share 1 − 1024/1045 of δ. -/
theorem realistic (stores : List (Fin (2^20) → Fin (2^1024))) (unique : stores.Nodup)
    (whole : 2^(2^30) ≤ stores.length) (seen : (Fin (2^20) → Fin (2^1024)) → Fin (2^(2^29)))
    (predict : Fin (2^(2^29)) → Fin (2^20) → Fin (2^1024)) :
    (reads stores).countP (fun t => predict (seen t.1) t.2 == t.1 t.2) * 2^10 +
      (513751+1) * (2^10-1) * stores.length ≤ 2^20 * 2^10 * stores.length :=
  retained_share (c := 20+1024+1) stores unique seen predict 513751
    (word_bits 20 1024)
    (by decide) whole (by decide)

end Verity.ForcedReads.Ideal
