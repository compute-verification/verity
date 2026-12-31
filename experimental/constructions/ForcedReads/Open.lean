module

public import constructions.ForcedReads.Join
public import constructions.ForcedReads.Earlier
public import security.Definitions.Complexity
public import verity.circuits.Evaluation
meta import constructions.ForcedReads.Join
meta import constructions.ForcedReads.Earlier
meta import security.Definitions.Complexity
meta import verity.circuits.Evaluation

/-! What is open, with exact statements, and what is proved toward each.

    `Region`: the headline's count for a concrete codec and H, where work is gates and not calls.
    `Search`: decode calls against the true inverse of a key's permutation, where the headline answers
    a decode away from the pair's word by a function fixed outside the count; the reduction to it is
    proved (`decoded_true`). The other open items are prose in the entry. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.ForcedReads
open Verity Common
open Verity.Security Verity.Accounting Verity.PoUS

/-! A concrete codec and H. -/

/-- One read after the keys are drawn: every block's key, the read's seed, the block read. -/
abbrev ReadRun (n : Nat) := (Fin n → Nat) × Nat × Fin n

def bitsOf (width x : Nat) : Fin width → Bool := fun i => x.testBit i

/-- **Open: the region for a concrete codec and H.** For every choice of the blocks' data, every
    `space` bits held as a function of the keys, and every circuit of at most `work` gates over the
    gates `eval` that reads the held bits, the seed and the index: the reads it answers, out of
    `runs`, number at most the fraction `bound space work` (numerator first) of them. A COUNT over
    executions when `runs` lists keys, seeds and indices uniformly. See `Masked.region` for a
    full-width XOR response. For the intended codec and H, a success bound below one at work
    below an encode's cost would give a circuit lower bound for an explicit function.
    `headline_unbroken` is this claim with the codec's permutation and H idealized, where work is counted in
    calls: Core's gates output one bit and include no such gate. Time is not in either. By kind: a
    property of a concrete primitive, no hypothesis of any theorem here; the headline takes in its place
    the two idealizations it names. A bound below one at work below an encode's is an explicit circuit
    lower bound, and no bound is free of `space` (`region_floor`). -/
def Region {Op : Nat → Type} (eval : ∀ {n}, Op n → (Fin n → Bool) → Bool) (S : Scheme) (n width : Nat)
    (runs : List (ReadRun n)) (bound : Nat → Nat → Nat × Nat) : Prop :=
  ∀ (space work : Nat) (data : Fin n → Nat) (held : (Fin n → Nat) → Fin space → Bool)
    (E : ReadRun n → Prop),
    fits eval E (Complexity.joint (fun r => held r.1)
        (fun r => Sum.elim (bitsOf width r.2.1) (bitsOf width r.2.2.val)))
      (fun r => bitsOf width (S.hash r.2.1 (S.codec.encode (r.1 r.2.2) (data r.2.2)))) work →
    hits runs E * (bound space work).2 ≤ (bound space work).1 * runs.length

/-- **No bound below one in #runs holds at the digest's width.** If `Region` holds, then at `space` the
    digest's width and no gates its bound is at least 1/#runs: a device that holds one run's digest
    answers that run with its input wires alone. So `Region` cannot be read at zero error, and no
    `bound` is free of `space`. ONE execution; no assumption. -/
theorem region_floor {Op : Nat → Type} (eval : ∀ {n}, Op n → (Fin n → Bool) → Bool) (S : Scheme) (n width : Nat)
    (runs : List (ReadRun n)) (bound : Nat → Nat → Nat × Nat)
    (region : Region eval S n width runs bound) (data : Fin n → Nat) {w : ReadRun n} (mem : w ∈ runs) :
    (bound width 0).2 ≤ (bound width 0).1 * runs.length := by
  let dig (r : ReadRun n) := bitsOf width (S.hash r.2.1 (S.codec.encode (r.1 r.2.2) (data r.2.2)))
  let q : CircuitDescription Op := ⟨width,fun _ => .input,width,id,.empty,[],[]⟩
  have empty : q.computedGates = [] :=
    List.eq_nil_iff_forall_not_mem.mpr fun g h => Bool.false_ne_true (List.mem_filter.mp h).2
  have := region width 0 data (fun _ => dig w) (· = w) ⟨q,by simp [empty],Sum.inl,id,fun u eq => by
    subst eq
    funext j
    exact q.evaluate_input eval _ j rfl⟩
  have one : 1 ≤ hits runs (· = w) := by
    unfold hits
    rw [List.countP_eq_length_filter]
    exact List.length_pos_of_mem (List.mem_filter.mpr ⟨mem,by simp⟩)
  exact Nat.le_trans (Nat.le_trans (Nat.le_of_eq (Nat.one_mul _).symm) (Nat.mul_le_mul_right _ one)) this

/-! Decode calls: one read, the device answering with the encoding. -/

variable {n q N r : Nat}

/-- Every read: a memory of the family and an address. -/
def everyRead (family : List (Fin n → Fin q)) : List ((Fin n → Fin q) × Fin n) := product family (List.finRange n)

/-- **The interface with Core.** A device whose answer to every address is a function of its held
    value, one of N, and of an advice, one of the values of a list; both are any functions of the
    memory. The reads answered with the encoding, over the memories and the n addresses, number at most
    (n − (e+1))·#memories + (e+1)·N·#advice·(n·q+1)^e (Core's `Storage.fresh`). A COUNT over executions.
    Idealized: the codec's permutation (the family). -/
theorem advised {A : Type} (family : List (Fin n → Fin q)) (unique : family.Nodup)
    (held : (Fin n → Fin q) → Fin N) (advice : (Fin n → Fin q) → A) (advs : List A)
    (all : ∀ E, advice E ∈ advs) (predict : Fin N → A → Fin n → Fin q) (e : Nat) :
    (everyRead family).countP (fun t => predict (held t.1) (advice t.1) t.2 == t.1 t.2) ≤
      (n-(e+1)) * family.length + (e+1) * (N * advs.length * (n*q+1)^e) := by
  have := Storage.fresh (family.map fun E => (E,())) (List.Pairwise.map _ (fun _ _ h eq => h (congrArg Prod.fst eq)) unique)
    (fun w => (held w.1,advice w.1)) (fun k => predict k.1 k.2) (fun w i => predict (held w.1) (advice w.1) i == w.1 i) e
    (fun _ _ ok => beq_iff_eq.mp ok)
    (possibilities.pair ⟨List.finRange N,Nat.le_of_eq List.length_finRange,fun _ _ => List.mem_finRange _⟩ ⟨advs,Nat.le_refl _,fun _ _ => all _⟩)
    fun _ _ _ _ _ _ => rfl
  simpa [everyRead,product,List.flatMap_map,List.countP_flatMap,List.countP_map,Function.comp_def] using this

/-- **Candidates.** A device that names, for each held value and address, at most m candidate
    words: the reads whose encoding is among the candidates number at most
    (n − (e+1))·#memories + (e+1)·N·m^n·(n·q+1)^e. A COUNT over executions (a memory and an address).
    Idealized: the codec's permutation. -/
theorem listed (family : List (Fin n → Fin q)) (unique : family.Nodup)
    (held : (Fin n → Fin q) → Fin N) (cand : Fin N → Fin n → List (Fin q)) (m : Nat)
    (short : ∀ k i, (cand k i).length ≤ m) (e : Nat) :
    (everyRead family).countP (fun t => (cand (held t.1) t.2).contains (t.1 t.2)) ≤
      (n-(e+1)) * family.length + (e+1) * (N * m^n * (n*q+1)^e) := by
  match family, m with
  | [], _ => simp [everyRead,product]
  | _ :: _, 0 =>
    have none : ∀ k i, cand k i = [] := fun k i => List.length_eq_zero_iff.mp (Nat.le_zero.mp (short k i))
    simp [none]
  | E0 :: rest, m+1 =>
    let pick (E : Fin n → Fin q) (i : Fin n) : Fin (m+1) :=
      if h : (cand (held E) i).idxOf (E i) < m+1 then ⟨_,h⟩ else 0
    let predict (k : Fin N) (l : List (Fin (m+1))) (i : Fin n) : Fin q :=
      match l[i.val]? with
      | some a => (cand k i)[a.val]?.getD (E0 i)
      | none => E0 i
    have := (advised (E0 :: rest) unique held (fun E => List.ofFn (pick E)) (seqs (List.finRange (m+1)) n)
      (fun _ => mem_lists _ (by simp)) predict e)
    rw [length_lists] at this
    refine Nat.le_trans (List.countP_mono_left fun t _ ok => ?_) this
    have mem : t.1 t.2 ∈ cand (held t.1) t.2 := by simpa using ok
    have lt := List.idxOf_lt_length_of_mem mem
    have small : (cand (held t.1) t.2).idxOf (t.1 t.2) < m+1 := Nat.lt_of_lt_of_le lt (short _ _)
    simp [predict,pick,small,List.getElem?_eq_getElem lt]

/-- The answers to T adaptive calls, each one of r values: the next call is a function of the answers
    so far. -/
def adaptive {Call : Type} (ask : List (Fin r) → Call) (oracle : Call → Fin r) : Nat → List (Fin r)
  | 0 => []
  | T+1 => adaptive ask oracle T ++ [oracle (ask (adaptive ask oracle T))]

theorem length_adaptive {Call : Type} (ask : List (Fin r) → Call) (oracle : Call → Fin r) (T : Nat) :
    (adaptive ask oracle T).length = T := by
  induction T with
  | zero => rfl
  | succ T ih => simp [adaptive,ih]

/-- **Calls after the address.** The device makes T adaptive calls, each answered by one of r values,
    any function of the call and the whole memory, and answers from its held value and the
    answers. The reads answered with the encoding number at most
    (n − (e+1))·#memories + (e+1)·N·(r^T)^n·(n·q+1)^e: every call is charged log2 r bits for every
    block. A COUNT over executions. Idealized: the codec's permutation. -/
theorem called {Call : Type} (family : List (Fin n → Fin q)) (unique : family.Nodup)
    (held : (Fin n → Fin q) → Fin N) (tells : (Fin n → Fin q) → Call → Fin r)
    (ask : Fin N → Fin n → List (Fin r) → Call) (out : Fin N → Fin n → List (Fin r) → Fin q) (T e : Nat) :
    (everyRead family).countP
        (fun t => out (held t.1) t.2 (adaptive (ask (held t.1) t.2) (tells t.1) T) == t.1 t.2) ≤
      (n-(e+1)) * family.length + (e+1) * (N * (r^T)^n * (n*q+1)^e) := by
  refine Nat.le_trans (List.countP_mono_left fun t _ ok => ?_)
    (listed family unique held (fun k i => (seqs (List.finRange r) T).map (out k i)) (r^T)
      (fun _ _ => by simp [length_lists]) e)
  simp only [List.contains_eq_mem,List.mem_map,decide_eq_true_eq]
  exact ⟨_,mem_lists _ (length_adaptive ..),by simpa using ok⟩

/-- The inverse fixed outside the count: the block's data on its encoding, ρ elsewhere. A decode call
    then tells one bit, whether the word is the encoding (`called` with r = 2). -/
def offEncoding (d : Fin n → Fin q) (ρ : Fin n → Fin q → Fin q) (E : Fin n → Fin q) (c : Fin n × Fin q) : Fin q :=
  if c.2 = E c.1 then d c.1 else ρ c.1 c.2

/-- The true inverse: as above, but the hidden word of the key goes where ρ sends the encoding. -/
def trueInverse (d : Fin n → Fin q) (ρ : Fin n → Fin q → Fin q) (hidden : Fin n → Fin q) (E : Fin n → Fin q)
    (c : Fin n × Fin q) : Fin q :=
  if c.2 = E c.1 then d c.1 else if c.2 = hidden c.1 then ρ c.1 (E c.1) else ρ c.1 c.2

/-- **It is a permutation's inverse**: ρ_j after exchanging E_j and the hidden word, when ρ_j sends the
    hidden word to the block's data; so it is a bijection when ρ_j is, and it sends E_j to the data. -/
theorem trueInverse_eq (d : Fin n → Fin q) (ρ : Fin n → Fin q → Fin q) (hidden E : Fin n → Fin q)
    (at_ : ∀ j, ρ j (hidden j) = d j) (c : Fin n × Fin q) :
    trueInverse d ρ hidden E c =
      ρ c.1 (if c.2 = E c.1 then hidden c.1 else if c.2 = hidden c.1 then E c.1 else c.2) := by
  unfold trueInverse
  split
  · exact (at_ _).symm
  · split <;> rfl

/-- Calls against two oracles that agree on every call of the first get the same answers. -/
theorem adaptive_congr {Call : Type} {r : Nat} (ask : List (Fin r) → Call) (A B : Call → Fin r) : ∀ T : Nat,
    (∀ i, i < T → A (ask (adaptive ask A i)) = B (ask (adaptive ask A i))) → adaptive ask A T = adaptive ask B T
  | 0, _ => rfl
  | T+1, same => by
    have ih := adaptive_congr ask A B T fun i lt => same i (by omega)
    rw [adaptive,adaptive,← ih,same T (by omega)]

/-- The calls against `offEncoding` name a key's hidden word, off the encoding. -/
def finds (d : Fin n → Fin q) (ρ : Fin n → Fin q → Fin q) (hidden E : Fin n → Fin q)
    (ask : List (Fin q) → Fin n × Fin q) (T : Nat) : Bool :=
  (List.range T).any fun i =>
    let c := ask (adaptive ask (offEncoding d ρ E) i)
    decide (c.2 = hidden c.1 ∧ c.2 ≠ E c.1)

/-- **The true inverse answers as `offEncoding` unless the hidden word is called.** ONE execution; no
    assumption. -/
theorem same_unless_found (d : Fin n → Fin q) (ρ : Fin n → Fin q → Fin q) (hidden E : Fin n → Fin q)
    (ask : List (Fin q) → Fin n × Fin q) (T : Nat) (no : finds d ρ hidden E ask T = false) :
    adaptive ask (trueInverse d ρ hidden E) T = adaptive ask (offEncoding d ρ E) T := by
  refine (adaptive_congr ask _ _ T fun i lt => ?_).symm
  have := List.any_eq_false.mp no i (List.mem_range.mpr lt)
  simp only [decide_eq_true_eq,not_and,Decidable.not_not] at this
  generalize ask (adaptive ask (offEncoding d ρ E) i) = c at this
  show offEncoding d ρ E c = trueInverse d ρ hidden E c
  unfold offEncoding trueInverse
  by_cases at_ : c.2 = E c.1
  · simp [at_]
  · have : ¬ c.2 = hidden c.1 := fun h => at_ (this h)
    simp [at_,this]

/-- The answers of `offEncoding`, rebuilt from the bits "the word is the encoding". -/
def values (d : Fin n → Fin q) (ρ : Fin n → Fin q → Fin q) (ask : List (Fin q) → Fin n × Fin q)
    (bits : List (Fin 2)) : List (Fin q) :=
  bits.foldl (fun got bit => got ++ [if bit = 1 then d (ask got).1 else ρ (ask got).1 (ask got).2]) []

theorem values_adaptive (d : Fin n → Fin q) (ρ : Fin n → Fin q → Fin q) (E : Fin n → Fin q)
    (ask : List (Fin q) → Fin n × Fin q) : ∀ T : Nat,
    values d ρ ask (adaptive (fun bits => ask (values d ρ ask bits)) (fun c => if c.2 = E c.1 then 1 else 0) T) =
      adaptive ask (offEncoding d ρ E) T
  | 0 => rfl
  | T+1 => by
    have ih := values_adaptive d ρ E ask T
    rw [adaptive,adaptive,values,List.foldl_append,← values,ih]
    simp only [List.foldl_cons,List.foldl_nil,offEncoding]
    split <;> simp

/-- **Decodes against the true inverse.** A COUNT over executions: a read (a memory of the family and
    an address) and the rest ρ of the keys' inverse permutations, out of any list. The device holds
    `held E`, makes t decode calls answered by the true inverse, and answers the read. The reads
    answered with the encoding number at most `called`'s count at r = 2 for every ρ, and the executions
    on which a call names the hidden word (`finds`, bounded by `Search`). The device is a function of
    the answers alone, not of ρ. Idealized: the codec's permutation, its inverse at key j being ρ_j
    after exchanging E_j and the hidden word. -/
theorem decoded_true (family : List (Fin n → Fin q)) (unique : family.Nodup) (held : (Fin n → Fin q) → Fin N)
    (ask : Fin N → Fin n → List (Fin q) → Fin n × Fin q) (out : Fin N → Fin n → List (Fin q) → Fin q)
    (d : Fin n → Fin q) (rests : List (Fin n → Fin q → Fin q))
    (hidden : (Fin n → Fin q → Fin q) → Fin n → Fin q) (t e : Nat) :
    (product (everyRead family) rests).countP (fun x => out (held x.1.1) x.1.2
        (adaptive (ask (held x.1.1) x.1.2) (trueInverse d x.2 (hidden x.2) x.1.1) t) == x.1.1 x.1.2) ≤
      rests.length * ((n-(e+1)) * family.length + (e+1) * (N * (2^t)^n * (n*q+1)^e)) +
      (product (everyRead family) rests).countP (fun x =>
        finds d x.2 (hidden x.2) x.1.1 (ask (held x.1.1) x.1.2) t) := by
  refine Nat.le_trans (List.countP_mono_left (p := _) (q := fun x =>
    (out (held x.1.1) x.1.2 (adaptive (ask (held x.1.1) x.1.2) (offEncoding d x.2 x.1.1) t) == x.1.1 x.1.2) ||
      finds d x.2 (hidden x.2) x.1.1 (ask (held x.1.1) x.1.2) t) fun x _ ok => ?_)
    (Nat.le_trans (count_or _ _ _) (Nat.add_le_add_right ?_ _))
  · cases no : finds d x.2 (hidden x.2) x.1.1 (ask (held x.1.1) x.1.2) t
    · rw [same_unless_found d x.2 (hidden x.2) x.1.1 _ t no] at ok
      simp [ok]
    · simp
  · refine Nat.le_trans (Nat.le_of_eq (Nat.mul_one _).symm) (share_cols _ _ _ (D := 1) _ fun ρ _ => ?_)
    rw [Nat.mul_one]
    have := called family unique held (fun E c => if c.2 = E c.1 then 1 else 0) (fun k i bits => ask k i (values d ρ (ask k i) bits))
      (fun k i bits => out k i (values d ρ (ask k i) bits)) t e
    simpa only [values_adaptive] using this

/-- **Open: the search.** A device that makes t decode calls names a key's hidden word on at most
    `found` of the executions. For `rests` every sequence of n permutations of the q words, each once,
    and `hidden ρ j` the word that ρ_j sends to d j, the bound to prove is
    found · (q − t) ≤ t · (#reads · #rests): each call names the hidden word of its key with probability
    at most 1/(q − t), since the answers so far are values of ρ off it. By kind: an idealized
    primitive's error, the codec's permutation searched adaptively for a preimage, error t/(q − t) a
    read; it is no hypothesis of `headline_unbroken`, which answers a decode away from the pair's word by `away`,
    and `decoded_true` adds it to the count when the true inverse answers instead. Evaluated at q = 4
    (`Toy.perms4`); a proof for every q needs the list of the permutations of Fin q and a count of its
    fibers, which Core does not have. -/
def Search (family : List (Fin n → Fin q)) (held : (Fin n → Fin q) → Fin N)
    (ask : Fin N → Fin n → List (Fin q) → Fin n × Fin q) (d : Fin n → Fin q)
    (rests : List (Fin n → Fin q → Fin q)) (hidden : (Fin n → Fin q → Fin q) → Fin n → Fin q) (t found : Nat) : Prop :=
  (product (everyRead family) rests).countP (fun x =>
    finds d x.2 (hidden x.2) x.1.1 (ask (held x.1.1) x.1.2) t) ≤ found

/-! `Search` at a point, by evaluation: one key, four words, every permutation of them, the data 2, and
    a device whose call is adaptive (the word after the number of answers plus the first answer).
    The bound holds at t = 1, 2, 3, and the search is not zero: on 18 of the 96 executions one call
    names the hidden word, where `away` and the true inverse answer differently. -/
namespace Toy

def perms4 : List (Fin 1 → Fin 4 → Fin 4) := ((seqs (List.finRange 4) 4).filter (·.Nodup)).map fun l _ c => l.getD c.val 0
def d4 : Fin 1 → Fin 4 := fun _ => 2
def hidden4 (ρ : Fin 1 → Fin 4 → Fin 4) (j : Fin 1) : Fin 4 := ((List.finRange 4).find? fun w => ρ j w == d4 j).getD 0
def family4 : List (Fin 1 → Fin 4) := (List.finRange 4).map fun w _ => w
def ask4 (_ : Fin 1) (_ : Fin 1) (got : List (Fin 4)) : Fin 1 × Fin 4 := (0,Fin.ofNat 4 (got.length + (got.headD 0).val))

#guard perms4.length == 24
/-- `Search` at q = 4: t calls name the hidden word on 0, 18, 32 and 44 of the 96 executions at
    t = 0 … 3, each within t/(q − t) of them. -/
theorem search4 (t : Fin 4) :
    Search family4 (fun _ => (0 : Fin 1)) ask4 d4 perms4 hidden4 t.val ([0,18,32,44].getD t.val 0) ∧
      [0,18,32,44].getD t.val 0 * (4 - t.val) ≤ t.val * (4 * 24) := by
  unfold Search; revert t; decide +kernel
#guard (product (everyRead family4) perms4).countP (fun x =>
  finds d4 x.2 (hidden4 x.2) x.1.1 (ask4 0 x.1.2) 1) == 18

end Toy

end Constructions.ForcedReads
