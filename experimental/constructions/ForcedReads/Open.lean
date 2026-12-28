import constructions.ForcedReads.Join
import security.Definitions.Complexity

/-! What is open, with exact statements, and what is proved toward each.

    `Region`: the headline's count for a concrete codec and H, where work is gates and not calls.
    `Search`: decode calls against the true inverse of a key's permutation, where the headline answers
    a decode away from the pair's word by a function fixed outside the count; the reduction to it is
    proved (`decoded_true`). `YoungDecodes`: a decode of a block not yet credited. `OtherSeeds`: H at the
    seed of another pass's read. The other open items are prose in the entry. -/
set_option autoImplicit false
namespace Verity.ForcedReads
open Verity.Security Verity.Accounting Verity.PoUS

/-! A concrete codec and H. -/

/-- One read after the keys are drawn: every block's key, the read's seed, the block read. -/
abbrev ReadRun (n : Nat) := (Fin n → Nat) × Nat × Fin n

def bitsOf (width x : Nat) : Fin width → Bool := fun i => x.testBit i

/-- **Open: the region for a concrete codec and H.** For every choice of the blocks' data, every
    `space` bits held as a function of the keys, and every circuit of at most `work` gates over the
    gates `eval` that reads the held bits, the seed and the index: the reads it answers, out of
    `runs`, number at most the fraction `bound space work` (numerator first) of them. A COUNT over
    executions when `runs` lists keys, seeds and indices uniformly. A `Prop` still to be proved: a
    bound below one at work below an encode's is a lower bound on circuits for an explicit function.
    `headline` is this claim with the codec's permutation and H idealized, where work is counted in
    calls: Core's gates output one bit and include no such gate. Time is not in either. -/
def Region {Op : Nat → Type} (eval : ∀ {n}, Op n → (Fin n → Bool) → Bool) (S : Scheme) (n width : Nat)
    (runs : List (ReadRun n)) (bound : Nat → Nat → Nat × Nat) : Prop :=
  ∀ (space work : Nat) (data : Fin n → Nat) (held : (Fin n → Nat) → Fin space → Bool)
    (E : ReadRun n → Prop),
    fits eval E (Complexity.joint (fun r => held r.1)
        (fun r => Sum.elim (bitsOf width r.2.1) (bitsOf width r.2.2.val)))
      (fun r => bitsOf width (S.hash r.2.1 (S.codec.encode (r.1 r.2.2) (data r.2.2)))) work →
    hits runs E * (bound space work).2 ≤ (bound space work).1 * runs.length

/-! Decode calls: one read, the device answering with the encoding. -/

variable {n q N r : Nat}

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
  | [], _ => simp [everyRead]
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
    have := (advised (E0 :: rest) unique held (fun E => List.ofFn (pick E)) (lists (m+1) n)
      (fun _ => mem_lists _ (by simp)) predict e).2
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
    (listed family unique held (fun k i => (lists r T).map (out k i)) (r^T)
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
    ((everyRead family).flatMap fun u => rests.map (Prod.mk u)).countP (fun x => out (held x.1.1) x.1.2
        (adaptive (ask (held x.1.1) x.1.2) (trueInverse d x.2 (hidden x.2) x.1.1) t) == x.1.1 x.1.2) ≤
      rests.length * ((n-(e+1)) * family.length + (e+1) * (N * (2^t)^n * (n*q+1)^e)) +
      ((everyRead family).flatMap fun u => rests.map (Prod.mk u)).countP (fun x =>
        finds d x.2 (hidden x.2) x.1.1 (ask (held x.1.1) x.1.2) t) := by
  refine Nat.le_trans (List.countP_mono_left (p := _) (q := fun x =>
    (out (held x.1.1) x.1.2 (adaptive (ask (held x.1.1) x.1.2) (offEncoding d x.2 x.1.1) t) == x.1.1 x.1.2) ||
      finds d x.2 (hidden x.2) x.1.1 (ask (held x.1.1) x.1.2) t) fun x _ ok => ?_)
    (Nat.le_trans (count_or _ _ _) (Nat.add_le_add_right ?_ _))
  · cases no : finds d x.2 (hidden x.2) x.1.1 (ask (held x.1.1) x.1.2) t
    · rw [same_unless_found d x.2 (hidden x.2) x.1.1 _ t no] at ok
      simp [ok]
    · simp
  · refine count_cols _ _ _ _ _ fun ρ _ => ?_
    have := called family unique held (fun E c => if c.2 = E c.1 then 1 else 0) (fun k i bits => ask k i (values d ρ (ask k i) bits))
      (fun k i bits => out k i (values d ρ (ask k i) bits)) t e
    simpa only [values_adaptive] using this

/-- **Open: the search.** A device that makes t decode calls names a key's hidden word on at most
    `found` of the executions. For `rests` every sequence of n permutations of the q words, each once,
    and `hidden ρ j` the word that ρ_j sends to d j, the bound to prove is
    found · (q − t) ≤ t · (#reads · #rests): each call names the hidden word of its key with probability
    at most 1/(q − t), since the answers so far are values of ρ off it. It needs the list of the
    permutations of Fin q and a count of its fibers, which Core does not have. -/
def Search (family : List (Fin n → Fin q)) (held : (Fin n → Fin q) → Fin N)
    (ask : Fin N → Fin n → List (Fin q) → Fin n × Fin q) (d : Fin n → Fin q)
    (rests : List (Fin n → Fin q → Fin q)) (hidden : (Fin n → Fin q → Fin q) → Fin n → Fin q) (t found : Nat) : Prop :=
  ((everyRead family).flatMap fun u => rests.map (Prod.mk u)).countP (fun x =>
    finds d x.2 (hidden x.2) x.1.1 (ask (held x.1.1) x.1.2) t) ≤ found

/-! A decode of a block not yet credited. -/

/-- **Open: a decode of a pair not credited pays for itself.** `digests_need_encodings` asks that what a
    decode returns does not vary over the family at every slot the device can decode (`opn`), so a
    block not yet credited, whose data may hold a word in use, is not among them, and what a device
    learns by decoding one is counted as a load. To prove: the same count when only the credited
    slots' data is fixed, for a family whole on a set `live` that holds the credited slots and `opn`,
    with (R+1)·(#opn+1) in place of R+1. A COUNT over executions.
    Three hypotheses on the data of a slot not credited, without which the count fails: it is a word
    (`bounded`: below q; a decode that returned the whole memory as one number would answer every read
    for one load), whether a decode returns does not vary over the family (`ready`), and what it
    returns does not vary with the words out (`stable`). `Device.decodes` has the last two; the first
    asks the writer for K-bit data.
    Argued, not proved, constants included: a hit on a slot not credited returns log2 q bits that vary
    with the memory and fixes the slot's own word, a word of the whole family. Add to the code of
    `digests_need_encodings`, for each slot of `opn` not credited, the data its first returning hit
    returned: q values a slot hit, y of them; the memories with one code then agree on the d − e
    credited words named and on the y words hit, a share q^-(d−e+y) of a family whole on `live`. So the
    budget is unchanged and the union is over d and y, (R+1)·(#opn+1) values. What is missing in Lean:
    `same_run` for two memories whose data differ, given that the data agree at each slot hit (its
    decode step is the one place the proof reads `data`; the hit there is a hit of the final run),
    and `known` extended by the words of the slots hit, with `known_agrees` and `known_defined`.
    Its caller is `pass`, whose `fixed` would then be asked of the credited pairs alone, and
    `under_rules`, whose `decoded` would then be asked of no pair that is not credited. -/
def YoungDecodes {n q N r D R Z : Nat} {Call : Type} (family : List (Fin n → Fin q)) (credit live : Fin n → Bool)
    (pos : Fin R → Nat) (slot : Fin R → Nat → Fin n) (held : (Fin n → Fin q) → Fin N)
    (tells : (Fin n → Fin q) → Call → Fin r) (kind : Call → Option (Fin n × Fin q))
    (data : (Fin n → Fin q) → List Nat → Fin n → Option Nat) (D0 : Fin n × Fin q → Nat) (opn : List (Fin n))
    (z : Fin R → Fin Z) (H0 : Fin Z × Fin q → Fin D) (ask : Fin N → Had r R Z q D → List (Fin Z) → Step Call Z q)
    (fit : Nat → Bool) (T : Nat → Nat) (t e c : Nat) : Prop :=
  Whole live family → (∀ s, credit s = true → live s = true) → (∀ σ ∈ opn, live σ = true) →
  (∀ M sent σ, σ ∉ opn → data M sent σ = none) →
  (∀ M ∈ family, ∀ M' ∈ family, ∀ sent σ, credit σ = true → data M sent σ = data M' sent σ) →
  (∀ M ∈ family, ∀ sent σ B, credit σ = false → data M sent σ = some B → B < q) →
  (∀ M ∈ family, ∀ M' ∈ family, ∀ sent σ, (data M sent σ).isSome = (data M' sent σ).isSome) →
  (∀ M ∈ family, ∀ sent sent' σ B B', data M sent σ = some B → data M sent' σ = some B' → B = B') →
  0 < r → 0 < D → (∀ d, fit d = true → N * (r^(T d) * ((t+1)^R * (t+1)^opn.length)) * c ≤ q^(d-e)) →
  (family.flatMap fun M => (tables R D).map (Prod.mk M)).countP (fun x =>
      fit (pairsNamed pos slot credit (endState pos slot held tells (fun M => decAt kind (data M) D0 M) z H0 ask t x)) &&
      decide ((endState pos slot held tells (fun M => decAt kind (data M) D0 M) z H0 ask t x).answers.length ≤
        T (pairsNamed pos slot credit (endState pos slot held tells (fun M => decAt kind (data M) D0 M) z H0 ask t x))) &&
      high e (digestRight pos slot held tells (fun M => decAt kind (data M) D0 M) z H0 ask t x)) * (D * c) ≤
    ((R+1) * (opn.length+1) * D + R * c) * (family.length * D^R)

/-! H at the seed of another pass's read. -/

/-- **Open: every pass's device is answered by the run's H.** ONE execution: every answer every pass's
    device got from H is the value of `hashRun`, the one function the verifier checks the run with.
    Proved for the answers at a seed of no other pass's read, off the pass's own `clash` and `early`
    (`answers_are_hashRun`). At the seed of another pass's read the count's device is answered by H0,
    fixed outside the count, where `hashRun` is that read's digest at the word of that read's slot.
    An earlier read's seed: the device has the seed and the digest (they are among what came before
    the pass), so the run's H there tells it one thing more than H0, whether its word is that read's
    encoding: a test of a guessed K-bit word against a digest it carried. In the count that bit is a
    load: a load is any function of the whole memory, so a device that makes one load for each such
    call, and reads the bit, takes the steps of a device answered by the run's H. So `headline`
    covers a device that queries H at earlier seeds when each such query is counted among its loads,
    b bits a query; argued, by that substitution of steps, not a theorem (it needs the device run
    against a second oracle). A later read's seed: not yet drawn; the calls of earlier passes are at
    most 2^a a pass, so a later seed is one of them on a share at most R·P·2^a/Z a pass, by
    `reused_rare` for the seeds called (to count: add that event to `runShort`; the set of seeds
    called before a pass is a function of the memory and of the passes before it). Caller: `headline`. -/
def OtherSeeds {N n R Z Q D k Load space b : Nat} (M : Fin (N*n) → Fin Q) (H0 : Fin Z × Fin Q → Fin D)
    (passes : List (List Event)) (sts : List (Stage N n R Z Q D k Load space b)) (slots : 0 < N*n) : Prop :=
  ∀ (p : Nat) (st : Stage N n R Z Q D k Load space b), sts[p]? = some st →
    ∀ e ∈ (st.dev.ends st.z H0 (upTo passes p) slots (M,st.v)).hashed,
      e.2 = hashRun M H0 passes sts slots e.1.2

/-! The writer across passes. -/

/-- **Open: the count's decode is the run's codec.** ONE execution: in every pass, what a decode call
    made when the device has put out some of its words returns at a pair's word (`Device.decodes`: the
    data the pass's writer or device has for the write the pair's key is a key of) is the data the
    run's codec carries to that word (`schemeRun`: the data of the device of the pass that made the
    write). `headline` is proved without it: where it fails, the count's decode call is not the inverse
    of the codec the verifier checks with. To prove: it holds when, for each key number u that a write
    drew before pass p, pass p's writer gives `prior M u = some (dataRun u, saltRun u)`. That needs
    `origin (upTo passes p) u = origin passes.flatten u` for each key u drawn by the end of pass p (by
    `origins_append` and `track_writes`), that `passOf` is the pass of a key, and, for a write of the
    pass itself, that its data is out once a key of it is drawn (`keysBy` against `writeAt`). A writer
    may be any function, so this restricts no device: it says which writer a run's pass has. Its
    caller is `headline`, in its `fixed`. -/
def WritersAgree {N n R Z Q D k Load space b : Nat} (M : Fin (N*n) → Fin Q) (H0 : Fin Z × Fin Q → Fin D)
    (passes : List (List Event)) (sts : List (Stage N n R Z Q D k Load space b)) (slots : 0 < N*n) : Prop :=
  ∀ (p : Nat) (st : Stage N n R Z Q D k Load space b), sts[p]? = some st →
    ∀ (sent : List Nat) (σ : Fin (N*n)) (B : Nat), sent <+: (st.dev.ends st.z H0 (upTo passes p) slots (M,st.v)).sent →
      st.dev.decodes (upTo passes p) M sent σ = some B →
      B = dataRun M H0 passes sts slots (origin passes.flatten (σ.val % n))

end Verity.ForcedReads
