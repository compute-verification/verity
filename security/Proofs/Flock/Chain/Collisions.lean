import Proofs.Flock.Soundness.StrictCR
import Proofs.Flock.Chain.Knowledge
import verity.protocols.Encoding
import security.Definitions.Protocols.Circuit

/-!
# The prover's error terms as collision finders

The error of `knowledge_sound` depends on the prover `σ` through three quantities: `adv₀` (two runs open a
level-0 position differently), `advR` at each rep and level (the same at that cap) and `Pr[SelfClash]` (one
run opens a position twice differently). Each is at most the probability that a finder built from `σ`
outputs a collision of the Merkle hash `H`. The finders are the deployed ones (`StrictCR.adv₀Finder`,
`advRFinder`, `selfFinder`): games played by a fixed strategy whose output is a pair of byte strings.

* `found H Fd`: the probability that the finder `Fd` outputs a collision of `H`.
* `adv₀_le_found`, `advR_le_found`, `selfClash_le_found`: the three reductions. None assumes that `H` has
  no collisions.
* `knowledgeError_le_found`: the error of `knowledge_sound` with every prover term replaced by its finder's.
* `hashCommitment` and `collision`: a collision of `H` as a `Security.Collision`, the form Core's statements
  about commitments take. The two byte strings are framed to one length (`frame`), since a `Collision`'s
  two values have one size.
-/

set_option autoImplicit false

namespace FlockChain

open FlockSoundness FlockSoundness.Model FlockSoundness.Accounting FlockSoundness.StrictCR Verity Verity.Game

variable {F K : Type} [Field F] [Fintype F] [DecidableEq F] [Field K] [Fintype K] [DecidableEq K]
variable {D : Type}

/-- **The probability that a finder outputs a collision of `H`.** -/
noncomputable def found (H : List UInt8 → D) (Fd : Finder Pair) : ℝ := Fd.ev (ind (IsColl H))

omit [Fintype K] in
/-- **`adv₀` is at most its finder's collision probability.** -/
theorem adv₀_le_found (A : Arith F K) (H : List UInt8 → D) (E : Merkle.Enc (List F) D) (S : Statement)
    (sch : Schedule) (hm : 13 ≤ S.m) (ptLocal mPts : ℕ) (σ : Strategy (tableC A H E S sch hm ptLocal mPts)) :
    adv₀ A H E S sch hm ptLocal mPts σ ≤ found H (adv₀Finder A H E S sch hm ptLocal mPts σ) :=
  expect₂_conflict_le H (tableCmp A H E S sch hm ptLocal mPts σ.1) σ.2 (op₀ H E sch σ.1) (op₀Pair H E sch σ.1)
    fun _ _ h => op₀_conflict_collision h

/-- **`advR` is at most its finder's collision probability**, at every rep and level. -/
theorem advR_le_found [Inhabited D] (A : Arith F K) (H : List UInt8 → D) (E : Merkle.Enc (List F) D)
    (S : Statement) (m k0 : ℕ) (l₀ l₁ : Level) (rest : List Level) (ext : ℕ) (hk0 : l₀.lanes = k0)
    (hm : 13 ≤ S.m) (ptLocal mPts : ℕ) (r ℓ : ℕ)
    (σ : Strategy (tableC A H E S ⟨m, k0, l₀ :: l₁ :: rest, ext⟩ hm ptLocal mPts)) :
    advR A H E S m k0 l₀ l₁ rest ext hk0 hm ptLocal mPts r ℓ σ ≤
      found H (advRFinder A H E S m k0 l₀ l₁ rest ext hk0 hm ptLocal mPts r ℓ σ) :=
  forkE_conflict_le H (plurC H E ⟨m, k0, l₀ :: l₁ :: rest, ext⟩) (slotOf r ℓ)
    (opR H E ⟨m, k0, l₀ :: l₁ :: rest, ext⟩ r ℓ) (opRPair H E ⟨m, k0, l₀ :: l₁ :: rest, ext⟩ r ℓ)
    (fun _ _ _ h => opR_conflict_collision h)
    (lockTable A H E S m k0 l₀ l₁ rest ext hk0 hm ptLocal mPts
      (C0star A H E S ⟨m, k0, l₀ :: l₁ :: rest, ext⟩ hm ptLocal mPts σ.1 σ.2) σ.1) σ.2

omit [Fintype K] in
/-- **`Pr[SelfClash]` is at most its finder's collision probability.** -/
theorem selfClash_le_found (A : Arith F K) (H : List UInt8 → D) (E : Merkle.Enc (List F) D) (S : Statement)
    (sch : Schedule) (hm : 13 ≤ S.m) (ptLocal mPts : ℕ) (σ : Strategy (tableC A H E S sch hm ptLocal mPts)) :
    expect (ind (SelfClash H E sch)) (tableC A H E S sch hm ptLocal mPts) σ ≤
      found H (selfFinder A H E S sch hm ptLocal mPts σ) :=
  expect_one_le H _ σ (SelfClash H E sch) (selfCands H E sch) (fun _ h => h.cand)
    fun _ _ hc h => selfCands_spec hc h

/-- **The error of `knowledge_sound` over the finders**: the oracle term, a rewinding term for each rep and
level at `advR`'s finder, the self-clash finder, `K` times `adv₀`'s finder, and the list term. -/
theorem knowledgeError_le_found [Inhabited D] (A : Arith F K) (H : List UInt8 → D) (E : Merkle.Enc (List F) D)
    (S : Statement) (m k0 : ℕ) (l₀ l₁ : Level) (rest : List Level) (ext : ℕ) (hk0 : l₀.lanes = k0)
    (hm : 13 ≤ S.m) (ptLocal mPts : ℕ)
    (σ : Strategy (tableC A H E S ⟨m, k0, l₀ :: l₁ :: rest, ext⟩ hm ptLocal mPts)) (Kr : ℕ) :
    epsCminus A H E S m k0 l₀ l₁ rest ext hk0 hm ptLocal mPts σ +
        (Kr * adv₀ A H E S ⟨m, k0, l₀ :: l₁ :: rest, ext⟩ hm ptLocal mPts σ + 2 ^ l₀.logLen / (Real.exp 1 * Kr)) ≤
      tableError ⟨m, k0, l₀ :: l₁ :: rest, ext⟩ (S.shape mPts) +
          ∑ r ∈ Finset.range 2, ∑ ℓ ∈ Finset.Icc 1 (l₀ :: l₁ :: rest).length,
            Real.sqrt (2 ^ (lvOf ⟨m, k0, l₀ :: l₁ :: rest, ext⟩ ℓ).logLen *
              (lvOf ⟨m, k0, l₀ :: l₁ :: rest, ext⟩ ℓ).queries *
              found H (advRFinder A H E S m k0 l₀ l₁ rest ext hk0 hm ptLocal mPts r ℓ σ)) +
          found H (selfFinder A H E S ⟨m, k0, l₀ :: l₁ :: rest, ext⟩ hm ptLocal mPts σ) +
        (Kr * found H (adv₀Finder A H E S ⟨m, k0, l₀ :: l₁ :: rest, ext⟩ hm ptLocal mPts σ) +
          2 ^ l₀.logLen / (Real.exp 1 * Kr)) := by
  unfold epsCminus
  refine add_le_add (add_le_add (add_le_add le_rfl ?_) (selfClash_le_found A H E S _ hm ptLocal mPts σ))
    (add_le_add (mul_le_mul_of_nonneg_left (adv₀_le_found A H E S _ hm ptLocal mPts σ) (Nat.cast_nonneg _)) le_rfl)
  exact Finset.sum_le_sum fun r _ => Finset.sum_le_sum fun ℓ _ => Real.sqrt_le_sqrt
    (mul_le_mul_of_nonneg_left (advR_le_found A H E S m k0 l₀ l₁ rest ext hk0 hm ptLocal mPts r ℓ σ) (by positivity))

/-! ## A collision of the hash as a collision of a commitment -/

/-- A byte string closed by a one and `k` zeros, so strings of different lengths frame to one length. -/
def frame (k : ℕ) (x : List UInt8) : List UInt8 := x ++ 1 :: List.replicate k 0

/-- The byte string a frame holds: the bytes before its last nonzero byte. -/
def unframe (l : List UInt8) : List UInt8 := ((l.reverse.dropWhile (· == 0)).drop 1).reverse

theorem unframe_frame (k : ℕ) (x : List UInt8) : unframe (frame k x) = x := by
  have h : ∀ k : ℕ, (List.replicate k (0 : UInt8) ++ 1 :: x.reverse).dropWhile (· == 0) = 1 :: x.reverse := by
    intro k
    induction k with
    | zero => simp
    | succ k ih => simp [List.replicate_succ, ih]
  simp [unframe, frame, h]

theorem frame_length (k : ℕ) (x : List UInt8) : (frame k x).length = x.length + 1 + k := by
  simp [frame]; omega

/-- **The hash as a commitment** to the byte string its bits frame, with no randomness; `digest` writes a
digest as bits. -/
def hashCommitment {width : ℕ} (H : List UInt8 → D) (digest : D → Bits width) : Security.Commitment Unit width :=
  fun _ {_} v _ => digest (H (unframe (bytesOfBits v).data.toList))

/-- A list of `n` bytes as `8 n` bits. -/
def bitsOfList (n : ℕ) (l : List UInt8) (h : l.length = n) : Bits (8 * n) :=
  fun i => bitsOfBytes ⟨l.toArray⟩ (i.cast (by subst h; simp [ByteArray.size]))

theorem bytesOfBits_cast {n m : ℕ} (h : m = n) (v : Bits n) :
    bytesOfBits (fun i : Fin m => v (i.cast h)) = bytesOfBits v := by
  subst h
  rfl

theorem bytesOfBits_bitsOfList (n : ℕ) (l : List UInt8) (h : l.length = n) :
    (bytesOfBits (bitsOfList n l h)).data.toList = l := by
  have e := bytesOfBits_cast (m := 8 * n) (by subst h; simp [ByteArray.size]) (bitsOfBytes ⟨l.toArray⟩)
  exact (congrArg (·.data.toList) e).trans (by rw [bytesOfBits_bitsOfBytes])

/-- **A collision of `H` as a collision of the commitment**: the two byte strings framed to one length. -/
def collision {width : ℕ} (H : List UInt8 → D) (digest : D → Bits width) (x y : List UInt8) (hne : x ≠ y)
    (hH : H x = H y) : Security.Collision (hashCommitment H digest) where
  slot := 0
  size := 8 * (max x.length y.length + 1)
  left := bitsOfList _ (frame (max x.length y.length - x.length) x) (by rw [frame_length]; omega)
  right := bitsOfList _ (frame (max x.length y.length - y.length) y) (by rw [frame_length]; omega)
  blindLeft := ()
  blindRight := ()
  differ := fun h => hne (by
    have := congrArg (fun v => unframe (bytesOfBits v).data.toList) h
    simpa [bytesOfBits_bitsOfList, unframe_frame] using this)
  same := by
    show digest (H (unframe _)) = digest (H (unframe _))
    rw [bytesOfBits_bitsOfList, bytesOfBits_bitsOfList, unframe_frame, unframe_frame, hH]

end FlockChain
