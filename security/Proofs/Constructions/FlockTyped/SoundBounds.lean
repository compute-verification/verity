module

public import Proofs.Constructions.FlockTyped.SoundSkeleton
public import Proofs.Constructions.FlockTyped.Plurality
public import constructions.Common.Break

/-! The three event counts of Flock's knowledge soundness bounded apart (Merkle binding, extraction, the unbound
words) and the numbers, as named Props; and the headline in shares from them and from `knowledge_sound`
(`knowledge_sound_bounded`). -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Verity.Security Common

variable {E : Type} [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [Inv E] [Extension E]
  (lagrange : E → Fin 64 → E) (skip : SkipDomain E) (pinned : Fin 7 → E) (packing : Packing E)
  (ω : Nat → E) {Digest : Type} (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest)
  (saltBits : Nat) (low : E → Nat)

/-- Every session's coins: the fresh run's draws without the seed. -/
def sessions {S : Constraints} (points : List (LinkPoints E S)) (coins : List (RepetitionCoins E S)) :
    List (SessionCoins E S) :=
  (Transfer.pairs points (Transfer.pairs coins coins)).map fun (p, r₁, r₂) => ⟨p, r₁, r₂⟩

/-- **An entry's opening relation**, Core's `opens` form: the cap, the level and the position commit, the row is the
    value, and the salt and the path open it as the check's `opens` does. An entry opens exactly when its row opens
    its cap, level and position by its salt and path (`entry_opens`). -/
def entryOpens [DecidableEq Digest] (x : List Digest × Level × Nat) (row : List Word) (p : List Bool × List Digest) :
    Prop :=
  opens node leaf saltBits x.1 x.2.1.cap x.2.1.d (2 ^ x.2.1.lanes) x.2.2 row p.1 p.2 = true

instance instDecidableEntryOpens [DecidableEq Digest] (x : List Digest × Level × Nat) (row : List Word)
    (p : List Bool × List Digest) : Decidable (entryOpens node leaf saltBits x row p) :=
  inferInstanceAs (Decidable (_ = true))

theorem entry_opens [DecidableEq Digest] (e : Entry Digest) :
    entryOpens node leaf saltBits (e.cap, e.lv, e.pos) e.row (e.salt, e.path) ↔ e.opens node leaf saltBits = true :=
  Iff.rfl

deriving instance DecidableEq for Level

/-- **The break of two transcripts**, at level 0 (above it when `above`): the first pair of their entries, one of
    each, at one cap, level and position, whose rows differ and both open, as a collision of `entryOpens`; none
    where no pair is. A finder on the pair of runs: the break is the runs' own colliding entries. -/
def collide [DecidableEq Digest] (S : Constraints) (above : Bool) (t t' : RunTranscript (E := E) (Digest := Digest) S) :
    Option (Collision (entryOpens node leaf saltBits)) :=
  (sessionEntries low S t).findSome? fun e =>
    (sessionEntries low S t').findSome? fun e' =>
      if decide (e.level ≠ 0) = above ∧ e.level = e'.level ∧ e.cap = e'.cap ∧ e.lv = e'.lv ∧ e.pos = e'.pos then
        Collision.between (entryOpens node leaf saltBits) (e.cap, e.lv, e.pos) e.row (e.salt, e.path) e'.row
          (e'.salt, e'.path)
      else none

/-- **Merkle binding**, a reduction: a collision of an entry's opening is a collision of the leaf hash or of the
    node hash. So `entryOpens` is binding (Core's `Binding`, refuted by any collision, `Collision.not_binding`) on
    every run where neither hash collides. Proved (`merkle_binding`). -/
def MerkleBinding [DecidableEq Digest] : Prop :=
  Nonempty (Collision (entryOpens node leaf saltBits) →
    HashCollision (fun x : List Word × List Bool => leaf x.1 x.2) ⊕ HashCollision (fun x : Digest × Digest => node x.1 x.2))

/-- **Broken, in pairs**, a count: on a prover whose root is one on every coins it answers (`rooted`: no
    assumption for the conversation's run, by its order law; a hypothesis on an abstract `run`), with seeds every
    `reruns` sessions' coins, the broken draws are at most `reruns` times the other reruns' draws times the pairs of
    sessions whose runs break at level 0 (`collide`: a filled row is some rerun's verifying entry, and the fresh run's
    verifying entry differs from it under the same cap). With `MerkleBinding`, each such pair's break is a collision
    of the leaf or the node hash. Proved (`broken_pairs`). -/
def BrokenPairs [DecidableEq Digest] (S : Constraints) {Prover : Type} (run : Prover → Run (E := E) (Digest := Digest) S)
    (points : List (LinkPoints E S)) (coins : List (RepetitionCoins E S)) (reruns : Nat) : Prop :=
  ∀ P : Prover, (∀ c c' m m', run P c = some m → run P c' = some m' → m.root = m'.root) →
    hits (seededDraws points coins (seqs (sessions points coins) reruns))
        (fun d => Broken node leaf saltBits low S (d.2.map fun c => (c, run P c))
          (d.1, run P d.1)) ≤
      reruns * (sessions points coins).length ^ (reruns - 1) *
        hits (Transfer.pairs (sessions points coins) (sessions points coins))
          (fun w => (collide node leaf saltBits low S false (w.1, run P w.1)
            (w.2, run P w.2)).isSome)

/-- **Extraction**: with seeds every `reruns` sessions' coins, the lost draws are at most a share 2^d₀/(e·reruns),
    d₀ level 0's positions' bits: at each position, a fresh run opens it and none of `reruns` independent reruns does
    on at most a share 1/(e·reruns). Independent of the phases. Proved for any prover (`extraction`). -/
def Extraction [DecidableEq Digest] (S : Constraints) {Prover : Type} (run : Prover → Run (E := E) (Digest := Digest) S)
    (points : List (LinkPoints E S)) (coins : List (RepetitionCoins E S)) (reruns : Nat) : Prop :=
  ∀ P : Prover,
    (hits (seededDraws points coins (seqs (sessions points coins) reruns))
        (fun d => Lost node leaf saltBits low S (d.2.map fun c => (c, run P c)) (d.1, run P d.1)) : ℝ) ≤
      (2 : ℝ) ^ ((schedule S.m).getD 0 noLevel).d / (Real.exp 1 * reruns) *
        (seededDraws points coins (seqs (sessions points coins) reruns)).length

/-- **The unbound bound** of a run on `runs`: over each repetition w and level l above 0, the root of the prefixes'
    number (the classes of `before w l` among `runs`), times 2^d_l, times level l's queries, times the ordered pairs of
    runs on one prefix that collide above level 0 (`collide`). -/
noncomputable def unboundBound [DecidableEq Digest] (S : Constraints) {X : Type} [DecidableEq X]
    (run : Run (E := E) (Digest := Digest) S) (before : Fin 2 → Nat → SessionCoins E S → X)
    (runs : List (SessionCoins E S)) : ℝ :=
  ((Transfer.pairs (List.finRange 2) (List.range' 1 ((schedule S.m).length - 1))).map fun p =>
    Real.sqrt ((classes (before p.1 p.2) runs).length * 2 ^ ((schedule S.m).getD p.2 noLevel).d *
      ((schedule S.m).getD p.2 noLevel).queries * hits (Transfer.pairs runs runs) fun r =>
        before p.1 p.2 r.1 = before p.1 p.2 r.2 ∧
          (collide node leaf saltBits low S true (r.1, run r.1) (r.2, run r.2)).isSome :
        ℝ)).sum

/-- **Unbound**, a count at the words `words P`, each a function of the coins `before w l`: the unbound draws are at
    most the seeds' number times `unboundBound` of P's run on the sessions. A hypothesis at any words; proved at the
    plurality words for any prover's run of the conversation on coins of the schedule's lengths
    (`conversation_unbound_share`). -/
def UnboundShare [DecidableEq Digest] (S : Constraints) {Prover X : Type} [DecidableEq X]
    (run : Prover → Run (E := E) (Digest := Digest) S) (before : Fin 2 → Nat → SessionCoins E S → X)
    (points : List (LinkPoints E S)) (coins : List (RepetitionCoins E S)) (seeds : List (List (SessionCoins E S)))
    (words : Prover → Fin 2 → Nat → X → Nat → List Word) : Prop :=
  ∀ P : Prover,
    (hits (seededDraws points coins seeds)
        (fun d => Unbound node leaf saltBits low S
          (fun w l => words P w l (before w l d.1)) (d.1, run P d.1)) : ℝ) ≤
      seeds.length * unboundBound node leaf saltBits low S (run P) before
        (sessions points coins)

/-- **Numbers**, still to be proved: the count bound is at most 2^-200 of the draws, at the schedule's m. -/
def Numbers (e : Errors) (L R K list : Nat) : Prop :=
  (e.bound L R K list : ℝ) ≤ (2 : ℝ) ^ (-200 : ℤ) * (L * R ^ 2 * K)

/-- Knowledge soundness holds at any weaker error. -/
theorem KnowledgeSound.weaken {Statement Witness Verifier Coins Seed RunTranscript Prover : Type}
    {relation : Statement → Witness → Prop} {verifier : Coins → Verifier}
    {run : Prover → Verifier → Statement → RunTranscript} {accepts : Statement → RunTranscript → Prop}
    {efficient : (Statement → Seed → Extractor Coins RunTranscript Witness) → Prop}
    {within within' : Prover → Statement → (Coins × Seed → Prop) → Prop}
    (h : KnowledgeSound relation verifier run accepts efficient within)
    (weaker : ∀ P x ev, within P x ev → within' P x ev) :
    KnowledgeSound relation verifier run accepts efficient within' :=
  let ⟨X, cheap, sound⟩ := h
  ⟨X, cheap, fun P x => weaker P x _ (sound P x)⟩

omit [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [Inv E] [Extension E] in
/-- The draws are the sessions, each beside every seed. -/
theorem seededDraws_pairs {S : Constraints} (points : List (LinkPoints E S)) (coins : List (RepetitionCoins E S))
    (seeds : List (List (SessionCoins E S))) :
    seededDraws points coins seeds = Transfer.pairs (sessions points coins) seeds := by
  have pairs_map : ∀ {X Y Z : Type} (f : X → Z) (xs : List X) (ys : List Y),
      (Transfer.pairs xs ys).map (fun w => (f w.1, w.2)) = Transfer.pairs (xs.map f) ys := by
    intro X Y Z f xs ys; induction xs <;> simp_all [Transfer.pairs]
  exact pairs_map (fun x : LinkPoints E S × RepetitionCoins E S × RepetitionCoins E S =>
    (⟨x.1, x.2.1, x.2.2⟩ : SessionCoins E S)) _ seeds

/-- The allowed number of extraction failures. The four terms account for
the IOP, conflicting openings at the root, missed positions and conflicting
openings above the root. Multiplicities in the draw lists matter. -/
def withinBound [DecidableEq Digest] (S : Constraints) {X : Type} [DecidableEq X]
    (before : Fin 2 → Nat → SessionCoins E S → X)
    (points : List (LinkPoints E S)) (coins : List (RepetitionCoins E S)) (reruns : Nat)
    (run : Run (E := E) (Digest := Digest) S) (_ : Unit)
    (event : SessionCoins E S × List (SessionCoins E S) → Prop) : Prop :=
  let draws := seededDraws points coins (seqs (sessions points coins) reruns)
  (hits draws event : ℝ) ≤
  (2 : ℝ) ^ (-200 : ℤ) * (points.length * coins.length ^ 2 * (seqs (sessions points coins) reruns).length) +
  reruns * (sessions points coins).length ^ (reruns - 1) *
    (hits (Transfer.pairs (sessions points coins) (sessions points coins))
      (fun w => (collide node leaf saltBits low S false (w.1, run w.1)
        (w.2, run w.2)).isSome) : ℝ) +
  (2 : ℝ) ^ ((schedule S.m).getD 0 noLevel).d / (Real.exp 1 * reruns) * draws.length +
  (seqs (sessions points coins) reruns).length *
    unboundBound node leaf saltBits low S run before (sessions points coins)

/-- Only the partition of the supported runs matters. In particular we can
index a commitment by the bits actually released to the peer. -/
theorem classes_length_eq {A X Y : Type} [DecidableEq X] [DecidableEq Y]
    {f : A → X} {g : A → Y} (runs : List A)
    (same : ∀ a ∈ runs, ∀ b ∈ runs, f a = f b ↔ g a = g b) :
    (classes f runs).length = (classes g runs).length := by
  unfold classes
  induction runs with
  | nil => rfl
  | cons a xs ih =>
    simp only [List.forall_mem_cons] at same
    have mem : f a ∈ xs.map f ↔ g a ∈ xs.map g := by
      simp only [List.mem_map]
      exact exists_congr fun b => and_congr_right fun hb => (same.2 b hb).1
    specialize ih fun b hb => (same.2 b hb).2
    simp only [List.map_cons,List.dedup_cons,mem]
    split <;> simp only [List.length_cons,ih]

omit [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [Inv E] [Extension E] in
/-- The bound only observes supported replies, events, and which runs
share a challenge history at each non-root commitment. -/
theorem withinBound_onSupport [DecidableEq Digest] (S : Constraints) {X Y : Type}
    [DecidableEq X] [DecidableEq Y] (before : Fin 2 → Nat → SessionCoins E S → X)
    (after : Fin 2 → Nat → SessionCoins E S → Y)
    (points : List (LinkPoints E S)) (coins : List (RepetitionCoins E S)) (reruns : Nat)
    (f g : Run (E := E) (Digest := Digest) S) (x : Unit)
    (bad bad' : SessionCoins E S × List (SessionCoins E S) → Prop)
    (same : ∀ w l, 0 < l → l < (schedule S.m).length →
      ∀ c ∈ sessions points coins, ∀ d ∈ sessions points coins, before w l c = before w l d ↔ after w l c = after w l d)
    (eq : ∀ c ∈ sessions points coins, f c = g c)
    (events : ∀ r : SessionCoins E S × List (SessionCoins E S), r.1 ∈ sessions points coins → (∀ c ∈ r.2, c ∈ sessions points coins) → (bad r ↔ bad' r)) :
    withinBound node leaf saltBits low S before points coins reruns f x bad →
    withinBound node leaf saltBits low S after points coins reruns g x bad' := by
  let runs := sessions points coins
  have counts : hits (seededDraws points coins (seqs runs reruns)) bad =
      hits (seededDraws points coins (seqs runs reruns)) bad' := by
    rw [seededDraws_pairs]
    apply hits_congr
    intro r hr
    obtain ⟨hc,hs⟩ := (mem_pairs (xs := runs) (ys := seqs runs reruns)).mp hr
    exact events r hc ((mem_seqs runs).mp hs).2
  have root : hits (Transfer.pairs runs runs) (fun w =>
      (collide node leaf saltBits low S false (w.1, f w.1) (w.2, f w.2)).isSome) =
      hits (Transfer.pairs runs runs) (fun w =>
      (collide node leaf saltBits low S false (w.1, g w.1) (w.2, g w.2)).isSome) := by
    apply hits_congr
    intro w hw
    obtain ⟨h,k⟩ := (mem_pairs (xs := runs) (ys := runs)).mp hw
    rw [eq _ h,eq _ k]
  have upper : unboundBound node leaf saltBits low S f before runs =
      unboundBound node leaf saltBits low S g after runs := by
    unfold unboundBound
    apply congrArg List.sum
    apply List.map_congr_left
    intro p hp
    have hl := List.mem_range'.mp (mem_pairs.mp hp).2
    have agree := same p.1 p.2 (by omega) (by omega)
    rw [classes_length_eq runs agree]
    apply congrArg Real.sqrt
    apply congrArg (HMul.hMul (_ : ℝ) : ℝ → ℝ)
    apply congrArg (Nat.cast : Nat → ℝ)
    apply hits_congr
    intro w hw
    obtain ⟨h,k⟩ := (mem_pairs (xs := runs) (ys := runs)).mp hw
    rw [eq _ h,eq _ k,agree _ h _ k]
  dsimp only [withinBound]
  rw [counts,root,upper]
  exact id


section headline
variable {Op : Nat → Type} {Blind : Type} {width : Nat} (D : CircuitDescription Op)
  (eval : ∀ {n}, Op n → Bits n → Bool) (commit : Commitment Blind width)
  (constraints : DecidedStatement D commit → Constraints)

/-- **Flock's knowledge soundness in shares**: `knowledge_sound`'s counts with Merkle binding, extraction, the
    unbound words and the numbers: the accepted draws with no extracted opening are at most 2^-200 of L·R²·K, plus
    `reruns` times the colliding level-0 pairs (each a collision by `MerkleBinding`; `rooted`, the run's root one on
    every coins, no assumption for the conversation's run), plus a share 2^d₀/(e·reruns) of the draws, plus the
    seeds' number times `unboundBound`. -/
theorem knowledge_sound_bounded [DecidableEq E] [DecidableEq Digest] (s : DecidedStatement D commit) {Prover X : Type}
    [DecidableEq X]
    (run : Prover → Run (E := E) (Digest := Digest) (constraints s))
    (before : Fin 2 → Nat → SessionCoins E (constraints s) → X)
    (points : List (LinkPoints E (constraints s))) (coins : List (RepetitionCoins E (constraints s))) (reruns list : Nat)
    (efficient : (Unit → List (SessionCoins E (constraints s)) → Extractor (SessionCoins E (constraints s))
      (RunTranscript (E := E) (Digest := Digest) (constraints s)) (Opening D (Blind := Blind))) → Prop)
    (e : Errors)
    (words : Prover → Fin 2 → Nat → X → Nat → List Word)
    (rooted : ∀ P c c' m m', run P c = some m → run P c' = some m' → m.root = m'.root)
    (counts : KnowledgeSoundness D eval commit constraints lagrange skip pinned packing ω node leaf saltBits
      low s run before points coins (seqs (sessions points coins) reruns) efficient e list)
    (broken : BrokenPairs node leaf saltBits low (constraints s) run points coins
      reruns)
    (lost : Extraction node leaf saltBits low (constraints s) run points coins
      reruns)
    (unbound : UnboundShare node leaf saltBits low (constraints s) run before points
      coins (seqs (sessions points coins) reruns) words)
    (numbers : Numbers e points.length coins.length (seqs (sessions points coins) reruns).length list) :
    let S := constraints s
    KnowledgeSound (Statement := Unit) (Prover := Prover) (fun _ a => Relation D eval commit s.toCircuitStatement a) id
      (fun P c _ => ((c, run P c) : RunTranscript (E := E) (Digest := Digest) S))
      (fun _ t => t.2.any fun m => flock (lagrange := lagrange) (skip := skip) (pinned := pinned) (packing := packing)
        (ω := ω) (node := node) (leaf := leaf) (saltBits := saltBits) (low := low) (D := D) (commit := commit)
        (constraints := constraints) s m t.1) efficient
      (fun P => withinBound node leaf saltBits low S before
        points coins reruns (run P)) := by
  dsimp only [withinBound]
  refine KnowledgeSound.weaken counts fun P x ev h => ?_
  have h₁ := (Nat.cast_le (α := ℝ)).mpr (h (words P))
  have b := (Nat.cast_le (α := ℝ)).mpr (broken P (rooted P))
  push_cast at h₁ b
  have l := lost P
  have u := unbound P
  have n := numbers
  unfold Numbers at n
  refine h₁.trans ?_
  have := add_le_add (add_le_add (add_le_add n b) u) l
  refine this.trans (le_of_eq ?_)
  ring

end headline

end Constructions.FlockTyped
