import Proofs.Constructions.FlockTyped.OpeningResidual
import Proofs.Constructions.FlockTyped.OpeningSample

/-! The prover's front and the check's claim side by side, at a field of characteristic 2: a batch joins the front's
weight and the check's claim alike (`join_tracks`), and the lane rounds are halvings, the last splitting when asked
(`rounds_halves`). -/
set_option autoImplicit false
namespace Constructions.FlockTyped
open Finset

variable {F : Type} [Field F] [CharP F 2] [Extension F]

/-- The message is linear in the weight. -/
theorem join_message (f : Front F) (v : ℕ → Wide F) (β : F) :
    (f.join v β).message = f.message.add (({ f with weight := v } : Front F).message.1 * β,
      ({ f with weight := v } : Front F).message.2 * β) := by
  simp only [message_eq, Front.join, Said.add, smul_ofE, Finset.sum_mul]
  rw [Prod.mk.injEq]
  constructor
  · rw [← Finset.sum_add_distrib]; exact sum_congr rfl fun i _ => by ring
  · rw [← Finset.sum_add_distrib]; exact sum_congr rfl fun i _ => by ring

theorem join_inner (f : Front F) (v : ℕ → Wide F) (β : F) :
    (f.join v β).inner = f.inner + ({ f with weight := v } : Front F).inner * β := by
  simp only [inner_eq, Front.join, smul_ofE, Finset.sum_mul, ← Finset.sum_add_distrib]
  exact sum_congr rfl fun i _ => by ring

/-- **A batch tracks the front**: the check's join of a claim whose value is the front's against the weight `more`. -/
theorem join_tracks (f : Front F) (more : ℕ → Wide F) (β : F) (y : Wide F)
    (hy : y = ({ f with weight := more } : Front F).inner) :
    join (A := F) (f.inner, f.message) y ({ f with weight := more } : Front F).message β =
      ((f.join more β).inner, (f.join more β).message) := by
  rw [join, join_message, join_inner, hy]

/-- The fronts the lane rounds pass through, halving. -/
def halveAll (rs : List (Wide F)) (f : Front F) : Front F := rs.foldl (fun f r => f.halve r) f

omit [CharP F 2] in
theorem rounds_halves (rs : List (Wide F)) (f : Front F) :
    (f.rounds false rs).1 = halveAll rs f ∧ (rs ≠ [] → (f.rounds true rs).1 = (halveAll rs f).split) := by
  induction rs generalizing f with
  | nil => exact ⟨rfl, fun h => absurd rfl h⟩
  | cons r rs ih =>
    refine ⟨?_, fun _ => ?_⟩
    · show (Front.rounds false _ rs).1 = _
      simp only [Bool.false_and, Bool.false_eq_true, ↓reduceIte]
      exact (ih _).1
    · show (Front.rounds true _ rs).1 = _
      cases rs with
      | nil => rfl
      | cons r' rs =>
        simp only [Bool.true_and, List.isEmpty_cons, Bool.false_eq_true, ↓reduceIte]
        exact (ih _).2 (by simp)

omit [CharP F 2] in
theorem halveAll_word (rs : List (Wide F)) (f : Front F) : (halveAll rs f).word = foldList rs f.word := by
  induction rs generalizing f with
  | nil => rfl
  | cons r rs ih => exact ih (f.halve r)

omit [CharP F 2] in
theorem halveAll_size (rs : List (Wide F)) (f : Front F) : (halveAll rs f).size = f.size / 2 ^ rs.length := by
  induction rs generalizing f with
  | nil => simp [halveAll]
  | cons r rs ih =>
    show (halveAll rs (f.halve r)).size = _
    rw [ih, Front.halve, List.length_cons, pow_succ', Nat.div_div_eq_div_mul]

variable (ω : ℕ → F) {Digest : Type} [Inhabited Digest] (node : Digest → Digest → Digest)
  (leaf : List Word → List Bool → Digest) (saltBits : ℕ) (low : F → ℕ)
  (pack : Word → F) (unpack : F → Word)

/-- A sample's value as the check reads it: the front's sum against eq at its point. -/
theorem sample_tracks (f : Front F) (z : List F) (hw : f.word = Wide.ofE ∘ f.table) (hs : f.size = 2 ^ z.length) :
    (⟨(sample f.table z).2, Sent.zero F⟩ : Wide F) = ({ f with weight := (sample f.table z).1 } : Front F).inner := by
  have h := (sample_correct (F := F) f.table z).2
  rw [← hs, ← hw] at h
  exact h

omit [CharP F 2] in
theorem split_word (f : Front F) : f.split.word = Wide.ofE ∘ f.split.table := rfl

/-- **A level tracks the front**: on the honest fold of a level whose front is its table, the check's claim is the
    front's after, the front is again its table, of the next level's size, and its queries' paths open to its cap. -/
theorem level_tracks [DecidableEq Digest] (sch : List Level) (l : ℕ) (tape : List Bool) (g : ℕ → F) (f : Front F)
    (rounds : List (Wide F)) (z₁ z₂ : List F) (β₁ β₂ : F) (q : QueryCoins F) (s : Carried F F)
    (hw : f.word = Wide.ofE ∘ g) (hsize : f.size = 2 ^ ((sch.getD l ⟨0, 0, 0, 0⟩).cols + (sch.getD l ⟨0, 0, 0, 0⟩).lanes))
    (hr : rounds.length = (sch.getD l ⟨0, 0, 0, 0⟩).lanes) (hr0 : rounds ≠ [])
    (hz₁ : z₁.length = (sch.getD l ⟨0, 0, 0, 0⟩).cols + 1) (hz₂ : z₂.length = (sch.getD l ⟨0, 0, 0, 0⟩).cols + 1)
    (hcap : (sch.getD l ⟨0, 0, 0, 0⟩).cap ≤ (sch.getD l ⟨0, 0, 0, 0⟩).d)
    (hss : (saltsAt saltBits sch tape l).length = 2 ^ (sch.getD l ⟨0, 0, 0, 0⟩).d)
    (hsalt : ∀ t ∈ saltsAt saltBits sch tape l, t.length = saltBits) (hpack : ∀ e, pack (unpack e) = e)
    (hs : s.claim = (f.inner, f.message)) :
    let lv := sch.getD l ⟨0, 0, 0, 0⟩
    let cm := commit ω node leaf unpack lv g (saltsAt saltBits sch tape l)
    let c : FoldCoins F := ⟨rounds, [(z₁, β₁), (z₂, β₂)], q⟩
    let res := foldLevel ω node leaf low saltBits unpack sch l tape cm.1 f c
    (level pack low l lv res.2.1 c res.2.2 s).1.claim = (res.1.1.inner, res.1.1.message) ∧
      (level pack low l lv res.2.1 c res.2.2 s).2 = positions low lv q.queries ∧
      paths node leaf saltBits lv cm.2 (positions low lv q.queries) res.2.2 = true ∧
      res.1.1.word = Wide.ofE ∘ res.1.1.table ∧ res.1.1.size = 2 ^ (lv.cols + 1) := by
  intro lv cm c res
  have hask := ask_correct ω node leaf saltBits low pack unpack lv g (saltsAt saltBits sch tape l) rounds q hcap hss
    hsalt hr hpack
  have hpaths : paths node leaf saltBits lv cm.2 (positions low lv q.queries) (ask ω low lv cm.1 q).2 = true := hask.1
  have henf : (enforced pack rounds q.alpha (ask ω low lv cm.1 q).2.rows).lift (A := F) =
      (⟨2 ^ (lv.cols + 1), Wide.ofE ∘ splitOf (foldLow lv.lanes (fun i => rounds.getD i.val 0) (Wide.ofE ∘ g)),
        (ask ω low lv cm.1 q).1⟩ : Front F).inner := hask.2.2
  have hdiv : 2 ^ rounds.length ∣ f.size := by rw [hsize, hr, pow_add]; exact Dvd.intro_left _ rfl
  have hlanes := rounds_correct (F := F) true f rounds hdiv
  set f₁ := (Front.rounds true f rounds).1 with hf₁
  have hf₁' : f₁ = (halveAll rounds f).split := (rounds_halves rounds f).2 hr0
  have hw₁ : f₁.word = Wide.ofE ∘ f₁.table := by rw [hf₁']; rfl
  have hs₁ : f₁.size = 2 ^ (lv.cols + 1) := by
    rw [hf₁', Front.split, halveAll_size, hsize, hr, pow_add, Nat.mul_div_cancel _ (by positivity), pow_succ, mul_comm]
  have hword : f₁.word = Wide.ofE ∘ splitOf (foldLow lv.lanes (fun i => rounds.getD i.val 0) (Wide.ofE ∘ g)) := by
    rw [hf₁', Front.split, halveAll_word, hw, foldList_eq, hr]
  simp only [res, c, foldLevel, level, query, List.foldl_cons, List.foldl_nil, List.nil_append, List.cons_append,
    List.zip_cons_cons, List.zip_nil_left, ← hf₁]
  rw [hs, hlanes]
  refine ⟨?_, trivial, hpaths, hw₁, hs₁⟩
  rw [← hf₁, join_tracks f₁ _ β₁ _ (sample_tracks f₁ z₁ hw₁ (by rw [hs₁, hz₁]))]
  set f₁' := f₁.join (sample f₁.table z₁).1 β₁
  rw [join_tracks f₁' _ β₂ _ (sample_tracks f₁' z₂ hw₁ (by rw [show f₁'.size = f₁.size from rfl, hs₁, hz₂]))]
  set f₂ := f₁'.join (sample f₁'.table z₂).1 β₂
  refine join_tracks f₂ _ q.batch _ ?_
  rw [henf]
  show (⟨_, _, _⟩ : Front F).inner = (⟨f₁.size, f₁.word, _⟩ : Front F).inner
  rw [hs₁, hword]

end Constructions.FlockTyped
