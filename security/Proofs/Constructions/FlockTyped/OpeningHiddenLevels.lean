module

public import Proofs.Constructions.FlockTyped.OpeningHiddenAsk
public import Proofs.Constructions.FlockTyped.OpeningHiddenLaw

/-! The masked opening's levels, at a field of characteristic 2. Level 0, its lane rounds spent, tracks the blinded
front (`hidden_level0_tracks`): the check's start differs from the front's claim by what the pair and the padding add
at level 0's query coin, which the additive joins carry to that coin's batch. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Finset

variable {F : Type} [Field F] [CharP F 2] [Extension F] (ω : ℕ → F) (c : F) {Digest : Type} [Inhabited Digest]
  [DecidableEq Digest] (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest) (saltBits : ℕ)
  (low : F → ℕ) (pack : Word → F) (unpack : F → Word)

omit [Inhabited Digest] [DecidableEq Digest] in
theorem join_shift (x δ : Wide F) (m : Said F) (y : Wide F) (n : Said F) (β : F) :
    join (A := F) (x + δ, m) y n β = ((join (A := F) (x, m) y n β).1 + δ, (join (A := F) (x, m) y n β).2) := by
  simp only [join, Prod.mk.injEq, and_true]
  ring

/-- **Level 0 tracks the blinded front**: on the honest fold of level 0 from the split blinded word, its lane rounds
    spent, the check's claim from the start the hand-over gives is the front's after, its positions and paths are the
    honest ones at rows of `extraLanes` words more, and the front is the next table, of the next level's size. -/
theorem hidden_level0_tracks (sch : List Level) (tape : List Bool) (bl : Blinds F) (rep : ℕ) (g : ℕ → F)
    (f : Front F) (rounds : List (Wide F)) (z₁ z₂ : List F) (β₁ β₂ : F) (q : QueryCoins F) (ρ : Wide F × Wide F)
    (s : Carried F F)
    (hw : f.word = Wide.ofE ∘ splitOf (blindedWord (sch.getD 0 noLevel) bl rep g rounds ρ))
    (hsize : f.size = 2 ^ ((sch.getD 0 noLevel).cols + 1)) (hr : rounds.length = (sch.getD 0 noLevel).lanes)
    (hz₁ : z₁.length = (sch.getD 0 noLevel).cols + 1) (hz₂ : z₂.length = (sch.getD 0 noLevel).cols + 1)
    (hcap : (sch.getD 0 noLevel).cap ≤ (sch.getD 0 noLevel).d)
    (hss : (saltsAt saltBits sch tape 0).length = 2 ^ (sch.getD 0 noLevel).d)
    (hsalt : ∀ t ∈ saltsAt saltBits sch tape 0, t.length = saltBits) (hpack : ∀ e, pack (unpack e) = e) (hrep : rep < 2) :
    let lv := sch.getD 0 noLevel
    let cm := commitRows node leaf lv (hiddenRow ω c unpack lv bl g) (saltsAt saltBits sch tape 0)
    let res := foldLevel ω node leaf low saltBits unpack sch 0 tape cm.1 f ⟨[], [(z₁, β₁), (z₂, β₂)], q⟩
    let o := res.2.2
    s.claim = (f.inner + blindSum ω pack c lv rep ρ (bl.padding lv rep rounds ρ) (positions low lv q.queries) q.alpha
      o.rows * q.batch, f.message) →
    let k : FoldCoins F := ⟨rounds, [(z₁, β₁), (z₂, β₂)], q⟩
    let r := level pack low 0 lv res.2.1 k { o with rows := o.rows.map (·.take (2 ^ lv.lanes)) } s
    r.1.claim = (res.1.1.inner, res.1.1.message) ∧ r.2 = positions low lv q.queries ∧
      pathsAt node leaf saltBits (2 ^ lv.lanes + extraLanes) lv cm.2 (positions low lv q.queries) o = true ∧
      res.1.1.word = Wide.ofE ∘ res.1.1.table ∧ res.1.1.size = 2 ^ (lv.cols + 1) := by
  intro lv cm res o hs k r
  have hask := hidden_ask ω c pack unpack node leaf saltBits low lv bl rep g (saltsAt saltBits sch tape 0) rounds q ρ
    hcap hss hsalt hr hpack hrep
  obtain ⟨hpaths, hmore, hsum⟩ := hask
  have hwt : f.word = Wide.ofE ∘ f.table := by funext i; simp only [Front.table, hw, Function.comp]; rfl
  set δ := blindSum ω pack c lv rep ρ (bl.padding lv rep rounds ρ) (positions low lv q.queries) q.alpha o.rows
  simp only [r, k, res, foldLevel, Front.tabled_eq, level, query, Front.rounds_nil, List.foldl_cons, List.foldl_nil, List.nil_append,
    List.cons_append, List.zip_cons_cons, List.zip_nil_left, lanes]
  rw [hs]
  refine ⟨?_, trivial, hpaths, hwt, hsize⟩
  rw [join_shift, join_tracks f _ β₁ _ (sample_tracks f z₁ hwt (by rw [hsize, hz₁]))]
  set f₁ := f.join (sample f.table z₁).1 β₁
  rw [join_shift, join_tracks f₁ _ β₂ _ (sample_tracks f₁ z₂ hwt (by rw [show f₁.size = f.size from rfl, hsize, hz₂]))]
  set f₂ := f₁.join (sample f₁.table z₂).1 β₂
  have hj := join_tracks f₂ (ask ω low lv cm.1 q).1 q.batch
    (Wide.lift (A := F) (enforced pack rounds q.alpha (o.rows.map (·.take (2 ^ lv.lanes)))) + δ) (by
      refine hsum.trans ?_
      show _ = (⟨f.size, f.word, _⟩ : Front F).inner
      rw [hsize, hw, ← hmore])
  rw [← hj]
  simp only [join, Prod.mk.injEq]
  exact ⟨by simp only [smul_ofE]; ring, rfl⟩

/-! ## The blinded front -/

omit [DecidableEq Digest] [Inhabited Digest] in
theorem hiddenSchedule_sizes (m : ℕ) :
    (hiddenSchedule m).map (fun lv => 2 ^ lv.d * saltBits) = (schedule m).map fun lv => 2 ^ lv.d * saltBits := by
  unfold hiddenSchedule
  cases schedule m with
  | nil => rfl
  | cons lv rest => rfl

omit [CharP F 2] [DecidableEq Digest] [Inhabited Digest] in
/-- **The blinded front**: level 0's lane rounds fold the front at every lane coin, and the hand-over blinds the folded
    word and splits it; the weight is folded and split as Flock's. -/
theorem hiddenRounds_front (lv : Level) (bl : Blinds F) (rep : ℕ) (f : Front F) (g : ℕ → F) (coins : List (Wide F))
    (ρ : Wide F × Wide F) (hw : f.word = Wide.ofE ∘ g) (hc : coins.length = lv.lanes) (hne : coins ≠ []) :
    let r := (hiddenRounds lv bl rep f coins ρ).1
    r.word = Wide.ofE ∘ splitOf (blindedWord lv bl rep g coins ρ) ∧ r.size = 2 * (f.size / 2 ^ lv.lanes) ∧
      r.weight = roundsW true coins f.weight := by
  intro r
  have hsplit : coins = coins.dropLast ++ [coins.getLastD 0] := by
    rw [List.getLastD_eq_getLast?, List.getLast?_eq_some_getLast hne, Option.getD_some, List.dropLast_append_getLast]
  have hh : ((f.rounds false coins.dropLast).1.halve (coins.getLastD 0)) = halveAll coins f := by
    rw [(rounds_halves coins.dropLast f).1]
    conv_rhs => rw [hsplit]
    simp [halveAll, List.foldl_append]
  have hfold : ∀ n (h : coins.length = n) (v : ℕ → Wide F),
      foldLow n (fun i => coins.getD i.val 0) v = foldList coins v := by
    intro n h v; subst h; exact (foldList_eq coins v).symm
  have hweight : ∀ (rs : List (Wide F)) (f : Front F), (halveAll rs f).weight = foldList rs f.weight := by
    intro rs
    induction rs with
    | nil => intro f; rfl
    | cons r rs ih => intro f; exact ih (f.halve r)
  refine ⟨?_, ?_, ?_⟩
  · funext i
    simp only [r, hiddenRounds_eq, hh, Front.split, Function.comp, halveAll_word, hw]
    congr 2
    funext cc
    simp only [blindedWord, hfold _ hc]
  · simp only [r, hiddenRounds_eq, hh, Front.split, halveAll_size, hc]
  · simp only [r, hiddenRounds_eq, hh, Front.split]
    rw [roundsW_true _ hne, ← hweight]
    rfl

end Constructions.FlockTyped
