import Proofs.Constructions.FlockTyped.ZkInner

/-! The levels above level 0 against the core's `aboveAt`: level 0's commitment reaches only level 0's answers
(`levelsFrom_cm`), and the tape only through the salts of the levels above level 0 (`levelsFrom_tape`). -/
set_option autoImplicit false
namespace Constructions.FlockTyped

section levels
variable {F : Type} [Add F] [Mul F] [OfNat F 0] [OfNat F 1] [Inv F] [Extension F] (ω : ℕ → F) {Digest : Type}
  [Inhabited Digest] (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest) (low : F → ℕ)
  (saltBits : ℕ) (unpack : F → Word) (sch : List Level)

/-- One level's step of `levelsFrom`. -/
def levelStep (tape : List Bool) :
    Front F × Committed Digest × List (Fold Digest F) × Openings Digest → ℕ × FoldCoins F →
      Front F × Committed Digest × List (Fold Digest F) × Openings Digest :=
  fun (f, cm, folds, os) (l, fc) =>
    let ((f, cm), (fd, o)) := foldLevel ω node leaf low saltBits unpack sch l tape cm f fc
    (f, cm, folds ++ [fd], os ++ [o])

theorem levelsFrom_eq (tape : List Bool) (f : Front F) (cm : Committed Digest) (folds : List (FoldCoins F)) :
    levelsFrom ω node leaf low saltBits unpack sch tape f cm folds =
      ((List.range (sch.length - 1)).zip folds).foldl (levelStep ω node leaf low saltBits unpack sch tape)
        (f, cm, [], []) := rfl

/-- The steps append to what they are given. -/
theorem foldl_levelStep (tape : List Bool) : ∀ (xs : List (ℕ × FoldCoins F)) (f : Front F) (cm : Committed Digest)
    (A : List (Fold Digest F)) (B : Openings Digest),
    xs.foldl (levelStep ω node leaf low saltBits unpack sch tape) (f, cm, A, B) =
      let r := xs.foldl (levelStep ω node leaf low saltBits unpack sch tape) (f, cm, [], [])
      (r.1, r.2.1, A ++ r.2.2.1, B ++ r.2.2.2)
  | [], _, _, _, _ => by simp
  | x :: xs, f, cm, A, B => by
    simp only [List.foldl_cons, levelStep]
    rw [foldl_levelStep tape xs _ _ (A ++ _) (B ++ _), foldl_levelStep tape xs _ _ ([] ++ _) ([] ++ _)]
    simp

/-- **Level 0's commitment reaches only level 0's answers.** -/
theorem levelsFrom_cm (tape : List Bool) (f : Front F) (cm cm' : Committed Digest) (fc : FoldCoins F)
    (fcs : List (FoldCoins F)) (n : ℕ) (hn : sch.length - 1 = n + 1) :
    let a := levelsFrom ω node leaf low saltBits unpack sch tape f cm (fc :: fcs)
    let b := levelsFrom ω node leaf low saltBits unpack sch tape f cm' (fc :: fcs)
    a.1 = b.1 ∧ a.2.1 = b.2.1 ∧ a.2.2.1 = b.2.2.1 ∧ a.2.2.2.tail = b.2.2.2.tail ∧
      a.2.2.2 = (foldLevel ω node leaf low saltBits unpack sch 0 tape cm f fc).2.2 :: a.2.2.2.tail := by
  intro a b
  have e : ∀ c₀, levelsFrom ω node leaf low saltBits unpack sch tape f c₀ (fc :: fcs) =
      let s := foldLevel ω node leaf low saltBits unpack sch 0 tape c₀ f fc
      let r := (((List.range n).map Nat.succ).zip fcs).foldl (levelStep ω node leaf low saltBits unpack sch tape)
        (s.1.1, s.1.2, [], [])
      (r.1, r.2.1, [s.2.1] ++ r.2.2.1, [s.2.2] ++ r.2.2.2) := fun c₀ => by
    rw [levelsFrom_eq, hn, List.range_succ_eq_map, List.zip_cons_cons, List.foldl_cons]
    exact foldl_levelStep ω node leaf low saltBits unpack sch tape _ _ _ _ _
  simp only [a, b, e]
  exact ⟨rfl, rfl, rfl, rfl, rfl⟩

/-- **The tape reaches the levels only through the salts of the levels above level 0.** -/
theorem levelsFrom_tape (t₁ t₂ : List Bool)
    (h : ∀ l, 1 ≤ l → l < sch.length → saltsAt saltBits sch t₁ l = saltsAt saltBits sch t₂ l)
    (f : Front F) (cm : Committed Digest) (folds : List (FoldCoins F)) :
    levelsFrom ω node leaf low saltBits unpack sch t₁ f cm folds =
      levelsFrom ω node leaf low saltBits unpack sch t₂ f cm folds := by
  rw [levelsFrom_eq, levelsFrom_eq]
  apply List.foldl_ext
  intro acc x hx
  obtain ⟨f, cm, A, B⟩ := acc
  obtain ⟨l, fc⟩ := x
  have hl := List.mem_range.mp (List.of_mem_zip hx).1
  simp only [levelStep, foldLevel, h (l + 1) (by omega) (by omega)]

/-- **The salts of a level above level 0 lie in the tape's part past level 0's, within the levels' total.** -/
theorem saltsAt_above (t₁ t₂ : List Bool)
    (h : ((t₁.drop ((sch.take 1).map fun lv => 2 ^ lv.d * saltBits).sum).take
        ((sch.map fun lv => 2 ^ lv.d * saltBits).sum - ((sch.take 1).map fun lv => 2 ^ lv.d * saltBits).sum)) =
      ((t₂.drop ((sch.take 1).map fun lv => 2 ^ lv.d * saltBits).sum).take
        ((sch.map fun lv => 2 ^ lv.d * saltBits).sum - ((sch.take 1).map fun lv => 2 ^ lv.d * saltBits).sum)))
    (l : ℕ) (h1 : 1 ≤ l) (h2 : l < sch.length) : saltsAt saltBits sch t₁ l = saltsAt saltBits sch t₂ l := by
  set g := fun lv : Level => 2 ^ lv.d * saltBits
  set first := ((sch.take 1).map g).sum
  set start := ((sch.take l).map g).sum
  have sz : start + g (sch.getD l ⟨0, 0, 0, 0⟩) ≤ (sch.map g).sum := by
    have : ((sch.take (l + 1)).map g).sum = start + g (sch.getD l ⟨0, 0, 0, 0⟩) := by
      rw [List.take_add_one, List.map_append, List.sum_append]
      simp [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem h2, start]
    rw [← this]
    conv_rhs => rw [← List.take_append_drop (l + 1) sch]
    rw [List.map_append, List.sum_append]
    omega
  have fs : first ≤ start := by
    have : sch.take l = sch.take 1 ++ (sch.drop 1).take (l - 1) := by
      conv_lhs => rw [show l = 1 + (l - 1) by omega, List.take_add]
    simp only [start, this, List.map_append, List.sum_append]
    omega
  simp only [saltsAt]
  refine List.map_congr_left fun p hp => ?_
  have hp := List.mem_range.mp hp
  have hpb : (p + 1) * saltBits ≤ g (sch.getD l ⟨0, 0, 0, 0⟩) := by
    simp only [g]; exact Nat.mul_le_mul_right _ hp
  have key : ∀ t : List Bool, (t.drop (start + p * saltBits)).take saltBits =
      (((t.drop first).take ((sch.map g).sum - first)).drop (start - first + p * saltBits)).take saltBits := by
    intro t
    have e1 : first = ((sch.take 1).map g).sum := rfl
    have e2 : start = ((sch.take l).map g).sum := rfl
    rw [List.drop_take, List.drop_drop, List.take_take]
    have : (p + 1) * saltBits = p * saltBits + saltBits := by ring
    congr 2 <;> omega
  rw [key t₁, key t₂, h]

end levels

section above
variable {F : Type} [Field F] [CharP F 2] [Extension F] [DecidableEq F]
  (lagrange : F → Fin 64 → F) (skip : SkipDomain F) (pinned : Fin 7 → F) (packing : Packing F) (ω : ℕ → F)
  (padding : F) {Digest : Type} [Inhabited Digest] (node : Digest → Digest → Digest)
  (leaf : List Word → List Bool → Digest) (tauLeaf : Word → List Bool → Digest) (saltBits : ℕ) (point : ℕ → F)
  (low : F → ℕ) (S : Constraints) (sl : MaskSlot) (c : MaskedSessionCoins F S) (M : Hm96Leaf leaf saltBits)

omit [DecidableEq F] in
/-- The honest blinded front is the core's, at the core's restarted table. -/
theorem blindedFront_eq (r : Fin 2) (w : Table S) (u : MaskAt S sl) (vis : VisAt (F := F) S)
    (hc : (c.rep r).plain.opening.lanes0.length = firstLanes S.m) (h1 : 25 ≤ S.m) (h2 : S.m ≤ 35) :
    ({ laneFrontAt lagrange skip pinned packing S c r (filledAt S sl w u) with
        word := laneBlinded lagrange skip pinned packing S c r (filledAt S sl w u) (blindsAt S vis) } : Front F) =
      { laneFrontAt lagrange skip pinned packing S c r (publicTable S) with
        word := extendFin 0 ((tableAt lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl
          c M).y1' w u vis.2.1 r) } := by
  obtain ⟨hs, hw⟩ := laneFrontAt_weight lagrange skip pinned packing S c r (publicTable S) (filledAt S sl w u)
  rw [laneBlinded_eq lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M r w u vis hc
    h1 h2]
  simp only [hs, hw]

theorem map_hiddenSchedule (m : ℕ) (g : Level → ℕ) (hg : ∀ lv q, g { lv with queries := q } = g lv) :
    (hiddenSchedule m).map g = (schedule m).map g := by
  unfold hiddenSchedule
  cases schedule m with
  | nil => rfl
  | cons lv lvs => simp [hg]

theorem levelsAt_succ (m : ℕ) : levelsAt m = (levelsAt m - 1) + 1 := by unfold levelsAt; split_ifs <;> omega

/-- Level 0's salts: 2^d of them, d level 0's. -/
theorem hiddenFirst (m : ℕ) :
    (((hiddenSchedule m).take 1).map fun lv => 2 ^ lv.d * saltBits).sum = 2 ^ (hiddenLevel m).d * saltBits := by
  simp only [hiddenLevel, hiddenSchedule, schedule]
  rw [levelsAt_succ, List.range_succ_eq_map]
  simp [Level.d]

theorem schedule_headD (m : ℕ) :
    ((schedule m).map fun lv => 2 ^ lv.d * saltBits).headD 0 = 2 ^ (hiddenLevel m).d * saltBits := by
  simp only [hiddenLevel, hiddenSchedule, schedule]
  rw [levelsAt_succ, List.range_succ_eq_map]
  simp [Level.d]

/-- The salts past level 0's: one repetition's levels above. -/
theorem hiddenAbove (m : ℕ) :
    ((hiddenSchedule m).map fun lv => 2 ^ lv.d * saltBits).sum -
        (((hiddenSchedule m).take 1).map fun lv => 2 ^ lv.d * saltBits).sum = aboveTapeLength saltBits m := by
  rw [hiddenFirst, map_hiddenSchedule m _ (fun _ _ => rfl), ← schedule_headD]
  rfl

omit [CharP F 2] [Extension F] [DecidableEq F] in
/-- The core's tape for the levels above level 0 holds their salts past level 0's. -/
theorem aboveTape_drop (hi : Fin (aboveTapeLength saltBits S.m) → ZMod 2) :
    ((aboveTape saltBits S hi).drop (((hiddenSchedule S.m).take 1).map fun lv => 2 ^ lv.d * saltBits).sum).take
        (((hiddenSchedule S.m).map fun lv => 2 ^ lv.d * saltBits).sum -
          (((hiddenSchedule S.m).take 1).map fun lv => 2 ^ lv.d * saltBits).sum) =
      List.ofFn fun i => decide (hi i = 1) := by
  rw [hiddenAbove, hiddenFirst, aboveTape, List.drop_append_of_le_length (by simp)]
  simp

omit [DecidableEq F] in
/-- **The honest opening from T' on is the core's** (`aboveAt` at the core's restarted table): its split word's
    message, levels, last level and the openings past level 0's, where the tape's salts past level 0's are the core's. -/
theorem above_eq (r : Fin 2) (w : Table S) (u : MaskAt S sl) (vis : VisAt (F := F) S) (t : List Bool)
    (hi : Fin (aboveTapeLength saltBits S.m) → ZMod 2)
    (htape : (t.drop (((hiddenSchedule S.m).take 1).map fun lv => 2 ^ lv.d * saltBits).sum).take
        (((hiddenSchedule S.m).map fun lv => 2 ^ lv.d * saltBits).sum -
          (((hiddenSchedule S.m).take 1).map fun lv => 2 ^ lv.d * saltBits).sum) =
      List.ofFn fun i => decide (hi i = 1))
    (hfit : (c.rep r).Fit) (h1 : 25 ≤ S.m) (h2 : S.m ≤ 35) :
    let z := filledAt S sl w u
    let o := hiddenOpening ω padding node leaf low saltBits packing.pack packing.bit S ⟨z, t⟩ (blindsAt S vis) r.val
      (frontRun lagrange skip pinned packing S c r z).2.2.1 (c.rep r).opening
    let A := aboveAt lagrange skip pinned packing ω node leaf saltBits low S c r
      ((tableAt lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M).y1' w u vis.2.1 r) hi
    o.2.after = A.after ∧ o.2.folds = A.folds ∧ o.2.last = A.last ∧ o.2.word = A.word ∧ o.1.tail = A.openings := by
  intro z o A
  have hc := lanes0_length _ hfit.1 h1 h2
  have hb := blindedFront_eq lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M r w u vis
    hc h1 h2
  obtain ⟨-, hlen, -⟩ := hfit.1
  have hl : (hiddenSchedule S.m).length = levelsAt S.m := by
    simp [hiddenSchedule, schedule]
  obtain ⟨fc, fcs, hfs⟩ : ∃ fc fcs, (c.rep r).plain.opening.folds.modifyHead (fun fc => { fc with rounds := [] }) =
      fc :: fcs := by
    cases e : (c.rep r).plain.opening.folds with
    | nil => rw [e, hl] at hlen; simp at hlen; unfold levelsAt at hlen; split_ifs at hlen
    | cons f fs => exact ⟨_, _, rfl⟩
  have hn : (hiddenSchedule S.m).length - 1 = (levelsAt S.m - 2) + 1 := by
    rw [hl]; unfold levelsAt; split_ifs <;> omega
  have tapes := levelsFrom_tape ω node leaf low saltBits packing.bit (hiddenSchedule S.m) t (aboveTape saltBits S hi)
    (fun l l1 l2 => saltsAt_above saltBits (hiddenSchedule S.m) t (aboveTape saltBits S hi)
      (by rw [htape, aboveTape_drop saltBits S hi]) l l1 l2)
  set B : Front F := { laneFrontAt lagrange skip pinned packing S c r (publicTable S) with
    word := extendFin 0 ((tableAt lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c
      M).y1' w u vis.2.1 r) }
  set cm₀ := (hiddenCommit ω padding node leaf saltBits packing.pack packing.bit S ⟨z, t⟩ (blindsAt S vis)).1
  obtain ⟨e1, e2, e3, e4, -⟩ := levelsFrom_cm ω node leaf low saltBits packing.bit (hiddenSchedule S.m)
    (aboveTape saltBits S hi) B.split cm₀ ⟨[], [], []⟩ fc fcs _ hn
  have real : ∀ x : Front F, x = ({ laneFrontAt lagrange skip pinned packing S c r z with
      word := laneBlinded lagrange skip pinned packing S c r z (blindsAt S vis) } : Front F) → x.split = B.split :=
    fun x hx => by rw [hx, hb]
  set sp := (c.rep r).plain.opening.folds.modifyHead fun fc => { fc with rounds := [] }
  set Rf : Front F := ({ laneFrontAt lagrange skip pinned packing S c r z with
      word := laneBlinded lagrange skip pinned packing S c r z (blindsAt S vis) } : Front F)
  have L₁ : levelsFrom ω node leaf low saltBits packing.bit (hiddenSchedule S.m) t Rf.split cm₀ sp =
      levelsFrom ω node leaf low saltBits packing.bit (hiddenSchedule S.m) (aboveTape saltBits S hi) B.split cm₀ sp := by
    rw [real Rf rfl, tapes]
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · show Rf.split.message = B.split.message
    rw [real Rf rfl]
  · show (levelsFrom ω node leaf low saltBits packing.bit (hiddenSchedule S.m) t Rf.split cm₀ sp).2.2.1 =
      (levelsFrom ω node leaf low saltBits packing.bit (hiddenSchedule S.m) (aboveTape saltBits S hi) B.split
        ⟨[], [], []⟩ sp).2.2.1
    rw [L₁, hfs]
    exact e3
  · show (lastLevel ω low (hiddenSchedule S.m)
        (levelsFrom ω node leaf low saltBits packing.bit (hiddenSchedule S.m) t Rf.split cm₀ sp).1
        (levelsFrom ω node leaf low saltBits packing.bit (hiddenSchedule S.m) t Rf.split cm₀ sp).2.1
        (c.rep r).plain.opening).1 =
      (lastLevel ω low (hiddenSchedule S.m)
        (levelsFrom ω node leaf low saltBits packing.bit (hiddenSchedule S.m) (aboveTape saltBits S hi) B.split
          ⟨[], [], []⟩ sp).1
        (levelsFrom ω node leaf low saltBits packing.bit (hiddenSchedule S.m) (aboveTape saltBits S hi) B.split
          ⟨[], [], []⟩ sp).2.1 (c.rep r).plain.opening).1
    rw [L₁, hfs, e1, e2]
  · show (lastLevel ω low (hiddenSchedule S.m)
        (levelsFrom ω node leaf low saltBits packing.bit (hiddenSchedule S.m) t Rf.split cm₀ sp).1
        (levelsFrom ω node leaf low saltBits packing.bit (hiddenSchedule S.m) t Rf.split cm₀ sp).2.1
        (c.rep r).plain.opening).2.1 =
      (lastLevel ω low (hiddenSchedule S.m)
        (levelsFrom ω node leaf low saltBits packing.bit (hiddenSchedule S.m) (aboveTape saltBits S hi) B.split
          ⟨[], [], []⟩ sp).1
        (levelsFrom ω node leaf low saltBits packing.bit (hiddenSchedule S.m) (aboveTape saltBits S hi) B.split
          ⟨[], [], []⟩ sp).2.1 (c.rep r).plain.opening).2.1
    rw [L₁, hfs, e1, e2]
  · show ((levelsFrom ω node leaf low saltBits packing.bit (hiddenSchedule S.m) t Rf.split cm₀ sp).2.2.2 ++
        [(lastLevel ω low (hiddenSchedule S.m)
          (levelsFrom ω node leaf low saltBits packing.bit (hiddenSchedule S.m) t Rf.split cm₀ sp).1
          (levelsFrom ω node leaf low saltBits packing.bit (hiddenSchedule S.m) t Rf.split cm₀ sp).2.1
          (c.rep r).plain.opening).2.2]).tail =
      (levelsFrom ω node leaf low saltBits packing.bit (hiddenSchedule S.m) (aboveTape saltBits S hi) B.split
          ⟨[], [], []⟩ sp).2.2.2.tail ++
        [(lastLevel ω low (hiddenSchedule S.m)
          (levelsFrom ω node leaf low saltBits packing.bit (hiddenSchedule S.m) (aboveTape saltBits S hi) B.split
            ⟨[], [], []⟩ sp).1
          (levelsFrom ω node leaf low saltBits packing.bit (hiddenSchedule S.m) (aboveTape saltBits S hi) B.split
            ⟨[], [], []⟩ sp).2.1 (c.rep r).plain.opening).2.2]
    have e6 := (levelsFrom_cm ω node leaf low saltBits packing.bit (hiddenSchedule S.m)
      (aboveTape saltBits S hi) B.split cm₀ ⟨[], [], []⟩ fc fcs _ hn).2.2.2.2
    rw [L₁, hfs, e1, e2, ← e4, e6]
    simp

end above

end Constructions.FlockTyped
