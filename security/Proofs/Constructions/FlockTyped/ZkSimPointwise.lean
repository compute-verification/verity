module

public import Proofs.Constructions.FlockTyped.ZkHonestPointwise

/-! Link 2a (`sim_pointwise`): on a simulator tape that agrees with the core's simulator randomness where the simulator
reads it (`SimReads`), the simulator's answer is `assemble` of the core's simulated view with real leaves, repetition by
repetition (`sim_rep`): level 0 and the levels above it the honest prover's on the public table at the dummy run's
randomness, the covered messages from the fresh numbers (`messages_sim`), and the inner argument's τ and opened mask
columns solved from the verifier's replay, as the core's. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Finset Verity Verity.Security Common

section sim
variable {F : Type} [Field F] [CharP F 2] [Extension F] [DecidableEq F]
  (lagrange : F → Fin 64 → F) (skip : SkipDomain F) (pinned : Fin 7 → F) (packing : Packing F) (ω : ℕ → F)
  (padding : F) {Digest : Type} [Inhabited Digest] (node : Digest → Digest → Digest)
  (leaf : List Word → List Bool → Digest) (tauLeaf : Word → List Bool → Digest) (saltBits : ℕ) (point : ℕ → F)
  (low : F → ℕ) (S : Constraints) (sl : MaskSlot) (c : MaskedSessionCoins F S) (M : Hm96Leaf leaf saltBits)

local notation "𝒯" => tableAt lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M

/-- **A simulator tape that agrees with the core's simulator randomness σ and the hidden leaves' salts** where the
    simulator reads it: its dummy tape's salts, slot and blinds are the honest tape's at the dummy run's randomness;
    each repetition's covered numbers at the exposed slots, its slices, ρ, σ and Y are σ's fresh ones, its columns at
    the shown positions σ's C_h, its columns' salts the dummy run's at the shown positions and the hidden leaves' at
    the others, and τ's salt the dummy run's. -/
def SimReads (σ : (𝒯).SimRand) (ys : (𝒯).Hid → SaltBits saltBits) (t : SimTape F S saltBits) : Prop :=
  let d := honestTape lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M
    ((𝒯).dummyOf σ) ys
  let s := σ.2.2.2.1.2.2.2
  t.dummy.salts = d.salts ∧ t.dummy.slot = d.slot ∧ t.dummy.blinds = d.blinds ∧
  ∀ r : Fin 2,
    (∀ q : Slot S, q.index.val < exposedCount S → (t.reps r).covered q.index = exposedAt (σ.2.2.1.2 r).1 q.index) ∧
    (∀ (k : Fin 2) (v : Fin 128), (t.reps r).slices k v = σ.1.2 ⟨2 * r.val + k.val, by show _ < 4; omega⟩ v) ∧
    (t.reps r).ρ = (σ.2.2.1.2 r).2.1 ∧ (t.reps r).σ = (σ.2.2.1.2 r).2.2 ∧
    List.ofFn (t.reps r).y = List.ofFn (fun i => σ.2.2.2.2.2.2 r (toPadIdx S i)) ++ List.ofFn (σ.2.2.2.2.2.1 r) ∧
    (∀ k : Fin innerQueries, extendFin 0 (t.reps r).columns ((c.shown low r).getD k.val 0) = σ.2.2.2.2.1 r k) ∧
    extendFin [] (fun j => List.ofFn ((t.reps r).salts j)) =
      byPosition (c.shown low r) (c.unshown low r) (fun k => (s.2.2.2.1 r k).bits)
        (fun k => (ys (.inr (r, k))).bits) ∧
    List.ofFn (t.reps r).tauSalt = (s.2.2.2.2.2.2.1 r).bits

omit [DecidableEq F] in
/-- The core's simulated messages before the inner row, at its randomness σ. -/
theorem sim_pre (w0 : Table S) (σ : (𝒯).SimRand) :
    ((𝒯).sim w0 σ).pre = (σ.1.2, fun r => (σ.2.2.1.2 r).1, (𝒯).y1' w0 σ.1.1 σ.2.1.2.1, (𝒯).ybar σ.2.1.1 σ.2.1.2.2,
      fun r => (σ.2.2.1.2 r).2,
      fun r => (𝒯).lig r ((𝒯).y1' w0 σ.1.1 σ.2.1.2.1 r) (σ.2.2.2.1.2.2.2.2.2.2.2.2.2.2.2 r)) := rfl

omit [CharP F 2] [Extension F] [DecidableEq F] in
/-- τ's form reads only the pads' entries of Y. -/
theorem padDot_append {k : ℕ} (a : Fin k → F) (l₁ l₂ : List F) (hl : l₁.length = k) :
    padDot a (l₁ ++ l₂) = padDot a l₁ := by
  simp only [padDot]
  congr 1
  funext i s
  rw [List.getD_append _ _ _ _ (hl ▸ i.isLt)]

/-- **The rebuilt messages are the simulator's**: on a tape that agrees with σ, the messages `messagesAt` rebuilds from
    the core's simulated view are the dummy run's on the public table, with the masked claims' slices and every covered
    number the fresh ones. -/
theorem messages_sim (σ : (𝒯).SimRand) (ys : (𝒯).Hid → SaltBits saltBits) (t : SimTape F S saltBits)
    (h : SimReads lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M σ ys t)
    (r : Fin 2) (tp : List Bool)
    (htape : (tp.drop (((hiddenSchedule S.m).take 1).map fun lv => 2 ^ lv.d * saltBits).sum).take
        (((hiddenSchedule S.m).map fun lv => 2 ^ lv.d * saltBits).sum -
          (((hiddenSchedule S.m).take 1).map fun lv => 2 ^ lv.d * saltBits).sum) =
      List.ofFn fun i => decide (σ.2.2.2.1.2.2.2.2.2.2.2.2.2.2.2 r i = 1))
    (whole : S.WholeWords) (al : sl.Aligned S) (unread : sl.Unread S) (h1 : 25 ≤ S.m) (h2 : S.m ≤ 35)
    (hfit : (c.rep r).Fit) :
    let z := filledAt S sl (publicTable S) σ.1.1
    let fr := frontPhases lagrange skip pinned packing S c r z
    let o := (openHidden ω padding node leaf low saltBits packing.pack packing.bit S ⟨z, tp⟩ (blindsAt S σ.2.1) r.val
      fr.2.2.1 (c.rep r).opening).2
    let sr' : RingSwitchResponse F S :=
      ⟨fun k v => if hk : k.val < 2 then (t.reps r).slices ⟨k.val, hk⟩ v else fr.2.2.2.slices k v⟩
    messagesAt lagrange skip pinned packing S sl c r ((𝒯).sim (publicTable S) σ).pre =
      (⟨fr.1.2, fr.2.1.2, sr', o⟩ : MaskedMessages Digest F F S).over (fun q _ => (t.reps r).covered q.index) id := by
  intro z fr o sr'
  obtain ⟨-, -, -, hreps⟩ := h
  obtain ⟨hcov, hsl, -⟩ := hreps r
  have κ1 : ((𝒯).dummyOf σ).1 = σ.1.1 := rfl
  obtain ⟨ea, ef, el, ew, -⟩ := above_eq lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S
    sl c M r (publicTable S) σ.1.1 σ.2.1 tp _ htape hfit h1 h2
  rw [sim_pre]
  unfold messagesAt
  have hc : (c.rep r).plain.opening.lanes0.length = firstLanes S.m := lanes0_length _ hfit.1 h1 h2
  apply MaskedMessages.over_eq_of (c₁ := 0) (c₂ := 0)
  · intro q hq
    exact (hcov q hq).symm
  · show (⟨_⟩ : RingSwitchResponse F S) = ⟨_⟩
    refine congrArg RingSwitchResponse.mk (funext fun k => funext fun v => ?_)
    by_cases hk : k.val < 2
    · rw [dite_eq_left_of_eq_true (eq_true hk), dite_eq_left_of_eq_true (eq_true hk), hsl]
      rfl
    · have e := slices_view lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M r
        (publicTable S) σ.1.1 al whole unread (regionsPublic_publicTable S) k v
      rw [dite_eq_right_of_eq_false (eq_false hk)] at e
      rw [dite_eq_right_of_eq_false (eq_false hk), dite_eq_right_of_eq_false (eq_false hk)]
      exact e
  · exact blinded_eq lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M r
      (publicTable S) σ.1.1 σ.2.1 tp (σ.2.2.2.1.2.2.2.2.2.2.2.2.2.2.2 r) hc h1 h2
  · show List.ofFn _ = (blindsAt S σ.2.1).padding (hiddenLevel0 S.m) r.val (c.rep r).plain.opening.lanes0
      (c.rep r).pair
    erw [padding_eq S σ.2.1 r]
    congr 1
  · exact ea.symm
  · exact ef.symm
  · exact el.symm
  · exact ew.symm
  · exact List.length_replicate
  · show (openHidden ω padding node leaf low saltBits packing.pack packing.bit S ⟨z, tp⟩ (blindsAt S σ.2.1) r.val
      fr.2.2.1 (c.rep r).opening).2.lanes.length = _
    rw [openHidden_lanes]
    show (c.rep r).plain.opening.lanes0.length - 1 = _
    rw [hc]

omit [DecidableEq F] in
/-- **τ solved from the replay is the core's**: the verifier's replay of the inner row at Y₁ ‖ Y₂, over β. -/
theorem tau_sim (r : Fin 2) (pre : PreAt (F := F) (Digest := Digest) S) (l : Affine F (padCount S))
    (hl : replayAt lagrange skip pinned packing S sl c r pre = l)
    (Y1 : FlockSoundness.ZK.PadIdx (exposedCount S) → F) (Y2 : Fin innerPadding → F) :
    (padDot l.coeff (List.ofFn (fun i => Y1 (toPadIdx S i)) ++ List.ofFn Y2) + l.const) * (c.rep r).inner.β⁻¹ =
      (∑ i, (𝒯).lam r pre i * Y1 i - (𝒯).theta r pre) / (𝒯).β r := by
  subst hl
  rw [padDot_append _ _ _ List.length_ofFn, padDot_core]
  show _ = (_ - -(replayAt lagrange skip pinned packing S sl c r pre).const) / (c.rep r).inner.β
  rw [sub_neg_eq_add, div_eq_mul_inv]
  rfl

omit [DecidableEq F] in
/-- **An opened mask column solved from Y is the core's**: (Code(Y) − C_h)/β at the column's point. -/
theorem cm_sim (r : Fin 2) (q : Fin innerQueries) (Y1 : FlockSoundness.ZK.PadIdx (exposedCount S) → F)
    (Y2 : Fin innerPadding → F) (ch : F) :
    (codeAt (List.ofFn (fun i => Y1 (toPadIdx S i)) ++ List.ofFn Y2) (point ((c.shown low r).getD q.val 0)) + ch) *
        (c.rep r).inner.β⁻¹ =
      (∑ i, (𝒯).Ch r q i * Y1 i + ∑ j, (𝒯).Cp r q j * Y2 j - ch) / (𝒯).β r := by
  rw [show List.ofFn (fun i => Y1 (toPadIdx S i)) ++ List.ofFn Y2 = withPadding (fun i => Y1 (toPadIdx S i)) Y2 from
    rfl, codeAt_core S _ _ _ Y1 (fun _ => rfl), CharTwo.sub_eq_add, div_eq_mul_inv]
  rfl

/-- **Repetition r of the simulator is `assemble`'s**: on a tape that agrees with σ and the hidden leaves' salts, at
    constraints whose regions are of whole words, on an aligned slot they do not read, and coins of the deployed
    lengths. -/
theorem sim_rep (σ : (𝒯).SimRand) (ys : (𝒯).Hid → SaltBits saltBits) (t : SimTape F S saltBits)
    (h : SimReads lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M σ ys t)
    (whole : S.WholeWords) (al : sl.Aligned S) (unread : sl.Unread S) (h1 : 25 ≤ S.m) (h2 : S.m ≤ 35) (r : Fin 2)
    (hfit : (c.rep r).Fit) :
    simRepetitionAt lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S
        ((⟨fillSlot sl t.dummy.slot (publicTable S), t.dummy.salts⟩ : Witness S).repetition saltBits r.val)
        t.dummy.blinds r.val (link S c.points) (t.reps r) (c.rep r) =
      assembleRep lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M
        ((hm96At lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M).simR
          (publicTable S) σ ys) r := by
  obtain ⟨hsalts, hslot, hbl, hreps⟩ := id h
  obtain ⟨hcov, -, hρ, hσ, hy, hcol, hsalt, htau⟩ := hreps r
  set κ := (𝒯).dummyOf σ
  set tape := honestTape lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M κ ys
  set z := filledAt S sl (publicTable S) σ.1.1
  set W := (⟨z, tape.salts⟩ : Witness S).repetition saltBits r.val
  set f := t.reps r
  set v := (hm96At lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M).simR
    (publicTable S) σ ys
  have hw : simRepetitionAt lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S
        ((⟨fillSlot sl t.dummy.slot (publicTable S), t.dummy.salts⟩ : Witness S).repetition saltBits r.val)
        t.dummy.blinds r.val (link S c.points) f (c.rep r) =
      simRepetitionAt lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S W
        (blindsAt S σ.2.1) r.val (link S c.points) f (c.rep r) := by
    rw [hsalts, hslot, hbl]
    rfl
  have htape := honest_repetition lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M
    z κ ys r
  have hab : (W.tape.drop (((hiddenSchedule S.m).take 1).map fun lv => 2 ^ lv.d * saltBits).sum).take
      (((hiddenSchedule S.m).map fun lv => 2 ^ lv.d * saltBits).sum -
        (((hiddenSchedule S.m).take 1).map fun lv => 2 ^ lv.d * saltBits).sum) =
      List.ofFn fun i => decide (σ.2.2.2.1.2.2.2.2.2.2.2.2.2.2.2 r i = 1) := by
    rw [htape, hiddenAbove, hiddenFirst, List.drop_left' (length_flatMap_blocks _ saltBits _
      (honestSalts0_length lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M κ ys)),
      List.take_left' (l₁ := honestAbove lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl
        c M κ r) List.length_ofFn]
    rfl
  have eo := (above_eq lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M r
    (publicTable S) σ.1.1 σ.2.1 _ _ hab hfit h1 h2).2.2.2.2
  have hm := messages_sim lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M σ ys t h
    r W.tape hab whole al unread h1 h2 hfit
  have hq := query0_honest lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M
    (publicTable S) κ ys
    (honestAbove lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M κ r ++
      if r = 0 then honestAbove lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M κ 1
      else []) r
  rw [← htape] at hq
  have e4 := exposedCount_lt S
  have ic : (Slot.c : Slot S).index.val < exposedCount S := by simp only [Slot.index, exposedCount, padCount]; omega
  have hrep : repeatedAt S r v.pre = f.covered (Slot.c : Slot S).index := by
    show exposedAt (σ.2.2.1.2 r).1 (Slot.c : Slot S).index = _
    exact (hcov _ ic).symm
  have hin : v.pre.2.2.2.2.1 r = (f.ρ, f.σ) := by
    show (σ.2.2.1.2 r).2 = _
    rw [hρ, hσ]
  have hl : ∀ m, messagesAt lagrange skip pinned packing S sl c r v.pre = m →
      replayAt lagrange skip pinned packing S sl c r v.pre =
        replayOf lagrange skip pinned packing S c (c.rep r) m (f.covered (Slot.c : Slot S).index) (f.ρ, f.σ) := by
    rintro m rfl
    unfold replayAt
    rw [hrep, hin]
  have hτ : ∀ m, messagesAt lagrange skip pinned packing S sl c r v.pre = m →
      (padDot (replayOf lagrange skip pinned packing S c (c.rep r) m (f.covered (Slot.c : Slot S).index)
          (f.ρ, f.σ)).coeff (List.ofFn f.y) + (replayOf lagrange skip pinned packing S c (c.rep r) m
            (f.covered (Slot.c : Slot S).index) (f.ρ, f.σ)).const) * (c.rep r).inner.β⁻¹ = v.tau r := fun m hm => by
    rw [hy]
    exact tau_sim lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M r v.pre _
      (hl m hm) _ _
  have hn : (c.shown low r).length = innerQueries := padsShown_length low (padCount S) _ hfit.2.2
  have hn' : (others (innerDepth (padCount S)) (c.shown low r)).length = 2 ^ innerDepth (padCount S) - innerQueries :=
    (others_length _ (c.shown low r) (padsShown_nodup low _ _) (padsShown_lt low _ _)).trans (congrArg _ hn)
  have hsalt' : ∀ q : Fin innerQueries, extendFin [] (fun j => List.ofFn (f.salts j)) ((c.shown low r).getD q.val 0) =
      (σ.2.2.2.1.2.2.2.2.2.2.1 r q).bits := fun q => by
    rw [hsalt]
    exact byPosition_opened (c.shown low r) _ _ hn (padsShown_nodup low _ _) q _
  have hjs : ∀ j ∈ columnsAt (k := padCount S) low (c.rep r).inner.columns, j ∈ c.shown low r := fun j hj => by
    have hlt : j < 2 ^ innerDepth (padCount S) := by
      obtain ⟨x, -, rfl⟩ := List.mem_map.mp hj
      exact Nat.mod_lt _ (by positivity)
    simp only [MaskedSessionCoins.shown]
    rw [padsShown_eq]
    exact List.mem_append_left _ (List.mem_filter.mpr ⟨List.mem_range.mpr hlt, List.contains_iff_mem.mpr hj⟩)
  have atP : ∀ j ∈ columnsAt (k := padCount S) low (c.rep r).inner.columns, ∃ q : Fin (𝒯).nQ,
      (c.shown low r).getD q.val 0 = j ∧ (c.shown low r).idxOf j = q.val := fun j hj =>
    ⟨⟨_, lt_of_lt_of_eq (List.idxOf_lt_length_iff.mpr (hjs j hj)) hn⟩, getD_idxOf _ j (hjs j hj), rfl⟩
  have hcm : ∀ q : Fin innerQueries, (codeAt (List.ofFn f.y) (point ((c.shown low r).getD q.val 0)) +
      extendFin 0 f.columns ((c.shown low r).getD q.val 0)) * (c.rep r).inner.β⁻¹ = v.cm r q := fun q => by
    rw [hy, hcol]
    exact cm_sim lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M r q _ _ _
  have hL : ∀ g : ℕ → Digest,
      (∀ q : Fin innerQueries, g ((c.shown low r).getD q.val 0) = (v.leavesP r).1 q) →
      (∀ q : Fin (2 ^ innerDepth (padCount S) - innerQueries),
        g ((c.unshown low r).getD q.val 0) = (v.leavesP r).2 q) →
      layersUp node (innerDepth (padCount S)) ((List.range (2 ^ innerDepth (padCount S))).map g) =
        layersUp node (innerDepth (padCount S)) ((List.range (2 ^ innerDepth (padCount S))).map
          (byPosition (c.shown low r) (c.unshown low r) (v.leavesP r).1 (v.leavesP r).2)) := fun g ha hb =>
    congrArg (layersUp node _) (List.map_congr_left fun j hj => (byPosition_eq
      (n := innerQueries) (n' := 2 ^ innerDepth (padCount S) - innerQueries) _ (c.shown low r) hn hn' _ _ g
      (fun q => (ha q).symm) (fun q => (hb q).symm) j (List.mem_range.mp hj)).symm)
  have mem : ∀ q : Fin innerQueries, (c.shown low r).contains ((c.shown low r).getD q.val 0) = true := fun q => by
    rw [List.contains_iff_mem, List.getD_eq_getElem?_getD, List.getElem?_eq_getElem (lt_of_lt_of_eq q.isLt hn.symm)]
    exact List.getElem_mem _
  have nmem : ∀ q : Fin (2 ^ innerDepth (padCount S) - innerQueries),
      (c.shown low r).contains ((c.unshown low r).getD q.val 0) = false := fun q => by
    have hq : q.val < (c.unshown low r).length := lt_of_lt_of_eq q.isLt hn'.symm
    rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hq, Option.getD_some]
    have := (mem_others.mp (List.getElem_mem hq)).2
    simpa [List.contains_iff_mem] using this
  have hLs := hL (fun j => if (padsShown (padCount S) low (c.rep r).inner.columns).contains j then
      leaf [packing.bit (extendFin 0 f.columns j), packing.bit ((codeAt (List.ofFn f.y) (point j) +
        extendFin 0 f.columns j) * (c.rep r).inner.β⁻¹)] (extendFin [] (fun j => List.ofFn (f.salts j)) j)
    else leaf [packing.bit 0, packing.bit 0] (extendFin [] (fun j => List.ofFn (f.salts j)) j))
    (fun q => by
      have e : (padsShown (padCount S) low (c.rep r).inner.columns).contains ((c.shown low r).getD q.val 0) = true :=
        mem q
      rw [ite_eq_left_of_eq_true _ _ (eq_true e), hcm q, hcol q, hsalt' q]
      rfl)
    (fun q => by
      have e : ¬ (padsShown (padCount S) low (c.rep r).inner.columns).contains ((c.unshown low r).getD q.val 0) =
          true := by
        rw [show (padsShown (padCount S) low (c.rep r).inner.columns) = c.shown low r from rfl, nmem q]
        exact Bool.false_ne_true
      rw [ite_eq_right_of_eq_false _ _ (eq_false e), hsalt]
      exact (congrArg (leaf _) (byPosition_others _ (c.shown low r) (fun k => (σ.2.2.2.1.2.2.2.2.2.2.1 r k).bits)
        (fun k => (ys (.inr (r, k))).bits) hn' q)).trans (M.leaf_eq _ _))
  have hS : simRepetitionAt lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S W
        (blindsAt S σ.2.1) r.val (link S c.points) f (c.rep r) =
      let fr := frontPhases lagrange skip pinned packing S c r z
      let o := openHidden ω padding node leaf low saltBits packing.pack packing.bit S W (blindsAt S σ.2.1) r.val
        fr.2.2.1 (c.rep r).opening
      let sr' : RingSwitchResponse F S :=
        ⟨fun k v => if hk : k.val < 2 then f.slices ⟨k.val, hk⟩ v else fr.2.2.2.slices k v⟩
      let m := (⟨fr.1.2, fr.2.1.2, sr', o.2⟩ : MaskedMessages Digest F F S).over (fun q _ => f.covered q.index) id
      let cin := f.covered (Slot.c : Slot S).index
      let mf := maskedFront lagrange skip pinned packing S (link S c.points) m cin (c.rep r).plain
      let hand := handOver (laneClaim mf.1.total (read m).opening (c.rep r).plain.opening) (read m).opening.handOver
        (c.rep r).pair
      let l := batchRows ((mf.2.2 ++ hand) ++ tripleRows (S := S) (c.rep r).inner.sacrifice f.ρ f.σ)
        (c.rep r).inner.batch
      let y := List.ofFn f.y
      let τ := (padDot l.coeff y + l.const) * (c.rep r).inner.β⁻¹
      let js := columnsAt (k := padCount S) low (c.rep r).inner.columns
      let ch := extendFin 0 f.columns
      let cm := fun j => (codeAt y (point j) + ch j) * (c.rep r).inner.β⁻¹
      let salt := extendFin [] fun j => List.ofFn (f.salts j)
      let shown := padsShown (padCount S) low (c.rep r).inner.columns
      let leafAt := fun j => if shown.contains j then leaf [packing.bit (ch j), packing.bit (cm j)] (salt j)
        else leaf [packing.bit 0, packing.bit 0] (salt j)
      let layers := layersUp node (innerDepth (padCount S)) ((List.range (2 ^ innerDepth (padCount S))).map leafAt)
      (⟨o.1, ⟨τ, List.ofFn f.tauSalt, js.map fun j => (ch j, cm j), js.map salt,
          js.map (siblings layers (innerDepth (padCount S)))⟩⟩,
        ⟨(layers.getLastD []).getD 0 default, m, ⟨cin, f.ρ, f.σ, tauLeaf (packing.bit τ) (List.ofFn f.tauSalt), y⟩⟩) :=
    rfl
  rw [hw, hS]
  refine congrArg₂ Prod.mk ?_ ?_
  · show MaskedOpenings.mk _ _ = MaskedOpenings.mk _ _
    refine congr (congrArg MaskedOpenings.mk ?_) ?_
    · exact (openHidden_head packing ω padding node leaf saltBits low S W (blindsAt S σ.2.1) r.val _ (c.rep r)
        hfit).trans ((congrArg (List.cons _) eo).trans hq.symm)
    · show InnerOpenings.mk _ _ _ _ _ = InnerOpenings.mk _ _ _ _ _
      refine congr (congr (congr (congr (congrArg InnerOpenings.mk ?_) ?_) ?_) ?_) ?_
      · exact hτ _ hm
      · exact htau
      · refine List.map_congr_left fun j hj => ?_
        obtain ⟨q, hq', hi⟩ := atP j hj
        beta_reduce
        rw [hi, atD_val, atD_val, ← hq']
        exact Prod.ext (hcol q) (hcm q)
      · refine List.map_congr_left fun j hj => ?_
        obtain ⟨q, hq', hi⟩ := atP j hj
        beta_reduce
        rw [hi, atD_val, ← hq']
        exact hsalt' q
      · exact congrArg (fun L => List.map (siblings L (innerDepth (padCount S)))
          (columnsAt (k := padCount S) low (c.rep r).inner.columns)) hLs
  · show MaskedResponse.mk _ _ _ = MaskedResponse.mk _ _ _
    refine congr (congr (congrArg MaskedResponse.mk ?_) ?_) ?_
    · exact congrArg (fun L : List (List Digest) => (L.getLastD []).getD 0 default) hLs
    · exact hm.symm
    · show InnerResponse.mk _ _ _ _ _ = InnerResponse.mk _ _ _ _ _
      refine congr (congr (congr (congr (congrArg InnerResponse.mk ?_) ?_) ?_) ?_) ?_
      · exact hrep.symm
      · exact (congrArg Prod.fst hin).symm
      · exact (congrArg Prod.snd hin).symm
      · show _ = tauLeaf (packing.bit (v.tau r)) (σ.2.2.2.1.2.2.2.2.2.2.2.2.2.1 r).bits
        rw [← htau]
        exact congrArg (fun x => tauLeaf (packing.bit x) (List.ofFn f.tauSalt)) (hτ _ hm)
      · exact hy

end sim

section session
variable {F : Type} [Field F] [CharP F 2] [Extension F] [DecidableEq F]
  (lagrange : F → Fin 64 → F) (skip : SkipDomain F) (pinned : Fin 7 → F) (packing : Packing F) (ω : ℕ → F)
  (padding : F) {Digest : Type} [Inhabited Digest] (node : Digest → Digest → Digest)
  (leaf : List Word → List Bool → Digest) (tauLeaf : Word → List Bool → Digest) (saltBits : ℕ) (point : ℕ → F)
  (low : F → ℕ)
  {Op : ℕ → Type} {Blind : Type} {width : ℕ} (D : CircuitDescription Op) (commit : Commitment Blind width)
  (constraints : DecidedStatement D commit → Constraints) (slot : DecidedStatement D commit → MaskSlot)

/-- **Link 2a: on a tape that agrees with σ, the simulator's answer is the core's simulated view, assembled**: at a
    covered statement and coins of the deployed lengths, for every core simulator randomness σ, hidden leaves' salts
    and simulator tape that agrees with them where the simulator reads it (`SimReads`). -/
theorem sim_pointwise (M : Hm96Leaf leaf saltBits) (s : DecidedStatement D commit)
    (c : MaskedSessionCoins F (constraints s)) (cov : Covered D commit constraints slot s) (hc : c.Fit)
    (σ : (tableAt lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low (constraints s) (slot s) c
      M).SimRand)
    (ys : (tableAt lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low (constraints s) (slot s) c
      M).Hid → SaltBits saltBits) (t : SimTape F (constraints s) saltBits)
    (h : SimReads lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low (constraints s) (slot s) c
      M σ ys t) :
    simResponse lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low D commit constraints slot s t
        c =
      assemble lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low (constraints s) (slot s) c M
        ((hm96At lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low (constraints s) (slot s) c
          M).simR (publicTable (constraints s)) σ ys) := by
  obtain ⟨whole, al, unread, h1, h2⟩ := cov
  have r0 := sim_rep lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low (constraints s) (slot s)
    c M σ ys t h whole al unread h1 h2 0 hc.1
  have r1 := sim_rep lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low (constraints s) (slot s)
    c M σ ys t h whole al unread h1 h2 1 hc.2
  obtain ⟨hsalts, hslot, hbl, -⟩ := id h
  set κ := (tableAt lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low (constraints s) (slot s)
    c M).dummyOf σ
  have hs : ∀ r : Fin 2, ((⟨fillSlot (slot s) t.dummy.slot (publicTable (constraints s)), t.dummy.salts⟩ :
      Witness (constraints s)).repetition saltBits r.val).Salted saltBits := fun r => by
    rw [hsalts]
    exact honest_salted lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low (constraints s)
      (slot s) c M _ κ ys r
  rw [simRepetitionAt, hiddenCommit_repetition ω padding node leaf saltBits packing.pack packing.bit _ _ _ _ (hs 0)]
    at r0
  rw [simRepetitionAt, hiddenCommit_repetition ω padding node leaf saltBits packing.pack packing.bit _ _ _ _ (hs 1)]
    at r1
  have root := layers0_honest lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low (constraints s)
    (slot s) c M (publicTable (constraints s)) κ ys
    (honestAbove lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low (constraints s) (slot s) c
      M κ 0 ++ honestAbove lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low (constraints s)
        (slot s) c M κ 1)
  simp only [← List.append_assoc] at root
  have root' : (hiddenCommit ω padding node leaf saltBits packing.pack packing.bit (constraints s)
      ⟨fillSlot (slot s) t.dummy.slot (publicTable (constraints s)), t.dummy.salts⟩ t.dummy.blinds).1.layers =
      assembleLayers0 lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low (constraints s)
        (slot s) c M ((hm96At lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low (constraints s)
          (slot s) c M).simR (publicTable (constraints s)) σ ys) := by
    rw [hsalts, hslot, hbl]
    exact root
  refine (congrArg₂ (fun L (X : (MaskedOpenings Digest F × MaskedResponse Digest F (constraints s)) ×
      (MaskedOpenings Digest F × MaskedResponse Digest F (constraints s))) =>
    (⟨L.getLastD [], X.1.2, X.2.2, (X.1.1, X.2.1)⟩ : MaskedSessionResponse Digest F (constraints s))) root'
    (congrArg₂ Prod.mk r0 r1)).trans rfl

end session

end Constructions.FlockTyped
