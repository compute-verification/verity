module

public import Proofs.Constructions.FlockTyped.VerifyRounds
public import Proofs.Flock.VBridge.Family.Setup

/-! **The counts the sizes give.** Coins of the squeeze sizes of a rep's frames (`Sized`) are the phases' counts and the
opening's (`phaseCoins_of_sized`, `answered_of_sized`), so an accepted rep's rounds have them (`counted_of_emitted`). -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open FlockSoundness FlockSoundness.Refine FlockSoundness.Discharge.Exec Verity
open FlockVBridge.Family (size_at)
open _root_.Flock (F128 Stmt Setup Round)

/-- The coins from round k on have the sizes ns. -/
def Sized (C : Array (Array F128)) (k : ℕ) (ns : List ℕ) : Prop := ∀ i < ns.length, (C[k + i]!).size = ns[i]!

theorem Sized.left {C : Array (Array F128)} {k : ℕ} {a b : List ℕ} (h : Sized C k (a ++ b)) : Sized C k a :=
  fun i hi => by
    have := h i (by simp; omega)
    rwa [List.getElem!_eq_getElem?_getD, List.getElem?_append_left hi, ← List.getElem!_eq_getElem?_getD] at this

theorem Sized.right {C : Array (Array F128)} {k : ℕ} {a b : List ℕ} (h : Sized C k (a ++ b)) :
    Sized C (k + a.length) b := fun i hi => by
  have := h (a.length + i) (by simp; omega)
  rwa [List.getElem!_eq_getElem?_getD, List.getElem?_append_right (by omega), Nat.add_sub_cancel_left,
    ← List.getElem!_eq_getElem?_getD, ← Nat.add_assoc] at this

theorem Sized.at {C : Array (Array F128)} {k : ℕ} {ns : List ℕ} (h : Sized C k ns) {i : ℕ} (hi : i < ns.length)
    {v : ℕ} (hv : ns[i]! = v) : (C[k + i]!).size = v := (h i hi).trans hv

theorem Sized.rep {C : Array (Array F128)} {k n x : ℕ} (h : Sized C k (List.replicate n x)) {i : ℕ} (hi : i < n) :
    (C[k + i]!).size = x :=
  h.at (by simpa using hi) (by simp [hi])

theorem Sized.flatMap {C : Array (Array F128)} {f : ℕ → List ℕ} {w : ℕ} :
    ∀ {k N : ℕ}, (∀ i < N, (f i).length = w) → Sized C k ((List.range' 0 N).flatMap f) → ∀ i < N, Sized C (k + w * i) (f i)
  | _, 0, _, _, i, hi => absurd hi (Nat.not_lt_zero i)
  | k, N + 1, hw, h, i, hi => by
    rw [List.range'_concat, List.flatMap_append] at h
    by_cases hiN : i < N
    · exact Sized.flatMap (fun j hj => hw j (by omega)) h.left i hiN
    · have hi' : i = N := by omega
      subst hi'
      have := h.right
      simp only [List.flatMap_cons, List.flatMap_nil, List.append_nil, Nat.zero_add] at this
      have len : ((List.range' 0 i).flatMap f).length = w * i := by
        rw [List.length_flatMap]
        rw [List.map_congr_left (fun j hj => hw j (by simp at hj; omega))]
        simp [List.sum_replicate, Nat.mul_comm]
      rwa [len, Nat.one_mul] at this

/-- **The phases' sizes are their counts.** -/
theorem phaseCoins_of_sized {C : Array (Array F128)} {m kLog n : ℕ} (h : Sized C 0 (phaseSizes m kLog n)) :
    PhaseCoins m kLog n C 0 := by
  unfold phaseSizes at h
  have z := h.left.left
  have zr := h.left.left.right
  have l := h.left.right
  have r := h.right
  simp only [List.length_append, List.length_cons, List.length_nil, List.length_replicate] at zr l r
  refine ⟨z.at (i := 0) (by simp) rfl, z.at (i := 1) (by simp) rfl, z.at (i := 2) (by simp) rfl, fun i hi => ?_,
    ?_, ?_, fun j hj => ?_, ?_, fun i hi => ?_, ?_⟩
  · have := zr.rep hi; rwa [show 0 + (0 + 1 + 1 + 1) + i = 0 + 3 + i by omega] at this
  · have := l.left.left.at (i := 0) (by simp) rfl; rwa [show 0 + (0 + 1 + 1 + 1 + (m - 6)) + 0 = 0 + 3 + (m - 6) by omega] at this
  · have := l.left.left.at (i := 1) (by simp) rfl; rwa [show 0 + (0 + 1 + 1 + 1 + (m - 6)) + 1 = 0 + 3 + (m - 6) + 1 by omega] at this
  · have := l.left.right.rep hj; simp only [List.length_cons, List.length_nil] at this
    rwa [show 0 + (0 + 1 + 1 + 1 + (m - 6)) + (0 + 1 + 1) + j = 0 + 3 + (m - 6) + 2 + j by omega] at this
  · have := l.right.at (i := 0) (by simp) rfl
    simp only [List.length_append, List.length_cons, List.length_nil, List.length_replicate] at this
    rwa [show 0 + (0 + 1 + 1 + 1 + (m - 6)) + (0 + 1 + 1 + (kLog - 6)) + 0 = 0 + 3 + (m - 6) + 2 + (kLog - 6) by omega] at this
  · have := r.left.rep hi
    rwa [show 0 + (0 + 1 + 1 + 1 + (m - 6) + (0 + 1 + 1 + (kLog - 6) + (0 + 1))) + i =
      0 + 3 + (m - 6) + 3 + (kLog - 6) + i by omega] at this
  · have := r.right.at (i := 0) (by simp) rfl
    simp only [List.length_replicate] at this
    rwa [show 0 + (0 + 1 + 1 + 1 + (m - 6) + (0 + 1 + 1 + (kLog - 6) + (0 + 1))) + n + 0 =
      0 + 3 + (m - 6) + 3 + (kLog - 6) + n by omega] at this

theorem levelSizes_below {sch : _root_.Flock.Schedule} {i : ℕ} (hi : i + 1 < sch.levels.size - 1) :
    levelSizes sch i = List.replicate 4 2 ++ ([(sch.levels.getD (i + 1) default).cols + 1, 1,
      (sch.levels.getD (i + 1) default).cols + 1, 1] ++ querySizes (sch.levels.getD (i + 1) default)) := by
  rw [levelSizes, ite_eq_left hi]

theorem levelSizes_last {sch : _root_.Flock.Schedule} {i : ℕ} (hi : ¬ i + 1 < sch.levels.size - 1) :
    levelSizes sch i = List.replicate 4 2 ++ querySizes (sch.levels.getD (sch.levels.size - 1) default) := by
  rw [levelSizes, ite_eq_right hi]

/-- **The opening's sizes are its counts**, at a schedule that matches the typed one. -/
theorem answered_of_sized {C : Array (Array F128)} {m k : ℕ} {sch : _root_.Flock.Schedule} (M : Matches m sch)
    (h : Sized C k (ligSizes sch)) : Converse.Answered m C k := by
  obtain ⟨hn, hk0, -, hL, hdim, three, lv⟩ := M
  obtain ⟨-, -, -, hc0, -⟩ := hdim
  unfold ligSizes at h
  have p01 := h.left.left.left.left
  have p1 := h.left.left.left.right
  have p2 := h.left.left.right
  have p3 := h.left.right
  have p4 := h.right
  simp only [List.length_append, List.length_cons, List.length_nil, List.length_replicate, querySizes] at p1 p2 p3 p4
  rw [show sch.levels.size - 1 = (sch.levels.size - 2) + 1 by omega, List.range'_concat, List.flatMap_append] at p4
  have below := Sized.flatMap (w := 11) (fun i hi => by rw [levelSizes_below (by omega)]; simp [querySizes]) p4.left
  have last := p4.right
  simp only [List.flatMap_cons, List.flatMap_nil, List.append_nil, Nat.zero_add, Nat.one_mul] at last
  rw [levelSizes_last (by omega), List.length_flatMap,
    List.map_congr_left (fun j hj => by rw [levelSizes_below (by simp at hj; omega)])] at last
  simp only [List.length_append, List.length_replicate, List.length_cons, List.length_nil, querySizes, List.map_const',
    List.length_range', List.sum_replicate, smul_eq_mul] at last
  have get : ∀ l < levelsAt m, sch.levels.getD l default = sch.levels.getD l default := fun _ _ => rfl
  clear get
  refine ⟨?_, p01.at (i := 1) (by simp) rfl, fun l hl i hi => ?_, fun l hl => ?_, fun l hl => ?_⟩
  · exact size_at (by omega) (p01.at (i := 0) (by simp) hn)
  · obtain ⟨-, -, -, -, -, -, -, -, hlanes, -⟩ := lv l hl
    by_cases l0 : l = 0
    · subst l0
      rw [hlanes, ite_eq_left rfl, ← hk0] at hi
      exact size_at (by simp [startAt]) (p1.rep hi)
    · rw [hlanes, ite_eq_right l0] at hi
      by_cases lL : l + 1 < levelsAt m
      · exact size_at (by simp [startAt, l0, hk0]; omega) ((below (l - 1) (by omega)).left.rep hi)
      · exact size_at (by simp [startAt, l0, hk0]; omega) (last.left.rep hi)
  · obtain ⟨-, -, hc, -, -, -, -, -, hlanes, -⟩ := lv l (by omega)
    by_cases l0 : l = 0
    · subst l0
      rw [hlanes, ite_eq_left rfl, ← hk0, ← hc, hc0]
      refine ⟨size_at ?_ (p2.at (i := 0) (by simp) rfl), size_at ?_ (p2.at (i := 1) (by simp) rfl),
        size_at ?_ (p2.at (i := 2) (by simp) rfl), size_at ?_ (p2.at (i := 3) (by simp) rfl)⟩ <;>
        simp [startAt] <;> omega
    · rw [hlanes, ite_eq_right l0, ← hc]
      have b := below (l - 1) (by omega)
      rw [levelSizes_below (by omega), show l - 1 + 1 = l by omega] at b
      have b₁ := b.right.left
      simp only [List.length_replicate] at b₁
      refine ⟨size_at ?_ (b₁.at (i := 0) (by simp) rfl), size_at ?_ (b₁.at (i := 1) (by simp) rfl),
        size_at ?_ (b₁.at (i := 2) (by simp) rfl), size_at ?_ (b₁.at (i := 3) (by simp) rfl)⟩ <;>
        simp [startAt, l0, hk0] <;> omega
  · obtain ⟨-, hq, -, -, -, -, -, -, hlanes, -⟩ := lv l hl
    by_cases l0 : l = 0
    · subst l0
      rw [← hq]
      refine ⟨size_at ?_ (p3.at (i := 0) (by simp) rfl), size_at ?_ (p3.at (i := 1) (by simp) rfl),
        size_at ?_ (p3.at (i := 2) (by simp) rfl)⟩ <;>
        simp [Converse.queryAt, startAt, hlanes, hk0, show 1 < levelsAt m by omega] <;> omega
    · by_cases lL : l + 1 < levelsAt m
      · have b := below (l - 1) (by omega)
        rw [levelSizes_below (by omega), show l - 1 + 1 = l by omega] at b
        have b₂ := b.right.right
        simp only [List.length_replicate, List.length_cons, List.length_nil, querySizes] at b₂
        rw [← hq]
        refine ⟨size_at ?_ (b₂.at (i := 0) (by simp) rfl), size_at ?_ (b₂.at (i := 1) (by simp) rfl),
          size_at ?_ (b₂.at (i := 2) (by simp) rfl)⟩ <;>
          simp [Converse.queryAt, startAt, hlanes, l0, lL, hk0] <;> omega
      · have b₂ := last.right
        simp only [List.length_replicate] at b₂
        rw [show sch.levels.size - 1 = l by omega] at b₂
        rw [← hq]
        refine ⟨size_at ?_ (b₂.at (i := 0) (by simp) rfl), size_at ?_ (b₂.at (i := 1) (by simp) rfl),
          size_at ?_ (b₂.at (i := 2) (by simp) rfl)⟩ <;>
          simp [Converse.queryAt, startAt, hlanes, l0, lL, hk0] <;> omega

theorem sized_of_emitted {rounds : Array Round} {t' : _root_.Flock.Transcript} {fs : List Frame}
    (e : Emitted ⟨rounds, 0, ByteArray.empty⟩ t' fs) (wf : RoundsWF rounds) (hk : t'.k = rounds.size) :
    Sized (rounds.map (·.coins)) 0 (sizes fs) := by
  have len : (chunks fs).1.length = rounds.size := by have := e.k; simp at this; omega
  obtain ⟨hl, hs⟩ := emitted_sizes e wf (by simp [len])
  intro i hi
  have hi' : i < rounds.size := by omega
  have := hs i (by omega)
  simp only [Nat.zero_add] at this ⊢
  rw [← this, getElem!_pos _ i (by simpa using hi'), getElem!_pos rounds i hi', Array.getElem_map]

section statement
variable (st : Stmt) (h : StmtWF st) (wf : RegionsWF st)

/-- **An accepted rep's rounds have the schedule's counts**: the rounds a run of the rep's program consumes, on a
    record whose rounds hold the coins they issued, all of them, have the phases' and the opening's counts. -/
theorem counted_of_emitted (sch : _root_.Flock.Schedule) (fast : _root_.Flock.fast100 st.m = some sch)
    (p : _root_.Flock.Proof) (domain : ByteArray) (T : F128) (rounds : Array Round) (wfr : RoundsWF rounds)
    {t' : _root_.Flock.Transcript}
    (e : Emitted ⟨rounds, 0, ByteArray.empty⟩ t' (repFrames (Setup.ofCircuit st) sch domain
      (constraintsOf st h wf).claims p T)) (hk : t'.k = rounds.size) :
    Counted st (constraintsOf st h wf) (rounds.map (·.coins)) := by
  have m : (constraintsOf st h wf).m = st.m := constraintsOf_m st h wf
  have low := exec_fast100_ge fast
  have high := fast100_le fast
  have M := matches_of st.m low high sch fast
  obtain ⟨hn, -, -, hL, -, three, lv⟩ := M
  have sz := sized_of_emitted e wfr hk
  have sm : (Setup.ofCircuit st).m = st.m := rfl
  have sk : (Setup.ofCircuit st).fold.kLog = st.c.kLog := rfl
  rw [repFrames_sizes _ _ _ _ _ _ (by rw [sm]; omega) (by unfold Constraints.claims; omega) (by omega)
    (fun l hl => by
      obtain ⟨-, hq, -, -, -, -, -, two, -⟩ := lv l (by omega)
      omega) (by omega), sm, sk] at sz
  refine ⟨phaseCoins_of_sized sz.left, ?_⟩
  have a := answered_of_sized (matches_of st.m low high sch fast) sz.right
  rw [m]
  convert a using 2
  have kl : (constraintsOf st h wf).kLog = st.c.kLog := rfl
  simp only [phaseSizes, openingStart, m, kl, List.length_append, List.length_cons, List.length_nil,
    List.length_replicate]
  omega

end statement

end Constructions.FlockTyped.Deployed
