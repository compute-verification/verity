module

public import Proofs.Constructions.FlockTyped.DeployedHiddenRun
public import Proofs.Constructions.FlockTyped.DeployedForms

/-! The masked opening's rows against the deployed ones: the deployed `Zk.ligeritoConstraints` on the record and the
proof is the typed hand-over's two equations, as forms in the pads (`hidden_rows`), each lane round the typed one
(`lane_affine`, `lane_forms`). -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open _root_.Flock (F128 F256 LigeritoProof Round)
open _root_.Flock.Zk (Lin Lin2 PadLayout)
open FlockSoundness.Discharge.ZkExec (laneLhs laneStepE)

theorem affine_ext {k : ℕ} {a b : Affine F128 k} (h1 : a.const = b.const) (h2 : ∀ j, a.coeff j = b.coeff j) :
    a = b := by
  cases a; cases b; simp only at h1 h2; subst h1; congr; funext j; exact h2 j

theorem wide_ext {A : Type} {a b : Wide A} (h1 : a.c0 = b.c0) (h2 : a.c1 = b.c1) : a = b := by
  cases a; cases b; simp only at h1 h2; subst h1 h2; rfl

section parts
variable {k : ℕ}
@[simp] theorem wsum_c0 {A : Type} [Add A] (a b : Wide A) : (a + b).c0 = a.c0 + b.c0 := rfl
@[simp] theorem wsum_c1 {A : Type} [Add A] (a b : Wide A) : (a + b).c1 = a.c1 + b.c1 := rfl
@[simp] theorem wtimes_c0 (a : Wide (Affine F128 k)) (r : Wide F128) :
    (a * r).c0 = a.c0 * r.c0 + a.c1 * r.c1 * F256.xinv := rfl
@[simp] theorem wtimes_c1 (a : Wide (Affine F128 k)) (r : Wide F128) :
    (a * r).c1 = (a.c0 + a.c1) * (r.c0 + r.c1) + a.c0 * r.c0 := rfl
@[simp] theorem wscale_c0 (a : Wide (Affine F128 k)) (e : F128) : (a * e).c0 = a.c0 * e := rfl
@[simp] theorem wscale_c1 (a : Wide (Affine F128 k)) (e : F128) : (a * e).c1 = a.c1 * e := rfl
@[simp] theorem wmul_c0 (a r : Wide F128) : (a * r).c0 = a.c0 * r.c0 + a.c1 * r.c1 * F256.xinv := rfl
@[simp] theorem wmul_c1 (a r : Wide F128) : (a * r).c1 = (a.c0 + a.c1) * (r.c0 + r.c1) + a.c0 * r.c0 := rfl
@[simp] theorem asum_const (a b : Affine F128 k) : (a + b).const = a.const + b.const := rfl
@[simp] theorem asum_coeff (a b : Affine F128 k) (j : Fin k) : (a + b).coeff j = a.coeff j + b.coeff j := rfl
@[simp] theorem ascale_const (a : Affine F128 k) (e : F128) : (a * e).const = a.const * e := rfl
@[simp] theorem ascale_coeff (a : Affine F128 k) (e : F128) (j : Fin k) : (a * e).coeff j = a.coeff j * e := rfl
@[simp] theorem ashift_const (a : Affine F128 k) (e : F128) : (a + e).const = a.const + e := rfl
@[simp] theorem ashift_coeff (a : Affine F128 k) (e : F128) (j : Fin k) : (a + e).coeff j = a.coeff j := rfl
@[simp] theorem azero_const : (0 : Affine F128 k).const = 0 := rfl
@[simp] theorem azero_coeff (j : Fin k) : (0 : Affine F128 k).coeff j = 0 := rfl
@[simp] theorem aclear_const (e : F128) : (Affine.clear e : Affine F128 k).const = e := rfl
@[simp] theorem aclear_coeff (e : F128) (j : Fin k) : (Affine.clear e : Affine F128 k).coeff j = 0 := rfl
end parts

/-- **A lane round over the pads is the deployed one**: in characteristic 2, `u₀ + (claim + u₂)·r + u₂·r²`. -/
theorem lane_affine {k : ℕ} (c : Wide (Affine F128 k)) (m : Said (Affine F128 k)) (r : Wide F128) :
    lane c m r = (m.1 + (c + m.2) * r) + m.2 * (r * r) := by
  unfold lane update
  refine wide_ext (affine_ext ?_ fun j => ?_) (affine_ext ?_ fun j => ?_) <;> simp <;> grind

/-- The deployed lane phase's constraints, when the record and the proof have the layout's lengths. -/
theorem ligeritoConstraints_ok (lay : PadLayout) (rec : _root_.Flock.Zk.L0Rec) (lg : LigeritoProof)
    (msgs : _root_.Flock.Zk.Level0Msgs) (hn : lay.nOod0 = 1) (h1 : rec.ood.size = 1) (h2 : rec.challenges.size = lay.k0)
    (h3 : lay.k0 ≤ lg.messages.size) :
    _root_.Flock.Zk.ligeritoConstraints lay rec lg msgs =
      .ok #[("ligerito lane phase (c0)", (laneLhs lay rec lg msgs).1),
        ("ligerito lane phase (c1)", (laneLhs lay rec lg msgs).2)] := by
  unfold _root_.Flock.Zk.ligeritoConstraints
  dsimp only
  rw [ite_eq_right (by simp only [Bool.or_eq_true, bne_iff_ne, ne_eq, not_or, not_not, decide_eq_true_eq, not_lt]; omega)]
  simp only [Std.Legacy.Range.forIn_eq_forIn_range', FlockSoundness.Refine.range_size, List.forIn_pure_yield_eq_foldl, h1]
  simp [laneLhs, List.range'_one]
  rfl

/-- The lane rounds from a claim and its message, as a fold over the rounds. -/
theorem lanes_fold {E A : Type} [Sent E A] [Add E] [Mul E] [Extension E]
    [OfNat E 0] [OfNat E 1] (msg : ℕ → Said A) (coin : ℕ → Wide E) :
    ∀ (n a : ℕ) (x : Wide A), lanes (x, msg a) ((List.range n).map fun i => msg (a + 1 + i))
      ((List.range n).map fun i => coin (a + i)) =
        ((List.range n).foldl (fun cl i => lane cl (msg (a + i)) (coin (a + i))) x, msg (a + n))
  | 0, a, x => rfl
  | n + 1, a, x => by
    rw [List.range_succ_eq_map, List.map_cons, List.map_cons, lanes, id, List.map_map, List.map_map, List.foldl_cons,
      List.foldl_map]
    have := lanes_fold msg coin n (a + 1) (lane x (msg (a + 0)) (coin (a + 0)))
    simp only [Function.comp_def, Nat.add_zero] at this ⊢
    rw [show a + 1 + 0 = a + 1 from rfl]
    convert this using 3 <;> simp only [Nat.add_assoc, Nat.add_comm 1]

section rows
variable (S : Constraints)

/-- Level 0's lane message j, as the masked check reads it from the deployed proof. -/
def msgT (p : LigeritoProof) (j : ℕ) : Said (Affine F128 (padCount S)) :=
  laneOver (S := S) (fun s x => Affine.received x s.index) Affine.clear j (unsaid p.messages[j]!)

/-- **A deployed lane round is the typed one**, on a lane message of level 0 and its coin. -/
theorem laneStep_form (p : LigeritoProof) (ch : Array F256) (claim : Lin2) (c : Wide (Affine F128 (padCount S)))
    (j : ℕ) (hj : j < firstLanes S.m) (r : Wide F128) (hr : ch[j]! = wide r) (h : Form2Is claim c) :
    Form2Is (laneStepE (layoutOf S) p ch claim j) (lane c (msgT S p j) r) := by
  rw [lane_affine]
  have hm : msgT S p j = (⟨Affine.received (p.messages[j]!).1.c0 (Slot.lane ⟨j, hj⟩ 0 : Slot S).index,
      Affine.received (p.messages[j]!).1.c1 (Slot.lane ⟨j, hj⟩ 1 : Slot S).index⟩,
      ⟨Affine.received (p.messages[j]!).2.c0 (Slot.lane ⟨j, hj⟩ 2 : Slot S).index,
      Affine.received (p.messages[j]!).2.c1 (Slot.lane ⟨j, hj⟩ 3 : Slot S).index⟩) := by
    simp only [msgT, laneOver, hj, ↓reduceDIte]; rfl
  rw [hm]
  have u0 := Form2Is.masked (p.messages[j]!).1 (Slot.lane ⟨j, hj⟩ 0 : Slot S).index (Slot.lane ⟨j, hj⟩ 1 : Slot S).index
  have u2 := Form2Is.masked (p.messages[j]!).2 (Slot.lane ⟨j, hj⟩ 2 : Slot S).index (Slot.lane ⟨j, hj⟩ 3 : Slot S).index
  unfold laneStepE
  have e0 : (layoutOf S).lgMsg j 0 = (Slot.lane ⟨j, hj⟩ 0 : Slot S).index.val := layout_lane (S := S) ⟨j, hj⟩ 0
  have e1 : (layoutOf S).lgMsg j 1 = (Slot.lane ⟨j, hj⟩ 1 : Slot S).index.val := layout_lane (S := S) ⟨j, hj⟩ 1
  have e2 : (layoutOf S).lgMsg j 2 = (Slot.lane ⟨j, hj⟩ 2 : Slot S).index.val := layout_lane (S := S) ⟨j, hj⟩ 2
  have e3 : (layoutOf S).lgMsg j 3 = (Slot.lane ⟨j, hj⟩ 3 : Slot S).index.val := layout_lane (S := S) ⟨j, hj⟩ 3
  rw [hr, ← wide_mul, layoutOf_len, e0, e1, e2, e3]
  exact (u0.add ((h.add u2).scale r)).add (u2.scale (r * r))

/-- **The deployed lane rounds are the typed ones**: from forms that agree, n rounds of level 0 on its coins. -/
theorem lanes_form (p : LigeritoProof) (ch : Array F256) (rs : Array Round) (k : ℕ)
    (hch : ∀ j < firstLanes S.m, ch[j]! = wide (wideAt rs (k + 2 + j))) (claim : Lin2)
    (c : Wide (Affine F128 (padCount S))) (h : Form2Is claim c) :
    ∀ n ≤ firstLanes S.m, Form2Is ((List.range' 0 n).foldl (laneStepE (layoutOf S) p ch) claim)
      ((List.range n).foldl (fun cl i => lane cl (msgT S p i) (wideAt rs (k + 2 + i))) c)
  | 0, _ => h
  | n + 1, hn => by
    rw [List.range'_concat, List.range_succ, List.foldl_append, List.foldl_append, Nat.zero_add, Nat.one_mul,
      List.foldl_cons, List.foldl_nil, List.foldl_cons, List.foldl_nil]
    exact laneStep_form S p ch _ _ n (by omega) _ (hch n (by omega)) (lanes_form p ch rs k hch claim c h n (by omega))

/-- **The masked opening's rows are the deployed lane phase's constraints**: on the deployed proof and the record
`hiddenRec`, with the batched claim's total the clear T, the deployed constraints are the typed hand-over's two
equations, as forms in the pads. -/
theorem hidden_rows (b : Batched F128 (Affine F128 (padCount S)) S) (T : F128) (hT : b.total = Affine.clear T)
    (p : LigeritoProof) (z : _root_.Flock.Zk.Level0Msgs) (rs : Array Round) (k : ℕ)
    (hmsz : firstLanes S.m ≤ p.messages.size) (hl : 2 ≤ levelsAt S.m) :
    let r := (hiddenResponse S.m p z).over (S := S) (fun s x => Affine.received x s.index) Affine.clear
    ∃ lg, _root_.Flock.Zk.ligeritoConstraints (layoutOf S) (hiddenRec S.m T p rs k) p z = .ok lg ∧
      RowsAre lg (handOver (laneClaim b.total r (hiddenCoins S.m rs k).opening) r.handOver
        (hiddenCoins S.m rs k).pair) := by
  intro r
  have hfl1 : 1 ≤ firstLanes S.m := by unfold firstLanes; split_ifs <;> omega
  refine ⟨_, ligeritoConstraints_ok (layoutOf S) _ p z rfl rfl (by simp [hiddenRec, widesFrom]; rfl) hmsz, ?_⟩
  obtain ⟨n, hn⟩ : ∃ n, levelsAt S.m - 1 = n + 1 := ⟨levelsAt S.m - 2, by omega⟩
  obtain ⟨f, hf⟩ : ∃ f, firstLanes S.m = f + 1 := ⟨firstLanes S.m - 1, by omega⟩
  have hlanes0 : (hiddenCoins S.m rs k).opening.lanes0 = widesFrom rs (k + 2) (firstLanes S.m) := by
    simp only [OpeningCoins.lanes0, hiddenCoins, openingCoins, hn, modifyHead_range_map]
    rw [List.range_succ_eq_map]
    rfl
  have hw : widesFrom rs (k + 2) (firstLanes S.m) =
      (List.range f).map (fun i => wideAt rs (k + 2 + (0 + i))) ++ [wideAt rs (k + 2 + f)] := by
    rw [widesFrom, hf, List.range_succ, List.map_append]
    simp
  have hlanes : r.lanes = (List.range f).map fun i => msgT S p (0 + 1 + i) := by
    refine List.ext_getElem (by simp [r, HiddenResponse.over, hiddenResponse, msgsFrom, hf]) fun i h1 h2 => ?_
    simp [r, HiddenResponse.over, hiddenResponse, msgsFrom, msgT, Nat.add_comm]
  have hclaim : laneClaim b.total r (hiddenCoins S.m rs k).opening =
      (List.range (firstLanes S.m)).foldl (fun cl i => lane cl (msgT S p i) (wideAt rs (k + 2 + i)))
        (begin b.total r.value r.first (hiddenCoins S.m rs k).opening.point
          (hiddenCoins S.m rs k).opening.batch).claim.1 := by
    unfold laneClaim
    rw [hlanes0, hw, List.dropLast_concat, List.getLastD_concat, hlanes]
    have := lanes_fold (msgT S p) (fun i => wideAt rs (k + 2 + i)) f 0
      (begin b.total r.value r.first (hiddenCoins S.m rs k).opening.point (hiddenCoins S.m rs k).opening.batch).claim.1
    simp only [Nat.zero_add] at this ⊢
    rw [show (begin b.total r.value r.first (hiddenCoins S.m rs k).opening.point
      (hiddenCoins S.m rs k).opening.batch).claim = ((begin b.total r.value r.first (hiddenCoins S.m rs k).opening.point
      (hiddenCoins S.m rs k).opening.batch).claim.1, msgT S p 0) from rfl, this, hf, List.range_succ, List.foldl_append]
    rfl
  have hch : ∀ j < firstLanes S.m, (hiddenRec S.m T p rs k).challenges[j]! = wide (wideAt rs (k + 2 + j)) := by
    intro j hj
    simp only [hiddenRec, widesFrom]
    rw [getElem!_pos _ j (by simp; omega)]
    simp
  have hbase : Form2Is ((Lin.konst T (padCount S)).add ((Lin.masked p.oodValues[0]! (Slot.value : Slot S).index.val
      (padCount S)).scale (oneAt rs (k + 1))), Lin.konst 0 (padCount S))
      (begin b.total r.value r.first (hiddenCoins S.m rs k).opening.point
        (hiddenCoins S.m rs k).opening.batch).claim.1 := by
    have e : (begin b.total r.value r.first (hiddenCoins S.m rs k).opening.point
        (hiddenCoins S.m rs k).opening.batch).claim.1 =
        ⟨Affine.clear T + Affine.received p.oodValues[0]! (Slot.value : Slot S).index * oneAt rs (k + 1),
          Affine.clear 0⟩ := by
      rw [show (begin b.total r.value r.first (hiddenCoins S.m rs k).opening.point
        (hiddenCoins S.m rs k).opening.batch).claim.1 =
          (⟨b.total, (Sent.zero F128 : Affine F128 (padCount S))⟩ : Wide (Affine F128 (padCount S))) +
          (⟨r.value, (Sent.zero F128 : Affine F128 (padCount S))⟩ : Wide (Affine F128 (padCount S))) *
          (hiddenCoins S.m rs k).opening.batch from rfl, hT]
      refine wide_ext (affine_ext ?_ fun j => ?_) (affine_ext ?_ fun j => ?_) <;>
        simp [r, HiddenResponse.over, hiddenResponse, hiddenCoins, openingCoins, Sent.zero]
    rw [e]
    exact ⟨(FormIs.konst T).add ((FormIs.masked _ _).scale _), FormIs.konst 0⟩
  have hC := lanes_form S p (hiddenRec S.m T p rs k).challenges rs k hch _ _ hbase (firstLanes S.m) le_rfl
  have he0 : (layoutOf S).lgE 0 0 = (Slot.hiding 0 0 : Slot S).index.val := layout_hiding (S := S) 0 0
  have he1 : (layoutOf S).lgE 0 1 = (Slot.hiding 0 1 : Slot S).index.val := layout_hiding (S := S) 0 1
  have he2 : (layoutOf S).lgE 1 0 = (Slot.hiding 1 0 : Slot S).index.val := layout_hiding (S := S) 1 0
  have he3 : (layoutOf S).lgE 1 1 = (Slot.hiding 1 1 : Slot S).index.val := layout_hiding (S := S) 1 1
  have hform := (hC.add ((Form2Is.masked z.e0 (Slot.hiding 0 0 : Slot S).index (Slot.hiding 0 1 : Slot S).index).scale
    (hiddenCoins S.m rs k).pair.1)).add (((Form2Is.masked z.e1 (Slot.hiding 1 0 : Slot S).index
      (Slot.hiding 1 1 : Slot S).index).scale (hiddenCoins S.m rs k).pair.2).add (Form2Is.konst (k := padCount S) z.tPrime))
  have hL : laneLhs (layoutOf S) (hiddenRec S.m T p rs k) p z = _root_.Flock.Zk.l2add (_root_.Flock.Zk.l2add
      ((List.range' 0 (firstLanes S.m)).foldl (laneStepE (layoutOf S) p (hiddenRec S.m T p rs k).challenges)
        ((Lin.konst T (padCount S)).add ((Lin.masked p.oodValues[0]! (Slot.value : Slot S).index.val
          (padCount S)).scale (oneAt rs (k + 1))), Lin.konst 0 (padCount S)))
      (_root_.Flock.Zk.l2scale (_root_.Flock.Zk.l2masked z.e0 (Slot.hiding 0 0 : Slot S).index.val
        (Slot.hiding 0 1 : Slot S).index.val (padCount S)) (wide (hiddenCoins S.m rs k).pair.1)))
      (_root_.Flock.Zk.l2add (_root_.Flock.Zk.l2scale (_root_.Flock.Zk.l2masked z.e1 (Slot.hiding 1 0 : Slot S).index.val
        (Slot.hiding 1 1 : Slot S).index.val (padCount S)) (wide (hiddenCoins S.m rs k).pair.2))
        (_root_.Flock.Zk.l2konst z.tPrime (padCount S))) := by
    unfold laneLhs
    rw [layoutOf_len, ← he0, ← he1, ← he2, ← he3, ← layout_value (S := S)]
    rfl
  rw [hL, hclaim]
  unfold RowsAre handOver
  refine List.Forall₂.cons ?_ (List.Forall₂.cons ?_ List.Forall₂.nil)
  · convert hform.1 using 1
    refine affine_ext ?_ fun j => ?_
    · simp [r, HiddenResponse.over, hiddenResponse, Wide.lift, Sent.zero, unwide, Affine.received]; ring
    · simp [r, HiddenResponse.over, hiddenResponse, Wide.lift, Sent.zero, unwide, Affine.received]
  · convert hform.2 using 1
    refine affine_ext ?_ fun j => ?_
    · simp [r, HiddenResponse.over, hiddenResponse, Wide.lift, Sent.zero, unwide, Affine.received]; ring
    · simp [r, HiddenResponse.over, hiddenResponse, Wide.lift, Sent.zero, unwide, Affine.received]

end rows

end Constructions.FlockTyped.Deployed
