import Proofs.Flock.Argument.Witness.Rows

/-!
# The committed-output circuit's trace satisfies every row

`wH` is one block's values: the two `hm96` slots', the `sha512x3` slot's, 1 at the unit's constant and 0 elsewhere. Each
slot holds its net's forward evaluation, `sha512x3` from the two rows' prefix midstates and zero messages, each `hm96`
from its row's compression, the padding block and a zero salt. `copiesH` is Δ as a list of copies, the output row's
message bits from the unit's output among them, and `holds_block` proves every row of a statement of that shape
(`ShapeH`) at `wH`. It reads nothing else of the circuit file.
-/

set_option autoImplicit false
set_option maxRecDepth 100000

namespace FlockArgument.Witness.Copy16

open _root_.Flock FlockLevel3 FlockSoundness FlockSoundness.Discharge.Hm
open _root_.Flock.HmNets hiding and
open FlockDeploy.Concrete (UN)
open FlockDeploy.Concrete.Trace hiding zIn vS vH xS xH E RS PIN ZERO constSrcW leafSrc
open Rows
open Properties.Flock.Nets (FixedNetsBuild)

/-- The pinned column: the first `hm96` slot's constant. -/
abbrev PINH : ℕ := 246784
/-- The unit slot's forced-zero row. -/
abbrev ZEROH : ℕ := 786689

/-- A constant bit's source: the pin for 1, the forced-zero row for 0. -/
def cs (ws : Array ℕ) (t : ℕ) : ℕ := if wbit ws t then 246784 else 786689

/-- The unit's leaf bits' sources: the input row's first word's bits in its message, high byte first. -/
def leafH (t : ℕ) : ℕ := if t < 8 then 524856 + t else 524840 + t

/-- The output row's message bits' columns, bit `q % 8` of byte `q / 8`. -/
def outMsg (q : ℕ) : ℕ := 526392 + 64 * (q / 64) + q % 8 - 8 * (q % 64 / 8)

/-- Their sources: the unit's 16 output bits, then the forced-zero row. -/
def outFrom (q : ℕ) : ℕ := if q < 16 then 786560 + q else 786689

/-- Δ's copies into a run of `n` columns from `a`: column `a + t` from `g t`. -/
def runC (a n : ℕ) (g : ℕ → ℕ) : List (ℕ × ℕ) := (List.range n).map fun t => (a + t, g t)

/-- **`HmRow.delta`'s copies**, by block: each slot's constant from the pin; each row's first `cv` the prefix's
midstate and its `hm96` slot's `pad` the padding block; the unit's leaf bits from the input row's message; and each
`hm96` slot's `cv` its row's compression's output. -/
def rowBlocks : List (List (ℕ × ℕ)) :=
  [[(508928, 246784)], [(780288, 246784)], [(786688, 246784)], runC 524288 512 (cs msW), runC 512 1024 (cs padW),
    runC 525824 512 (cs msW), runC 262656 1024 (cs padW), runC 786432 16 leafH, runC 0 512 (778240 + ·),
    runC 262144 512 (778752 + ·)]

def rowCopiesH : List (ℕ × ℕ) := rowBlocks.flatten

/-- **Δ's copies of the output row's message** from the unit's output. -/
def outCopiesH : List (ℕ × ℕ) := (List.range 1024).map fun q => (outMsg q, outFrom q)

/-- **Δ's copies.** -/
def copiesH : List (ℕ × ℕ) := rowCopiesH ++ outCopiesH

theorem copiesH_flat : copiesH = (rowBlocks ++ [outCopiesH]).flatten := by
  unfold copiesH rowCopiesH
  rw [List.flatten_append, List.flatten_singleton]

/-! ## The values -/

/-- The `sha512x3` slot's inputs: `cv0` and `cv1` the midstate, everything else 0. -/
def inS (j : ℕ) : Bool :=
  if j < 512 then wbit msW j else if 1536 ≤ j ∧ j < 2048 then wbit msW (j - 1536) else false

/-- Row `p`'s `hm96` slot's inputs: `cv` its compression's output, `pad` the padding block, the salt 0. -/
def inH (p j : ℕ) : Bool :=
  if j < 512 then vSha inS (253952 + 512 * p + j) else if j < 1536 then wbit padW (j - 512) else false

/-- **One block's values.** -/
def wH (i : ℕ) : Bool :=
  if i < 262144 then vHm (inH 0) i else if i < 524288 then vHm (inH 1) (i - 262144)
  else if i < 786432 then vSha inS (i - 524288) else decide (i = 786688)

theorem wH_hm0 {i : ℕ} (h : i < 262144) : wH i = vHm (inH 0) i := by unfold wH; rw [ite_eq_left h]

theorem wH_hm1 {i : ℕ} (h : i < 262144) : wH (262144 + i) = vHm (inH 1) i := by
  unfold wH
  rw [ite_eq_right (show ¬ 262144 + i < 262144 by omega), ite_eq_left (show 262144 + i < 524288 by omega),
    Nat.add_sub_cancel_left]

theorem wH_sha {i : ℕ} (h : i < 262144) : wH (524288 + i) = vSha inS i := by
  unfold wH
  rw [ite_eq_right (show ¬ 524288 + i < 262144 by omega), ite_eq_right (show ¬ 524288 + i < 524288 by omega),
    ite_eq_left (show 524288 + i < 786432 by omega), Nat.add_sub_cancel_left]

theorem wH_unit {i : ℕ} (h : 786432 ≤ i) : wH i = decide (i = 786688) := by
  unfold wH
  rw [ite_eq_right (show ¬ i < 262144 by omega), ite_eq_right (show ¬ i < 524288 by omega),
    ite_eq_right (show ¬ i < 786432 by omega)]

theorem inS_past (i : ℕ) (h : 4608 ≤ i) : inS i = false := by
  unfold inS; rw [ite_eq_right (by omega), ite_eq_right (by omega)]

theorem inS_msg {i : ℕ} (h : (512 ≤ i ∧ i < 1536) ∨ 2048 ≤ i) : inS i = false := by
  unfold inS; rw [ite_eq_right (by omega), ite_eq_right (by omega)]

theorem inH_past (p i : ℕ) (h : 3072 ≤ i) : inH p i = false := by
  unfold inH; rw [ite_eq_right (by omega), ite_eq_right (by omega)]

theorem wH_pin (hn : FixedNetsBuild) : wH PINH = true := by
  rw [wH_hm0 (by decide)]; exact vHm_const hn _

theorem wH_cs (hn : FixedNetsBuild) (ws : Array ℕ) (t : ℕ) : wH (cs ws t) = wbit ws t := by
  unfold cs
  by_cases h : wbit ws t = true
  · rw [ite_eq_left h, show (246784 : ℕ) = PINH from rfl, wH_pin hn, h]
  · rw [ite_eq_right h, wH_unit (by decide)]
    exact (Bool.eq_false_iff.2 h).symm

theorem cs_lt (ws : Array ℕ) (t : ℕ) : cs ws t < 2 ^ 22 := by unfold cs; split <;> decide

/-! ## The copies -/

theorem mem_runC {a n x s : ℕ} {g : ℕ → ℕ} (h : (x, s) ∈ runC a n g) : ∃ t < n, x = a + t ∧ s = g t := by
  obtain ⟨t, ht, he⟩ := List.mem_map.1 h
  exact ⟨t, List.mem_range.1 ht, (Prod.mk.inj he).1.symm, (Prod.mk.inj he).2.symm⟩

theorem outMsg_range {q : ℕ} (h : q < 1024) : 526336 ≤ outMsg q ∧ outMsg q < 527360 := by unfold outMsg; omega

theorem outMsg_inj {q q' : ℕ} (h : q < 1024) (h' : q' < 1024) (he : outMsg q = outMsg q') : q = q' := by
  unfold outMsg at he; omega

/-- The copies, block by block. -/
theorem copiesH_mem {x s : ℕ} (h : (x, s) ∈ copiesH) :
    (x = 508928 ∧ s = 246784) ∨ (x = 780288 ∧ s = 246784) ∨ (x = 786688 ∧ s = 246784) ∨
    (∃ t < 512, x = 524288 + t ∧ s = cs msW t) ∨ (∃ t < 1024, x = 512 + t ∧ s = cs padW t) ∨
    (∃ t < 512, x = 525824 + t ∧ s = cs msW t) ∨ (∃ t < 1024, x = 262656 + t ∧ s = cs padW t) ∨
    (∃ t < 16, x = 786432 + t ∧ s = leafH t) ∨ (∃ t < 512, x = 0 + t ∧ s = 778240 + t) ∨
    (∃ t < 512, x = 262144 + t ∧ s = 778752 + t) ∨ (∃ q < 1024, x = outMsg q ∧ s = outFrom q) := by
  rw [copiesH_flat] at h
  obtain ⟨B, hB, hx⟩ := List.mem_flatten.1 h
  simp only [rowBlocks, List.cons_append, List.nil_append, List.mem_cons, List.not_mem_nil, or_false] at hB
  rcases hB with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
  · simp only [List.mem_singleton, Prod.mk.injEq] at hx; exact Or.inl hx
  · simp only [List.mem_singleton, Prod.mk.injEq] at hx; exact Or.inr (Or.inl hx)
  · simp only [List.mem_singleton, Prod.mk.injEq] at hx; exact Or.inr (Or.inr (Or.inl hx))
  · exact Or.inr (Or.inr (Or.inr (Or.inl (mem_runC hx))))
  · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inl (mem_runC hx)))))
  · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl (mem_runC hx))))))
  · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl (mem_runC hx)))))))
  · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl (mem_runC hx))))))))
  · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl (mem_runC hx)))))))))
  · exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl (mem_runC hx))))))))))
  · obtain ⟨q, hq, he⟩ := List.mem_map.1 hx
    exact Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr
      ⟨q, List.mem_range.1 hq, (Prod.mk.inj he).1.symm, (Prod.mk.inj he).2.symm⟩)))))))))

/-- The columns the copies are at. -/
theorem copiesH_at {x s : ℕ} (h : (x, s) ∈ copiesH) :
    x = 508928 ∨ x = 780288 ∨ x = 786688 ∨ x < 1536 ∨ (262144 ≤ x ∧ x < 263680) ∨ (524288 ≤ x ∧ x < 524800) ∨
      (525824 ≤ x ∧ x < 527360) ∨ (786432 ≤ x ∧ x < 786448) := by
  rcases copiesH_mem h with h | h | h | ⟨t, ht, h, -⟩ | ⟨t, ht, h, -⟩ | ⟨t, ht, h, -⟩ | ⟨t, ht, h, -⟩ |
    ⟨t, ht, h, -⟩ | ⟨t, ht, h, -⟩ | ⟨t, ht, h, -⟩ | ⟨t, ht, h, -⟩
  all_goals first | omega | (have := outMsg_range ht; omega)

theorem iv_runC {a n : ℕ} {g : ℕ → ℕ} : ∀ x ∈ (runC a n g).map Prod.fst, a ≤ x ∧ x < a + n := by
  intro x hx
  obtain ⟨p, hp, rfl⟩ := List.mem_map.1 hx
  obtain ⟨t, ht, he, -⟩ := mem_runC (x := p.1) (s := p.2) hp
  omega

theorem iv_one {c d : ℕ} : ∀ x ∈ [(c, d)].map Prod.fst, c ≤ x ∧ x < c + 1 := by
  intro x hx; simp at hx; omega

theorem iv_out : ∀ x ∈ outCopiesH.map Prod.fst, 526336 ≤ x ∧ x < 526336 + 1024 := by
  intro x hx
  obtain ⟨p, hp, rfl⟩ := List.mem_map.1 hx
  obtain ⟨q, hq, rfl⟩ := List.mem_map.1 hp
  have := outMsg_range (List.mem_range.1 hq)
  dsimp only
  omega

theorem disj_of {B C : List ℕ} {a n a' n' : ℕ} (hB : ∀ x ∈ B, a ≤ x ∧ x < a + n) (hC : ∀ x ∈ C, a' ≤ x ∧ x < a' + n')
    (h : a + n ≤ a' ∨ a' + n' ≤ a) : B.Disjoint C := fun x hx hx' => by
  have := hB x hx; have := hC x hx'; omega

theorem nodup_runC (a n : ℕ) (g : ℕ → ℕ) : ((runC a n g).map Prod.fst).Nodup := by
  unfold runC
  rw [List.map_map]
  exact List.Nodup.map_on (fun x _ y _ h => by simpa using h) List.nodup_range

theorem exists_of_forall₂ {α β : Type} {P : α → β → Prop} : ∀ {L : List α} {I : List β}, List.Forall₂ P L I →
    ∀ {c : α}, c ∈ L → ∃ d ∈ I, P c d
  | _, _, .nil, _, h => absurd h List.not_mem_nil
  | _, _, .cons (b := b) hab h, c, hc => by
    rcases List.mem_cons.1 hc with rfl | hc
    · exact ⟨b, List.mem_cons_self, hab⟩
    · obtain ⟨d, hd, hcd⟩ := exists_of_forall₂ h hc
      exact ⟨d, List.mem_cons_of_mem _ hd, hcd⟩

/-- A list is pairwise related where each element has a witness in a pairwise related list. -/
theorem pairwise_of_forall₂ {α β : Type} {P : α → β → Prop} {R : α → α → Prop} {R' : β → β → Prop}
    (hR : ∀ a b c d, P a b → P c d → R' b d → R a c) : ∀ {L : List α} {I : List β}, List.Forall₂ P L I →
      I.Pairwise R' → L.Pairwise R
  | _, _, .nil, _ => .nil
  | _, _, .cons (a := a) (b := b) hab h, hI => by
    rw [List.pairwise_cons] at hI ⊢
    refine ⟨fun c hc => ?_, pairwise_of_forall₂ hR h hI.2⟩
    obtain ⟨d, hd, hcd⟩ := exists_of_forall₂ h hc
    exact hR _ _ _ _ hab hcd (hI.1 d hd)

/-- Each block's columns, an interval. -/
def ivs : List (ℕ × ℕ) :=
  [(508928, 1), (780288, 1), (786688, 1), (524288, 512), (512, 1024), (525824, 512), (262656, 1024), (786432, 16),
    (0, 512), (262144, 512), (526336, 1024)]

/-- **The copies are at distinct columns.** -/
theorem copiesH_nodup : (copiesH.map Prod.fst).Nodup := by
  rw [copiesH_flat, List.map_flatten, List.nodup_flatten]
  refine ⟨fun l hl => ?_, ?_⟩
  · obtain ⟨B, hB, rfl⟩ := List.mem_map.1 hl
    simp only [rowBlocks, List.cons_append, List.nil_append, List.mem_cons, List.not_mem_nil, or_false] at hB
    rcases hB with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
    all_goals first
      | exact List.nodup_singleton _
      | exact nodup_runC _ _ _
      | (unfold outCopiesH; rw [List.map_map]
         exact List.Nodup.map_on (fun x hx y hy h => outMsg_inj (List.mem_range.1 hx) (List.mem_range.1 hy) h)
           List.nodup_range)
  · rw [List.pairwise_map]
    have hF : List.Forall₂ (fun (B : List (ℕ × ℕ)) (iv : ℕ × ℕ) => ∀ x ∈ B.map Prod.fst, iv.1 ≤ x ∧ x < iv.1 + iv.2)
        (rowBlocks ++ [outCopiesH]) ivs :=
      .cons iv_one (.cons iv_one (.cons iv_one (.cons iv_runC (.cons iv_runC (.cons iv_runC (.cons iv_runC
        (.cons iv_runC (.cons iv_runC (.cons iv_runC (.cons iv_out .nil))))))))))
    refine pairwise_of_forall₂ (R := fun B C : List (ℕ × ℕ) => (B.map Prod.fst).Disjoint (C.map Prod.fst))
      (R' := fun a b : ℕ × ℕ => a.1 + a.2 ≤ b.1 ∨ b.1 + b.2 ≤ a.1)
      (fun _ _ _ _ hB hC h => disj_of hB hC h) hF (by decide)

/-- **Each copy's two columns hold one value.** -/
theorem copiesH_vals (hn : FixedNetsBuild) {x s : ℕ} (h : (x, s) ∈ copiesH) : wH x = wH s ∧ s < 2 ^ 22 := by
  have hs : ∀ i < 8192, wH (524288 + i) = inS i := fun i hi => by rw [wH_sha (by omega), vSha_in hi]
  have h0 : ∀ i < 4096, wH i = inH 0 i := fun i hi => by rw [wH_hm0 (by omega), vHm_in hi]
  have h1 : ∀ i < 4096, wH (262144 + i) = inH 1 i := fun i hi => by rw [wH_hm1 (by omega), vHm_in hi]
  have hp : wH 246784 = true := wH_pin hn
  rcases copiesH_mem h with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨t, ht, rfl, rfl⟩ | ⟨t, ht, rfl, rfl⟩ |
    ⟨t, ht, rfl, rfl⟩ | ⟨t, ht, rfl, rfl⟩ | ⟨t, ht, rfl, rfl⟩ | ⟨t, ht, rfl, rfl⟩ | ⟨t, ht, rfl, rfl⟩ | ⟨t, ht, rfl, rfl⟩
  · exact ⟨by rw [hp, show 508928 = 262144 + 246784 from rfl, wH_hm1 (by decide)]; exact vHm_const hn _,
      by decide⟩
  · exact ⟨by rw [hp, show 780288 = 524288 + 256000 from rfl, wH_sha (by decide)]; exact vSha_const hn _,
      by decide⟩
  · exact ⟨by rw [hp, wH_unit (by decide)]; rfl, by decide⟩
  · refine ⟨?_, cs_lt _ _⟩
    rw [wH_cs hn, hs t (by omega)]; unfold inS; rw [ite_eq_left ht]
  · refine ⟨?_, cs_lt _ _⟩
    rw [wH_cs hn, h0 _ (by omega)]; unfold inH
    rw [ite_eq_right (by omega), ite_eq_left (by omega), Nat.add_sub_cancel_left]
  · refine ⟨?_, cs_lt _ _⟩
    rw [wH_cs hn, show 525824 + t = 524288 + (1536 + t) by omega, hs _ (by omega)]; unfold inS
    rw [ite_eq_right (by omega), ite_eq_left (by omega), Nat.add_sub_cancel_left]
  · refine ⟨?_, cs_lt _ _⟩
    rw [wH_cs hn, show 262656 + t = 262144 + (512 + t) by omega, h1 _ (by omega)]; unfold inH
    rw [ite_eq_right (by omega), ite_eq_left (by omega), Nat.add_sub_cancel_left]
  · have hl : 524840 ≤ leafH t ∧ leafH t < 524864 := by unfold leafH; split <;> omega
    refine ⟨?_, lt_trans hl.2 (by norm_num)⟩
    obtain ⟨i, hi⟩ := Nat.exists_eq_add_of_le (show 524288 ≤ leafH t by omega)
    rw [hi, hs i (by omega), inS_msg (by omega), wH_unit (by omega)]
    exact decide_eq_false (by omega)
  · refine ⟨?_, lt_of_lt_of_le (show 778240 + t < 780288 by omega) (by norm_num)⟩
    rw [Nat.zero_add, h0 _ (by omega), show 778240 + t = 524288 + (253952 + t) by omega, wH_sha (by omega)]; unfold inH
    rw [ite_eq_left ht, Nat.mul_zero, Nat.add_zero]
  · refine ⟨?_, lt_of_lt_of_le (show 778752 + t < 780288 by omega) (by norm_num)⟩
    rw [h1 _ (by omega), show 778752 + t = 524288 + (253952 + 512 * 1 + t) by omega, wH_sha (by omega)]; unfold inH
    rw [ite_eq_left ht]
  · have hr := outMsg_range ht
    have hf : 786432 ≤ outFrom t ∧ outFrom t ≠ 786688 ∧ outFrom t < 786690 := by unfold outFrom; split <;> omega
    refine ⟨?_, lt_trans hf.2.2 (by norm_num)⟩
    obtain ⟨i, hi⟩ := Nat.exists_eq_add_of_le (show 524288 ≤ outMsg t by omega)
    rw [hi, hs i (by omega), inS_msg (by omega), wH_unit hf.1]
    exact (decide_eq_false hf.2.1).symm

/-! ## Every row of the block -/

/-- What the trace's proof reads of the statement: its size, pin, unit, ranges and Δ. -/
structure ShapeH (st : Stmt) : Prop where
  kLog : st.c.kLog = 22
  pin : st.pin = PINH
  tmpl : st.c.tmpl = none
  unit : st.c.unit = UN
  ranges : st.c.ranges.toList.map (fun r => (r.kind, r.slotLog, r.pos0, r.count)) =
    [(Kind.net 2, 18, 0, 2), (Kind.net 1, 18, 2, 1), (Kind.net 0, 9, 1536, 1), (Kind.mask, 14, 49, 1)]
  unitRange : st.c.unitRange.count = 1 ∧ st.c.unitRange.slot 0 = 786432
  sha : (st.c.rangeOf st.c.shaNet).count = 1 ∧ (st.c.rangeOf st.c.shaNet).slotLog = 18 ∧
    (st.c.rangeOf st.c.shaNet).slot 0 = 524288
  hm : (st.c.rangeOf st.c.hmNet).count = 2 ∧ (st.c.rangeOf st.c.hmNet).slotLog = 18 ∧
    (st.c.rangeOf st.c.hmNet).slot 0 = 0 ∧ (st.c.rangeOf st.c.hmNet).slot 1 = 262144
  delta : st.da.toList = deltaOf copiesH

/-- The unit's columns by row: inputs and the constant read themselves, the outputs copy an input, the rest are empty. -/
theorem UN_rows : ∀ off < 512, (off < 16 ∨ off = 256) ∧ UN.a.row off = #[off] ∧ UN.b.row off = #[off] ∨
    (128 ≤ off ∧ off < 144) ∧ UN.a.row off = #[off - 128] ∧ UN.b.row off = #[256] ∨
    UN.a.row off = #[] ∧ UN.b.row off = #[] ∧ 16 ≤ off ∧ off ≠ 256 := by
  decide +kernel

section rowsHold

variable {st : Stmt} (L : FlockSoundness.Layout st) (regs : List (Model.Region st.c.kLog (st.m - st.c.kLog)))
  (S : ShapeH st) (hn : FixedNetsBuild)
include S hn

/-- **A row holds at `wH`** whose local rows multiply to its value, and which is a self row wherever Δ copies it. -/
theorem holds_at (o : Fin (2 ^ (L.model regs).nbl)) {r : Fin (2 ^ (L.model regs).kLog)} {b off : ℕ} {ra rb : Array ℕ}
    (h : EntriesAt st r.val b ra rb) (hr : r.val = b + off)
    (hself : ∀ s, (r.val, s) ∈ copiesH → ra = #[off] ∧ rb = #[off])
    (he : (xorRow (fun j => wH (b + j)) ra && xorRow (fun j => wH (b + j)) rb) = wH r.val) :
    ((L.model regs).A₀.mulVec ((L.model regs).block (zW wH (L.model regs).m) o)) r *
        ((L.model regs).B₀.mulVec ((L.model regs).block (zW wH (L.model regs).m) o)) r =
      (L.model regs).block (zW wH (L.model regs).m) o r := by
  by_cases hp : ∃ s, (r.val, s) ∈ copiesH
  · obtain ⟨s, hs⟩ := hp
    obtain ⟨rfl, rfl⟩ := hself s hs
    obtain ⟨hv, hlt⟩ := copiesH_vals hn hs
    refine holds_copy L regs S.kLog wH o h hr hlt (fun j => ?_) hv
    rw [deltaEntry_eq_count, S.delta, count_deltaOf_mem copiesH_nodup hs]
  · refine holds_free L regs S.kLog wH o h (fun j => ?_) he
    rw [deltaEntry_eq_count, S.delta, count_deltaOf_none (fun p hp' hx => hp ⟨p.2, by rw [← hx]; exact hp'⟩),
      Nat.cast_zero]

/-- **A slot of one of the verifier's two nets holds** where the values in it are the net's (`Holds`). -/
theorem holds_net (R : RowRanges st.c) (o : Fin (2 ^ (L.model regs).nbl)) {r : Fin (2 ^ (L.model regs).kLog)}
    {n s b off : ℕ} (hnn : n = st.c.shaNet ∨ n = st.c.hmNet) (hc : s < (st.c.rangeOf n).count)
    (hsl : (st.c.rangeOf n).slotLog = 18) (hb : (st.c.rangeOf n).slot s = b) (hr : r.val = b + off) (hoff : off < 262144)
    {l : Laid} {name : String}
    (hl : Net.ofRows name l.useful l.constPos l.inGroups l.outGroups l.ra l.rb = .ok (st.c.nets.getD n default).2)
    {v : ℕ → Bool} (hv : ∀ j < 262144, wH (b + j) = v j) (hh : Holds l v off)
    (hself : ∀ s, (r.val, s) ∈ copiesH → l.ra.getD off #[] = #[off] ∧ l.rb.getD off #[] = #[off]) :
    ((L.model regs).A₀.mulVec ((L.model regs).block (zW wH (L.model regs).m) o)) r *
        ((L.model regs).B₀.mulVec ((L.model regs).block (zW wH (L.model regs).m) o)) r =
      (L.model regs).block (zW wH (L.model regs).m) o r := by
  have hat : AtSlot st.c n s off r.val :=
    ⟨hc, by rw [hsl]; exact lt_of_lt_of_le hoff (by norm_num), by rw [hb]; exact hr⟩
  have h := entriesAt_net R hnn hat hl
  rw [hb] at h
  obtain ⟨-, ha, hbr, -⟩ := Net.ofRows_ok hl
  have hwid : (st.c.nets.getD n default).2.unitLog = 18 := (R.range (R.rowNet_lt hnn)).2.2.2.symm.trans hsl
  have hx : ∀ cs : Array ℕ, (∀ y ∈ cs.toList, y < 2 ^ (st.c.nets.getD n default).2.unitLog) →
      xorRow (fun j => wH (b + j)) cs = xorRow v cs := fun cs hcs =>
    xorRow_congr fun j hj => hv j (lt_of_lt_of_eq (hcs j hj) (by rw [hwid]; norm_num))
  refine holds_at L regs S hn o h hr hself ?_
  rw [hx _ (ofRows_cols_lt ha _), hx _ (ofRows_cols_lt hbr _), hr, hv off hoff]
  exact hh

/-- **Every row of the block holds** at `wH`. -/
theorem holds_block (R : RowRanges st.c) (o : Fin (2 ^ (L.model regs).nbl)) (r : Fin (2 ^ (L.model regs).kLog)) :
    ((L.model regs).A₀.mulVec ((L.model regs).block (zW wH (L.model regs).m) o)) r *
        ((L.model regs).B₀.mulVec ((L.model regs).block (zW wH (L.model regs).m) o)) r =
      (L.model regs).block (zW wH (L.model regs).m) o r := by
  have hrlt : r.val < 2 ^ st.c.kLog := r.isLt
  by_cases h1 : r.val < 262144
  · refine holds_net L regs S hn R o (Or.inr rfl) (s := 0) (by rw [S.hm.1]; omega) S.hm.2.1 S.hm.2.2.1
      (Nat.zero_add _).symm h1 (hmNet_ofRows R.rowNets) (v := vHm (inH 0))
      (fun j hj => by rw [Nat.zero_add]; exact wH_hm0 hj) (hm_rows hn (inH_past 0) _) fun s hs => ?_
    exact hmLaid_self (by have := copiesH_at hs; omega)
  by_cases h2 : r.val < 524288
  · have hoff : r.val - 262144 < 262144 := by omega
    refine holds_net L regs S hn R o (Or.inr rfl) (s := 1) (by rw [S.hm.1]; omega) S.hm.2.1 S.hm.2.2.2
      (show r.val = 262144 + (r.val - 262144) by omega) hoff (hmNet_ofRows R.rowNets) (v := vHm (inH 1))
      (fun j hj => wH_hm1 hj) (hm_rows hn (inH_past 1) _) fun s hs => ?_
    by_cases hc : r.val - 262144 = 246784
    · rw [hc]; exact hmLaid_const hn
    · exact hmLaid_self (by have := copiesH_at hs; omega)
  by_cases h3 : r.val < 786432
  · have hoff : r.val - 524288 < 262144 := by omega
    refine holds_net L regs S hn R o (Or.inl rfl) (s := 0) (by rw [S.sha.1]; omega) S.sha.2.1 S.sha.2.2
      (show r.val = 524288 + (r.val - 524288) by omega) hoff (shaNet_ofRows R.rowNets) (v := vSha inS)
      (fun j hj => wH_sha hj) (sha_rows hn inS_past _) fun s hs => ?_
    by_cases hc : r.val - 524288 = 256000
    · rw [hc]; exact shaLaid_const hn
    · exact shaLaid_self (by have := copiesH_at hs; omega)
  by_cases h4 : r.val < 786944
  · obtain ⟨off, hoff⟩ := Nat.exists_eq_add_of_le (show 786432 ≤ r.val by omega)
    have ho : off < 512 := by omega
    have hrow := UN_rows off ho
    have hul : 2 ^ st.c.unit.unitLog = 512 := by rw [S.unit]; rfl
    have h := entriesAt_unit L (L.built_flat S.tmpl) (s := 0) (off := off) (by rw [S.unitRange.1]; omega)
      (by rw [hul]; exact ho)
      (by rw [hul, S.unit]; rcases hrow with ⟨-, h, -⟩ | ⟨h', h, -⟩ | ⟨h, -⟩ <;> rw [h] <;> simp <;> omega)
      (by rw [hul, S.unit]; rcases hrow with ⟨-, -, h⟩ | ⟨-, -, h⟩ | ⟨-, h, -⟩ <;> rw [h] <;> simp <;> omega)
    rw [S.unitRange.2, ← hoff, S.unit] at h
    refine holds_at L regs S hn o h hoff (fun s hs => ?_) ?_
    · have := copiesH_at hs
      rcases hrow with ⟨-, h⟩ | ⟨h, -⟩ | ⟨-, -, h⟩
      · exact h
      · omega
      · omega
    · rw [hoff, wH_unit (by omega)]
      rcases hrow with ⟨-, h, h'⟩ | ⟨hb, h, h'⟩ | ⟨h, h', hb⟩
      · rw [h, h', xorRow_single, Bool.and_self, wH_unit (by omega)]
      · rw [h, h', xorRow_single, xorRow_single, wH_unit (i := 786432 + (off - 128)) (by omega),
          decide_eq_false (show ¬ 786432 + (off - 128) = 786688 by omega), Bool.false_and]
        exact (decide_eq_false (by omega)).symm
      · rw [h, h']
        exact (decide_eq_false (by omega)).symm
  have hw0 : wH r.val = false := by rw [wH_unit (by omega)]; exact decide_eq_false (by omega)
  by_cases h5 : 802816 ≤ r.val ∧ r.val < 819200
  · have hm : (Kind.mask, 14, 49, 1) ∈ st.c.ranges.toList.map (fun r => (r.kind, r.slotLog, r.pos0, r.count)) := by
      rw [S.ranges]; simp
    obtain ⟨M, hM, hf⟩ := List.mem_map.1 hm
    simp only [Prod.mk.injEq] at hf
    obtain ⟨hk, hs, hp, hc⟩ := hf
    refine holds_at L regs S hn o (entriesAt_mask L hM hk ?_ hrlt) (Nat.zero_add _).symm (fun _ _ => ⟨rfl, rfl⟩) ?_
    · unfold FlockLevel3.covers; rw [hs, hp, hc]; norm_num; omega
    · rw [xorRow_single, Bool.and_self, Nat.zero_add]
  · refine holds_at L regs S hn o (off := r.val) (entriesAt_gap fun M hM hc => ?_) (Nat.zero_add _).symm
      (fun s hs => absurd (copiesH_at hs) (by omega)) (by rw [hw0]; rfl)
    have hm := List.mem_map_of_mem (f := fun r : Range => (r.kind, r.slotLog, r.pos0, r.count)) hM
    rw [S.ranges] at hm
    unfold FlockLevel3.covers at hc
    simp only [List.mem_cons, Prod.mk.injEq, List.not_mem_nil, or_false] at hm
    rcases hm with ⟨-, a1, a2, a3⟩ | ⟨-, a1, a2, a3⟩ | ⟨-, a1, a2, a3⟩ | ⟨-, a1, a2, a3⟩ <;>
      rw [a1, a2, a3] at hc <;> norm_num at hc <;> omega

/-- **The trace satisfies the statement** at no public region. -/
theorem satisfies_block (R : RowRanges st.c) : (L.model []).Satisfies (zW wH (L.model []).m) := by
  refine ⟨fun o r => holds_block L [] S hn R o r, fun o => ?_, fun R hR => absurd hR List.not_mem_nil⟩
  rw [block_zW (S := L.model []) wH S.kLog]
  show (if wH st.pin then 1 else 0) = 1
  rw [S.pin, wH_pin hn]
  rfl

end rowsHold

end FlockArgument.Witness.Copy16
