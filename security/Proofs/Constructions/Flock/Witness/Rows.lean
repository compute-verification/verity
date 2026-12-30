module

public import Proofs.Flock.SessionLoop.Concrete.Trace

/-!
# A block's rows hold at given in-block values, slot by slot

`Trace.lean`'s reading of a flat statement whose Δ is a list of copies. A row's entries are the ranges' (`EntriesAt`: a slot's
local rows at its base) and Δ's (`deltaOf`: each copy a self pair and its source's). Where Δ skips a row, it holds when
the XORs over its local rows multiply to its value (`holds_free`); where Δ copies a self row from `src`, when the values
at the two agree (`holds_copy`). `sha_rows` and `hm_rows` are the first at every row of the verifier's two nets, for the
forward evaluation (`Total.laidVal`) from any inputs that are 0 past the input bits.
-/

@[expose] public section

set_option autoImplicit false

namespace FlockArgument.Witness.Rows

open _root_.Flock FlockLevel3 FlockSoundness FlockSoundness.Discharge.Hm
open _root_.Flock.HmNets hiding and
open FlockDeploy.Concrete FlockDeploy.Concrete.Trace
open Properties.Flock.Nets (FixedNetsBuild)

/-! ## Δ as a list of copies -/

/-- Δ's pairs of the copies `P`: for each `(x, src)`, `x`'s self pair and its source's. -/
def deltaOf (P : List (ℕ × ℕ)) : List (ℕ × ℕ) := P.flatMap fun p => [(p.1, p.1), (p.1, p.2)]

theorem deltaOf_append (P Q : List (ℕ × ℕ)) : deltaOf (P ++ Q) = deltaOf P ++ deltaOf Q := List.flatMap_append

theorem count_deltaOf_none {P : List (ℕ × ℕ)} {x : ℕ} (h : ∀ p ∈ P, p.1 ≠ x) (j : ℕ) :
    (deltaOf P).count (x, j) = 0 :=
  count_flatMap_zero fun p hp => by
    rw [count_pair, ite_eq_right (fun h' => h p hp h'.1), ite_eq_right (fun h' => h p hp h'.1)]

theorem count_deltaOf_mem : ∀ {P : List (ℕ × ℕ)}, (P.map Prod.fst).Nodup → ∀ {x s : ℕ}, (x, s) ∈ P → ∀ j : ℕ,
    (deltaOf P).count (x, j) = (if j = x then 1 else 0) + (if j = s then 1 else 0)
  | [], _, _, _, h, _ => absurd h List.not_mem_nil
  | p :: P, hn, x, s, h, j => by
    rw [List.map_cons, List.nodup_cons] at hn
    have hc : deltaOf (p :: P) = [(p.1, p.1), (p.1, p.2)] ++ deltaOf P := rfl
    rw [hc, List.count_append, count_pair]
    rcases List.mem_cons.1 h with h | h
    · subst h
      rw [count_deltaOf_none (fun q hq he => hn.1 (List.mem_map.2 ⟨q, hq, he⟩))]
      simp only [true_and, Nat.add_zero]
      rw [ite_flip x j, ite_flip s j]
    · have hne : p.1 ≠ x := fun he => hn.1 (List.mem_map.2 ⟨_, h, he.symm⟩)
      rw [count_deltaOf_mem hn.2 h, ite_eq_right (fun h' => hne h'.1), ite_eq_right (fun h' => hne h'.1)]
      omega

/-! ## A witness of one block's values -/

/-- The witness that holds the values `w` in every block of `2^22` bits. -/
def zW (w : ℕ → Bool) (m : ℕ) : Model.Witness m := fun a => if w (a.val % 2 ^ 22) then 1 else 0

theorem block_zW {S : Model.Statement} (w : ℕ → Bool) (hk : S.kLog = 22) (o : Fin (2 ^ S.nbl))
    (i : Fin (2 ^ S.kLog)) : S.block (zW w S.m) o i = if w i.val then 1 else 0 := by
  have hi : i.val < 2 ^ 22 := lt_of_lt_of_eq i.isLt (by rw [hk])
  show (if w ((o.val * 2 ^ S.kLog + i.val) % 2 ^ 22) then 1 else 0) = _
  rw [mod_block _ _ _ hk hi]

theorem chunkBit_zW {S : Model.Statement} (w : ℕ → Bool) (hk : S.kLog = 22) (o : Fin (2 ^ S.nbl)) {y : ℕ}
    (hy : y < 2 ^ 22) : chunkBit S (zW w S.m) o y = w y := by
  have hy' : y < 2 ^ S.kLog := lt_of_lt_of_eq hy (by rw [hk])
  rw [chunkBit_of_lt _ _ o hy', block_zW w hk]
  show FlockSoundness.bit (if w y then 1 else 0) = w y
  cases w y <;> rfl

/-! ## A row's entries -/

/-- The ranges' entries at column `x` are the local rows `ra` and `rb` at base `b`, inside the block. -/
structure EntriesAt (st : Stmt) (x b : ℕ) (ra rb : Array ℕ) : Prop where
  ea : ∀ j, rangesEntry st (slotEntryA st) x j = (((ra.toList.map (b + ·)).count j : ℕ) : ZMod 2)
  eb : ∀ j, rangesEntry st (slotEntryB st) x j = (((rb.toList.map (b + ·)).count j : ℕ) : ZMod 2)
  lt_a : ∀ y ∈ ra.toList.map (b + ·), y < 2 ^ st.c.kLog
  lt_b : ∀ y ∈ rb.toList.map (b + ·), y < 2 ^ st.c.kLog

variable {st : Stmt}

section holds

variable (L : FlockSoundness.Layout st) (regs : List (Model.Region st.c.kLog (st.m - st.c.kLog)))

/-- **A row Δ skips holds** where the XORs of the values over its local rows multiply to its own. -/
theorem holds_free (hk : st.c.kLog = 22) (w : ℕ → Bool) (o : Fin (2 ^ (L.model regs).nbl))
    {r : Fin (2 ^ (L.model regs).kLog)} {b : ℕ} {ra rb : Array ℕ} (h : EntriesAt st r.val b ra rb)
    (hd : ∀ j, deltaEntry st.da r.val j = 0)
    (he : (xorRow (fun j => w (b + j)) ra && xorRow (fun j => w (b + j)) rb) = w r.val) :
    ((L.model regs).A₀.mulVec ((L.model regs).block (zW w (L.model regs).m) o)) r *
        ((L.model regs).B₀.mulVec ((L.model regs).block (zW w (L.model regs).m) o)) r =
      (L.model regs).block (zW w (L.model regs).m) o r := by
  have hv : ∀ cs : Array ℕ, (∀ y ∈ cs.toList.map (b + ·), y < 2 ^ st.c.kLog) →
      xorRow (fun j => chunkBit (L.model regs) (zW w (L.model regs).m) o (b + j)) cs =
        xorRow (fun j => w (b + j)) cs := fun cs hcs =>
    xorRow_congr fun j hj => chunkBit_zW (S := L.model regs) w hk o
      (lt_of_lt_of_eq (hcs _ (List.mem_map_of_mem hj)) (by rw [hk]))
  refine netRow_holds (b := b) (ra := ra) (rb := rb) (fun j => ?_) (fun j => ?_) h.lt_a h.lt_b ?_
  · show rangesEntry st (slotEntryA st) r.val j.val + deltaEntry st.da r.val j.val = _
    rw [hd, add_zero, h.ea]
  · show rangesEntry st (slotEntryB st) r.val j.val + deltaEntry st.db r.val j.val = _
    rw [L.delta_b, hd, add_zero, h.eb]
  · rw [hv _ h.lt_a, hv _ h.lt_b, he]
    exact (chunkBit_zW (S := L.model regs) w hk o (lt_of_lt_of_eq r.isLt (by
      show 2 ^ st.c.kLog = 2 ^ 22; rw [hk]))).symm

/-- **A self row Δ copies from `src` holds** where the values at the two agree. -/
theorem holds_copy (hk : st.c.kLog = 22) (w : ℕ → Bool) (o : Fin (2 ^ (L.model regs).nbl))
    {r : Fin (2 ^ (L.model regs).kLog)} {b off src : ℕ} (h : EntriesAt st r.val b #[off] #[off]) (hr : r.val = b + off)
    (hs : src < 2 ^ 22)
    (hd : ∀ j, deltaEntry st.da r.val j = (((if j = r.val then 1 else 0) + (if j = src then 1 else 0) : ℕ) : ZMod 2))
    (he : w r.val = w src) :
    ((L.model regs).A₀.mulVec ((L.model regs).block (zW w (L.model regs).m) o)) r *
        ((L.model regs).B₀.mulVec ((L.model regs).block (zW w (L.model regs).m) o)) r =
      (L.model regs).block (zW w (L.model regs).m) o r := by
  have hs' : src < 2 ^ (L.model regs).kLog := lt_of_lt_of_eq hs (by show _ = 2 ^ st.c.kLog; rw [hk])
  have key : ∀ j : ℕ, (((((#[off] : Array ℕ).toList.map (b + ·)).count j : ℕ) : ZMod 2) +
      (((if j = r.val then 1 else 0) + (if j = src then 1 else 0) : ℕ) : ZMod 2)) = if j = src then 1 else 0 := by
    intro j
    have e : ((#[off] : Array ℕ).toList.map (b + ·)).count j = if r.val = j then 1 else 0 := by
      rw [hr]; simp [List.count_cons]
    rw [e]
    split_ifs <;> first | decide | (exfalso; omega)
  have hrow : CopyRow (L.model regs) r ⟨src, hs'⟩ := by
    refine ⟨fun j => ?_, fun j => ?_⟩
    · show rangesEntry st (slotEntryA st) r.val j.val + deltaEntry st.da r.val j.val = _
      rw [h.ea, hd, key]
      exact if_congr ⟨fun h => Fin.ext h, fun h => congrArg Fin.val h⟩ rfl rfl
    · show rangesEntry st (slotEntryB st) r.val j.val + deltaEntry st.db r.val j.val = _
      rw [L.delta_b, h.eb, hd, key]
      exact if_congr ⟨fun h => Fin.ext h, fun h => congrArg Fin.val h⟩ rfl rfl
  refine copyRow_holds hrow ?_
  rw [block_zW (S := L.model regs) w hk, block_zW (S := L.model regs) w hk, he]

end holds

/-! ## Local rows by place -/

/-- A row of a slot of one of the verifier's two nets. -/
theorem entriesAt_net (R : RowRanges st.c) {n s off x : ℕ} (hn : n = st.c.shaNet ∨ n = st.c.hmNet)
    (hat : AtSlot st.c n s off x) {l : _root_.Flock.HmNets.Laid} {name : String}
    (hl : Net.ofRows name l.useful l.constPos l.inGroups l.outGroups l.ra l.rb = .ok (st.c.nets.getD n default).2) :
    EntriesAt st x ((st.c.rangeOf n).slot s) (l.ra.getD off #[]) (l.rb.getD off #[]) := by
  obtain ⟨hm, hkd, -, hsl⟩ := R.range (R.rowNet_lt hn)
  have h32 : (st.c.nets.getD n default).2.unitLog ≤ 32 := by
    rw [← hsl]; exact le_trans (hat.slotLog_le R.bound hm) R.kLog
  have hw : 2 ^ (st.c.nets.getD n default).2.unitLog ≤ 2 ^ 32 := Nat.pow_le_pow_right (by norm_num) h32
  obtain ⟨-, ha, hb, -, -, -, -, -, -, -, -, -, hlk, -⟩ := Net.ofRows_ok hl
  have hla : ∀ y ∈ (l.ra.getD off #[]).toList, y < 2 ^ (st.c.rangeOf n).slotLog := by
    rw [hsl]; exact ofRows_cols_lt ha off
  have hlb : ∀ y ∈ (l.rb.getD off #[]).toList, y < 2 ^ (st.c.rangeOf n).slotLog := by
    rw [hsl]; exact ofRows_cols_lt hb off
  have hcl : ∀ rr : Array ℕ, (∀ y ∈ rr.toList, y < 2 ^ (st.c.rangeOf n).slotLog) →
      ∀ y ∈ rr.toList.map ((st.c.rangeOf n).slot s + ·), y < 2 ^ st.c.kLog := fun rr hrr y hy => by
    obtain ⟨y', hy', rfl⟩ := List.mem_map.1 hy
    exact AtSlot.lt R.bound hm ⟨hat.1, hrr y' hy', rfl⟩
  refine ⟨fun j => ?_, fun j => ?_, hcl _ hla, hcl _ hlb⟩
  · rw [rangesEntry_at R.disj hm hkd hat, ← count_slot _ hla j]
    refine if_congr Iff.rfl ?_ rfl
    show sparseEntry (st.c.nets.getD n default).2.a off _ = _
    rw [sparseEntry_ofRows ha, ofRows_row ha hw]
  · rw [rangesEntry_at R.disj hm hkd hat, ← count_slot _ hlb j]
    refine if_congr Iff.rfl ?_ rfl
    show sparseEntry (st.c.nets.getD n default).2.b off _ + lookupEntry (st.c.nets.getD n default).2.lookup off _ = _
    rw [hlk, sparseEntry_ofRows hb, ofRows_row hb hw]
    simp [lookupEntry]

/-- A row of a unit slot, the unit a built net whose columns lie in its slot. -/
theorem entriesAt_unit (L : FlockSoundness.Layout st) (hU : Built st.c.unit) {s off : ℕ} (hs : s < st.c.unitRange.count)
    (hoff : off < 2 ^ st.c.unit.unitLog) (hla : ∀ y ∈ (st.c.unit.a.row off).toList, y < 2 ^ st.c.unit.unitLog)
    (hlb : ∀ y ∈ (st.c.unit.b.row off).toList, y < 2 ^ st.c.unit.unitLog) :
    EntriesAt st (st.c.unitRange.slot s + off) (st.c.unitRange.slot s) (st.c.unit.a.row off) (st.c.unit.b.row off) := by
  have hsl := L.unit_slotLog
  have hcl : ∀ rr : Array ℕ, (∀ y ∈ rr.toList, y < 2 ^ st.c.unit.unitLog) →
      ∀ y ∈ rr.toList.map (st.c.unitRange.slot s + ·), y < 2 ^ st.c.kLog := fun rr h y hy => by
    obtain ⟨x, hx, rfl⟩ := List.mem_map.1 hy
    exact L.unit_slot_lt hs (h x hx)
  refine ⟨fun j => ?_, fun j => ?_, hcl _ hla, hcl _ hlb⟩
  · rw [L.rangesEntry_unit hs hoff, ← count_slot (r := st.c.unitRange) _ (by rw [hsl]; exact hla) j, hsl]
    refine if_congr Iff.rfl ?_ rfl
    show sparseEntry st.c.unit.a off _ = _
    rw [sparseEntry_built_a hU]
  · rw [L.rangesEntry_unit hs hoff, ← count_slot (r := st.c.unitRange) _ (by rw [hsl]; exact hlb) j, hsl]
    refine if_congr Iff.rfl ?_ rfl
    show sparseEntry st.c.unit.b off _ + lookupEntry st.c.unit.lookup off _ = _
    rw [sparseEntry_built_b hU, L.unit_lookup]
    simp [lookupEntry]

/-- A row of the mask's slot reads itself. -/
theorem entriesAt_mask (L : FlockSoundness.Layout st) {R : Range} (hR : R ∈ st.c.ranges.toList) (hkd : R.kind = .mask) {x : ℕ}
    (hc : FlockLevel3.covers R x) (hx : x < 2 ^ st.c.kLog) : EntriesAt st x 0 #[x] #[x] := by
  have key : ∀ e : Kind → ℕ → ℕ → ZMod 2, (∀ i i', e .mask i i' = if i = i' then 1 else 0) → ∀ j : ℕ,
      rangesEntry st e x j = ((((#[x] : Array ℕ).toList.map (0 + ·)).count j : ℕ) : ZMod 2) := by
    intro e he j
    have e2 : ((#[x] : Array ℕ).toList.map (0 + ·)).count j = if x = j then 1 else 0 := by simp [List.count_cons]
    rw [rangesEntry_of_covers L.disj hR hc e j, hkd, he, e2]
    by_cases hj : j = x
    · subst hj; simp
    · rw [ite_eq_right (Ne.symm hj)]
      by_cases hq : j / 2 ^ R.slotLog = x / 2 ^ R.slotLog
      · rw [ite_eq_left hq, ite_eq_right, Nat.cast_zero]
        intro hm'
        exact hj (by rw [← Nat.div_add_mod j (2 ^ R.slotLog), ← Nat.div_add_mod x (2 ^ R.slotLog), hq, hm'])
      · rw [ite_eq_right hq, Nat.cast_zero]
  have hl : ∀ y ∈ (#[x] : Array ℕ).toList.map (0 + ·), y < 2 ^ st.c.kLog := fun y hy => by
    simp at hy; omega
  exact ⟨key _ fun _ _ => rfl, key _ fun _ _ => rfl, hl, hl⟩

/-- A row outside every range is empty. -/
theorem entriesAt_gap {x : ℕ} (hc : ∀ R ∈ st.c.ranges.toList, ¬ FlockLevel3.covers R x) : EntriesAt st x 0 #[] #[] :=
  ⟨fun j => (rangesEntry_outside hc _ j).trans (by simp), fun j => (rangesEntry_outside hc _ j).trans (by simp),
    by simp, by simp⟩

/-! ## The verifier's two nets at their forward evaluation -/

/-- The `sha512x3` net's column values from the inputs `x`. -/
def vSha (x : ℕ → Bool) : ℕ → Bool :=
  Total.laidVal (compression3.run St.empty).2 SHA_IN SHA_OUT (compression3.run St.empty).1.2.flatten.toArray x

/-- The `hm96` net's column values from the inputs `x`. -/
def vHm (x : ℕ → Bool) : ℕ → Bool :=
  Total.laidVal ((hm96Row Hm96.Default512.key).run St.empty).2 HM_IN HM_OUT
    ((hm96Row Hm96.Default512.key).run St.empty).1.2.2.2.toArray x

theorem vSha_in {x : ℕ → Bool} {i : ℕ} (h : i < 8192) : vSha x i = x i :=
  Total.laidVal_input (by rw [inRows_SHA_IN]; exact h)

theorem vHm_in {x : ℕ → Bool} {i : ℕ} (h : i < 4096) : vHm x i = x i :=
  Total.laidVal_input (by rw [inRows_HM_IN]; exact h)

theorem vSha_const (hn : FixedNetsBuild) (x : ℕ → Bool) : vSha x 256000 = true := by
  rw [← shaLaid_constPos hn]; exact (Total.sha_total x).1

theorem vHm_const (hn : FixedNetsBuild) (x : ℕ → Bool) : vHm x 246784 = true := by
  have h := (Total.hm_total x).1
  rw [hmLaid_constPos hn] at h
  exact h

/-- **The `hm96` net's constant row reads itself.** -/
theorem hmLaid_const (hn : FixedNetsBuild) :
    (HmNets.hmLaid ()).ra.getD 246784 #[] = #[246784] ∧ (HmNets.hmLaid ()).rb.getD 246784 #[] = #[246784] := by
  obtain ⟨-, -, -, -, -, -, -, -, ha, hb, -⟩ := Net.ofRows_ok hn.2.2.2.1
  rw [hmLaid_constPos hn] at ha hb
  exact ⟨ha, hb⟩

/-- A row `(ra, rb)` holds at the values `v`, its own `v i`. -/
def Holds (l : Laid) (v : ℕ → Bool) (i : ℕ) : Prop :=
  (xorRow v (l.ra.getD i #[]) && xorRow v (l.rb.getD i #[])) = v i

theorem holds_self {l : Laid} {v : ℕ → Bool} {i : ℕ} (h : l.ra.getD i #[] = #[i] ∧ l.rb.getD i #[] = #[i]) :
    Holds l v i := by
  unfold Holds; rw [h.1, h.2, xorRow_single, Bool.and_self]

theorem holds_empty {l : Laid} {v : ℕ → Bool} {i : ℕ} (h : l.ra.getD i #[] = #[] ∧ l.rb.getD i #[] = #[])
    (hv : v i = false) : Holds l v i := by
  unfold Holds; rw [h.1, h.2, hv]; rfl

/-- Every row holds at `v` where the rows below `n` and row `c` read themselves, those from `m` to `c` hold, and those
between `n` and `m` and past `c` are empty at values 0. -/
theorem holds_by {l : Laid} {v : ℕ → Bool} {n m c : ℕ}
    (hs : ∀ i, i < n ∨ i = c → l.ra.getD i #[] = #[i] ∧ l.rb.getD i #[] = #[i])
    (he : ∀ i, n ≤ i ∧ i < m ∨ c < i → (l.ra.getD i #[] = #[] ∧ l.rb.getD i #[] = #[]) ∧ v i = false)
    (hc : ∀ i, m ≤ i → i < c → Holds l v i) (i : ℕ) : Holds l v i := by
  by_cases h1 : i < n ∨ i = c
  · exact holds_self (hs i h1)
  by_cases h2 : n ≤ i ∧ i < m ∨ c < i
  · exact holds_empty (he i h2).1 (he i h2).2
  · exact hc i (by omega) (by omega)

/-- **Every row of the `sha512x3` net holds** at its forward evaluation from inputs that are 0 past the input bits. -/
theorem sha_rows (hn : FixedNetsBuild) {x : ℕ → Bool} (hx : ∀ i, 4608 ≤ i → x i = false) :
    ∀ i, Holds (HmNets.shaLaid ()) (vSha x) i :=
  holds_by (n := 4608) (m := 8192) (c := 256000)
    (fun i h => h.elim shaLaid_self fun h => h ▸ shaLaid_const hn)
    (fun i h => h.elim (fun h => ⟨shaLaid_gap h.1 h.2, (vSha_in h.2).trans (hx i h.1)⟩) fun h =>
      ⟨⟨getD_past (by rw [hn.1.1]; omega), getD_past (by rw [hn.1.2.1]; omega)⟩,
        laidVal_past sha_outs (by rw [sha_end hn]; omega)⟩)
    fun i h h' => (Total.sha_total x).2 i (by rw [inRows_SHA_IN]; exact h) (by rw [shaLaid_constPos hn]; exact h')

/-- **Every row of the `hm96` net holds** at its forward evaluation from inputs that are 0 past the input bits. -/
theorem hm_rows (hn : FixedNetsBuild) {x : ℕ → Bool} (hx : ∀ i, 3072 ≤ i → x i = false) :
    ∀ i, Holds (HmNets.hmLaid ()) (vHm x) i :=
  holds_by (n := 3072) (m := 4096) (c := 246784)
    (fun i h => h.elim hmLaid_self fun h => h ▸ hmLaid_const hn)
    (fun i h => h.elim (fun h => ⟨hmLaid_gap h.1 h.2, (vHm_in h.2).trans (hx i h.1)⟩) fun h =>
      ⟨⟨getD_past (by rw [hn.2.1]; omega), getD_past (by rw [hn.2.2.1]; omega)⟩,
        laidVal_past hm_outs (by rw [hm_end hn]; show 246784 < i; omega)⟩)
    fun i h h' => (Total.hm_total x).2 i (by rw [inRows_HM_IN]; exact h) (by rw [hmLaid_constPos hn]; exact h')

end FlockArgument.Witness.Rows
