import Proofs.Constructions.FlockTyped.OpeningLaw
import Proofs.Constructions.FlockTyped.Hidden
import constructions.FlockTyped.OpeningHiddenProver

/-! Level 0's hidden rows, read by the masked check, at a field of characteristic 2: each opened row's lanes folded at
the lane coins, with what the pair and the padding add (`blindSum`), is the blinded word's encoding at the row's
position, the paddings cancelling (`hidden_row_value`). -/
set_option autoImplicit false
namespace Constructions.FlockTyped
open Finset

variable {F : Type} [Field F] [CharP F 2] [Extension F] (ω : ℕ → F) (c : F) (pack : Word → F) (unpack : F → Word)

/-- The encoding of a lane of a level's 2^cols columns at the domain's point p. -/
def encAt (lv : Level) (v : ℕ → F) (p : ℕ) : F :=
  ∑ cc ∈ range (2 ^ lv.cols), v cc * xhat ω (svTable ω (lv.cols + 1)) lv.cols p cc

omit [CharP F 2] [Extension F] in
theorem codeRow_getElem {α : Type} (u : F → α) (lv : Level) (g : ℕ → F) (p : ℕ) {l : ℕ} (hl : l < 2 ^ lv.lanes) :
    (codeRow ω u lv g p)[l]? = some (u (encAt ω lv (fun cc => g (cc * 2 ^ lv.lanes + l)) p)) := by
  simp [codeRow, hl, foldl_range, encAt]

omit [CharP F 2] [Extension F] in
/-- **A hidden row's entry**: lane l's encoding, the table's or an extra lane's, plus its padding's codeword. -/
theorem hidden_pack (lv : Level) (bl : Blinds F) (g : ℕ → F) (p : ℕ) (hpack : ∀ e, pack (unpack e) = e) {l : ℕ}
    (hl : l < 2 ^ lv.lanes + extraLanes) :
    pack ((hiddenRow ω c unpack lv bl g p).getD l fun _ => false) =
      (if l < 2 ^ lv.lanes then encAt ω lv (fun cc => g (cc * 2 ^ lv.lanes + l)) p
        else encAt ω lv (bl.extra (l - 2 ^ lv.lanes)) p) + padAt ω 0 c lv.cols (bl.lane lv l) p := by
  have hlen : (codeRow ω id lv g p ++ codeRow ω id { lv with lanes := 2 } bl.table p).length =
      2 ^ lv.lanes + extraLanes := by simp [codeRow_length, extraLanes]
  have hl' : l < (codeRow ω id lv g p ++ codeRow ω id { lv with lanes := 2 } bl.table p).length := by rw [hlen]; exact hl
  simp only [hiddenRow, List.getD_eq_getElem?_getD, List.getElem?_map, List.getElem?_zipIdx, List.getElem?_eq_getElem hl',
    Option.map_some, Option.getD_some, hpack, Nat.zero_add]
  congr 1
  split_ifs with h
  · have := codeRow_getElem ω id lv g p h
    rw [List.getElem_append_left (by rw [codeRow_length]; exact h)]
    simpa [List.getElem?_eq_getElem (show l < (codeRow ω id lv g p).length by rw [codeRow_length]; exact h)] using this
  · have he : l - 2 ^ lv.lanes < 2 ^ ({ lv with lanes := 2 } : Level).lanes := by
      simp only [extraLanes] at hl; show l - 2 ^ lv.lanes < 4; omega
    have := codeRow_getElem ω id { lv with lanes := 2 } bl.table p he
    rw [List.getElem_append_right (by rw [codeRow_length]; omega)]
    simp only [codeRow_length] at this ⊢
    rw [List.getElem?_eq_getElem (by rw [codeRow_length]; exact he)] at this
    simp only [Option.some.injEq, id] at this
    rw [this]
    unfold encAt
    refine sum_congr rfl fun cc _ => ?_
    simp only [Blinds.table, extraLanes]
    congr 2
    · show (cc * 2 ^ 2 + (l - 2 ^ lv.lanes)) % 4 = l - 2 ^ lv.lanes; simp only [extraLanes] at hl; omega
    · show (cc * 2 ^ 2 + (l - 2 ^ lv.lanes)) / 4 = cc; simp only [extraLanes] at hl; omega

/-! ## The padding -/

/-- X'_i at p: the novel basis's i-th polynomial over cols + 1 bits; and the padding's factor c + Ŵ_cols. -/
def padBasis (cols p i : ℕ) : F := xhat ω (svTable ω (cols + 1)) (cols + 1) p i
def padFactor (cols p : ℕ) : F := c + (whats ω (svTable ω (cols + 1)) p (cols + 1)).getD cols 0

omit [CharP F 2] [Extension F] in
theorem padAt_range (cols n : ℕ) (f : ℕ → F) (p : ℕ) :
    padAt ω (0 : F) c cols ((List.range n).map f) p = (∑ i ∈ range n, f i * padBasis ω cols p i) * padFactor ω c cols p := by
  simp only [padAt, range_zipIdx, List.foldl_map]
  rw [foldl_range]; rfl

theorem padAt_range_wide (cols n : ℕ) (f : ℕ → Wide F) (p : ℕ) :
    padAt ω (0 : Wide F) c cols ((List.range n).map f) p =
      (∑ i ∈ range n, f i * Wide.ofE (padBasis ω cols p i)) * Wide.ofE (padFactor ω c cols p) := by
  simp only [padAt, range_zipIdx, List.foldl_map, smul_ofE]
  rw [foldl_range]; rfl

/-- **The padding's combination encodes the lanes' paddings combined**: at the lanes' coins and the pair's. -/
theorem padding_padAt (lv : Level) (bl : Blinds F) (rep : ℕ) (fold : List (Wide F)) (ρ : Wide F × Wide F) (p : ℕ) :
    padAt ω (0 : Wide F) c lv.cols (bl.padding lv rep fold ρ) p =
      ∑ l ∈ range (2 ^ lv.lanes), eqList fold l * Wide.ofE (padAt ω 0 c lv.cols (bl.lane lv l) p) +
        ρ.1 * Wide.ofE (padAt ω 0 c lv.cols (bl.lane lv (2 ^ lv.lanes + 2 * rep)) p) +
        ρ.2 * Wide.ofE (padAt ω 0 c lv.cols (bl.lane lv (2 ^ lv.lanes + 2 * rep + 1)) p) := by
  simp only [Blinds.padding, Blinds.lane, padAt_range_wide, padAt_range, foldl_sum, range_sum, smul_ofE, ofE_mul,
    ofE_sum]
  simp only [add_mul, Finset.sum_add_distrib, Finset.sum_mul, Finset.mul_sum]
  rw [Finset.sum_comm (s := range lv.tPad)]
  have e : ∀ (a b x y : Wide F), a * b * x * y = a * (b * x * y) := fun _ _ _ _ => by ring
  simp only [e]
  ring

/-! ## A row's value -/

/-- The blinded word: the folded word plus the pair's lanes at the pair's coins. -/
def blindedWord (lv : Level) (bl : Blinds F) (rep : ℕ) (g : ℕ → F) (fold : List (Wide F)) (ρ : Wide F × Wide F) :
    ℕ → Wide F := fun cc =>
  foldLow lv.lanes (fun i => fold.getD i.val 0) (Wide.ofE ∘ g) cc + bl.word (2 * rep) cc * ρ.1 +
    bl.word (2 * rep + 1) cc * ρ.2

/-- **A hidden row's value**: its lanes at the lane coins, its pair at the pair's coins and the padding's combination
    make the blinded word's encoding at the row's position. -/
theorem hidden_row_value (lv : Level) (bl : Blinds F) (rep : ℕ) (g : ℕ → F) (fold : List (Wide F))
    (ρ : Wide F × Wide F) (p : ℕ) (hpack : ∀ e, pack (unpack e) = e) (hrep : rep < 2) (hfold : fold.length = lv.lanes) :
    let row := hiddenRow ω c unpack lv bl g p
    let entry := fun i => pack (row.getD i fun _ => false)
    ∑ l ∈ range (2 ^ lv.lanes), eqList fold l * Wide.ofE (entry l) + ρ.1 * Wide.ofE (entry (2 ^ lv.lanes + 2 * rep)) +
        ρ.2 * Wide.ofE (entry (2 ^ lv.lanes + 2 * rep + 1)) + padAt ω (0 : Wide F) c lv.cols (bl.padding lv rep fold ρ) p =
      ∑ cc ∈ range (2 ^ lv.cols), Wide.ofE (xhat ω (svTable ω (lv.cols + 1)) lv.cols p cc) *
        blindedWord lv bl rep g fold ρ cc := by
  intro row entry
  have hL : ∀ l ∈ range (2 ^ lv.lanes), entry l = encAt ω lv (fun cc => g (cc * 2 ^ lv.lanes + l)) p +
      padAt ω 0 c lv.cols (bl.lane lv l) p := fun l hl => by
    rw [mem_range] at hl
    rw [show entry l = _ from hidden_pack ω c pack unpack lv bl g p hpack (l := l) (by simp only [extraLanes]; omega)]
    simp only [hl, ↓reduceIte]
  have hE : ∀ e < 4, entry (2 ^ lv.lanes + e) = encAt ω lv (bl.extra e) p +
      padAt ω 0 c lv.cols (bl.lane lv (2 ^ lv.lanes + e)) p := fun e he => by
    rw [show entry (2 ^ lv.lanes + e) = _ from hidden_pack ω c pack unpack lv bl g p hpack (l := 2 ^ lv.lanes + e)
      (by simp only [extraLanes]; omega)]
    simp only [show ¬2 ^ lv.lanes + e < 2 ^ lv.lanes by omega, ↓reduceIte, Nat.add_sub_cancel_left]
  rw [sum_congr rfl fun l hl => by rw [hL l hl], hE (2 * rep) (by omega),
    show 2 ^ lv.lanes + 2 * rep + 1 = 2 ^ lv.lanes + (2 * rep + 1) by ring, hE (2 * rep + 1) (by omega),
    padding_padAt, show 2 ^ lv.lanes + 2 * rep + 1 = 2 ^ lv.lanes + (2 * rep + 1) by ring]
  -- the paddings cancel
  have two : ∀ x : Wide F, x + x = 0 := fun x => by rw [← two_mul, wide_two, zero_mul]
  simp only [ofE_add, mul_add, Finset.sum_add_distrib]
  set P := ∑ l ∈ range (2 ^ lv.lanes), eqList fold l * Wide.ofE (padAt ω 0 c lv.cols (bl.lane lv l) p)
  set P₀ := ρ.1 * Wide.ofE (padAt ω 0 c lv.cols (bl.lane lv (2 ^ lv.lanes + 2 * rep)) p)
  set P₁ := ρ.2 * Wide.ofE (padAt ω 0 c lv.cols (bl.lane lv (2 ^ lv.lanes + (2 * rep + 1))) p)
  have cancel : ∀ a b d : Wide F, a + P + (b + P₀) + (d + P₁) + (P + P₀ + P₁) = a + b + d := fun a b d => by
    linear_combination P * wide_two (F := F) + P₀ * wide_two (F := F) + P₁ * wide_two (F := F)
  rw [cancel]
  -- the encodings, column by column
  simp only [blindedWord, mul_add, Finset.sum_add_distrib, foldLow_eq, Finset.mul_sum, encAt, ofE_sum, ofE_mul,
    eqList_getD fold hfold, Blinds.word, Function.comp]
  rw [Finset.sum_comm (s := range (2 ^ lv.lanes))]
  congr 1
  congr 1
  · refine sum_congr rfl fun cc _ => sum_congr rfl fun l _ => ?_
    rw [show l + 2 ^ lv.lanes * cc = cc * 2 ^ lv.lanes + l by ring]; ring
  · refine sum_congr rfl fun cc _ => ?_; ring
  · refine sum_congr rfl fun cc _ => ?_; ring

/-! ## The queries -/

section queries
variable {Digest : Type} [Inhabited Digest] [DecidableEq Digest] (node : Digest → Digest → Digest)
  (leaf : List Word → List Bool → Digest) (saltBits : ℕ) (low : F → ℕ)

omit [CharP F 2] in
/-- **The answers open**: for rows of `width` words, every query of a level's commitment opens to its cap. -/
theorem rows_paths (lv : Level) (row : ℕ → List Word) (ss : List (List Bool)) (q : QueryCoins F) (width : ℕ)
    (hcap : lv.cap ≤ lv.d) (hss : ss.length = 2 ^ lv.d) (hsalt : ∀ s ∈ ss, s.length = saltBits)
    (hrow : ∀ p < 2 ^ lv.d, (row p).length = width) :
    pathsAt node leaf saltBits width lv (commitRows node leaf lv row ss).2 (positions low lv q.queries)
      (ask ω low lv (commitRows node leaf lv row ss).1 q).2 = true := by
  have pos_lt := positions_lt low lv q.queries
  simp only [pathsAt, ask, commitRows, layersUp_last, zip_maps, List.length_map, Bool.and_eq_true, beq_iff_eq,
    List.all_map, List.all_eq_true, Function.comp]
  set rows := (List.range (2 ^ lv.d)).map row
  set bottom := (List.range (2 ^ lv.d)).map fun p => leaf (rows.getD p []) (ss.getD p [])
  have hb : bottom.length = 2 ^ lv.d := by simp [bottom]
  have hrow' : ∀ p < 2 ^ lv.d, (rows.getD p []).length = width := fun p hp => by
    simp [rows, List.getD_eq_getElem?_getD, hp, hrow p hp]
  have hleaf : ∀ p < 2 ^ lv.d, bottom.getD p default = leaf (rows.getD p []) (ss.getD p []) := fun p hp => by
    simp [bottom, List.getD_eq_getElem?_getD, hp]
  refine ⟨⟨⟨⟨?_, trivial⟩, trivial⟩, trivial⟩, fun p hp => ?_⟩
  · rw [iterate_length node lv.d bottom hb _ (by omega), show lv.d - (lv.d - lv.cap) = lv.cap by omega]
  have hp' := pos_lt p hp
  have hk : p >>> (lv.d - lv.cap) < ((above node)^[lv.d - lv.cap] bottom).length := by
    rw [iterate_length node lv.d bottom hb _ (by omega), Nat.shiftRight_eq_div_pow]
    exact Nat.div_lt_of_lt_mul (by rw [← pow_add, show lv.d - lv.cap + (lv.d - (lv.d - lv.cap)) = lv.d by omega]; exact hp')
  simp only [opens, Bool.and_eq_true, beq_iff_eq]
  refine ⟨⟨⟨hrow' p hp', by simp [siblings]⟩, ?_⟩, ?_⟩
  · refine hsalt _ ?_
    rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem (show p < ss.length by omega), Option.getD_some]
    exact List.getElem_mem _
  · have hc := climb_siblings node lv.d (lv.d - lv.cap) (by omega) bottom hb hp' _ le_rfl
    have hget : ((above node)^[lv.d - lv.cap] bottom).getD (p >>> (lv.d - lv.cap)) default =
        ((above node)^[lv.d - lv.cap] bottom)[p >>> (lv.d - lv.cap)] := by
      rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hk, Option.getD_some]
    rw [hleaf p hp', hget] at hc
    rw [List.getElem?_eq_getElem hk]
    simp only [hc, decide_true]

theorem enforced_sum (fold : List (Wide F)) (alpha : List F) (rows : List (List Word)) :
    enforced pack fold alpha rows = (rows.zipIdx.map fun x =>
      (x.1.zipIdx.map fun y => eqList fold y.2 * Wide.ofE (pack y.1)).sum * Wide.ofE (eqList alpha x.2)).sum := by
  simp only [enforced, smul_ofE]
  rw [foldl_sum, zero_add]
  congr 1
  refine List.map_congr_left fun x _ => ?_
  rw [foldl_sum, zero_add]

omit [CharP F 2] [Extension F] in
theorem take_zipIdx (row : List Word) (L : ℕ) (hL : L ≤ row.length) :
    (row.take L).zipIdx = (List.range L).map fun l => (row.getD l fun _ => false, l) := by
  apply List.ext_getElem (by simp; omega)
  intro i h₁ h₂
  simp at h₂
  simp [List.getElem_zipIdx, List.getD_eq_getElem?_getD, List.getElem?_eq_getElem (show i < row.length by omega)]

omit [Field F] [CharP F 2] [Extension F] in
theorem zip_map_self {α β : Type} (f : α → β) : ∀ l : List α, (l.map f).zip l = l.map fun a => (f a, a)
  | [] => rfl
  | a :: l => by simp [zip_map_self f l]

/-- **Level 0's hidden queries' law**: on salts of the level's sizes, lane coins of its many and a repetition below two,
    where `pack` reads back what `unpack` writes, the answers open to the hidden cap at rows of `extraLanes` words more,
    the asked weight is the consistency weight, and the sum the check reads of the rows cut to their lanes, with what
    the pair and the padding add, is the next table's against it: the blinded word, split. -/
theorem hidden_ask (lv : Level) (bl : Blinds F) (rep : ℕ) (g : ℕ → F) (ss : List (List Bool)) (fold : List (Wide F))
    (q : QueryCoins F) (ρ : Wide F × Wide F) (hcap : lv.cap ≤ lv.d) (hss : ss.length = 2 ^ lv.d)
    (hsalt : ∀ s ∈ ss, s.length = saltBits) (hfold : fold.length = lv.lanes) (hpack : ∀ e, pack (unpack e) = e)
    (hrep : rep < 2) :
    let cm := commitRows node leaf lv (hiddenRow ω c unpack lv bl g) ss
    let o := (ask ω low lv cm.1 q).2
    pathsAt node leaf saltBits (2 ^ lv.lanes + extraLanes) lv cm.2 (positions low lv q.queries) o = true ∧
      (ask ω low lv cm.1 q).1 = consistency ω lv (positions low lv q.queries) q.alpha ∧
      Wide.lift (A := F) (enforced pack fold q.alpha (o.rows.map (·.take (2 ^ lv.lanes)))) +
          blindSum ω pack c lv rep ρ (bl.padding lv rep fold ρ) (positions low lv q.queries) q.alpha o.rows =
        (⟨2 ^ (lv.cols + 1), Wide.ofE ∘ splitOf (blindedWord lv bl rep g fold ρ),
          consistency ω lv (positions low lv q.queries) q.alpha⟩ : Front F).inner := by
  intro cm o
  have pos_lt := positions_lt low lv q.queries
  have hlen : ∀ p, (hiddenRow ω c unpack lv bl g p).length = 2 ^ lv.lanes + extraLanes := fun p =>
    (hiddenRow_correct ω c pack unpack lv bl g p hpack).1
  refine ⟨rows_paths ω node leaf saltBits low lv _ ss q _ hcap hss hsalt fun p _ => hlen p, rfl, ?_⟩
  set pos := positions low lv q.queries
  have hrows : o.rows = pos.map (hiddenRow ω c unpack lv bl g) := by
    show pos.map (((List.range (2 ^ lv.d)).map (hiddenRow ω c unpack lv bl g)).getD · []) = _
    exact List.map_congr_left fun p hp => by simp [List.getD_eq_getElem?_getD, pos_lt p hp]
  have hlift : ∀ a : Wide F, Wide.lift (A := F) a = a := fun a => by ext <;> simp [Wide.lift, Sent.zero]
  set X := fun p cc => xhat ω (svTable ω (lv.cols + 1)) lv.cols p cc
  set V : ℕ → Wide F := fun cc => Wide.ofE ((pos.zipIdx.map fun x => eqList q.alpha x.2 * X x.1 cc).sum) with hV
  have hcons : consistency ω lv pos q.alpha = splitW V := by
    funext i; simp only [consistency, splitW, hV, X, foldl_sum, zero_add]
  rw [hcons, split_inner_eq, hlift, enforced_sum, hrows]
  simp only [blindSum, List.zipIdx_map, List.map_map, smul_ofE]
  rw [foldl_sum, zero_add]
  rw [zip_map_self]
  simp only [List.zipIdx_map, List.map_map, Function.comp_def, Prod.map, id]
  rw [← List.sum_map_add]
  have hrow : ∀ x ∈ pos.zipIdx,
      (List.map (fun y => eqList fold y.2 * Wide.ofE (pack y.1))
          (List.take (2 ^ lv.lanes) (hiddenRow ω c unpack lv bl g x.1)).zipIdx).sum * Wide.ofE (eqList q.alpha x.2) +
        (ρ.1 * Wide.ofE (pack ((hiddenRow ω c unpack lv bl g x.1).getD (2 ^ lv.lanes + 2 * rep) fun _ => false)) +
          ρ.2 * Wide.ofE (pack ((hiddenRow ω c unpack lv bl g x.1).getD (2 ^ lv.lanes + (2 * rep + 1)) fun _ => false)) +
          padAt ω 0 c lv.cols (bl.padding lv rep fold ρ) x.1) * Wide.ofE (eqList q.alpha x.2) =
      (∑ cc ∈ range (2 ^ lv.cols), Wide.ofE (X x.1 cc) * blindedWord lv bl rep g fold ρ cc) *
        Wide.ofE (eqList q.alpha x.2) := fun x _ => by
    rw [take_zipIdx _ _ (by rw [hlen]; omega), List.map_map, ← add_mul]
    congr 1
    have := hidden_row_value ω c pack unpack lv bl rep g fold ρ x.1 hpack hrep hfold
    simp only at this
    rw [show 2 ^ lv.lanes + (2 * rep + 1) = 2 ^ lv.lanes + 2 * rep + 1 by ring, ← this, Function.comp_def, range_sum]
    ring
  rw [List.map_congr_left hrow]
  simp only [Finset.sum_mul]
  rw [list_finset_comm]
  refine sum_congr rfl fun cc _ => ?_
  simp only [hV, ofE_list_sum, List.map_map, ← List.sum_map_mul_left, Function.comp_def, ofE_mul]
  congr 1
  refine List.map_congr_left fun x _ => ?_
  ring

end queries

end Constructions.FlockTyped
