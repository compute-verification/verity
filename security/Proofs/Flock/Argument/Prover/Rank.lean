import Proofs.Flock.Claims.ZK.FrameRank

/-!
# The frame's rank stop is the session's rank check

`Flock.ZkServer.Frame.maskRank` reduces the mask slot's weight rows into an echelon basis; the honest session's check
(`FlockComplete.MaskRank.maskRankOk`) asks that the rows span `GF(2^128)^k` over GF(2). `Claims.ZKServer.Rank`'s
`maskRankOk_of_maskRank` has that a full rank spans. Here is the converse, so the frame stops exactly where the session does
(`maskRank_iff`):

* a row the frame reduces ends as zero or in the basis, so each row it takes is a sum of basis rows (`reduce_mem`);
* `r` basis rows have at most `2^r` sums (`card_closure_le`), so rows that span `GF(2^128)^k` leave a basis of `128 k`.
-/

set_option autoImplicit false

namespace FlockArgument.Prover

open _root_.Flock (F128)
open _root_.Flock.ZkServer.Frame (MaskSlot maskRank lowBit)
open FlockLevel3 (GF128)
open FlockComplete.MaskRank (maskRankOk weights maskRankOk_iff)
open Claims.ZKServer.Rank

/-! ## A loop in `Id`, by its index -/

/-- What a loop's step leaves: `P` where it goes on, `D` where it ends the loop. -/
def StepPost {β : Type} (P D : β → Prop) : ForInStep β → Prop
  | .yield b => P b
  | .done b => D b

theorem forIn_list_ind {β : Type} (P : ℕ → β → Prop) (Q : β → Prop) (f : ℕ → β → Id (ForInStep β)) :
    ∀ (len s : ℕ) (b : β), P s b →
      (∀ i, s ≤ i → i < s + len → ∀ b, P i b → StepPost (P (i + 1)) Q (f i b).run) →
      (∀ b, P (s + len) b → Q b) → Q (forIn (List.range' s len) b f).run
  | 0, s, b, hb, _, hQ => hQ b (by simpa using hb)
  | len + 1, s, b, hb, hf, hQ => by
    rw [List.range'_succ, List.forIn_cons]
    have h := hf s le_rfl (by omega) b hb
    obtain ⟨r, hr⟩ : ∃ r : ForInStep β, f s b = r := ⟨_, rfl⟩
    rw [hr] at h ⊢
    cases r with
    | done b' => exact h
    | yield b' =>
      exact forIn_list_ind P Q f len (s + 1) b' h (fun i h1 h2 => hf i (by omega) (by omega))
        (fun b hb => hQ b (by rwa [show s + (len + 1) = s + 1 + len by omega]))

/-- **A loop over `[:N]` in `Id`, then `k`**: an invariant by the index, kept by each step that goes on, and a
postcondition that each step that ends the loop, and the invariant at `N`, give `k`. -/
theorem forIn_range_ind {β γ : Type} (P : ℕ → β → Prop) (Q : γ → Prop) {N : ℕ} {f : ℕ → β → Id (ForInStep β)} {b : β}
    (k : β → Id γ) (h0 : P 0 b)
    (hf : ∀ i < N, ∀ b, P i b → StepPost (P (i + 1)) (fun b' => Q (k b').run) (f i b).run)
    (hN : ∀ b, P N b → Q (k b).run) : Q (forIn [:N] b f >>= k).run := by
  rw [Std.Legacy.Range.forIn_eq_forIn_range']
  have hs : [:N].size = N := by simp [Std.Legacy.Range.size]
  rw [hs]
  exact forIn_list_ind P (fun b => Q (k b).run) f N 0 b h0 (fun i _ hi => hf i (by omega))
    (fun b hb => hN b (by simpa using hb))

/-! ## Sums of a basis's rows -/

variable {n : ℕ}

/-- The vectors the basis `B`'s rows span. -/
noncomputable def spanB (n : ℕ) (B : Array (Option (Array UInt64))) : AddSubgroup (Fin n → GF128) :=
  AddSubgroup.closure {x : Fin n → GF128 | ∃ (c : ℕ) (b : Array UInt64), B[c]! = some b ∧ x = vecOf n b}

theorem mem_spanB {B : Array (Option (Array UInt64))} {c : ℕ} {b : Array UInt64} (h : B[c]! = some b) :
    vecOf n b ∈ spanB n B := AddSubgroup.subset_closure ⟨c, b, h, rfl⟩

/-- Filling a free slot keeps the span's vectors. -/
theorem spanB_set {B : Array (Option (Array UInt64))} {i : ℕ} (hi : i < B.size) (hf : B[i]! = none)
    (r : Array UInt64) : spanB n B ≤ spanB n (B.set! i (some r)) := by
  refine (AddSubgroup.closure_le _).2 ?_
  rintro _ ⟨c, b, hb, rfl⟩
  refine mem_spanB (c := c) ?_
  rw [getElem!_set! B _ _ hi, if_neg (by rintro rfl; rw [hf] at hb; cases hb)]
  exact hb

/-- **At most `2^r` sums**: the closure of `r` vectors of `GF(2^128)^n` has at most `2^r` elements. -/
theorem card_closure_le (S : Finset ℕ) (v : ℕ → Fin n → GF128) :
    Nat.card (AddSubgroup.closure (Set.range fun c : S => v c)) ≤ 2 ^ S.card := by
  classical
  let φ : (S → Bool) → (Fin n → GF128) := fun f => ∑ c : S, if f c then v c else 0
  have hsub : ∀ x ∈ AddSubgroup.closure (Set.range fun c : S => v c), ∃ f, φ f = x := by
    intro x hx
    induction hx using AddSubgroup.closure_induction with
    | mem x hx =>
      obtain ⟨c, rfl⟩ := hx
      refine ⟨fun d => decide (d = c), ?_⟩
      simp [φ]
    | zero => exact ⟨fun _ => false, by simp [φ]⟩
    | add x y _ _ hx hy =>
      obtain ⟨f, rfl⟩ := hx
      obtain ⟨g, rfl⟩ := hy
      refine ⟨fun c => f c ^^ g c, ?_⟩
      simp only [φ]
      rw [← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl fun c _ => ?_
      rcases Bool.eq_false_or_eq_true (f c) with h1 | h1 <;> rcases Bool.eq_false_or_eq_true (g c) with h2 | h2 <;>
        simp [h1, h2, add_self_vec]
    | neg x _ hx =>
      obtain ⟨f, rfl⟩ := hx
      exact ⟨f, eq_neg_of_add_eq_zero_left (add_self_vec _)⟩
  let ψ : (AddSubgroup.closure (Set.range fun c : S => v c)) → (S → Bool) := fun x => (hsub x x.2).choose
  have hinj : Function.Injective ψ := fun x y h => Subtype.ext (by
    rw [← (hsub x x.2).choose_spec, ← (hsub y y.2).choose_spec]
    exact congrArg φ h)
  refine (Nat.card_le_card_of_injective ψ hinj).trans ?_
  simp

/-- **A basis whose rows span everything is full.** -/
theorem full_of_span {F rank : ℕ} (hF : F = 128 * n) {B : Array (Option (Array UInt64))}
    (hcnt : rank = (List.range F).countP fun c => (B[c]!).isSome) (hsz : B.size = F) (h : spanB n B = ⊤) :
    rank = F := by
  classical
  let S : Finset ℕ := (Finset.range F).filter fun c => (B[c]!).isSome = true
  have hS : S.card = rank := by
    rw [hcnt, List.countP_eq_length_filter]
    simp only [S, Finset.card, Finset.filter_val, Finset.range_val, Multiset.range]
    simp
  have hle : spanB n B ≤ AddSubgroup.closure (Set.range fun c : S => vecOf n ((B[c.1]!).getD #[])) := by
    refine (AddSubgroup.closure_le _).2 ?_
    rintro _ ⟨c, b, hb, rfl⟩
    have hc : c < F := by
      by_contra hc
      rw [getElem!_neg _ c (by omega)] at hb
      cases hb
    refine AddSubgroup.subset_closure ⟨⟨c, by simp [S, hc, hb]⟩, ?_⟩
    simp [hb]
  rw [h, top_le_iff] at hle
  have h1 := card_closure_le S fun c => vecOf n ((B[c]!).getD #[])
  rw [hle, AddSubgroup.card_top, hS] at h1
  have h2 : Nat.card (Fin n → GF128) = 2 ^ (128 * n) := by
    rw [Nat.card_eq_fintype_card, Fintype.card_fun, Fintype.card_fin, FlockLevel3.card_F, ← pow_mul]
  rw [h2, ← hF] at h1
  have h3 := (Nat.pow_le_pow_iff_right (by norm_num)).1 h1
  have h4 : rank ≤ F := by
    rw [hcnt]
    simpa using List.countP_le_length (p := fun c => (B[c]!).isSome) (l := List.range F)
  omega

/-! ## The frame's reduction -/

/-- **A row mid-reduction, at step `i`**: the existing invariant with no span asked, the basis's span grown from `B₀`'s,
the row taken `r₀` the row's vector up to the span, and the row's bits below `i` zero. -/
def RedInv (F : ℕ) (B₀ : Array (Option (Array UInt64))) (r₀ : Fin n → GF128) (i : ℕ)
    (s : Array (Option (Array UInt64)) × ℕ × Array UInt64 × ℕ) : Prop :=
  InInv n ⊤ F s ∧ spanB n B₀ ≤ spanB n s.1 ∧ r₀ + vecOf n s.2.2.1 ∈ spanB n s.1 ∧
    ∀ c < i, c < F → bitAt s.2.2.1 c = false

/-- **What a reduction leaves**: a basis whose span holds `B₀`'s and the row taken. -/
def RedOut (F : ℕ) (B₀ : Array (Option (Array UInt64))) (r₀ : Fin n → GF128)
    (g : Array (Option (Array UInt64)) × ℕ) : Prop :=
  OutInv n ⊤ F g.1 g.2 ∧ spanB n B₀ ≤ spanB n g.1 ∧ r₀ ∈ spanB n g.1

theorem redOut_of_zero {F : ℕ} {B₀ : Array (Option (Array UInt64))} {r₀ : Fin n → GF128} {i : ℕ}
    {s : Array (Option (Array UInt64)) × ℕ × Array UInt64 × ℕ} (h : RedInv F B₀ r₀ i s)
    (hz : vecOf n s.2.2.1 = 0) : RedOut F B₀ r₀ (s.1, s.2.1) := by
  obtain ⟨h1, h2, h3, -⟩ := h
  rw [hz, add_zero] at h3
  exact ⟨h1.1, h2, h3⟩

theorem red_xor {L : ℕ} (hL : L = 2 * n) {B₀ B : Array (Option (Array UInt64))} {r₀ : Fin n → GF128} {i rank w k : ℕ}
    {row b : Array UInt64} (h : RedInv (64 * L) B₀ r₀ i (B, rank, row, w))
    (hfind : List.find? (fun k => row[k]! != 0) (List.range' w (L - w)) = some k)
    (hb : B[64 * k + lowBit row[k]!]! = some b) :
    RedInv (64 * L) B₀ r₀ (i + 1)
      (B, rank, (Array.range L).map (fun t => if t ≥ k then row[t]! ^^^ b[t]! else row[t]!), k) := by
  obtain ⟨h1, h2, h3, h4⟩ := h
  dsimp only at h2 h3 h4
  obtain ⟨hkL, -, hzk, hpiv, hcol⟩ := step_facts h1 hfind
  have hbp : Piv b (64 * k + lowBit row[k]!) := (h1.1.2.2 _ b hb).1
  have hnew := step_xor h1 hfind hL hb
  have hbz : ∀ q < k, b[q]! = 0 := fun q hq => limb_zero_of_piv hbp (by omega)
  have hvec : vecOf n ((Array.range L).map fun t => if t ≥ k then row[t]! ^^^ b[t]! else row[t]!) =
      vecOf n row + vecOf n b := vecOf_xor n row b _ fun q hq => by
    rw [getElem!_mapRange _ _ (by omega)]
    split
    · rfl
    · rw [hbz q (by omega), UInt64.xor_zero]
  refine ⟨hnew, h2, ?_, fun c hc hcF => ?_⟩
  · dsimp only
    rw [hvec, ← add_assoc]
    exact AddSubgroup.add_mem _ h3 (mem_spanB hb)
  · dsimp only
    have hic : i ≤ 64 * k + lowBit row[k]! := by
      by_contra hlt
      have := h4 _ (by omega) hcol
      rw [hpiv.1] at this
      cases this
    have hbit : bitAt ((Array.range L).map fun t => if t ≥ k then row[t]! ^^^ b[t]! else row[t]!) c =
        (bitAt row c ^^ bitAt b c) := by
      unfold bitAt
      rw [getElem!_mapRange _ _ (by omega)]
      split
      · rw [UInt64.toNat_xor, Nat.testBit_xor]
      · rw [hbz _ (by omega)]
        simp
    rw [hbit]
    rcases Nat.lt_or_eq_of_le (show c ≤ 64 * k + lowBit row[k]! by omega) with hlt | heq
    · rw [hpiv.2 c hlt, hbp.2 c hlt]; rfl
    · rw [heq, hpiv.1, hbp.1]; rfl

theorem red_insert {L : ℕ} (hL : L = 2 * n) {B₀ B : Array (Option (Array UInt64))} {r₀ : Fin n → GF128}
    {i rank w k : ℕ} {row : Array UInt64} (h : RedInv (64 * L) B₀ r₀ i (B, rank, row, w))
    (hfind : List.find? (fun k => row[k]! != 0) (List.range' w (L - w)) = some k)
    (hb : B[64 * k + lowBit row[k]!]! = none) :
    RedOut (64 * L) B₀ r₀ (B.set! (64 * k + lowBit row[k]!) (some row), rank + 1) := by
  obtain ⟨h1, h2, h3, -⟩ := h
  dsimp only at h2 h3
  obtain ⟨-, -, -, -, hcol⟩ := step_facts h1 hfind
  have hcB : 64 * k + lowBit row[k]! < B.size := by have := h1.1.1; dsimp only at this; omega
  have hle := spanB_set (n := n) hcB hb row
  refine ⟨(step_insert h1 hfind hL hb).1, h2.trans hle, ?_⟩
  have hrow : vecOf n row ∈ spanB n (B.set! (64 * k + lowBit row[k]!) (some row)) :=
    mem_spanB (c := 64 * k + lowBit row[k]!) (by rw [getElem!_set! B _ _ hcB, if_pos rfl])
  have := AddSubgroup.add_mem _ (hle h3) hrow
  rwa [add_assoc, add_self_vec, add_zero] at this

/-- No nonzero limb left: the row is the zero vector. -/
theorem vec_zero_of_find {L : ℕ} (hL : L = 2 * n) {s : Array (Option (Array UInt64)) × ℕ × Array UInt64 × ℕ} {F : ℕ}
    (h : InInv n ⊤ F s) (hfind : List.find? (fun k => s.2.2.1[k]! != 0) (List.range' s.2.2.2 (L - s.2.2.2)) = none) :
    vecOf n s.2.2.1 = 0 := by
  have hz : ∀ t < L, s.2.2.1[t]! = 0 := by
    intro t ht
    by_cases htw : t < s.2.2.2
    · exact h.2.1 t htw
    · have := List.find?_eq_none.1 hfind t (List.mem_range'_1.2 ⟨by omega, by omega⟩)
      simpa using this
  refine vecOf_zero n _ fun c hc => ?_
  unfold bitAt
  rw [hz _ (by omega)]
  simp

/-- **A basis that holds every weight row of a spanning slot is full.** -/
theorem rank_full {pts : Array (List F128)} {words : List ℕ} (h : maskRankOk pts words = true) {F rank : ℕ}
    (hF : F = 128 * pts.size) {B : Array (Option (Array UInt64))} (hO : OutInv pts.size ⊤ F B rank)
    (hB : ∀ x ∈ words, weights pts x ∈ spanB pts.size B) : rank = F := by
  rw [maskRankOk_iff] at h
  refine full_of_span hF hO.2.1 hO.1 ?_
  rw [eq_top_iff, ← h, AddSubgroup.closure_le]
  rintro _ ⟨j, rfl⟩
  exact hB _ (List.getElem_mem _)

section

variable (points : Array (Array F128)) (m : MaskSlot) (kLog : ℕ)

local notation "N" => Array.size (Array.map Array.toList points)
local notation "F" => 64 * (2 * Array.size points)
local notation "wRow" => fun i : ℕ => weights (Array.map Array.toList points) (MaskSlot.word m kLog i)

/-- **A rank check the session passes, the frame passes**: where the slot's weight rows span `GF(2^128)^k`, the frame's
reduction fills all `128 k` columns. -/
theorem maskRank_of_maskRankOk
    (h : maskRankOk (points.map Array.toList) ((List.range (m.blocks * m.n)).map (m.word kLog)) = true) :
    maskRank points m kLog = 64 * (2 * points.size) := by
  have hL : 2 * points.size = 2 * (points.map Array.toList).size := by rw [Array.size_map]
  have hdone : ∀ B rank, OutInv (points.map Array.toList).size ⊤ (64 * (2 * points.size)) B rank →
      (∀ i < m.blocks * m.n, weights (points.map Array.toList) (m.word kLog i) ∈
        spanB (points.map Array.toList).size B) → rank = 64 * (2 * points.size) := fun B rank hO hB =>
    rank_full h (by rw [Array.size_map]; omega) hO fun x hx => by
      obtain ⟨i, hi, rfl⟩ := List.mem_map.1 hx
      exact hB i (List.mem_range.1 hi)
  unfold maskRank
  refine forIn_range_ind (fun i r => OutInv N ⊤ F r.1 r.2 ∧ ∀ j < i, wRow j ∈ spanB N r.1) (fun g => g = F) _ ?_ ?_ ?_
  · exact ⟨outInv_init N ⊤ _, fun j hj => absurd hj (Nat.not_lt_zero _)⟩
  rotate_left
  · rintro ⟨B, rank⟩ ⟨h1, h2⟩
    exact hdone B rank h1 h2
  rintro i hi ⟨B, rank⟩ ⟨hO, hB⟩
  dsimp only at hO hB ⊢
  by_cases hfull : (rank == F) = true
  · rw [if_pos hfull]
    show rank = F
    exact by simpa using hfull
  rw [if_neg hfull]
  have fin : ∀ g : Array (Option (Array UInt64)) × ℕ, RedOut (n := N) F B (wRow i) g →
      OutInv N ⊤ F g.1 g.2 ∧ ∀ j < i + 1, wRow j ∈ spanB N g.1 := by
    rintro g ⟨h1, h2, h3⟩
    refine ⟨h1, fun j hj => ?_⟩
    rcases Nat.lt_succ_iff_lt_or_eq.1 hj with hj | rfl
    · exact h2 (hB j hj)
    · exact h3
  refine forIn_range_ind (RedInv (n := N) F B (wRow i)) (StepPost
    (fun r => OutInv N ⊤ F r.1 r.2 ∧ ∀ j < i + 1, wRow j ∈ spanB N r.1)
    (fun r => r.2 = F)) (fun r => pure (.yield (r.1, r.2.1))) ?_ ?_ ?_
  · refine ⟨⟨hO, fun t ht => absurd ht (Nat.not_lt_zero _), AddSubgroup.mem_top _⟩, le_rfl, ?_,
      fun c hc => absurd hc (Nat.not_lt_zero _)⟩
    dsimp only
    rw [vecOf_row0, add_self_vec]
    exact AddSubgroup.zero_mem _
  · rintro a - ⟨B', rank', row, w⟩ hs
    dsimp only
    cases hfind : (List.range' w (2 * points.size - w)).find? (fun k => row[k]! != 0) with
    | none => exact fin (B', rank') (redOut_of_zero hs (vec_zero_of_find hL hs.1 hfind))
    | some k =>
      dsimp only
      cases hb : B'[64 * k + lowBit row[k]!]! with
      | some b => exact red_xor hL hs hfind hb
      | none => exact fin _ (red_insert hL hs hfind hb)
  · exact fun r hr => fin (r.1, r.2.1)
      (redOut_of_zero hr (vecOf_zero N _ fun c hc => hr.2.2.2 c (by omega) (by omega)))

end

/-- **The frame's rank is full exactly where the session's rank check passes.** -/
theorem maskRank_iff (points : Array (Array F128)) (m : MaskSlot) (kLog : ℕ) :
    maskRank points m kLog = 128 * points.size ↔
      maskRankOk (points.map Array.toList) ((List.range (m.blocks * m.n)).map (m.word kLog)) = true := by
  rw [show 128 * points.size = 64 * (2 * points.size) by omega]
  exact ⟨maskRankOk_of_maskRank points m kLog, maskRank_of_maskRankOk points m kLog⟩

end FlockArgument.Prover
