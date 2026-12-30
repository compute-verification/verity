import Proofs.Constructions.FlockTyped.DeployedOpening
import Proofs.Flock.Soundness.Refine.Ligerito

/-! The typed opening's query positions and paths against the deployed verifier's (`Flock.positions`,
`Flock.climb`, `Flock.opens`, `Flock.merkleCheck`), under the obvious maps: a digest of 64 bytes is the `Root` of its
bits (`root`), a salt the list of its bits (`saltBits`), a word of F128 a `Word` by any `word` that `pack` undoes.

`merkleCheck_iff` says which of the deployed refusals the typed `paths` reproduces: the cap's size, the rows', salts'
and paths' counts, a row's width, a salt's width and a path's length. Two it cannot: a digest of the wrong width (a
`Root` has 512 bits) and siblings beyond the queries' paths (a typed path is a query's own list). Both are its other
conjunct. The typed opening is salted; an unsalted scheme sends no salts, which `paths` refuses. -/
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open _root_.Flock (F128 MerkleScheme)
open FlockSoundness.Refine (slotsOf posAt positions_foldl)

/-! ## The maps -/

/-- A digest's bits, byte i's bit k at 8i + k. -/
def root (d : ByteArray) : Root := fun i => (d[i.val / 8]!).toNat.testBit (i.val % 8)

/-- A salt's bits, in the same order. -/
def saltBits (b : ByteArray) : List Bool := (List.range (8 * b.size)).map fun i => (b[i / 8]!).toNat.testBit (i % 8)

theorem saltBits_length (b : ByteArray) : (saltBits b).length = 8 * b.size := by simp [saltBits]

theorem byte_eq {a b : UInt8} (h : ∀ k < 8, a.toNat.testBit k = b.toNat.testBit k) : a = b := by
  refine UInt8.toNat_inj.mp (Nat.eq_of_testBit_eq fun k => ?_)
  by_cases hk : k < 8
  · exact h k hk
  · rw [Nat.testBit_lt_two_pow (lt_of_lt_of_le a.toNat_lt (Nat.pow_le_pow_right (by norm_num) (by omega))),
      Nat.testBit_lt_two_pow (lt_of_lt_of_le b.toNat_lt (Nat.pow_le_pow_right (by norm_num) (by omega)))]

/-- Two digests of 64 bytes with the same bits are the same. -/
theorem root_inj {a b : ByteArray} (ha : a.size = 64) (hb : b.size = 64) (h : root a = root b) : a = b := by
  obtain ⟨a⟩ := a
  obtain ⟨b⟩ := b
  simp only [ByteArray.size] at ha hb
  congr 1
  refine Array.ext (ha.trans hb.symm) fun j h1 h2 => byte_eq fun k hk => ?_
  have e := congrFun h ⟨8 * j + k, by omega⟩
  simp only [root, show (8 * j + k) / 8 = j by omega, show (8 * j + k) % 8 = k by omega] at e
  have ga : (ByteArray.mk a)[j]! = a[j] := by
    rw [getElem!_pos (ByteArray.mk a) j (by simp [ByteArray.size]; omega)]; rfl
  have gb : (ByteArray.mk b)[j]! = b[j] := by
    rw [getElem!_pos (ByteArray.mk b) j (by simp [ByteArray.size]; omega)]; rfl
  rwa [ga, gb] at e

theorem agree_iff (a b : Root) : agree a b = true ↔ a = b := by
  simp only [agree, List.all_eq_true, List.mem_finRange, true_implies, beq_iff_eq]
  exact ⟨fun h => funext h, fun h i => h ▸ rfl⟩

/-- **The typed hashes are the scheme's**: on digests of 64 bytes, the node of their roots is the root of their node;
the leaf of a row's words and a salt's bits is the root of their leaf; the scheme's digests have 64 bytes. -/
structure Hashes (ms : MerkleScheme) (word : F128 → Word) (node : Root → Root → Root)
    (leaf : List Word → List Bool → Root) : Prop where
  node_root : ∀ a b : ByteArray, a.size = 64 → b.size = 64 → node (root a) (root b) = root (ms.node a b)
  leaf_root : ∀ (row : Array F128) (salt : ByteArray), leaf (row.toList.map word) (saltBits salt) = root (ms.leaf row salt)
  node_size : ∀ a b, (ms.node a b).size = 64
  leaf_size : ∀ row salt, (ms.leaf row salt).size = 64
  width : ms.digestLen = 64

/-! ## Positions -/

theorem strataOf_sum (d : ℕ) : ∀ fuel rem, rem ≤ fuel → ((strataOf d fuel rem).map (2 ^ ·)).sum = rem
  | 0, rem, h => by simp [strataOf]; omega
  | fuel + 1, rem, h => by
    unfold strataOf
    split_ifs with h0
    · simp [h0]
    · have hle : 2 ^ min (Nat.log2 rem) d ≤ rem :=
        (Nat.pow_le_pow_right (by norm_num) (min_le_left _ _)).trans (Nat.log2_self_le h0)
      have one : 1 ≤ 2 ^ min (Nat.log2 rem) d := Nat.one_le_two_pow
      have le : rem - 2 ^ min (Nat.log2 rem) d ≤ fuel := by omega
      rw [List.map_cons, List.sum_cons, strataOf_sum d fuel _ le]
      omega

theorem slots_length (lv : Level) : (slotsOf lv.strata).length = lv.queries := by
  have := FlockSoundness.Refine.slotsOf_length lv.strata
  rw [this]
  exact strataOf_sum _ _ _ le_rfl

theorem zip_map_zipIdx {α β γ : Type} [Inhabited β] (f : α → β → γ) (l : List α) (cs : List β)
    (h : l.length ≤ cs.length) :
    (l.zip cs).map (fun x => f x.1 x.2) = (l.zipIdx 0).map fun x => f x.1 cs[x.2]! := by
  refine List.ext_getElem (by simp; omega) fun i h1 h2 => ?_
  simp only [List.getElem_map, List.getElem_zip, List.getElem_zipIdx, Nat.zero_add]
  rw [getElem!_pos cs i (by simp at h1; omega)]

/-- **The query positions are the deployed ones** at a level with the deployed level's strata and rows, on at least
its queries' coins, each coin's low bits read from its low word. -/
theorem positions_deployed (lv : Level) (dl : _root_.Flock.Level) (hs : lv.strata = dl.strata.toList)
    (hd : lv.d = dl.d) (coins : List F128) (hc : lv.queries ≤ coins.length) :
    positions (fun c : F128 => c.lo.toNat) lv coins = (_root_.Flock.positions dl coins.toArray).toList := by
  have hpos : _root_.Flock.positions dl coins.toArray = (dl.strata.toList.foldl (fun (b : Array ℕ × ℕ) c =>
      (List.range' 0 (2 ^ c)).foldl (fun (b : Array ℕ × ℕ) s =>
        (b.1.push ((s <<< (dl.d - c)) ||| (coins.toArray[b.2]!).lo.toNat % 2 ^ (dl.d - c)), b.2 + 1)) b)
          (#[], 0)).1 := by
    unfold _root_.Flock.positions
    simp only [Id.run, Std.Legacy.Range.forIn_eq_forIn_range', FlockSoundness.Refine.range_size,
      List.forIn_pure_yield_eq_foldl, pure_bind, Array.forIn_pure_yield_eq_foldl, ← Array.foldl_toList]
    rfl
  rw [hpos, positions_foldl, List.nil_append, ← hs, ← hd]
  unfold positions
  dsimp only
  refine (zip_map_zipIdx (fun (x : ℕ × ℕ) (coin : F128) => (x.2 <<< (lv.d - x.1)) ||| coin.lo.toNat % 2 ^ (lv.d - x.1))
    (slotsOf lv.strata) coins (by rw [slots_length]; exact hc)).trans ?_
  refine List.map_congr_left fun x _ => ?_
  simp only [posAt]
  congr 3
  rw [getElem!_def, getElem!_def, List.getElem?_toArray]

/-! ## Paths -/

theorem any_size (l : Array ByteArray) : (l.any fun x => x.size != 64) = true ↔ ¬ ∀ e ∈ l, e.size = 64 := by
  simp only [Array.any_eq_true, bne_iff_ne, ne_eq]
  refine ⟨fun ⟨i, hi, hx⟩ he => hx (he _ (Array.getElem_mem hi)), fun hne => Classical.byContradiction fun hc => ?_⟩
  refine hne fun e he => ?_
  obtain ⟨i, hi, rfl⟩ := Array.mem_iff_getElem.mp he
  exact Classical.byContradiction fun hx => hc ⟨i, hi, hx⟩

theorem all_zip4 {α β γ δ : Type} [Inhabited α] [Inhabited β] [Inhabited γ] [Inhabited δ] (xs : List α)
    (ys : List β) (zs : List γ) (ws : List δ) (F : α × β × γ × δ → Bool) (hy : ys.length = xs.length)
    (hz : zs.length = xs.length) (hw : ws.length = xs.length) :
    (xs.zip (ys.zip (zs.zip ws))).all F = true ↔ ∀ j < xs.length, F (xs[j]!, ys[j]!, zs[j]!, ws[j]!) = true := by
  rw [List.all_eq_true, List.forall_mem_iff_getElem]
  simp only [List.length_zip, hy, hz, hw, Nat.min_self, List.getElem_zip]
  refine forall_congr' fun j => forall_congr' fun hj => ?_
  rw [getElem!_pos xs j hj, getElem!_pos ys j (by omega), getElem!_pos zs j (by omega), getElem!_pos ws j (by omega)]


section paths
variable {ms : MerkleScheme} {word : F128 → Word} {node : Root → Root → Root} {leaf : List Word → List Bool → Root}
  (h : Hashes ms word node leaf)
include h

theorem climb_size (acc : ByteArray) (hacc : acc.size = 64) : ∀ (idx : ℕ) (sibs : List ByteArray),
    (_root_.Flock.climb ms acc idx sibs).size = 64
  | _, [] => hacc
  | idx, s :: rest => by
    unfold _root_.Flock.climb
    split_ifs <;> exact climb_size _ (h.node_size _ _) _ rest

/-- A path climbs to the root of the deployed climb, on digests of 64 bytes. -/
theorem climb_root : ∀ (acc : ByteArray) (idx : ℕ) (sibs : List ByteArray), acc.size = 64 → (∀ s ∈ sibs, s.size = 64) →
    climb node (root acc) idx (sibs.map root) = root (_root_.Flock.climb ms acc idx sibs)
  | _, _, [], _, _ => rfl
  | acc, idx, s :: rest, ha, hs => by
    have hs1 := hs s (List.mem_cons_self ..)
    have hr := fun x hx => hs x (List.mem_cons_of_mem s hx)
    simp only [List.map_cons, climb, _root_.Flock.climb]
    split_ifs
    · rw [h.node_root _ _ ha hs1]; exact climb_root _ _ rest (h.node_size _ _) hr
    · rw [h.node_root _ _ hs1 ha]; exact climb_root _ _ rest (h.node_size _ _) hr

/-- **A query opens as the deployed one does**, on a cap and siblings of 64-byte digests. -/
theorem opens_deployed (cap : Array ByteArray) (hcap : ∀ e ∈ cap, e.size = 64) (c d lanes pos : ℕ) (row : Array F128)
    (salt : ByteArray) (sibs : List ByteArray) (hsibs : ∀ s ∈ sibs, s.size = 64) :
    opens node leaf (8 * ms.saltBytes) (cap.toList.map root) c d lanes pos (row.toList.map word) (saltBits salt)
        (sibs.map root) = _root_.Flock.opens ms cap c d lanes pos row salt sibs := by
  unfold opens _root_.Flock.opens
  rw [h.leaf_root, climb_root h _ _ _ (h.leaf_size _ _) hsibs]
  have hclimb := climb_size h _ (h.leaf_size row salt) pos sibs
  have hm : (match (cap.toList.map root)[pos >>> (d - c)]? with
      | some e => agree (root (_root_.Flock.climb ms (ms.leaf row salt) pos sibs)) e
      | none => false) =
      decide (_root_.Flock.climb ms (ms.leaf row salt) pos sibs = cap.getD (pos >>> (d - c)) ByteArray.empty) := by
    rw [List.getElem?_map, Array.getElem?_toList, Array.getD_eq_getD_getElem?]
    cases hg : cap[pos >>> (d - c)]? with
    | none =>
      refine (decide_eq_false fun e => ?_).symm
      rw [Option.getD_none] at e
      rw [e] at hclimb
      exact absurd hclimb (by decide)
    | some e =>
      have he := hcap e (Array.mem_of_getElem? hg)
      simp only [Option.map_some, Option.getD_some]
      rw [Bool.eq_iff_iff, agree_iff, decide_eq_true_iff]
      exact ⟨root_inj hclimb he, fun e => e ▸ rfl⟩
  congr 1
  · rw [saltBits_length]
    simp only [List.length_map, Array.length_toList]
    have hs : (8 * salt.size == 8 * ms.saltBytes) = decide (salt.size = ms.saltBytes) := by
      rw [Bool.eq_iff_iff, beq_iff_eq, decide_eq_true_iff]; omega
    rw [hs]
    rfl

/-- A level's deployed answers as the typed ones: each row's words, each salt's bits, and query j's path its `w`
siblings of the flat list. -/
def queried (word : F128 → Word) (rows : Array (Array F128)) (sibs salts : Array ByteArray) (w n : ℕ) : Queried :=
  ⟨rows.toList.map (·.toList.map word), salts.toList.map saltBits,
    (List.range n).map fun j => (_root_.Flock.sibsOf sibs w j).map root⟩

/-- **A level's paths verify exactly when the deployed Merkle check passes**, for a salted scheme, on the deployed
answers read as the typed ones, less two refusals the typed types make impossible: the digests' width and siblings
beyond the paths. -/
theorem merkleCheck_iff (salted : ms.saltBytes ≠ 0) (lv : Level) (cap : Array ByteArray) (pos : Array ℕ)
    (rows : Array (Array F128)) (sibs salts : Array ByteArray) :
    _root_.Flock.merkleCheck ms cap lv.cap lv.d pos rows sibs salts (2 ^ lv.lanes) = .ok () ↔
      ((∀ e ∈ cap, e.size = 64) ∧ (∀ s ∈ sibs, s.size = 64) ∧ sibs.size = pos.size * (lv.d - lv.cap)) ∧
        paths node leaf (8 * ms.saltBytes) lv (cap.toList.map root) pos.toList
          (queried word rows sibs salts (lv.d - lv.cap) pos.size) = true := by
  unfold _root_.Flock.merkleCheck
  simp only [_root_.Flock.saltCount, salted, ↓reduceIte, h.width]
  by_cases hs : cap.size = 2 ^ lv.cap ∧ rows.size = pos.size ∧ sibs.size = pos.size * (lv.d - lv.cap) ∧
      salts.size = pos.size
  · obtain ⟨h1, h2, h3, h4⟩ := hs
    rw [ite_eq_right (by simp [h1, h2, h3, h4])]
    by_cases hw : (∀ e ∈ cap, e.size = 64) ∧ ∀ s ∈ sibs, s.size = 64
    · rw [ite_eq_right (by
        rw [Bool.or_eq_true, any_size, any_size]; exact fun hh => hh.elim (· hw.1) (· hw.2))]
      have key : (∀ j < pos.size, _root_.Flock.opens ms cap lv.cap lv.d (2 ^ lv.lanes) pos[j]! rows[j]!
          (salts.getD j ByteArray.empty) (_root_.Flock.sibsOf sibs (lv.d - lv.cap) j) = true) ↔
          paths node leaf (8 * ms.saltBytes) lv (cap.toList.map root) pos.toList
            (queried word rows sibs salts (lv.d - lv.cap) pos.size) = true := by
        unfold paths
        simp only [queried, List.length_map, Array.length_toList, List.length_range, h1, h2, h4, beq_self_eq_true,
          Bool.true_and]
        rw [all_zip4 _ _ _ _ _ (by simp [h2]) (by simp [h4]) (by simp)]
        simp only [Array.length_toList]
        refine forall_congr' fun j => forall_congr' fun hj => ?_
        have hsib : ∀ s ∈ _root_.Flock.sibsOf sibs (lv.d - lv.cap) j, s.size = 64 := fun s hm =>
          hw.2 s (by
            obtain ⟨k, hk, e⟩ := Array.mem_extract_iff_getElem.mp (Array.mem_toList_iff.mp hm)
            exact e ▸ Array.getElem_mem _)
        rw [← opens_deployed h cap hw.1 _ _ _ _ _ _ _ hsib]
        rw [getElem!_pos (pos.toList) j (by simpa using hj), getElem!_pos pos j hj,
          getElem!_pos (rows.toList.map _) j (by simp; omega), getElem!_pos rows j (by omega),
          getElem!_pos (salts.toList.map _) j (by simp; omega),
          getElem!_pos ((List.range pos.size).map _) j (by simpa using hj),
          Array.getD_eq_getD_getElem?, Array.getElem?_eq_getElem (by omega), Option.getD_some]
        simp only [List.getElem_map, List.getElem_range, Array.getElem_toList]
      rw [← key]
      rw [and_iff_right ⟨hw.1, hw.2, h3⟩]
      split
      · rename_i j hj
        refine ⟨(fun e => nomatch e), fun hall => ?_⟩
        have e1 := List.find?_some hj
        have e2 := List.mem_range.mp (List.mem_of_find?_eq_some hj)
        rw [hall j e2] at e1
        cases e1
      · rename_i hf
        refine ⟨fun _ j hj => ?_, fun _ => rfl⟩
        have := List.find?_eq_none.mp hf j (List.mem_range.mpr hj)
        simpa using this
    · rw [ite_eq_left (by
        rw [Bool.or_eq_true, any_size, any_size]
        by_contra hh
        exact hw ⟨not_not.mp fun x => hh (.inl x), not_not.mp fun x => hh (.inr x)⟩)]
      exact ⟨(fun e => nomatch e), fun ⟨⟨a, b, _⟩, _⟩ => absurd ⟨a, b⟩ hw⟩
  · rw [ite_eq_left (by
      simp only [Bool.or_eq_true, bne_iff_ne, ne_eq]
      by_contra hh
      push Not at hh
      exact hs ⟨hh.1.1.1, hh.1.1.2, hh.1.2, hh.2⟩)]
    refine ⟨(fun e => nomatch e), fun ⟨⟨_, _, h3⟩, hp⟩ => (hs ?_).elim⟩
    simp only [paths, queried, List.length_map, Array.length_toList, List.length_range, Bool.and_eq_true,
      beq_iff_eq] at hp
    exact ⟨hp.1.1.1.1, hp.1.1.1.2, h3, hp.1.1.2⟩

end paths

end Constructions.FlockTyped.Deployed
