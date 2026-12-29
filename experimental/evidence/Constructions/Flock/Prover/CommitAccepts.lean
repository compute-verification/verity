import evidence.Constructions.Flock.Prover.Commit

/-! The verifier's graph accepts the prover's openings: for every tree and
    every position, of any size and any scheme of a fixed digest width. -/
set_option autoImplicit false
namespace Verity.Flock.Argument.Prover
open _root_.Flock
open Verity.Local

variable (ms : MerkleScheme)

section Layers
theorem above_get (n : Nat) (layer : Array ByteArray) {i : Nat} (h : i < n) :
    (above ms n layer)[i]! = ms.node layer[2 * i]! layer[2 * i + 1]! := tabulated _ h

theorem layersTo_get (d : Nat) (bottom : Array ByteArray) {w h : Nat} (below : h ≤ w) :
    (layersTo ms d bottom w)[h]! = layerAt ms d bottom h := tabulated _ (by omega)

theorem layerAt_size (d : Nat) (bottom : Array ByteArray) (size : bottom.size = 2 ^ d) (h : Nat) :
    (layerAt ms d bottom h).size = 2 ^ (d - h) := by
  cases h with
  | zero => exact size
  | succ h => simp [layerAt,above,Nat.sub_sub]

theorem shifted {p d h : Nat} (hp : p < 2 ^ d) (hh : h ≤ d) : p >>> h < 2 ^ (d - h) := by
  rw [Nat.shiftRight_eq_div_pow,Nat.div_lt_iff_lt_mul (Nat.two_pow_pos h),← Nat.pow_add,Nat.sub_add_cancel hh]
  exact hp

theorem beside (i : Nat) : i ^^^ 1 = if i % 2 = 0 then i + 1 else i - 1 := by
  apply Nat.eq_of_testBit_eq
  intro k
  cases k with
  | zero =>
    rw [Nat.testBit_xor]
    split
    · rename_i h
      simp [Nat.testBit_zero,h,show (i + 1) % 2 = 1 by omega]
    · rename_i h
      simp [Nat.testBit_zero,show i % 2 = 1 by omega,show (i - 1) % 2 = 0 by omega]
  | succ k =>
    rw [Nat.testBit_xor]
    simp only [Nat.testBit_succ]
    split
    · simp [show (i + 1) / 2 = i / 2 by omega]
    · simp [show (i - 1) / 2 = i / 2 by omega]

/-- The digests a position passes, joined with those beside them, are the
    tree's: from height h, k siblings climb to height h + k. -/
theorem climbs (d : Nat) (bottom : Array ByteArray) {p : Nat} (hp : p < 2 ^ d) (k h : Nat) (fits : h + k ≤ d) :
    climb ms (layerAt ms d bottom h)[p >>> h]! (p >>> h)
      ((List.range' h k).map fun j => (layerAt ms d bottom j)[(p >>> j) ^^^ 1]!) =
      (layerAt ms d bottom (h + k))[p >>> (h + k)]! := by
  induction k generalizing h with
  | zero => rfl
  | succ k ih =>
    simp only [List.range'_succ,List.map_cons,climb]
    have half : (p >>> h) / 2 = p >>> (h + 1) := (Nat.shiftRight_succ p h).symm
    have up : (if (p >>> h) % 2 = 0 then ms.node (layerAt ms d bottom h)[p >>> h]! (layerAt ms d bottom h)[(p >>> h) ^^^ 1]!
        else ms.node (layerAt ms d bottom h)[(p >>> h) ^^^ 1]! (layerAt ms d bottom h)[p >>> h]!) =
        (layerAt ms d bottom (h + 1))[p >>> (h + 1)]! := by
      have bound := shifted hp (show h + 1 ≤ d by omega)
      rw [layerAt,above_get ms _ _ (by rw [Nat.sub_sub]; exact bound),← half,beside]
      generalize p >>> h = i
      split
      · rw [show 2 * (i / 2) = i by omega]
      · rw [show 2 * (i / 2) = i - 1 by omega,show i - 1 + 1 = i by omega]
    rw [up,half,ih (h + 1) (by omega),show h + 1 + k = h + (k + 1) by omega]
end Layers

section OnePath
variable (v : Verifier.Variant)

/-- **Completeness of one path.** Fed the siblings `pathP` lists, the
    verifier's climb from position p's leaf ends at p's entry of the cap. -/
theorem path_accepts {O : Type} (c d : Nat) (bottom : Array ByteArray) {p : Nat} (hp : p < 2 ^ d) (first : Nat)
    (rest : Flow (Verifier.Kind.type v) Verifier.QueryWire O) (x : Verifier.QueryWire → Val (Verifier.Kind.type v))
    (siblings : Array ByteArray)
    (sent : ∀ i < d - c, siblings[first + i]! = siblingAt (layersTo ms d bottom (d - c)) p i)
    (hd : x .digest = ⟨.bytes,bottom[p]!⟩) (hi : x .position = ⟨.index,p⟩) (hs : x .siblings = ⟨.files,siblings⟩) :
    Flow.eval (Verifier.truth v) (Verifier.pathFlow v ms (d - c) first rest) x =
      Flow.eval (Verifier.truth v) rest (bound x .digest ⟨.bytes,(layerAt ms d bottom (d - c))[p >>> (d - c)]!⟩) := by
  have list : ((List.range' 0 (d - c)).map fun i => siblings[first + i]!) =
      (List.range' 0 (d - c)).map fun j => (layerAt ms d bottom j)[(p >>> j) ^^^ 1]! := by
    refine List.map_congr_left fun i h => ?_
    have h : i < d - c := by simpa using h
    rw [sent i h,siblingAt,layersTo_get ms d bottom (by omega)]
  have top := climbs ms d bottom hp (d - c) 0 (by omega)
  simp only [Nat.zero_add,Nat.shiftRight_zero,layerAt] at top
  rw [Verifier.path_eval v ms _ _ _ _ _ p siblings hd hi hs,list,top]
end OnePath

section Openings
variable (cm : Committed) (w : Nat) (positions : Array Nat)

theorem openings_succ (n : Nat) :
    openings ms cm w (n + 1) positions = answer ms cm w positions n (openings ms cm w n positions) := by
  simp [openings,List.range'_concat]

theorem get_append {α : Type} [Inhabited α] (a b : Array α) (i : Nat) :
    (a ++ b)[i]! = if i < a.size then a[i]! else b[i - a.size]! := by
  simp only [getElem!_def,Array.getElem?_append]
  by_cases h : i < a.size <;> simp only [h,↓reduceIte]

theorem get_push {α : Type} [Inhabited α] (a : Array α) (b : α) (i : Nat) :
    (a.push b)[i]! = if i = a.size then b else a[i]! := by
  simp only [getElem!_def,Array.getElem?_push]
  by_cases h : i = a.size <;> simp only [h,↓reduceIte]

/-- What the openings hold for each query. -/
theorem openings_hold (n : Nat) :
    (openings ms cm w n positions).rows.size = n ∧ (openings ms cm w n positions).siblings.size = n * w ∧
      (openings ms cm w n positions).salts.size = saltCount ms n ∧
      ∀ j < n, (openings ms cm w n positions).rows[j]! = cm.rows[positions[j]!]! ∧
        (∀ i < w, (openings ms cm w n positions).siblings[j * w + i]! = siblingAt cm.layers positions[j]! i) ∧
        (openings ms cm w n positions).salts.getD j .empty = if ms.saltBytes = 0 then .empty else cm.salts[positions[j]!]! := by
  induction n with
  | zero => simp [openings,saltCount]
  | succ n ih =>
    obtain ⟨rows,siblings,salts,each⟩ := ih
    rw [openings_succ]
    refine ⟨by simp [answer,rows],by simp [answer,siblings,Nat.succ_mul],?_,?_⟩
    · simp only [answer,saltCount] at salts ⊢
      split <;> simp_all
    · intro j below
      refine ⟨?_,?_,?_⟩
      · simp only [answer,get_push,rows]
        split
        · subst_vars; rfl
        · exact (each j (by omega)).1
      · intro i inside
        simp only [answer,get_append,siblings]
        split
        · rename_i h
          exact (each j (Nat.lt_of_mul_lt_mul_right (Nat.lt_of_le_of_lt (Nat.le_add_right _ i) h))).2.1 i inside
        · rename_i h
          have last : j = n := by
            refine Nat.le_antisymm (by omega) (Nat.le_of_not_lt fun less => h ?_)
            calc j * w + i < j * w + w := by omega
              _ = (j + 1) * w := (Nat.succ_mul j w).symm
              _ ≤ n * w := Nat.mul_le_mul_right w less
          subst last
          rw [Nat.add_sub_cancel_left,tabulated _ inside]
      · by_cases plain : ms.saltBytes = 0
        · simp only [saltCount,plain,↓reduceIte] at salts
          simp [answer,plain,Array.getD,salts]
        · simp only [saltCount,plain,↓reduceIte] at salts
          simp only [answer,plain,↓reduceIte,Array.getD_eq_getD_getElem?,Array.getElem?_push,salts]
          split
          · subst_vars; rfl
          · have := (each j (by omega)).2.2
            simpa only [plain,↓reduceIte,Array.getD_eq_getD_getElem?] using this
end Openings

/-- A scheme's digests have its width. -/
structure Sized : Prop where
  node : ∀ l r, (ms.node l r).size = ms.digestLen
  leaf : ∀ row salt, (ms.leaf row salt).size = ms.digestLen

section Accepts
variable {ms}

theorem layerAt_width (sized : Sized ms) (d : Nat) (rows : Array (Array F128)) (salts : Array ByteArray) (h : Nat) {i : Nat}
    (below : i < 2 ^ (d - h)) : (layerAt ms d (leafLayer ms (2 ^ d) rows salts) h)[i]!.size = ms.digestLen := by
  cases h with
  | zero => rw [layerAt,leafLayer,tabulated _ (by simpa using below)]; exact sized.leaf _ _
  | succ h => rw [layerAt,above_get ms _ _ (by simpa [Nat.sub_sub] using below)]; exact sized.node _ _

theorem beside_lt {i k : Nat} (h : i < 2 ^ (k + 1)) : i ^^^ 1 < 2 ^ (k + 1) := by
  rw [beside]
  have : 2 ^ (k + 1) = 2 * 2 ^ k := by rw [Nat.pow_succ,Nat.mul_comm]
  split <;> omega

theorem none_wrong (xs : Array ByteArray) (w : Nat) (h : ∀ i < xs.size, xs[i]!.size = w) :
    xs.any (·.size != w) = false := by
  rw [Array.any_eq_false]
  intro i below
  have := h i below
  rw [getElem!_pos xs i below] at this
  simp [this]

/-- **Completeness of the Merkle phase.** The verifier's check accepts the
    openings of a committed codeword, at any positions of it. -/
theorem check_accepts (sized : Sized ms) {c d lanes n : Nat} (fits : c ≤ d) (rows : Array (Array F128))
    (salts : Array ByteArray) (positions : Array Nat) (count : positions.size = n)
    (inside : ∀ j < n, positions[j]! < 2 ^ d) (wide : ∀ q < 2 ^ d, rows[q]!.size = lanes)
    (salted : ∀ q < 2 ^ d, salts[q]!.size = ms.saltBytes) :
    let cm := committed ms c d rows salts
    let o := openings ms cm (d - c) n positions
    merkleCheck ms cm.cap c d positions o.rows o.siblings o.salts lanes = .ok () := by
  intro cm o
  subst count
  obtain ⟨sr,ss,st,each⟩ := openings_hold ms cm (d - c) positions positions.size
  have bottom : (leafLayer ms (2 ^ d) rows salts).size = 2 ^ d := by simp [leafLayer]
  have capSize : cm.cap.size = 2 ^ c := by
    simp only [cm,committed]
    rw [layerAt_size ms d _ bottom,Nat.sub_sub_self fits]
  have capWidth : cm.cap.any (·.size != ms.digestLen) = false := none_wrong _ _ fun i h => by
    rw [capSize] at h
    exact layerAt_width sized d rows salts _ (by rwa [Nat.sub_sub_self fits])
  have sibling : ∀ j < positions.size, ∀ i < d - c, (siblingAt cm.layers positions[j]! i).size = ms.digestLen := by
    intro j hj i hi
    simp only [siblingAt,cm,committed]
    rw [layersTo_get ms d _ (by omega)]
    refine layerAt_width sized d rows salts i ?_
    have := shifted (inside j hj) (show i ≤ d by omega)
    obtain ⟨k,hk⟩ : ∃ k, d - i = k + 1 := ⟨d - i - 1,by omega⟩
    rw [hk] at this ⊢
    exact beside_lt this
  have siblingWidth : o.siblings.any (·.size != ms.digestLen) = false := none_wrong _ _ fun i h => by
    rw [ss] at h
    have pos : 0 < d - c := Nat.pos_of_ne_zero fun z => by simp [z] at h
    have hj : i / (d - c) < positions.size := Nat.div_lt_of_lt_mul (by rwa [Nat.mul_comm])
    have := (each _ hj).2.1 _ (Nat.mod_lt i pos)
    rw [Nat.mul_comm,Nat.div_add_mod] at this
    rw [this]
    exact sibling _ hj _ (Nat.mod_lt i pos)
  have all : (List.range positions.size).find? (fun j => !opens ms cm.cap c d lanes positions[j]! o.rows[j]!
      (o.salts.getD j ByteArray.empty) (sibsOf o.siblings (d - c) j)) = none := by
    rw [List.find?_eq_none]
    intro j hj
    have hj : j < positions.size := by simpa using hj
    obtain ⟨row,path,salt⟩ := each j hj
    have here := inside j hj
    have saltIs : o.salts.getD j ByteArray.empty = salts[positions[j]!]! := by
      rw [salt]
      split
      · rename_i zero
        have := salted _ here
        rw [zero] at this
        exact (ByteArray.size_eq_zero_iff.mp this).symm
      · rfl
    have climbTop := climbs ms d (leafLayer ms (2 ^ d) rows salts) here (d - c) 0 (by omega)
    simp only [Nat.zero_add,Nat.shiftRight_zero,layerAt] at climbTop
    have list : sibsOf o.siblings (d - c) j =
        (List.range' 0 (d - c)).map fun i => (layerAt ms d (leafLayer ms (2 ^ d) rows salts) i)[(positions[j]! >>> i) ^^^ 1]! := by
      rw [Verifier.siblings_of _ _ _ _ ss hj]
      refine List.map_congr_left fun i h => ?_
      have h : i < d - c := by simpa using h
      rw [path i h]
      simp only [siblingAt,cm,committed]
      rw [layersTo_get ms d _ (by omega)]
    have leafIs : ms.leaf rows[positions[j]!]! salts[positions[j]!]! = (leafLayer ms (2 ^ d) rows salts)[positions[j]!]! := by
      rw [leafLayer,tabulated _ here]
    have entry : cm.cap.getD (positions[j]! >>> (d - c)) ByteArray.empty =
        (layerAt ms d (leafLayer ms (2 ^ d) rows salts) (d - c))[positions[j]! >>> (d - c)]! := by
      have below : positions[j]! >>> (d - c) < cm.cap.size := by
        have := shifted here (show d - c ≤ d by omega)
        rwa [Nat.sub_sub_self fits,← capSize] at this
      show cm.cap.getD _ _ = cm.cap[_]!
      rw [getElem!_pos cm.cap _ below]
      simp [Array.getD,below]
    have rowIs : o.rows[j]! = rows[positions[j]!]! := row
    simp only [opens,rowIs,saltIs,leafIs,list,climbTop,entry,wide _ here,salted _ here]
    simp
  unfold merkleCheck
  rw [ite_eq_right (by simp [capSize,show o.rows.size = _ from sr,show o.siblings.size = _ from ss,show o.salts.size = _ from st]),
    ite_eq_right (by rw [capWidth,siblingWidth]; simp),all]
  rfl

/-- The same of the graphs: commit, open and check. -/
theorem merkle_accepts (v : Verifier.Variant) (sized : Sized ms) {c d lanes n : Nat} (fits : c ≤ d)
    (rows : Array (Array F128)) (salts : Array ByteArray) (positions : Array Nat) (count : positions.size = n)
    (inside : ∀ j < n, positions[j]! < 2 ^ d) (wide : ∀ q < 2 ^ d, rows[q]!.size = lanes)
    (salted : ∀ q < 2 ^ d, salts[q]!.size = ms.saltBytes) (x : Verifier.MerkleWire → Val (Verifier.Kind.type v))
    (hp : x .positions = ⟨.indices,positions⟩)
    (hc : x .cap = ⟨.files,(committed ms c d rows salts).cap⟩)
    (hr : x .rows = ⟨.rows,(openings ms (committed ms c d rows salts) (d - c) n positions).rows⟩)
    (hs : x .siblings = ⟨.files,(openings ms (committed ms c d rows salts) (d - c) n positions).siblings⟩)
    (ht : x .salts = ⟨.files,(openings ms (committed ms c d rows salts) (d - c) n positions).salts⟩) :
    Flow.eval (Verifier.truth v) (Verifier.merkleFlow v ms c d lanes n) x = .ok Empty.elim := by
  rw [Verifier.merkle_eval v ms _ c d lanes n positions _ _ _ count x hc hp hr hs ht,
    check_accepts sized fits rows salts positions count inside wide salted]
  rfl

/-- A codeword's rows have the level's lanes. -/
theorem codeword_wide (lv : Level) (g : Array F128) (q : Nat) (h : q < 2 ^ lv.d) :
    (codeword lv g)[q]!.size = 2 ^ lv.lanes := by
  rw [codeword,tabulated _ h]
  simp [codeRow]
end Accepts

end Verity.Flock.Argument.Prover
