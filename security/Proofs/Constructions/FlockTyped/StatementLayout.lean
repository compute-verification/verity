module

public import constructions.FlockTyped.Statement
public import Proofs.Constructions.FlockTyped.LinkPhase

/-! Where the constraints of a circuit statement put each bit: `place` undoes the column functions, every column is
below 2^`blockLog`, and a digest's region is its columns, in whole words of 128 bits (`regions_whole`). -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Verity.Security

variable {D : CircuitDescription RowOp} {blindBits width : ℕ} {commit : Commitment (Bits blindBits) width}
  (C : CommitmentCircuit commit) (s : DecidedStatement D commit)

/-- The column of bit i of port p's digest. -/
def digestColumn (width p i : ℕ) : ℕ := 2 ^ digestLog width * (p + 1) + i

theorem le_logUp (n : ℕ) : n ≤ 2 ^ logUp n := by
  unfold logUp
  split
  · omega
  · have := Nat.lt_log2_self (n := n - 1); omega

theorem width_le : width ≤ 2 ^ digestLog width :=
  (le_logUp width).trans (Nat.pow_le_pow_right (by norm_num) (le_max_right _ _))

theorem locate_start : ∀ (l : List ℕ) (p j : ℕ) (hp : p < l.length), j < l[p] → locate l ((l.take p).sum + j) = some (p, j)
  | n :: ns, 0, j, _, hj => by simpa [locate] using hj
  | n :: ns, p + 1, j, hp, hj => by
    have := locate_start ns p j (by simpa using hp) (by simpa using hj)
    simp [locate, show n + (ns.take p).sum + j - n = (ns.take p).sum + j by omega, this]
    omega

theorem locate_some : ∀ (l : List ℕ) (x p j : ℕ), locate l x = some (p, j) → x = (l.take p).sum + j
  | n :: ns, x, p, j, h => by
    unfold locate at h
    split at h
    · simp only [Option.some.injEq, Prod.mk.injEq] at h; simp [← h.1, h.2]
    · simp only [Option.map_eq_some_iff, Prod.mk.injEq, Prod.exists] at h
      obtain ⟨q, i, found, rfl, rfl⟩ := h
      have := locate_some ns _ _ _ found
      simp; omega

/-! ## Each part's columns -/

theorem gatesAt_pos : 0 < gatesAt s := Nat.mul_pos (Nat.two_pow_pos _) (Nat.succ_pos _)

theorem digestColumn_pos (p i : ℕ) : 0 < digestColumn width p i :=
  Nat.add_pos_left (Nat.mul_pos (Nat.two_pow_pos _) p.succ_pos) i

theorem digestColumn_lt {p i : ℕ} (hp : p < s.ports.length) (hi : i < 2 ^ digestLog width) :
    digestColumn width p i < gatesAt s := by
  unfold digestColumn gatesAt
  calc _ < 2 ^ digestLog width * (p + 1) + 2 ^ digestLog width := by omega
    _ = 2 ^ digestLog width * (p + 1 + 1) := by ring
    _ ≤ _ := Nat.mul_le_mul_left _ (by omega)

theorem digestColumn_div {p i : ℕ} (hi : i < 2 ^ digestLog width) :
    digestColumn width p i / 2 ^ digestLog width = p + 1 ∧ digestColumn width p i % 2 ^ digestLog width = i := by
  unfold digestColumn
  constructor
  · rw [Nat.mul_add_div (Nat.two_pow_pos _), Nat.div_eq_of_lt hi, add_zero]
  · rw [Nat.mul_add_mod, Nat.mod_eq_of_lt hi]

theorem place_zero (sizes : List ℕ) : place C s sizes 0 = .pin := by simp [place]

theorem place_digest (sizes : List ℕ) (p : Fin s.ports.length) (i : Fin width) :
    place C s sizes (digestColumn width p i) = .digest p i := by
  have hi := i.isLt.trans_le width_le
  obtain ⟨hd, hm⟩ := digestColumn_div (p := p.val) hi
  have low := digestColumn_lt s p.isLt hi
  unfold place
  rw [ite_eq_right (digestColumn_pos p i).ne', ite_eq_left low, dite_eq_left ⟨by omega, by omega, by omega⟩]
  congr 1 <;> apply Fin.ext <;> simp [hd, hm]

theorem place_pad (sizes : List ℕ) {p i : ℕ} (hp : p < s.ports.length) (hi : i < 2 ^ digestLog width) (past : ¬i < width) :
    place C s sizes (digestColumn width p i) = .zero := by
  obtain ⟨-, hm⟩ := digestColumn_div (p := p) hi
  unfold place
  rw [ite_eq_right (digestColumn_pos p i).ne', ite_eq_left (digestColumn_lt s hp hi), dite_eq_right (by omega)]

theorem place_gate (sizes : List ℕ) (g : D.Gate) : place C s sizes (gateColumn s g) = .gate g := by
  have := gatesAt_pos s
  unfold place gateColumn
  rw [ite_eq_right (by omega), ite_eq_right (by omega), dite_eq_left (by have := g.isLt; omega)]
  congr 1; apply Fin.ext; simp

theorem portSizes_get (p : Fin s.ports.length) : (portSizes C s)[p.val]'(by simp [portSizes]) =
    (portCircuit C s p).size - (s.ports.get p).1.gates.length := by simp [portSizes, portCircuit]

theorem portColumn_message (sizes : List ℕ) (p : Fin s.ports.length) (i : Fin (s.ports.get p).1.gates.length) :
    portColumn s sizes p i = gateColumn s ((s.ports.get p).1.gates.get i) := by
  unfold portColumn; rw [dite_eq_left i.isLt]

theorem place_own (p : Fin s.ports.length) (g : (portCircuit C s p).Gate) (own : (s.ports.get p).1.gates.length ≤ g.val) :
    place C s (portSizes C s) (portColumn s (portSizes C s) p g) = .own p g := by
  have := gatesAt_pos s
  have size := portSizes_get C s p
  have found := locate_start (portSizes C s) p (g - (s.ports.get p).1.gates.length) (by simp [portSizes])
    (by rw [size]; have := g.isLt; omega)
  unfold place portColumn portsAt
  rw [dite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega), dite_eq_right (by omega),
    show gatesAt s + D.size + ((portSizes C s).take p).sum + (g - (s.ports.get p).1.gates.length) - (gatesAt s + D.size) =
      ((portSizes C s).take p).sum + (g - (s.ports.get p).1.gates.length) by omega, found]
  simp only [p.isLt, dite_true]
  rw [dite_eq_left (by have := g.isLt; simp only [Fin.eta]; omega)]
  congr 1; apply Fin.ext; simp only [Fin.eta]; omega

/-! ## A column is the one its part gives -/

theorem of_place_digest {sizes : List ℕ} {c : ℕ} {p : Fin s.ports.length} {i : Fin width}
    (h : place C s sizes c = .digest p i) : c = digestColumn width p i := by
  unfold place at h
  split at h
  · cases h
  split at h
  · split at h
    · next into =>
      obtain ⟨rfl, rfl⟩ := Place.digest.inj h
      have := Nat.div_add_mod c (2 ^ digestLog width)
      simp only [digestColumn, Nat.sub_add_cancel into.1, this]
    · cases h
  split at h
  · cases h
  split at h
  · split at h <;> cases h
  split at h
  · split at h
    · cases h
    · cases h
  · cases h

theorem of_place_gate {sizes : List ℕ} {c : ℕ} {g : D.Gate} (h : place C s sizes c = .gate g) : c = gateColumn s g := by
  unfold place at h
  split at h
  · cases h
  split at h
  · split at h
    · cases h
    · cases h
  split at h
  · obtain rfl := Place.gate.inj h
    simp only [gateColumn]; omega
  split at h
  · split at h <;> cases h
  split at h
  · split at h
    · cases h
    · cases h
  · cases h

theorem of_place_own {sizes : List ℕ} {c : ℕ} {p : Fin s.ports.length} {g : (portCircuit C s p).Gate}
    (h : place C s sizes c = .own p g) : (s.ports.get p).1.gates.length ≤ g.val ∧ c = portColumn s sizes p g := by
  unfold place at h
  split at h
  · cases h
  split at h
  · split at h
    · cases h
    · cases h
  split at h
  · cases h
  split at h
  · split at h <;> cases h
  split at h
  · split at h
    · next q j found _ _ =>
      obtain ⟨rfl, same⟩ := Place.own.inj h
      obtain rfl := eq_of_heq same
      have := locate_some _ _ _ _ found
      refine ⟨Nat.le_add_right _ _, ?_⟩
      simp only [portColumn, portsAt] at this ⊢
      rw [dite_eq_right (by omega)]
      omega
    · cases h
  · cases h

/-! ## Every column is in the block -/

theorem columns_le_mask : portsAt s + (portSizes C s).sum ≤ (maskSlot C s).start := by
  simp only [maskSlot, maskSlotAt, maskLog]; omega

theorem mask_le : (maskSlot C s).start + 2 ^ maskLog ≤ 2 ^ blockLog C s :=
  (le_logUp _).trans (Nat.pow_le_pow_right (by norm_num) (le_max_right _ _))

theorem columns_le : portsAt s + (portSizes C s).sum ≤ 2 ^ blockLog C s :=
  (columns_le_mask C s).trans ((Nat.le_add_right _ _).trans (mask_le C s))

/-- **The constraints fit Flock** at m at most k, 24 or more, where the columns do and `least` is. -/
theorem constraints_m_le {least k : ℕ} (hk : 24 ≤ k) : (constraints C s least).m ≤ k ↔
    least ≤ k ∧ (maskSlot C s).start + 2 ^ maskLog ≤ 2 ^ k := by
  have digest : digestLog width ≤ 24 := max_le (by norm_num) (logUp_le C.narrow)
  rw [constraints_m, max_le_iff, blockLog, max_le_iff]
  exact and_congr_right fun _ => ⟨fun h => (le_logUp _).trans (Nat.pow_le_pow_right (by norm_num) h.2),
    fun h => ⟨digest.trans hk, logUp_le h⟩⟩

theorem gateColumn_lt (g : D.Gate) : gateColumn s g < 2 ^ blockLog C s := by
  have := columns_le C s
  have := g.isLt
  unfold portsAt at *; unfold gateColumn; omega

theorem digestColumn_bound {p i : ℕ} (hp : p < s.ports.length) (hi : i < 2 ^ digestLog width) :
    digestColumn width p i < 2 ^ blockLog C s := by
  have := columns_le C s
  have := digestColumn_lt s hp hi
  unfold portsAt at *; omega

theorem portColumn_lt_ports (p : Fin s.ports.length) (g : (portCircuit C s p).Gate) :
    portColumn s (portSizes C s) p g < portsAt s + (portSizes C s).sum := by
  unfold portColumn
  split
  · next h => have := ((s.ports.get p).1.gates.get ⟨g, h⟩).isLt; unfold portsAt gateColumn; omega
  · have here : p.val < (portSizes C s).length := by simp [portSizes]
    have size := portSizes_get C s p
    have total := List.sum_take_add_sum_drop (portSizes C s) p
    rw [List.drop_eq_getElem_cons here, List.sum_cons] at total
    have := g.isLt
    omega

theorem portColumn_lt (p : Fin s.ports.length) (g : (portCircuit C s p).Gate) :
    portColumn s (portSizes C s) p g < 2 ^ blockLog C s := (portColumn_lt_ports C s p g).trans_le (columns_le C s)

/-! ## The regions -/

theorem digestRegion_length {kLog blocksLog : ℕ} (wide : digestLog width ≤ kLog) (narrow : width ≤ 2 ^ 24) (p : ℕ)
    (digest : Bits width) : (digestRegion blocksLog wide narrow p digest).free.length = digestLog width := by
  simp [digestRegion]

theorem digestRegion_free {kLog blocksLog : ℕ} (wide : digestLog width ≤ kLog) (narrow : width ≤ 2 ^ 24) (p : ℕ)
    (digest : Bits width) (j : Fin kLog) :
    j ∈ (digestRegion blocksLog wide narrow p digest).free ↔ j.val < digestLog width := by
  simp only [digestRegion, List.mem_map, List.mem_finRange, true_and]
  exact ⟨fun ⟨t, e⟩ => e ▸ t.isLt, fun h => ⟨⟨j, h⟩, rfl⟩⟩

/-- An address is a digest's i-th position only where it is the column of the digest's bit i. -/
theorem digestRegion_at {kLog blocksLog : ℕ} (wide : digestLog width ≤ kLog) (narrow : width ≤ 2 ^ 24) (p : ℕ)
    (digest : Bits width) (c : Fin (2 ^ kLog)) (i : Fin (2 ^ (digestRegion blocksLog wide narrow p digest).free.length))
    (fits : digestColumn width p i < 2 ^ kLog) (at_ : (digestRegion blocksLog wide narrow p digest).At c i) :
    i.val < 2 ^ digestLog width ∧ c.val = digestColumn width p i := by
  have hi := i.isLt.trans_eq (congrArg (2 ^ ·) (digestRegion_length wide narrow p digest))
  refine ⟨hi, Nat.eq_of_testBit_eq fun j => ?_⟩
  by_cases hj : j < kLog
  · have bit := at_ ⟨j, hj⟩
    simp only [Region.bitAt, digestRegion_free] at bit
    rw [digestColumn, Nat.testBit_two_pow_mul_add _ hi, bit]
    split
    · next low =>
      have := Region.idxOf_get (R := digestRegion blocksLog wide narrow p digest) ⟨j, by simpa [digestRegion] using low⟩
      simp only [digestRegion, List.getElem_map, List.getElem_finRange] at this ⊢
      exact congrArg i.val.testBit this
    · next high => simp [digestRegion, Nat.testBit_two_pow_mul, Nat.not_lt.mp high]
  · have high := Nat.pow_le_pow_right (n := 2) (by norm_num) (Nat.not_lt.mp hj)
    rw [Nat.testBit_lt_two_pow (c.isLt.trans_le high), Nat.testBit_lt_two_pow (fits.trans_le high)]

/-- A column is in a region where its bits off the free ones are the region's. -/
theorem Region.at_iff {kLog blocksLog : ℕ} (R : Region kLog blocksLog) (c : Fin (2 ^ kLog)) :
    (∃ i, R.At c i) ↔ ∀ j : Fin kLog, j ∉ R.free → c.val.testBit j.val = R.fixed.testBit j.val :=
  ⟨fun ⟨i, h⟩ j off => by rw [h j, Region.bitAt, ite_eq_right off],
    fun agree => ⟨R.index c, by have := R.pos_at (R.index c); rwa [R.pos_index c agree] at this⟩⟩

theorem digestRegion_whole {kLog blocksLog : ℕ} (wide : digestLog width ≤ kLog) (narrow : width ≤ 2 ^ 24) (p : ℕ)
    (digest : Bits width) (c c' : Fin (2 ^ kLog)) (word : c.val / 128 = c'.val / 128) :
    (∃ i, (digestRegion blocksLog wide narrow p digest).At c i) ↔
      ∃ i, (digestRegion blocksLog wide narrow p digest).At c' i := by
  rw [Region.at_iff, Region.at_iff]
  refine forall_congr' fun j => imp_congr_right fun off => ?_
  rw [digestRegion_free] at off
  have seven : 7 ≤ j.val := (le_max_left _ _).trans (not_lt.mp off)
  have high (a : ℕ) : a.testBit j.val = (a / 128).testBit (j.val - 7) := by
    rw [show 128 = 2 ^ 7 by norm_num, Nat.testBit_div_two_pow, Nat.sub_add_cancel seven]
  rw [high c, high c', word]

/-- **Every region is whole words of 128 bits**, at every width of the commitment: of two columns in one word, both are
    in it or neither. -/
theorem regions_whole (least : ℕ) (R) (mem : R ∈ (constraints C s least).regions)
    (c c' : Fin (2 ^ (constraints C s least).kLog)) (word : c.val / 128 = c'.val / 128) :
    (∃ i, R.At c i) ↔ ∃ i, R.At c' i := by
  obtain ⟨p, -, rfl⟩ := List.mem_map.mp mem
  exact digestRegion_whole (digestLog_le C s) C.narrow p _ c c' word

end Constructions.FlockTyped
