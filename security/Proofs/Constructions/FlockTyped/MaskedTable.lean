module

public import Proofs.Constructions.FlockTyped.MaskedCandidate
public import Proofs.Constructions.FlockTyped.MaskedFrontCount
public import Proofs.Constructions.FlockTyped.MaskedDecoder

/-! A list fixed by the root contains a satisfying table outside the counted errors. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open Verity Verity.Security FlockSoundness FlockSoundness.Model
open _root_.Flock (F128)
open FlockSoundness.Refine (fOf)

/-- Decode the padded candidates for this repetition using only the
recovered word. Different candidates can give the same table. -/
noncomputable def maskedTables (S : Constraints) (padding : F128) (rep : ℕ)
    (word : ℕ → List Word) : List (Table S) :=
  let lv := hiddenLevel0 S.m
  (decodedPads lv rep word).map fun M => unpackTable packing S (tableOf (padWit (fOf padding) M))

theorem maskedTables_length (S : Constraints) (padding : F128) (rep : ℕ) (word : ℕ → List Word) :
    let lv := hiddenLevel0 S.m
    lv.d ≤ 40 → 2 ^ lv.cols + lv.tPad ≤ 2 ^ lv.d →
    (maskedTables S padding rep word).length ≤ (modelLevel lv).padListBound lv.tPad := by
  intro lv hd room
  rw [maskedTables, List.length_map, ← List.toFinset_card_of_nodup (decodedPads_nodup lv rep word)]
  exact (Finset.card_le_card (decodedPads_subset lv rep word)).trans (hidden_list_bound lv hd room rep word)

private theorem decodedPads_first (m : ℕ) (large : 25 ≤ m) (small : m ≤ 35) (rep : ℕ)
    (word : ℕ → List Word) :
    let lv := hiddenLevel0 m
    (decodedPads lv rep word).toFinset =
      padList execArith (modelLevel lv) lv.tPad lv.lanes 2 rep (laneTable word) := by
  have all : ∀ n < 36, 25 ≤ n → let lv := hiddenLevel0 n
    lv.d ≤ 40 ∧ 2 ^ lv.cols + lv.tPad ≤ 2 ^ lv.d ∧
      10000 < 2 ^ lv.d * (2 ^ lv.cols + lv.tPad) := by decide
  obtain ⟨hd, room, many⟩ := all m (by omega) large
  exact decodedPads_exact _ hd room many rep word

/-- Any one repetition suffices. The candidate surviving the batch
satisfies all products and pins outside the front error. The link
checks then give the required bits of every public region. -/
theorem maskedFlock_table {Digest : Type} [Inhabited Digest] [DecidableEq Digest]
    {Op : Nat → Type} {Blind : Type} {w : Nat}
    (D : CircuitDescription Op) (commit : Commitment Blind w)
    (constraints : DecidedStatement D commit → Constraints)
    (padding : F128) (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest)
    (tauLeaf : Word → List Bool → Digest) (saltBits : ℕ) (point : ℕ → F128)
    (s : DecidedStatement D commit) (m : MaskedSessionResponse Digest F128 (constraints s))
    (c : MaskedSessionCoins F128 (constraints s)) (second : Bool)
    (large : 25 ≤ (constraints s).m) (small : (constraints s).m ≤ 35)
    (rad : ℕ → ℕ) (pool : ℕ → List (Entry Digest))
    (pads : LinkPoints F128 (constraints s) → MaskedCoins F128 (constraints s) →
      Fin (padCount (constraints s)) → F128)
    (ok : maskedFlock D commit constraints lagrange skip pinned packing omega padding node leaf tauLeaf
      saltBits point low s m c = true) :
    let S := constraints s
    let k := if second then c.second else c.first
    let u := if second then m.second else m.first
    let rep := if second then 1 else 0
    let h := pads c.points (if second then c.first else c.second)
    let links := link S c.points
    let lv := fun j => (hiddenSchedule S.m).getD j noLevel
    let size := fun j => 2 ^ (lv j).lanes + if j = 0 then extraLanes else 0
    let word := fun cap => recoveredWord node leaf saltBits cap (lv 0) (size 0) (pool 0)
    let tables := fun cap => maskedTables S padding rep (word cap)
    h (Slot.product : Slot S).index = h (Slot.a : Slot S).index * h (Slot.b : Slot S).index →
    (∀ e ∈ maskedRows lagrange skip pinned packing links u.covered u.inner.c k.plain k.pair,
      e.1.eval h = e.2.eval h) →
    (∀ j < (hiddenSchedule S.m).length, ¬ rowDisagrees node leaf saltBits (lv j) (size j) j
      (pool j) (laterEntries low second c (some m))) →
    ¬ SessionLevelError lagrange skip pinned packing omega padding node leaf saltBits low rad
      (fun _ A => A 0) second c m pool →
    ¬ SessionStartError padding rad second pads word c m →
    ¬ SessionFrontError lagrange skip pinned packing second pads tables c m →
    ¬ LinkAny S (tables m.root) links →
    ∃ z ∈ tables m.root, Satisfies S z := by
  intro S k u rep h links lv size word tables closed fixed rows explained good front linked
  obtain ⟨product, eqs, M, mem, claim⟩ := maskedFlock_candidate D commit constraints padding node leaf
    tauLeaf saltBits point s m c second rad pool pads ok closed fixed rows explained good
  let z := unpackTable packing S (tableOf (padWit (fOf padding) M))
  have found : M ∈ decodedPads (hiddenLevel0 S.m) rep (word m.root) := by
    apply List.mem_toFinset.mp
    erw [decodedPads_first S.m large small rep (word m.root)]
    exact mem
  have listed : z ∈ tables m.root := List.mem_map.mpr ⟨M, found, rfl⟩
  have valid : ¬ FalseIn S z links :=
    fun failed => front ⟨z, listed, failed, eqs, product, claim⟩
  obtain ⟨products, pins, regions⟩ := Classical.not_not.mp valid
  exact ⟨z, listed, products, pins, Classical.not_not.mp
    (fun failed => linked ⟨z, listed, failed, regions⟩)⟩

end Constructions.FlockTyped.Deployed
