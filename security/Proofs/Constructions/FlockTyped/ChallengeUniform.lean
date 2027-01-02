module

public import Proofs.Constructions.FlockTyped.ChallengeCapacity
import Proofs.Flock.Claims.Complete.Zk.RankBridge
import Mathlib.Data.List.InsertIdx

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open Verity Rounds
open _root_.Flock (F128)
open FlockDeploy (Coin)

local notation "field" => Format.number numberCodec 128

/-- Each draw reads a prefix of its own block. The concatenation thus
uses a fixed list of distinct coordinates, independent of their values. -/
private theorem select_fields {k : ℕ} (js : List (Fin k)) (distinct : js.Nodup)
    (width : ℕ → ℕ) (fits : ∀ i < js.length, width i / 128 ≤ 65536) :
    ∃ coords : List (Fin k × Fin 65536), coords.Nodup ∧
      (∀ t ∈ coords, t.1 ∈ js) ∧ ∀ r : Fin k → Coin,
      ((js.map r).mapIdx fun i c => challengeFields c (width i)).flatten =
        (coords.map fun t => (field).write (r t.1 t.2)).flatten := by
  induction js generalizing width with
  | nil => exact ⟨[], by simp⟩
  | cons j js ih =>
    obtain ⟨fresh, rest⟩ := List.nodup_cons.mp distinct
    obtain ⟨tail, unique, mem, eq⟩ := ih rest (fun i => width (i+1))
      (fun i h => fits (i+1) (Nat.succ_lt_succ h))
    let n := width 0 / 128
    have bound : n ≤ 65536 := fits 0 (by simp)
    let addr := fun i : Fin n => (j, i.castLE bound)
    refine ⟨List.ofFn addr ++ tail, ?_, ?_, ?_⟩
    · apply List.nodup_append.mpr
      refine ⟨List.nodup_ofFn.mpr ?_, unique, ?_⟩
      · intro i l e
        exact Fin.ext (congrArg (fun t => t.2.val) e)
      · intro t ht u ht' e
        subst u
        obtain ⟨i, rfl⟩ := List.mem_ofFn.mp ht
        exact fresh (mem (addr i) ht')
    · intro t ht
      rcases List.mem_append.mp ht with h | h
      · obtain ⟨i,rfl⟩ := List.mem_ofFn.mp h
        exact List.mem_cons_self
      · exact List.mem_cons_of_mem _ (mem t h)
    · intro r
      simp only [List.map_cons, List.mapIdx_cons, List.flatten_cons, List.map_append,
        List.flatten_append]
      rw [eq r]
      simp only [challengeFields, writeVector_eq, Format.count, List.map_ofFn]
      congr 2
      apply congrArg List.ofFn
      funext i
      simp [Coin.at, i.isLt.trans_le bound, addr]
      rfl


private theorem vector_uniform {n bits : ℕ} (size : n * 128 = bits) (P : Message → Prop) :
    Claims.Pr (fun x : Fin n → F128 => P ((Format.vector field n).write x)) =
      Claims.Pr (fun y : Fin bits → Bool => P (List.ofFn y)) := by
  subst bits
  let write := (Format.vector field n).write
  have len (x) : (write x).length = n * 128 :=
    length_writeVector field 128 number_length n x
  let encode := fun x => fun i : Fin (n*128) => (write x)[i.val]'(by rw [len]; exact i.isLt)
  have back (x) : List.ofFn (encode x) = write x := by
    apply List.ext_getElem
    · rw [List.length_ofFn, len]
    · intro i hi _
      rw [List.getElem_ofFn]
  have read (x) : (Draws.next (Format.vector field n)).all (write x) = some x :=
    (reads_next_vector field (reads_number numberCodec 128 number_length number_back) n x).all
  have inj : Function.Injective encode := by
    intro x y eq
    have same := (back x).symm.trans ((congrArg List.ofFn eq).trans (back y))
    apply Option.some.inj
    rw [← read x, ← read y, same]
  have card : Fintype.card F128 = 2 ^ 128 := by
    simpa [everyNumber] using length_everyNumber
  have bij : Function.Bijective encode := by
    apply (Fintype.bijective_iff_injective_and_card encode).mpr
    refine ⟨inj, ?_⟩
    simp only [Fintype.card_fun, Fintype.card_fin, Fintype.card_bool, card, ← pow_mul, Nat.mul_comm 128 n]
  refine Eq.trans ?_ (FlockComplete.Pr_equiv (Equiv.ofBijective encode bij)
    (fun y => P (List.ofFn y)))
  exact Claims.Pr_congr fun x => iff_of_eq (congrArg P (back x).symm)

/-- Uniform blocks give a uniform tape if no draw reads beyond its block.
This holds for any event, including a verifier's decision against a fixed peer. -/
theorem unpackBlocks_uniform (zk : Bool) (S : Constraints) {k n : ℕ} (room : n ≤ k)
    (count : n = 1 + 2 * (drawCount
      (if zk then maskedRepetitionTurns S 128 else repetitionTurns S 128) + 1))
    (fits : fitsBlock 65536 (if zk then maskedSessionTurns S 128 else sessionTurns S 128))
    (P : Message → Prop) :
    Claims.Pr (fun r : Fin k → Coin =>
      P (unpackBlocks zk S ((List.range n).map (Claims.coinSeq r))).flatten) =
    Claims.Pr (fun r : Fin (if zk then maskedChallengeBits S else challengeBits S) → Bool =>
      P (List.ofFn r)) := by
  let ts := if zk then maskedSessionTurns S 128 else sessionTurns S 128
  let rep := drawCount (if zk then maskedRepetitionTurns S 128 else repetitionTurns S 128)
  let js := List.ofFn fun i : Fin n => i.castLE room
  have unique : js.Nodup := List.nodup_ofFn.mpr fun _ _ e => Fin.ext (congrArg (fun i : Fin k => i.val) e)
  have atMost (i : ℕ) (_ : i < (usedBlocks rep js).length) :
      (drawWidths ts).getD i 0 / 128 ≤ 65536 := by
    rw [List.getD_eq_getElem?_getD]
    by_cases h : i < (drawWidths ts).length
    · rw [List.getElem?_eq_getElem h, Option.getD_some]
      have bound := fits _ (List.getElem_mem h)
      omega
    · simp [List.getElem?_eq_none (not_lt.mp h)]
  obtain ⟨coords, nodup, _, selected⟩ := select_fields (usedBlocks rep js)
    ((unique.eraseIdx _).eraseIdx _) (fun i => (drawWidths ts).getD i 0) atMost
  let write := (Format.vector field coords.length).write
  let pick := fun (r : Fin k → Coin) (i : Fin coords.length) => r (coords.get i).1 (coords.get i).2
  have pack (r : Fin k → Coin) :
      (unpackBlocks zk S ((List.range n).map (Claims.coinSeq r))).flatten = write (pick r) := by
    have head : (List.range n).map (Claims.coinSeq r) = js.map r := by
      apply List.ext_getElem
      · simp [js]
      · intro i hi _
        simp only [List.length_map, List.length_range] at hi
        simp [js, Claims.coinSeq, hi.trans_le room]
    have eq : usedBlocks rep (js.map r) = (usedBlocks rep js).map r := by
      simp only [usedBlocks, List.eraseIdx_map]
    rw [head]
    change ((usedBlocks rep (js.map r)).mapIdx (blockMessage ts)).flatten = _
    rw [eq, show ((usedBlocks rep js).map r |>.mapIdx (blockMessage ts)).flatten = _
      from selected r, show write = (Format.vector field coords.length).write from rfl, writeVector_eq]
    have pick_eq : List.ofFn (pick r) = coords.map (fun t => r t.1 t.2) := by
      conv => rhs; rw [← List.ofFn_get coords, List.map_ofFn]
      rfl
    rw [pick_eq]
    simp only [Format.count, List.map_map, Function.comp_def]
  have size : coords.length * 128 = if zk then maskedChallengeBits S else challengeBits S := by
    let r : Fin k → Coin := fun _ => default
    rw [← length_writeVector field 128 number_length _ (pick r)]
    exact (congrArg List.length (pack r).symm).trans
      (unpackBlocks_length zk S _ (by simp [count]))
  let e : (Fin k → Coin) ≃ (Fin k × Fin 65536 → F128) :=
    (Equiv.curry (Fin k) (Fin 65536) F128).symm
  simp only [pack]
  refine Eq.trans ?_ (vector_uniform size P)
  refine Eq.trans ?_ (FlockComplete.MaskRank.Pr_comp_inj coords.get
    (List.nodup_iff_injective_get.mp nodup) (fun f => P (write f)))
  exact FlockComplete.Pr_equiv e (fun g => P (write (g ∘ coords.get)))

end Constructions.FlockTyped.Deployed
