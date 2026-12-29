import evidence.Constructions.Flock.Prover.OpenSteps
import evidence.Constructions.Flock.Prover.CommitAccepts

/-! What the verifier accepts of a level the prover opens, proved for every
    size: each round it replays returns the prover's live coins, and each
    level's queries open to the level's cap. -/
set_option autoImplicit false
namespace Verity.Flock.Argument.Prover
open _root_.Flock
open _root_.Flock.Transcript
open Verity.Local

/-- **A round replays.** Where the verifier's record holds, at its place,
    the round the prover's send made, its squeeze returns the prover's coins. -/
theorem draw_replay (kind : UInt8) (n : Nat) (t v : Transcript) (coins : Array F128) (pending : v.pending = t.pending)
    (positive : n ≠ 0) (recorded : v.rounds[v.k]? = some ⟨n,ByteArray.empty,coins,some (framed t kind n)⟩) :
    Transcript.squeeze kind n v = .ok (coins,{ v with pending := ByteArray.empty, k := v.k + 1 }) := by
  have same : framed v kind n = framed t kind n := by simp [framed,pending]
  simp only [Transcript.squeeze,same,positive,↓reduceIte,recorded,Round.answers,not_true_eq_false,ne_eq]

/-- The prover's record after a send: the round it made, at the place its count was. -/
theorem draw_records {C : Type} (ch : Channel C) (kind : UInt8) (n : Nat) (s : Sent × C) (positive : n ≠ 0)
    {d : (Array F128 × Sent) × C} (run : go (draw ch kind n) s = .ok d) :
    d.1.2.transcript.rounds = s.1.transcript.rounds.push ⟨n,ByteArray.empty,d.1.1,some (framed s.1.transcript kind n)⟩ ∧
      d.1.2.transcript.k = s.1.transcript.k + 1 := by
  have shape : go (draw ch kind n) s = (ch.round (framed s.1.transcript kind n)).run s.2 >>= fun c => .ok
      (((Array.range n).map c.1,{ s.1 with transcript := { s.1.transcript with
        pending := ByteArray.empty, k := s.1.transcript.k + 1,
        rounds := s.1.transcript.rounds.push ⟨n,ByteArray.empty,(Array.range n).map c.1,some (framed s.1.transcript kind n)⟩ } }),c.2) := by
    simp only [go,draw,act,squeezeP,positive,↓reduceIte,StateT.run,bind,StateT.bind,pure,StateT.pure,Except.pure]
    cases ch.round (framed s.1.transcript kind n) s.2 <;> rfl
  rw [shape] at run
  cases h : (ch.round (framed s.1.transcript kind n)).run s.2 <;> rw [h] at run <;> cases run
  exact ⟨rfl,rfl⟩

/-- Every position a level's coins choose is a row of its codeword. -/
theorem positions_below (lv : Level) (coins : Array F128) (strata : ∀ c ∈ lv.strata, c ≤ lv.d) :
    ∀ p ∈ positions lv coins, p < 2 ^ lv.d := by
  unfold positions
  simp only [Std.Legacy.Range.forIn_eq_forIn_range',← Array.forIn_toList,List.forIn_pure_yield_eq_foldl,pure_bind,
    Std.Legacy.Range.size,Nat.sub_zero,Nat.add_sub_cancel,Nat.div_one,Id.run]
  let below := fun st : Array Nat × Nat => ∀ p ∈ st.1, p < 2 ^ lv.d
  refine List.foldlRecOn (motive := below) _ _ (by simp [below]) fun st h c mem =>
    List.foldlRecOn (motive := below) _ _ h fun st h i inside p hp => ?_
  have hc := strata c (Array.mem_def.mpr mem)
  rcases Array.mem_push.mp hp with hp | rfl
  · exact h p hp
  refine Nat.or_lt_two_pow ?_ (Nat.lt_of_lt_of_le (Nat.mod_lt _ (Nat.two_pow_pos _)) (Nat.pow_le_pow_right (by omega) (by omega)))
  rw [Nat.shiftLeft_eq,← Nat.add_sub_cancel' hc,Nat.pow_add,Nat.add_sub_cancel_left]
  exact Nat.mul_lt_mul_of_pos_right (by simpa using inside) (Nat.two_pow_pos _)

variable {ms : MerkleScheme}

/-- **A level's queries open.** The verifier's check of a level accepts the
    openings the prover answers with, at any coins. -/
theorem asked_opens (sized : Sized ms) (lv : Level) (fits : lv.cap ≤ lv.d) (strata : ∀ c ∈ lv.strata, c ≤ lv.d)
    (g : Array F128) (salts : Array ByteArray) (salted : ∀ q < 2 ^ lv.d, salts[q]!.size = ms.saltBytes) (coins : Array F128) :
    let cm := committed ms lv.cap lv.d (encodeRows lv g) salts
    let o := openings ms cm (lv.d - lv.cap) (Verifier.queryCount lv) (positions lv coins)
    merkleCheck ms cm.cap lv.cap lv.d (positions lv coins) o.rows o.siblings o.salts (2 ^ lv.lanes) = .ok () :=
  check_accepts sized fits _ salts _ (Verifier.positions_size lv coins)
    (fun j h => positions_below lv coins strata _ (by
      rw [getElem!_pos _ _ (by rw [Verifier.positions_size]; exact h)]
      exact Array.getElem_mem _))
    (codeword_wide lv g) salted

end Verity.Flock.Argument.Prover
