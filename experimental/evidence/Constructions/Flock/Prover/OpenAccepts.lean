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
  have inv : ∀ (l : List Nat) (st : Array Nat × Nat), (∀ c ∈ l, c ≤ lv.d) → (∀ p ∈ st.1, p < 2 ^ lv.d) →
      ∀ p ∈ (l.foldl (fun st c => (List.range' 0 (2 ^ c)).foldl (fun st i =>
        (st.1.push ((i <<< (lv.d - c)) ||| (coins[st.2]!).lo.toNat % 2 ^ (lv.d - c)),st.2 + 1)) st) st).1,
        p < 2 ^ lv.d := by
    intro l
    induction l with
    | nil => intro st _ h; exact h
    | cons c l ih =>
      intro st hl h
      refine ih _ (fun c m => hl c (List.mem_cons_of_mem _ m)) ?_
      have hc := hl c List.mem_cons_self
      have inner : ∀ (k : Nat) (m : Nat) (st : Array Nat × Nat), m + k ≤ 2 ^ c → (∀ p ∈ st.1, p < 2 ^ lv.d) →
          ∀ p ∈ ((List.range' m k).foldl (fun st i =>
            (st.1.push ((i <<< (lv.d - c)) ||| (coins[st.2]!).lo.toNat % 2 ^ (lv.d - c)),st.2 + 1)) st).1,
            p < 2 ^ lv.d := by
        intro k
        induction k with
        | zero => intro m st _ h; exact h
        | succ k ih =>
          intro m st below h
          refine ih (m + 1) _ (by omega) fun p hp => ?_
          rcases Array.mem_push.mp hp with hp | hp
          · exact h p hp
          · subst hp
            have high : m <<< (lv.d - c) < 2 ^ lv.d := by
              rw [Nat.shiftLeft_eq]
              calc m * 2 ^ (lv.d - c) < 2 ^ c * 2 ^ (lv.d - c) :=
                    Nat.mul_lt_mul_of_pos_right (by omega) (Nat.two_pow_pos _)
                _ = 2 ^ lv.d := by rw [← Nat.pow_add,Nat.add_sub_cancel' hc]
            have low : (coins[st.2]!).lo.toNat % 2 ^ (lv.d - c) < 2 ^ lv.d :=
              Nat.lt_of_lt_of_le (Nat.mod_lt _ (Nat.two_pow_pos _)) (Nat.pow_le_pow_right (by omega) (by omega))
            exact Nat.or_lt_two_pow high low
      exact inner (2 ^ c) 0 st (by omega) h
  exact inv lv.strata.toList (#[],0) (fun c m => strata c (Array.mem_def.mpr m)) (fun p h => absurd h (by simp))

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
