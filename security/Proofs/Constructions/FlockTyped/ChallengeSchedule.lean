module

public import Proofs.Constructions.FlockTyped.TreePrefix
public import Proofs.Constructions.FlockTyped.ChallengeRead

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Verity.Security Rounds Rounds.Execution Common

/-- Run through every reply available after receiving n challenges.
Stop immediately before the next challenge, or at the end. -/
def throughDraws : List Move → ℕ → ℕ
  | [], _ => 0
  | .send :: ts, n => throughDraws ts n + 1
  | .draw _ :: _, 0 => 0
  | .draw _ :: ts, n + 1 => throughDraws ts n + 1

theorem drawsIn_throughDraws (ts : List Move) (n : ℕ) :
    drawsIn ts (throughDraws ts n) = min n (drawCount ts) := by
  change drawCount (ts.take _) = _
  induction ts generalizing n with
  | nil => simp [drawCount]
  | cons t ts ih =>
    cases t with
    | send => rw [throughDraws, List.take_succ_cons, drawCount_send, ih, drawCount_send]
    | draw b =>
      cases n with
      | zero => simp [throughDraws, drawCount]
      | succ n =>
        rw [throughDraws, List.take_succ_cons, drawCount_draw, ih, drawCount_draw]
        omega

theorem throughDraws_all (ts : List Move) : throughDraws ts (drawCount ts) = ts.length := by
  induction ts with
  | nil => rfl
  | cons t ts ih =>
    cases t with
    | send => rw [drawCount_send, throughDraws, ih, List.length_cons]
    | draw b => rw [drawCount_draw, throughDraws, ih, List.length_cons]

/-- A missing challenge rules out both final openings. -/
theorem before_openings_of_draws_lt (S : Constraints) (bits t : ℕ)
    (lt : drawsIn (maskedSessionTurns S bits) t < drawCount (maskedSessionTurns S bits)) :
    sendCount ((maskedSessionTurns S bits).take t) ≤ 1 + 2 * sendCount (maskedRepetitionTurns S bits) := by
  obtain ⟨ts, turns, n, _⟩ := masked_session_split S bits
  rw [turns] at lt ⊢
  have bound : t ≤ ts.length := by
    by_contra! h
    have le : drawCount ts ≤ drawsIn (ts ++ [.send,.send]) t := by
      rw [← drawsIn_prefix ts [.send,.send]]
      exact List.Sublist.countP_le (List.take_sublist_take_left h.le)
    rw [drawCount_append, drawCount_send, drawCount_send, show drawCount [] = 0 from rfl,
      Nat.add_zero] at lt
    exact (not_lt_of_ge le) lt
  rw [List.take_append_of_le_length bound]
  rw [← n]
  exact List.Sublist.countP_le (List.take_sublist _ _)

namespace Deployed
open _root_.Flock (F128)
open Claims (Msg)
open Claims.ZKMal (refK)
variable {D : CircuitDescription RowOp} {blindBits width : ℕ}
  {commit : Commitment (Bits blindBits) width} (C : CommitmentCircuit commit)
  (s : DecidedStatement D commit) (least : Nat)

local notation "shape" => constraints C s least
local notation "turns" => maskedSessionTurns (shape) 128
local notation "Draw" => FitCoins (E := F128) (shape)

/-- Exactly when the full challenge decoder admits an online implementation.
For the reverse direction, arbitrary zeros suffice for unopened blocks. -/
theorem readsThrough_iff (read : List FlockDeploy.Coin → Draw) (cut : ℕ → ℕ) (x : Msg) :
    (∃ unpack, ReadsThrough C s least read unpack cut x) ↔
      ∀ a b : List FlockDeploy.Coin, a.length = refK x → b.length = refK x →
        ∀ j ≤ refK x, a.take j = b.take j →
          (maskedSessionDraws numberCodec 128 (read a).1).take (drawsIn turns (cut j)) =
          (maskedSessionDraws numberCodec 128 (read b).1).take (drawsIn turns (cut j)) := by
  constructor
  · rintro ⟨unpack, h⟩ a b ha hb j hj same
    rw [← h a ha j (ha.symm ▸ hj), ← h b hb j (hb.symm ▸ hj), same]
  · intro causal
    let zero : FlockDeploy.Coin := fun _ => 0
    let fill := fun cs : List FlockDeploy.Coin =>
      cs ++ List.replicate (α := FlockDeploy.Coin) (refK x - cs.length) zero
    refine ⟨fun cs => (maskedSessionDraws numberCodec 128 (read (fill cs)).1).take
      (drawsIn turns (cut cs.length)), ?_⟩
    intro cs len j hj
    have size : (cs.take j).length = j := by rw [List.length_take, Nat.min_eq_left hj]
    dsimp only
    rw [size]
    apply causal _ _ _ len j (len ▸ hj)
    · exact List.take_left' size
    · unfold fill
      rw [List.length_append, size]
      exact (congrArg (j + ·) (List.length_replicate (α := FlockDeploy.Coin) (a := zero)
        (n := refK x - j))).trans (Nat.add_sub_of_le (len ▸ hj))

/-- Blocks may have different sizes. Only the last must supply a
challenge. The schedule also runs every remaining reply at the end. -/
theorem challenge_schedule (read : List FlockDeploy.Coin → Draw)
    (unpack : List FlockDeploy.Coin → List Message) (x : Msg) (n : ℕ → ℕ)
    (last : n (refK x) = drawCount turns)
    (early : ∀ j < refK x, n j < drawCount turns)
    (decode : ∀ cs : List FlockDeploy.Coin, cs.length = refK x →
      unpack cs = maskedSessionDraws numberCodec 128 (read cs).1)
    (size : ∀ cs : List FlockDeploy.Coin, cs.length ≤ refK x → (unpack cs).length = n cs.length)
    (stable : ∀ a b : List FlockDeploy.Coin, b.length = refK x → List.IsPrefix a b → List.IsPrefix (unpack a) (unpack b)) :
    let cut := fun j => throughDraws turns (n j)
    ReadsThrough C s least read unpack cut x ∧ BeforeFinal C s least cut (refK x) ∧
      cut (refK x) = (turns).length := by
  refine ⟨?_, ?_, ?_⟩
  · intro cs len j hj
    have le : n j ≤ drawCount turns := by
      rw [len] at hj
      rcases hj.eq_or_lt with eq | lt
      · rw [eq, last]
      · exact (early j lt).le
    have count : (unpack (cs.take j)).length = n j := by
      rw [size _ (by rw [List.length_take, Nat.min_eq_left hj]; omega),
        List.length_take, Nat.min_eq_left hj]
    obtain ⟨tail, h⟩ := stable _ _ len (List.take_prefix j cs)
    rw [drawsIn_throughDraws, Nat.min_eq_left le, ← decode cs len, ← h]
    exact (List.take_left' count).symm
  · intro j hj
    apply before_openings_of_draws_lt
    rw [drawsIn_throughDraws]
    exact lt_of_le_of_lt (min_le_left _ _) (early j hj)
  · simp only [last, throughDraws_all]

/-- For a fixed block schedule, a decoder can produce the typed session
exactly when each position is possible. The same reader as the honest
prover works on every prefix, with no choice of witnesses at run time. -/
theorem challenge_reader_iff (unpack : List FlockDeploy.Coin → List Message)
    (x : Msg) (n : ℕ → ℕ) (last : n (refK x) = drawCount turns)
    (early : ∀ j < refK x, n j < drawCount turns)
    (size : ∀ cs : List FlockDeploy.Coin, cs.length ≤ refK x → (unpack cs).length = n cs.length)
    (stable : ∀ a b : List FlockDeploy.Coin, b.length = refK x →
      List.IsPrefix a b → List.IsPrefix (unpack a) (unpack b)) :
    let cut := fun j => throughDraws turns (n j)
    (∃ read : List FlockDeploy.Coin → Draw,
      ReadsThrough C s least read unpack cut x ∧ BeforeFinal C s least cut (refK x) ∧
      cut (refK x) = (turns).length ∧
      ∀ cs : List FlockDeploy.Coin, cs.length ≤ refK x →
        (read cs).1 = completeMaskedCoins numberCodec 128 shape (unpack cs).flatten) ↔
    ∀ cs : List FlockDeploy.Coin, cs.length = refK x →
      ∀ i < (unpack cs).length, ∃ c : Draw,
        (maskedSessionDraws numberCodec 128 c.1)[i]? = (unpack cs)[i]? := by
  intro cut
  constructor
  · rintro ⟨read, reads, _, _, _⟩ cs len i hi
    have h := reads cs len cs.length le_rfl
    rw [List.take_length] at h
    have lt : i < drawsIn turns (cut cs.length) := by
      rw [h, List.length_take] at hi
      exact (lt_min_iff.mp hi).1
    exact ⟨read cs, (List.getElem?_take_of_lt lt).symm.trans
      (congrArg (fun xs => xs[i]?) h.symm)⟩
  intro each
  let parse := fun cs => completeMaskedCoins numberCodec 128 shape (unpack cs).flatten
  have valid (cs : List FlockDeploy.Coin) (le : cs.length ≤ refK x) :
      (parse cs).Fit ∧ (maskedSessionDraws numberCodec 128 (parse cs)).take (unpack cs).length = unpack cs := by
    apply (completeMaskedCoins_iff numberCodec 128 deployed_codecs.long deployed_codecs.back shape (unpack cs)).mpr
    constructor
    · rw [size cs le]
      rcases le.eq_or_lt with e | lt
      · rw [e, last]
      · exact (early _ lt).le
    · intro i hi
      let full := cs ++ List.replicate (refK x - cs.length) (default : FlockDeploy.Coin)
      have len : full.length = refK x := by
        simp only [full, List.length_append, List.length_replicate]
        omega
      have h := stable cs full len (List.prefix_append ..)
      obtain ⟨c, hc⟩ := each full len i (hi.trans_le h.length_le)
      refine ⟨c.1, c.2, hc.trans ?_⟩
      rw [List.getElem?_eq_getElem hi]
      exact List.prefix_iff_getElem?.mp h i hi
  let read := fun cs : List FlockDeploy.Coin =>
    (⟨parse (cs.take (refK x)), (valid _ (List.length_take_le ..)).1⟩ : Draw)
  have eq (cs : List FlockDeploy.Coin) (le : cs.length ≤ refK x) : (read cs).1 = parse cs :=
    congrArg parse (List.take_of_length_le le)
  have decode (cs : List FlockDeploy.Coin) (len : cs.length = refK x) :
      unpack cs = maskedSessionDraws numberCodec 128 (read cs).1 := by
    rw [eq cs len.le]
    have h := (valid cs len.le).2
    have count := masked_draws_back numberCodec 128 shape (parse cs) (valid cs len.le).1
    rw [drawsIn_length] at count
    rw [size cs len.le, len, last, count, List.take_length] at h
    exact h.symm
  obtain ⟨reads, before, done⟩ := challenge_schedule C s least read unpack x n last early decode size stable
  exact ⟨read, reads, before, done, eq⟩

end Deployed
end Constructions.FlockTyped
