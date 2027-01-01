module

public import Proofs.Constructions.FlockTyped.CutReplies

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Verity.Security Rounds Rounds.Execution Common

variable {F : Type} [Field F] [CharP F 2] [Extension F] [DecidableEq F]
  (lagrange : F → Fin 64 → F) (skip : SkipDomain F) (pinned : Fin 7 → F) (packing : Packing F) (ω : ℕ → F)
  (padding : F) {Digest : Type} [Inhabited Digest] (node : Digest → Digest → Digest)
  (leaf : List Word → List Bool → Digest) (tauLeaf : Word → List Bool → Digest) (saltBits : ℕ) (point : ℕ → F)
  (low : F → ℕ)
  {Op : ℕ → Type} {Blind : Type} {width : ℕ} (D : CircuitDescription Op) (commit : Commitment Blind width)
  (constraints : DecidedStatement D commit → Constraints)
  (encode : (s : DecidedStatement D commit) → Opening D (Blind := Blind) → Table (constraints s))
  (slot : DecidedStatement D commit → MaskSlot)
  (s : DecidedStatement D commit) (cov : Covered D commit constraints slot s)
  (M : Hm96Leaf leaf saltBits) (c : MaskedSessionCoins F (constraints s)) (hc : c.Fit)

local notation "S" => constraints s
local notation "sl" => slot s
local notation "Tape" => Window F (S) (sl) saltBits × PrefinalSeeds leaf saltBits (S) M
local notation "Witness" => Opening D (Blind := Blind)
local notation "answer" => maskedResponse D commit constraints encode slot lagrange skip pinned packing ω padding node
  leaf tauLeaf saltBits point low s
local notation "splitAt" => prefinalSplit lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low
  (S) (sl) c M (And.left (And.right cov)) hc

theorem response_of_split (a : Witness) (reg : RegionsPublic (S) (encode s a)) (t : Tape) :
    let p := splitAt t
    (answer a (window t.1) c).1 =
      assemble lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low (S) (sl) c M
        ((hm96At lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low (S) (sl) c M).viewR
          (encode s a) p.1.1 p.1.2) := by
  intro p
  have h := window_split_reading lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low
    (S) (sl) c M cov.2.1 hc p
  have back : (windowSplit lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low
      (S) (sl) c M cov.2.1 hc p).1 = t.1 := by
    simp only [p, prefinalSplit, Equiv.trans_apply, Equiv.apply_symm_apply, Equiv.prodCongr_apply, Prod.map_fst, Equiv.refl_apply]
  rw [back] at h
  rw [← maskedResponse_reading, h]
  exact honest_pointwise lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low D commit
    constraints encode slot M s a c cov reg hc p.1.1 p.1.2


local notation "𝓣" => tableAt lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low (S) (sl) c M
local notation "repAt" => assembleRep lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low (S) (sl) c M

omit [DecidableEq F] in
private theorem recommit (w : Table (S)) (a : (𝓣).Rand) (ys : (𝓣).Hid → SaltBits saltBits)
    (r : Fin 2) (pads τ : Digest) :
    (repAt ((hm96At lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low (S) (sl) c M).viewR
      w a ys) r).2.withCommitments pads τ =
    (repAt ((𝓣).view w a) r).2.withCommitments pads τ := by
  simp only [assembleRep, MaskedResponse.withCommitments, FlockSoundness.ZK.Table.Hm96.viewR,
    FlockSoundness.ZK.Table.viewWith, FlockSoundness.ZK.Table.View.pre]

private def sameReps (bits : ℕ) (x y : MaskedSessionResponse Digest F (S)) :=
  GuardedReplies (S) bits (pastCheck pinned packing (S) (sl) c bits 0) x.first y.first ∧
  GuardedReplies (S) bits (pastCheck pinned packing (S) (sl) c bits 1) x.second y.second

private theorem guard_pair (bits : ℕ) (w w' : Table (S)) (a b : (𝓣).Rand)
    (ys zs : (𝓣).Hid → SaltBits saltBits)
    (roots : (List Digest × (Fin 2 → Digest)) × (Fin 2 → Digest))
    (eq : let sent := released lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low
            (S) (sl) c M bits
          (𝓣).cut sent ((𝓣).preView w a) = (𝓣).cut sent ((𝓣).preView w' b)) :
    let real := (hm96At lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low (S) (sl) c M).viewR
    let build := assemble lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low (S) (sl) c M
    sameReps pinned packing D commit constraints slot s c bits
      ((build (real w a ys)).withCommitments roots) ((build (real w' b zs)).withCommitments roots) := by
  have guard := fun r => guarded_of_cut lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low
    (S) (sl) c M bits r (roots.1.2 r) (roots.2 r) (w := w) (w' := w') (a := a) (b := b) eq
  simp only [sameReps, MaskedSessionResponse.withCommitments, assemble, recommit]
  exact ⟨guard 0, guard 1⟩

omit [CharP F 2] [Inhabited Digest] [Extension F] in
private theorem sameReps.take (coin : Codec F) (bits : ℕ) (digest : Codec Digest) (digestBits : ℕ)
    (x y : MaskedSessionResponse Digest F (S)) (roots : (List Digest × (Fin 2 → Digest)) × (Fin 2 → Digest))
    (hx : x.first.covered.opening.Shaped (S).m ∧ x.second.covered.opening.Shaped (S).m)
    (hy : y.first.covered.opening.Shaped (S).m ∧ y.second.covered.opening.Shaped (S).m)
    (same : sameReps pinned packing D commit constraints slot s c bits
      (x.withCommitments roots) (y.withCommitments roots))
    {n : ℕ} (live : n ≤ sentBefore (maskedSessionTurns (S) bits) (c.stopsAt pinned packing (sl) bits))
    (early : n ≤ 1 + 2 * sendCount (maskedRepetitionTurns (S) bits)) :
    (maskedSessionMessages coin bits digest digestBits (S) (x.withCommitments roots)).take n =
    (maskedSessionMessages coin bits digest digestBits (S) (y.withCommitments roots)).take n :=
  session_prefix (S) bits coin digest digestBits pinned packing (sl) c
    (a := x.withCommitments roots) (b := y.withCommitments roots) hx hy rfl same.1 same.2 live early

/-- With common commitments, the ideal cut determines every encoded prover
message before the final openings, up to and including any earlier refusal. -/
theorem replies_of_cut (coin : Codec F) (bits : ℕ) (digest : Codec Digest) (digestBits : ℕ)
    (a b : Witness) (reg : RegionsPublic (S) (encode s a)) (reg' : RegionsPublic (S) (encode s b))
    (t u : Tape) (roots : (List Digest × (Fin 2 → Digest)) × (Fin 2 → Digest))
    (eq : let view := prefinalView lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low
            (S) (sl) c M bits cov.2.1 hc
          view (encode s a) t = view (encode s b) u)
    {n : ℕ} (live : n ≤ sentBefore (maskedSessionTurns (S) bits) (c.stopsAt pinned packing (sl) bits))
    (early : n ≤ 1 + 2 * sendCount (maskedRepetitionTurns (S) bits)) :
    let send := fun x (r : Window F (S) (sl) saltBits) => maskedSessionMessages coin bits digest digestBits (S)
      ((answer x (window r) c).1.withCommitments roots)
    (send a t.1).take n = (send b u.1).take n := by
  let shaped := fun x (r : Window F (S) (sl) saltBits) => maskedResponse_shaped lagrange skip pinned packing ω padding node leaf tauLeaf saltBits
    point low D commit constraints encode slot s x (window r) c hc
  intro send
  have both : sameReps pinned packing D commit constraints slot s c bits
      ((answer a (window t.1) c).1.withCommitments roots) ((answer b (window u.1) c).1.withCommitments roots) := by
    rw [response_of_split lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low D commit
        constraints encode slot s cov M c hc a reg t,
      response_of_split lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low D commit
        constraints encode slot s cov M c hc b reg' u]
    exact guard_pair lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low D commit constraints
      slot s M c bits (encode s a) (encode s b) (splitAt t).1.1 (splitAt u).1.1 (splitAt t).1.2 (splitAt u).1.2 roots eq
  exact sameReps.take pinned packing D commit constraints slot s c coin bits digest digestBits
    (answer a (window t.1) c).1 (answer b (window u.1) c).1 roots (shaped a t.1) (shaped b u.1) both live early

end Constructions.FlockTyped
