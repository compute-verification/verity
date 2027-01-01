module

public import Proofs.Constructions.FlockTyped.ZkRank
public import Proofs.Constructions.FlockTyped.ZkInner
public import Proofs.Constructions.FlockTyped.PadsPrivacy

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped

variable {F : Type} [Field F] [CharP F 2] [Extension F] [DecidableEq F]
  (lagrange : F → Fin 64 → F) (skip : SkipDomain F) (pinned : Fin 7 → F) (packing : Packing F)
  (S : Constraints) (sl : MaskSlot) (c : MaskedSessionCoins F S)
  (pf : PackingFacts packing) (al : sl.Aligned S) (whole : S.WholeWords) (unread : sl.Unread S)
  (w w' : Table S) (reg : RegionsPublic S w) (reg' : RegionsPublic S w')

local notation "front" => frontPhases lagrange skip pinned packing S c
local notation "base" => slicesAt lagrange skip pinned packing S sl c

include pf al whole unread reg reg' in
/-- A single translation of the shared slot matches all released slices of
both repetitions. Only the points of repetitions reaching ring switch count. -/
theorem ringSwitch_perm (t : Fin 3)
    (ranked : maskRanked packing pinned S sl ([c.first, c.second].take t.val) = true) :
    ∃ f : Equiv.Perm (MaskAt S sl), ∀ u (r : Fin 2), r.val < t.val →
      (front r (filledAt S sl w u)).2.2.2 = (front r (filledAt S sl w' (f u))).2.2.2 := by
  let diff := fun (v : Fin 128) (i : Fin 4) =>
    let (r,k) := maskedClaim S i
    base r w k v - base r w' k v
  choose shift reach using fun v => rank_prefix pinned packing S sl c pf t ranked (diff v)
  refine ⟨Equiv.addRight (fun x v => shift v x), ?_⟩
  intro u r hr
  have ext (a b : RingSwitchResponse F S) (h : ∀ k v, a.slices k v = b.slices k v) : a = b :=
    congrArg RingSwitchResponse.mk (funext fun k => funext (h k))
  apply ext
  intro k v
  by_cases hk : k.val < 2
  · have hit := reach v ⟨2 * r.val + k.val, by omega⟩ (by dsimp; omega)
    simp only [diff, maskedClaim_pair S r k hk] at hit
    rw [slices_masked lagrange skip pinned packing S sl c r k hk w u v al,
      slices_masked lagrange skip pinned packing S sl c r k hk w' _ v al]
    simp only [Equiv.coe_addRight, Pi.add_apply, map_add, mul_add, Finset.sum_add_distrib]
    rw [hit]
    have cancel (a b z : F) : a + z = b + (z + (a - b)) := by abel
    exact cancel _ _ _
  · rw [← slices_public lagrange skip pinned packing S sl c r w u whole unread reg k v hk,
      ← slices_public lagrange skip pinned packing S sl c r w' _ whole unread reg' k v hk]

open Verity Rounds Rounds.Execution Common

/-- The session permits a reply after a particular check in repetition r. -/
def pastCheck (bits : ℕ) (r : Fin 2) (check : ℕ) : Prop :=
  let ts := maskedSessionTurns S bits
  let start := 2 + r.val * (maskedRepetitionTurns S bits).length
  sendCount (ts.take (start + check)) < sentBefore ts (c.stopsAt pinned packing sl bits)

omit [CharP F 2] [Extension F] in
theorem ranked_releases (bits : ℕ) :
    ∃ t : Fin 3, maskRanked packing pinned S sl ([c.first, c.second].take t.val) = true ∧
      ∀ r, pastCheck pinned packing S sl c bits r (rankMove S bits) → r.val < t.val := by
  by_cases second : pastCheck pinned packing S sl c bits 1 (rankMove S bits)
  · refine ⟨2, ?_, fun r _ => r.isLt⟩
    unfold pastCheck at second
    have h := ((lt_sentBefore_iff _ _ _).mp second).2 _ le_rfl
    simp [MaskedSessionCoins.stopsAt, MaskedCoins.stopsAt] at h
    exact h.2.1.1.2
  by_cases first : pastCheck pinned packing S sl c bits 0 (rankMove S bits)
  · refine ⟨1, ?_, ?_⟩
    · unfold pastCheck at first
      have h := ((lt_sentBefore_iff _ _ _).mp first).2 _ le_rfl
      simp [MaskedSessionCoins.stopsAt, MaskedCoins.stopsAt] at h
      exact h.1.1.1.2
    · intro r hr
      fin_cases r
      · decide
      · exact (second hr).elim
  refine ⟨0, ?_, ?_⟩
  · unfold maskRanked
    rw [independentColumns_eq]
    rfl
  · intro r hr
    fin_cases r
    · exact (first hr).elim
    · exact (second hr).elim

open FlockSoundness.ZK (Strategy Responder run)

local notation "PadsAt" => Fin 2 → Fin (padCount S) → F
local notation "Draw" => (MaskAt S sl) × (PadsAt)

include pf al whole unread reg reg' in
/-- With independent uniform slot and pads, adaptive observations of the
two arithmetic checks and released ring switches match exactly. Any public
history is fixed here. Commitment roots correlated with this randomness
must be handled separately by the leaf hiding argument. -/
theorem adaptiveFront_perm [Fintype F] {D M C : Type} [Inhabited M] {n : ℕ}
    (P Q : Strategy (Draw) M C n) (V : Responder M C n)
    (draws : (Fin n → C) → MaskedSessionCoins F S) (bits : ℕ)
    (x y : (Fin n → C) → MaskAt S sl → Fin 2 → MaskedMessages D F F S)
    (same : ∀ a u u' (h h' : PadsAt),
      (∀ r, let b := cover (closePads S (h r)) (x a u r)
            let b' := cover (closePads S (h' r)) (y a u' r)
            b.zerocheck = b'.zerocheck ∧ b.lincheck = b'.lincheck) →
      (∀ r : Fin 2, pastCheck pinned packing S sl (draws a) bits r (rankMove S bits) →
        (frontPhases lagrange skip pinned packing S (draws a) r (filledAt S sl w u)).2.2.2 =
        (frontPhases lagrange skip pinned packing S (draws a) r (filledAt S sl w' u')).2.2.2) →
      P.msg (u,h) a = Q.msg (u',h') a) :
    ∃ f : Equiv.Perm (Draw), ∀ r, run Q V (f r) = run P V r := by
  apply Claims.ZKMal.run_perm
  intro a
  obtain ⟨t, ranked, past⟩ := ranked_releases pinned packing S sl (draws a) bits
  obtain ⟨shift, ring⟩ := ringSwitch_perm lagrange skip pinned packing S sl (draws a)
    pf al whole unread w w' reg reg' t ranked
  choose move matched using fun u r => checks_perm S (x a u r) (y a (shift u) r)
  let perm : Equiv.Perm (Draw) := shift.prodShear fun u => Equiv.piCongrRight (move u)
  refine ⟨perm, ?_⟩
  rintro ⟨u, h⟩
  exact (same a u (shift u) h (fun r => move u r (h r))
    (fun r => matched u r (h r)) (fun r hr => ring u r (past r hr))).symm

end Constructions.FlockTyped
