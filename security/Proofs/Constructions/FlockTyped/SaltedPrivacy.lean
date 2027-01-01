module

public import Proofs.Constructions.FlockTyped.AdaptiveLeaves
public import Proofs.Constructions.FlockTyped.SessionSalts

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Game Common
open FlockSoundness.ZK (Strategy Responder run run_eq_iff prCoin_congr_equiv prCoin_fst)
open scoped ENNReal

variable {F D Msg C : Type} {n : ℕ} [Inhabited Msg]
  (leaf : List Word → List Bool → D) (saltBits : ℕ) (S : Constraints) (sl : MaskSlot)
  (M : Hm96Leaf leaf saltBits)

local notation "Tape" => Window F S sl saltBits
local notation "Salts" => SaltIndex S → SaltBits saltBits
local notation "Seeds" => PrefinalSeeds leaf saltBits S M
local notation "Pads" => SaltIndex S → M.B × M.C

/-- Expose the hash calculation separately from the rest of a reply.
The input digest can depend on the challenge list, including for τ. -/
def saltedMessages (content : (Fin n → C) → (Tape) → SaltIndex S → M.B)
    (emit : (Fin n → C) → (Tape) → (SaltIndex S → D) → Fin n → Msg)
    (p : (Tape) × (Pads)) (a : Fin n → C) :=
  emit a p.1 fun i => M.H (content a p.1 i + (p.2 i).1, (p.2 i).2)

section
variable [Fintype F]

private theorem resample_run (P : Strategy (Tape) Msg C n) (Q : Strategy ((Tape) × (Pads)) Msg C n)
    (V : Responder Msg C n)
    (law : ∀ t s a, P.msg (replaceSalts S sl saltBits t s) a = Q.msg (M.salted (t,s)) a)
    (E : (Fin n → Msg) → Prop) :
    prCoin (fun t => E (run P V t)) =
      prCoin (fun p : (Tape) × (Salts) => E (run Q V (M.salted p))) := by
  rw [← prCoin_fst (E := Salts), ← prCoin_congr_equiv (swapSalts S sl saltBits)]
  congr 1
  funext p
  apply congrArg E
  apply (run_eq_iff ..).mpr
  exact (law p.1 p.2 _).trans ((run_eq_iff Q V (M.salted p) _).mp rfl)

end

section
variable [Field F] [CharP F 2] [Extension F] [DecidableEq F] [Inhabited D]
  (lagrange : F → Fin 64 → F) (skip : SkipDomain F) (pinned : Fin 7 → F) (packing : Packing F)
  (ω : ℕ → F) (padding : F) (node : D → D → D) (tauLeaf : Word → List Bool → D)
  (point : ℕ → F) (low : F → ℕ) (bits : ℕ) (al : sl.Aligned S)

def idealHashes (s : Seeds) (i : SaltIndex S) :=
  let z := prefinalSeedsEquiv S saltBits leaf M s i
  M.H (z.1, M.cs z.2)

/-- The cut lists opened and unopened columns separately. Matching the
cut matches the hashes in their original physical order, for any queries. -/
theorem prefinal_hashes (c : MaskedSessionCoins F S) (hc : c.Fit)
    {w w' : Table S} {t t' : (Tape) × (Seeds)}
    (eq :
      let view := prefinalView lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low
        S sl c M bits al hc
      view w t = view w' t') :
    idealHashes leaf saltBits S M t.2 = idealHashes leaf saltBits S M t'.2 := by
  funext i
  rcases i with i | ⟨r,i⟩ | r
  · obtain ⟨j, rfl⟩ := (levelZeroOrder low S c).surjective i
    cases j with
    | inl j => exact congrArg (fun v => v.leaves0.1 j) eq
    | inr j => exact congrArg (fun v => v.leaves0.2 j) eq
  · obtain ⟨j, rfl⟩ := (padOrder low S c hc r).surjective i
    cases j with
    | inl j => exact congrArg (fun v => (v.leavesP r).1 j) eq
    | inr j => exact congrArg (fun v => (v.leavesP r).2 j) eq
  · exact congrArg (fun v => v.tauCom r) eq

/-- Joint bound for the interaction before the final opening. The two
implementations must use these salts only through their indicated hashes.
With the hashes replaced by independent digests, the ideal cut must
determine all messages. No honest sampling assumption on the verifier. -/
theorem salted_prefinal [Fintype F] {δ : ℝ≥0∞} (hide : Claims.Hm96Hiding M.My M.cs δ)
    (pf : PackingFacts packing) (whole : S.WholeWords) (unread : sl.Unread S)
    (w w' : Table S) (reg : RegionsPublic S w) (reg' : RegionsPublic S w')
    (P Q : Strategy (Tape) Msg C n) (V : Responder Msg C n)
    (decode : (Fin n → C) → FitCoins (E := F) S)
    (x y : (Fin n → C) → (Tape) → SaltIndex S → M.B)
    (emit emit' : (Fin n → C) → (Tape) → (SaltIndex S → D) → Fin n → Msg)
    (U U' : Strategy ((Tape) × (Pads)) Msg C n)
    (evalHash : U.msg = saltedMessages leaf saltBits S sl M x emit)
    (evalHash' : U'.msg = saltedMessages leaf saltBits S sl M y emit')
    (real : ∀ t s a, P.msg (replaceSalts S sl saltBits t s) a = U.msg (M.salted (t,s)) a)
    (real' : ∀ t s a, Q.msg (replaceSalts S sl saltBits t s) a = U'.msg (M.salted (t,s)) a)
    (ideal : ∀ a (t t' : (Tape) × (Seeds)),
      let view := prefinalView lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl
        (decode a).1 M bits al (decode a).2
      let hashes := idealHashes leaf saltBits S M t.2
      view w t = view w' t' → emit a t.1 hashes = emit' a t'.1 hashes) :
    let view := fun R => (PMF.uniformOfFintype (Tape)).map (run R V)
    StatClose (2 * (Fintype.card (SaltIndex S) : ℝ≥0∞) * δ) (view P) (view Q) := by
  have bound := M.adaptive_hides hide U U' V
  have fixed : ∀ a, ∃ f : Equiv.Perm ((Tape) × (SaltIndex S → M.B × SaltBits saltBits)), ∀ p,
      U.msg (M.pads p) a = U'.msg (M.pads (f p)) a := by
    intro a
    obtain ⟨f, same⟩ := prefinalView_perm lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low
      S sl (decode a).1 M bits al pf whole unread w w' reg reg' (decode a).2
    let e := (Equiv.refl (Tape)).prodCongr (prefinalSeedsEquiv S saltBits leaf M)
    let l := e.trans (M.removeDigest (x a))
    let r := e.trans (M.removeDigest (y a))
    refine ⟨l.symm.trans (f.trans r), ?_⟩
    intro p
    obtain ⟨t, rfl⟩ := l.surjective p
    rw [Equiv.trans_apply l.symm, Equiv.symm_apply_apply, Equiv.trans_apply f, evalHash, evalHash']
    simp only [saltedMessages, l, r, Equiv.trans_apply, M.removeDigest_eq]
    have hashes := prefinal_hashes leaf saltBits S sl M lagrange skip pinned packing ω padding node tauLeaf
      point low bits al (decode a).1 (decode a).2 (w := w) (w' := w') (t := t) (t' := f t) (same t)
    exact (ideal a t (f t) (same t)).trans (congrArg (emit' a (f t).1) hashes)
  apply StatClose.of_prCoin
  intro E
  have h := bound fixed {msgs | E msgs}
  simp only [toOuterMeasure_uniform_map] at h
  rw [resample_run leaf saltBits S sl M P U V real E, resample_run leaf saltBits S sl M Q U' V real' E]
  exact h

end
end Constructions.FlockTyped
