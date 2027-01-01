module

public import Proofs.Constructions.FlockTyped.RingPrivacy
public import Proofs.Flock.Soundness.ZK.Refusal

@[expose] public section
set_option autoImplicit false

namespace FlockSoundness.ZK.Table

/-- The four translations form a permutation even when the prover refuses.
Each shift depends only on the original values of earlier blocks. -/
theorem prefinal_perm {F K W Salt Seed D Hi VL : Type} [Field F] [CommRing K] [CharP F 2]
    [AddCommGroup Salt] [AddCommGroup Seed] [AddCommGroup Hi]
    (T : Table F K W Salt Seed D Hi VL) (S : T.Sent) (live : T.Admits S)
    (w w' : W) (reg : T.sReg w = T.pubReg) (reg' : T.sReg w' = T.pubReg) :
    ∃ f : Equiv.Perm T.Rand, ∀ r,
      T.cut S (T.preView w r) = T.cut S (T.preView w' (f r)) := by
  obtain ⟨a,b,c,d,matchView⟩ := T.table_prefinal_translate_cut S live w w' reg reg'
  exact ⟨(Equiv.addRight a).prodShear fun x =>
    (Equiv.addRight (b x)).prodShear fun y =>
      (Equiv.addRight (c x y)).prodShear fun z => Equiv.addRight (d x y z), matchView⟩

end FlockSoundness.ZK.Table

namespace Constructions.FlockTyped
open Verity Rounds Rounds.Execution Common

variable {F : Type} [Field F] [CharP F 2] [Extension F] [DecidableEq F]
  (lagrange : F → Fin 64 → F) (skip : SkipDomain F) (pinned : Fin 7 → F) (packing : Packing F)
  (ω : ℕ → F) (padding : F) {D : Type} [Inhabited D] (node : D → D → D)
  (leaf : List Word → List Bool → D) (tauLeaf : Word → List Bool → D) (saltBits : ℕ) (point : ℕ → F)
  (low : F → ℕ) (S : Constraints) (sl : MaskSlot) (c : MaskedSessionCoins F S)
  (M : Hm96Leaf leaf saltBits) (bits : ℕ)

local notation "T" => tableAt lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M
local notation "passed" => pastCheck pinned packing S sl c bits

omit [CharP F 2] [Extension F] in
theorem pastCheck_ok (r : Fin 2) (i : ℕ) (h : passed r i) :
    (c.rep r).stopsAt pinned packing sl bits ([c.first].take r.val) i = false := by
  unfold pastCheck at h
  have ok := ((lt_sentBefore_iff _ _ _).mp h).2 _ le_rfl
  fin_cases r <;> simp [MaskedSessionCoins.stopsAt] at ok
  · exact ok.1
  · exact ok.2

/-- Guarded components of the ideal view that can be used by a reply. -/
def released : (T).Sent where
  cl i := passed (maskedClaim S i).1 (rankMove S bits)
  y1 r := passed r (pairMove S bits)
  fin r := passed r (betaMove S bits)

local notation "sent" => released lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M bits

theorem released_admits [Fintype F] (pf : PackingFacts packing) : (T).Admits (sent) := by
  refine ⟨?_, ?_, ?_⟩
  · classical
    obtain ⟨t, ranked, past⟩ := ranked_releases pinned packing S sl c bits
    intro v
    let extend := fun i : Fin 4 => if h : (sent).cl i then v ⟨i,h⟩ else 0
    obtain ⟨u, hu⟩ := rank_prefix pinned packing S sl c pf t ranked extend
    refine ⟨u, ?_⟩
    funext k
    have lt : k.val.val < 2 * t.val := by
      have h := past (maskedClaim S k.val).1 k.property
      simp only [maskedClaim] at h
      omega
    have eq := hu k.val lt
    simp only [extend, k.property, ↓reduceDIte] at eq
    exact eq
  · intro r hr
    have ok := pastCheck_ok pinned packing S sl c bits r (pairMove S bits) hr
    simp [MaskedCoins.stopsAt] at ok
    exact pair_bijective _ ok.1.2
  · intro r hr
    have ok := pastCheck_ok pinned packing S sl c bits r (betaMove S bits) hr
    simp [MaskedCoins.stopsAt] at ok
    exact ok.2

/-- Before final openings, even the enlarged ideal view has a matching for
every challenge vector, including ones rejected by the real stop tests. -/
theorem prefinal_at [Fintype F] (pf : PackingFacts packing)
    (whole : S.WholeWords) (unread : sl.Unread S) (w w' : Table S)
    (reg : RegionsPublic S w) (reg' : RegionsPublic S w') :
    ∃ f : Equiv.Perm (T).Rand, ∀ r,
      (T).cut (sent) ((T).preView w r) = (T).cut (sent) ((T).preView w' (f r)) := by
  exact (T).prefinal_perm (sent)
    (released_admits lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M bits pf)
    w w' (sReg_eq lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M w whole unread reg)
    (sReg_eq lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M w' whole unread reg')

/-- One ideal seed per level-zero leaf, pad column and inner commitment.
The tape has this shape before the verifier chooses any query. -/
abbrev PrefinalSeeds :=
  (Fin (2 ^ (hiddenLevel0 S.m).d) → M.B × SaltBits saltBits) ×
  (Fin 2 → Fin (2 ^ innerDepth (padCount S)) → M.B × SaltBits saltBits) ×
  (Fin 2 → M.B × SaltBits saltBits)

def splitSeeds {n m k : ℕ} {α : Type} (e : Fin n ⊕ Fin m ≃ Fin k) :
    (Fin k → α) ≃ (Fin n → α) × (Fin m → α) :=
  (Equiv.arrowCongr e.symm (Equiv.refl _)).trans (Equiv.sumArrowEquivProdArrow _ _ _)

def levelZeroOrder :=
  posEquiv _ (c.opened0 low) (c.hidden0 low)
    (opened0_nodup low S c) (others_nodup _ _) (opened0_lt low S c) (fun _ => mem_others) rfl rfl

def padOrder (hc : c.Fit) (r : Fin 2) :=
  let hn := padsShown_fit low S c hc r
  posEquiv _ (c.shown low r) (c.unshown low r)
    (padsShown_nodup low _ _) (others_nodup _ _) (padsShown_lt low _ _) (fun _ => mem_others)
    hn (unshown_length low S c r hn)

def seedOrder (hc : c.Fit) : PrefinalSeeds leaf saltBits S M ≃ Unread leaf saltBits low S c M :=
  let rows := splitSeeds (α := M.B × SaltBits saltBits) (levelZeroOrder low S c)
  let cols := fun r => splitSeeds (α := M.B × SaltBits saltBits) (padOrder low S c hc r)
  { toFun := fun p => ((rows p.1).1, (rows p.1).2, fun r => (cols r (p.2.1 r)).1,
        fun r => (cols r (p.2.1 r)).2, p.2.2)
    invFun := fun q => (rows.symm (q.1,q.2.1), (fun r => (cols r).symm (q.2.2.1 r,q.2.2.2.1 r)), q.2.2.2.2)
    left_inv := fun p => Prod.ext (rows.symm_apply_apply p.1)
      (Prod.ext (funext fun r => (cols r).symm_apply_apply (p.2.1 r)) rfl)
    right_inv := by intro q; simp only [Equiv.apply_symm_apply] }

local notation "Tape" => Window F S sl saltBits × PrefinalSeeds leaf saltBits S M

variable (al : sl.Aligned S)

/-- Decode the same tape for every possible choice of query positions. -/
def prefinalSplit (hc : c.Fit) :
    (Tape) ≃ ((T).Rand × ((T).Hid → SaltBits saltBits)) × (Fin 2 → F × F) :=
  (Equiv.prodCongr (Equiv.refl _) (seedOrder leaf saltBits low S c M hc)).trans
    (windowSplit lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M al hc).symm

noncomputable def prefinalView (hc : c.Fit) (w : Table S) (t : Tape) : (T).Cut :=
  let p := prefinalSplit lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M al hc t
  (T).cut (sent) ((T).preView w p.1.1)

open FlockSoundness.ZK (Strategy Responder run)

/-- Transport the matching to the same tape type for all query positions. -/
theorem prefinalView_perm [Fintype F] (pf : PackingFacts packing)
    (whole : S.WholeWords) (unread : sl.Unread S) (w w' : Table S)
    (reg : RegionsPublic S w) (reg' : RegionsPublic S w') (hc : c.Fit) :
    let view := prefinalView lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M bits al hc
    ∃ f : Equiv.Perm (Tape), ∀ t, view w t = view w' (f t) := by
  obtain ⟨f, eq⟩ := prefinal_at lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl
    c M bits pf whole unread w w' reg reg'
  let e := prefinalSplit lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M al hc
  refine ⟨e.trans (((f.prodCongr (Equiv.refl _)).prodCongr (Equiv.refl _)).trans e.symm), ?_⟩
  intro t
  simp only [prefinalView, Equiv.trans_apply, e, Equiv.apply_symm_apply]
  exact eq (e t).1.1

/-- The matched tape may depend on all challenges, including query positions.
The single adaptive matching is valid because the tape type itself is fixed. -/
theorem adaptive_prefinal_perm [Fintype F] (pf : PackingFacts packing)
    (whole : S.WholeWords) (unread : sl.Unread S) (w w' : Table S)
    (reg : RegionsPublic S w) (reg' : RegionsPublic S w')
    {Msg C : Type} [Inhabited Msg] {n : ℕ}
    (P Q : Strategy (Tape) Msg C n) (V : Responder Msg C n)
    (decode : (Fin n → C) → FitCoins (E := F) S)
    (same : ∀ a t t',
      let view := prefinalView lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl
        (decode a).1 M bits al (decode a).2
      view w t = view w' t' → P.msg t a = Q.msg t' a) :
    ∃ f : Equiv.Perm (Tape), ∀ t, run Q V (f t) = run P V t := by
  apply Claims.ZKMal.run_perm
  intro a
  obtain ⟨f, eq⟩ := prefinalView_perm lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl
    (decode a).1 M bits al pf whole unread w w' reg reg' (decode a).2
  exact ⟨f, fun t => (same a t (f t) (eq t)).symm⟩

end Constructions.FlockTyped
