module

public import Proofs.Constructions.FlockTyped.SessionSalts

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Verity.Security Game Common
open FlockSoundness.ZK (prCoin_congr_equiv)
open scoped ENNReal

variable {F D : Type} (S : Constraints) (sl : MaskSlot) (saltBits : ℕ)
  (al : sl.Aligned S)

local notation "K" => padCount S
local notation "A" => 2 ^ Level.d (hiddenLevel0 S.m)
local notation "B" => 2 ^ innerDepth (K)
local notation "Index" => Fin (A) ⊕ Fin 2 × Fin (B)
local notation "Salts" => (Index) → SaltBits saltBits
local notation "Draw" => MaskAt S sl × (Fin 2 → Fin (K) → F)
local notation "Tape" => Window F S sl saltBits

private abbrev Remaining (F : Type) (S : Constraints) (saltBits : ℕ) :=
  (Fin (2 * aboveTapeLength saltBits S.m) → Bool) ×
  (Fin extraLanes → Fin (2 ^ (hiddenLevel0 S.m).cols) → F) ×
  (Fin (2 ^ (hiddenLevel0 S.m).lanes + extraLanes) → Fin (hiddenLevel0 S.m).tPad → F) ×
  (Fin 2 → (Fin innerPadding → F) × (Fin (padCount S) → F) × (Fin innerPadding → F) × (Fin saltBits → Bool))

local notation "Rest" => Remaining F S saltBits

/-- Split all three trees' salts from the shared mask and both pad vectors.
No part of the split depends on challenges or opening positions. -/
private def frontWindow : ((Rest) × (Draw)) × (Salts) ≃ (Tape) where
  toFun p :=
    let (b,u,h) := p.1
    ⟨levelZeroSalts saltBits S (b.1, fun i => p.2 (.inl i)), maskEquiv S sl al u,
      b.2.1, b.2.2.1, fun r =>
        let (hp,μ,mp,τ) := b.2.2.2 r
        ⟨h r, hp, μ, mp, fun i => bitsEquiv saltBits (p.2 (.inr (r,i))), τ⟩⟩
  invFun t :=
    let z := (levelZeroSalts saltBits S).symm t.salts
    (((z.1, t.extra, t.pad, fun r =>
      let p := t.pads r
      (p.hPad,p.μ,p.μPad,p.tauSalt)), (maskEquiv S sl al).symm t.slot, fun r => (t.pads r).h),
      Sum.elim z.2 fun ri => (bitsEquiv saltBits).symm ((t.pads ri.1).salts ri.2))
  left_inv := by
    rintro ⟨⟨b,u,h⟩,ys⟩
    simp only [Equiv.symm_apply_apply, Prod.mk.injEq]
    simp only [true_and]
    funext i
    cases i <;> rfl
  right_inv := by
    intro t
    simp only [Sum.elim_inl, Sum.elim_inr, Equiv.apply_symm_apply]
    exact congrArg (fun s => {t with salts := s}) ((levelZeroSalts saltBits S).apply_symm_apply t.salts)

variable [Field F] [Inhabited D]
  (node : D → D → D) (leaf : List Word → List Bool → D)
  (ω : ℕ → F) (padding : F) (pack : Word → F) (unpack : F → Word) (point : ℕ → F)

local notation "Roots" => List D × (Fin 2 → D)

/-- The level-zero cap and both pad commitments, from the same window. -/
def frontRoots (w : Table S) (r : Tape) : Roots :=
  let t := window r
  (hiddenCommitment ω padding node leaf saltBits pack unpack S
    ⟨fillSlot sl t.slot w, t.salts⟩ t.blinds,
    fun j => padsRoot node leaf unpack point {t.pads j with h := closePads S (t.pads j).h})

def rootsFromLeaves (ds : (Index) → D) : Roots :=
  let lv := hiddenLevel0 S.m
  ((Merkle.layersUp node (lv.d - lv.cap) (List.ofFn fun i : Fin (A) => ds (.inl i))).getLastD [],
    fun j => ((Merkle.layersUp node (innerDepth (K))
      (List.ofFn fun i : Fin (B) => ds (.inr (j,i)))).getLastD []).getD 0 default)

def commitmentRows (w : Table S) (r : Tape) : (Index) → List Word :=
  let t := window r
  Sum.elim (fun i => hiddenRow ω padding unpack (hiddenLevel0 S.m) t.blinds
    (packed pack (S := S) ⟨fillSlot sl t.slot w, []⟩) i.val)
    (fun ri =>
      let q := t.pads ri.1
      let z := point ri.2.val
      [unpack (codeAt (withPadding (closePads S q.h) q.hPad) z),
       unpack (codeAt (withPadding q.μ q.μPad) z)])

private def frontRows (w : Table S) (p : (Rest) × (Draw)) :=
  commitmentRows S sl saltBits ω padding pack unpack point w (frontWindow S sl saltBits al (p,0))

local notation "roots" => frontRoots S sl saltBits node leaf ω padding pack unpack point
local notation "rows" => frontRows S sl saltBits al ω padding pack unpack point

/-- The three roots read their salts only when hashing their respective rows. -/
theorem frontRoots_replace (w : Table S) (r : Tape) (s : SaltIndex S → SaltBits saltBits) :
    roots w (replaceSalts S sl saltBits r s) =
      rootsFromLeaves S node (fun i => leaf (commitmentRows S sl saltBits ω padding pack unpack point w r i)
        (s (Sum.map id Sum.inl i)).bits) := by
  apply Prod.ext
  · simp only [frontRoots, hiddenCommitment, hiddenCommit_eq, rootsFromLeaves]
    apply cap_of_digests node leaf (hiddenLevel0 S.m)
    intro i
    exact congrArg (leaf (commitmentRows S sl saltBits ω padding pack unpack point w r (.inl i)))
      (levelZeroSalts_read saltBits S ((levelZeroSalts saltBits S).symm r.salts).1 (fun k => s (.inl k)) i)
  · funext j
    apply padsRoot_of_digests node leaf unpack point S
    intro i
    simp only [columnLeaf, window, PadsWindow.pads, extendFin, i.isLt, ↓reduceDIte]
    rfl

private theorem frontRoots_eq (w : Table S) (p : (Rest) × (Draw)) (y : Salts) :
    roots w (frontWindow S sl saltBits al (p,y)) =
      rootsFromLeaves S node (fun i => leaf (rows w p i) (y i).bits) := by
  let s : SaltIndex S → SaltBits saltBits := Sum.elim (fun i => y (.inl i))
    (Sum.elim (fun ri => y (.inr ri)) (fun j => (bitsEquiv saltBits).symm (p.1.2.2.2 j).2.2.2))
  have eq : replaceSalts S sl saltBits (frontWindow S sl saltBits al (p,0)) s =
      frontWindow S sl saltBits al (p,y) := by
    simp only [replaceSalts, frontWindow, Equiv.coe_fn_mk, Equiv.symm_apply_apply, s,
      Sum.elim_inl, Sum.elim_inr, Equiv.apply_symm_apply]
  rw [← eq, frontRoots_replace]
  apply congrArg (rootsFromLeaves S node)
  funext i
  cases i <;> rfl

variable [Fintype F]

/-- The arithmetic randomness already present in a prover window. -/
def frontDraw (r : Tape) : Draw :=
  ((maskEquiv S sl al).symm r.slot, fun j => (r.pads j).h)

local notation "draw" => frontDraw S sl saltBits al

/-- Joint hiding for all three commitments and any observation admitting a
matching of the arithmetic randomness for every fixed tuple of roots. -/
theorem frontRoots_hides {δ : ℝ≥0∞} (hide : LeafHides leaf saltBits δ)
    (w w' : Table S) (E G : (Roots) → (Draw) → Prop)
    (matching : ∀ d, ∃ f : Equiv.Perm (Draw), ∀ u, E d u = G d (f u)) :
    prCoin (fun r : Tape => E (roots w r) (draw r)) ≤
      prCoin (fun r : Tape => G (roots w' r) (draw r)) +
        2 * ((A) + 2 * (B) : ℕ) * δ := by
  let e := frontWindow (F := F) S sl saltBits al
  let view := fun (J : (Roots) → (Draw) → Prop) (p : (Rest) × (Draw)) ds =>
    J (rootsFromLeaves S node ds) p.2
  have law (z : Table S) (J : (Roots) → (Draw) → Prop) :
      prCoin (fun r : Tape => J (roots z r) (draw r)) =
      prCoin (fun p : ((Rest) × (Draw)) × (Salts) =>
        view J p.1 fun i => leaf (rows z p.1 i) (p.2 i).bits) := by
    rw [← prCoin_congr_equiv e]
    congr 1
    funext p
    have get : draw (e p) = p.1.2 := by
      simp only [frontDraw, e, frontWindow, Equiv.coe_fn_mk, Equiv.symm_apply_apply]
    rw [get, show roots z (e p) = _ from
      frontRoots_eq S sl saltBits al node leaf ω padding pack unpack point z p.1 p.2]
  rw [law w E, law w' G]
  let _ : Nonempty ((Rest) × (Draw)) := ⟨(e.symm (Classical.ofNonempty : Tape)).1⟩
  choose f eq using matching
  let perm := fun ds => (Equiv.refl (Rest)).prodCongr (f (rootsFromLeaves S node ds))
  simpa only [Fintype.card_sum, Fintype.card_prod, Fintype.card_fin] using
    LeafHides.compare leaf saltBits hide (rows w) (rows w') (view E) (view G) perm
      (fun ds p => eq (rootsFromLeaves S node ds) p.2)

open FlockSoundness.ZK (Strategy Responder run)

variable [CharP F 2] [Extension F] [DecidableEq F]

/-- Both repetitions' covered checks, released ring switches and commitment
roots seen jointly. The verifier may even inspect all three roots first.
The premise on messages excludes disclosures from later opening phases. -/
theorem adaptiveFront_hides {δ : ℝ≥0∞} (hide : LeafHides leaf saltBits δ)
    (lagrange : F → Fin 64 → F) (skip : SkipDomain F) (pinned : Fin 7 → F)
    (packing : Packing F) (pf : PackingFacts packing)
    (whole : S.WholeWords) (unread : sl.Unread S)
    (w w' : Table S) (reg : RegionsPublic S w) (reg' : RegionsPublic S w')
    {M C : Type} [Inhabited M] {n : ℕ}
    (P Q : (Roots) → Strategy (Draw) M C n) (V : (Roots) → Responder M C n)
    (challenges : (Roots) → (Fin n → C) → MaskedSessionCoins F S) (bits : ℕ)
    (x y : (Roots) → (Fin n → C) → MaskAt S sl → Fin 2 → MaskedMessages D F F S)
    (same : ∀ d a u u' (h h' : Fin 2 → Fin (K) → F),
      (∀ r, let b := cover (closePads S (h r)) (x d a u r)
            let b' := cover (closePads S (h' r)) (y d a u' r)
            b.zerocheck = b'.zerocheck ∧ b.lincheck = b'.lincheck) →
      (∀ r : Fin 2, pastCheck pinned packing S sl (challenges d a) bits r (rankMove S bits) →
        (frontPhases lagrange skip pinned packing S (challenges d a) r (filledAt S sl w u)).2.2.2 =
        (frontPhases lagrange skip pinned packing S (challenges d a) r (filledAt S sl w' u')).2.2.2) →
      (P d).msg (u,h) a = (Q d).msg (u',h') a) :
    let view := fun z (R : (Roots) → Strategy (Draw) M C n) =>
      (PMF.uniformOfFintype (Tape)).map fun r =>
        let d := frontRoots S sl saltBits node leaf ω padding packing.pack packing.bit point z r
        let msgs := run (R d) (V d) (draw r)
        (d, msgs, (V d).ans msgs)
    StatClose (2 * ((A) + 2 * (B) : ℕ) * δ) (view w P) (view w' Q) := by
  choose move matchRun using fun d =>
    adaptiveFront_perm lagrange skip pinned packing S sl pf al whole unread w w' reg reg'
      (P d) (Q d) (V d) (challenges d) bits (x d) (y d) (same d)
  apply StatClose.of_prCoin
  intro E
  let test := fun (R : (Roots) → Strategy (Draw) M C n) d u =>
    let msgs := run (R d) (V d) u
    E (d, msgs, (V d).ans msgs)
  have eq (d u) : test P d u = test Q d (move d u) := by simp only [test, matchRun]
  have bound := frontRoots_hides S sl saltBits al node leaf ω padding packing.pack packing.bit point hide
  refine ⟨bound w w' (test P) (test Q) (fun d => ⟨move d, eq d⟩),
    bound w' w (test Q) (test P) ?_⟩
  intro d
  refine ⟨(move d).symm, fun u => ?_⟩
  rw [eq, Equiv.apply_symm_apply]

end Constructions.FlockTyped
