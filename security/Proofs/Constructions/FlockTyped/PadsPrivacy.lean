module

public import Proofs.Constructions.FlockTyped.CapPrivacy
public import Proofs.Constructions.FlockTyped.ZkSlots
public import Proofs.Flock.Claims.ZK.Matching

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Verity.Security Game Common
open FlockSoundness.ZK (prCoin_congr_equiv prCoin_fst)
open scoped ENNReal

variable {D F : Type} [Inhabited D] [Field F] [Fintype F]
  (node : D → D → D) (leaf : List Word → List Bool → D)
  (unpack : F → Word) (point : ℕ → F) (S : Constraints) (saltBits : ℕ)

local notation "K" => padCount S
local notation "N" => 2 ^ innerDepth (K)
local notation "Tape" => PadsWindow F (K) saltBits
local notation "Salts" => Fin (N) → SaltBits saltBits

omit [Fintype F] in
theorem padsRoot_of_digests (p : Pads F (K)) (ds : Fin (N) → D)
    (atCol : ∀ i : Fin (N), columnLeaf leaf unpack point p i.val = ds i) :
    padsRoot node leaf unpack point p =
      ((Merkle.layersUp node (innerDepth (K)) (List.ofFn ds)).getLastD []).getD 0 default := by
  unfold padsRoot padsLayers
  apply congrArg (fun l => ((Merkle.layersUp node (innerDepth (K)) l).getLastD []).getD 0 default)
  apply List.ext_getElem (by simp)
  intro i hi _
  have lt : i < N := by simpa using hi
  simp only [List.getElem_map, List.getElem_range, List.getElem_ofFn]
  exact atCol ⟨i, lt⟩

/-- The match between masks can be chosen after seeing the root. This covers
observations made before any column openings or other disclosures of these pads. -/
theorem padsRoot_hides {δ : ℝ≥0∞} (hide : LeafHides leaf saltBits δ)
    (E G : D → (Fin (K) → F) → Prop)
    (move : D → Equiv.Perm (Fin (K) → F)) (eq : ∀ d h, E d h = G d (move d h)) :
    let root := fun r : Tape => padsRoot node leaf unpack point {r.pads with h := closePads S r.h}
    prCoin (fun r : Tape => E (root r) r.h) ≤
      prCoin (fun r : Tape => G (root r) r.h) + 2 * (N : ℕ) * δ := by
  let _ : Nonempty (Tape) := ⟨PadsWindow.equiv.symm (0,0,0,0,fun _ _ => false,fun _ => false)⟩
  let bits := Equiv.arrowCongr (Equiv.refl (Fin (N))) (bitsEquiv saltBits)
  let swap := fun p : (Tape) × (Salts) => ({p.1 with salts := bits p.2}, bits.symm p.1.salts)
  have inv : Function.Involutive swap := by rintro ⟨r,y⟩; simp [swap]
  let e : Equiv.Perm ((Tape) × (Salts)) := inv.toPerm
  let digest := fun ds : Fin (N) → D =>
    ((Common.Merkle.layersUp node (innerDepth (K)) (List.ofFn ds)).getLastD []).getD 0 default
  let cols := fun (r : Tape) (i : Fin (N)) =>
    [unpack (codeAt (withPadding (closePads S r.h) r.hPad) (point i.val)),
     unpack (codeAt (withPadding r.μ r.μPad) (point i.val))]
  let view := fun (A : D → (Fin (K) → F) → Prop) (r : Tape) ds => A (digest ds) r.h
  let perm : (Fin (N) → D) → Equiv.Perm (Tape) := fun ds => (PadsWindow.equiv.trans
    ((move (digest ds)).prodCongr (Equiv.refl _))).trans PadsWindow.equiv.symm
  intro root
  have law (A : D → (Fin (K) → F) → Prop) :
      prCoin (fun r : Tape => A (root r) r.h) =
      prCoin (fun p : (Tape) × (Salts) => view A p.1 fun i => leaf (cols p.1 i) (p.2 i).bits) := by
    rw [← prCoin_fst (E := Salts), ← prCoin_congr_equiv e]
    congr 1
    funext p
    apply congrArg (fun d => A d p.1.h)
    change root {p.1 with salts := bits p.2} = _
    apply padsRoot_of_digests node leaf unpack point S
    intro i
    simp only [columnLeaf, PadsWindow.pads, extendFin, i.isLt, ↓reduceDIte]
    rfl
  rw [law E, law G]
  simpa only [Fintype.card_fin] using LeafHides.compare leaf saltBits hide cols cols (view E) (view G) perm
    (fun ds r => eq (digest ds) r.h)

omit [Inhabited D] [Fintype F] in
theorem checks_perm (x y : MaskedMessages D F F S) :
    ∃ f : Equiv.Perm (Fin (K) → F), ∀ h,
      let a := cover (closePads S h) x
      let b := cover (closePads S (f h)) y
      a.zerocheck = b.zerocheck ∧ a.lincheck = b.lincheck := by
  let move := Equiv.addLeft (fun i : Fin (K) => x.at 0 i.val - y.at 0 i.val)
  refine ⟨move, ?_⟩
  intro h
  have cancel (a b c : F) : b + (a - b + c) = a + c := by abel
  simp [cover, MaskedMessages.over, closePads, Slot.index_injective.eq_iff,
    move, MaskedMessages.at_index, MaskedMessages.get, cancel]

/-- Joint privacy of the root and the two covered arithmetic responses for
one repetition. Both underlying messages may depend on the root. -/
theorem coveredChecks_hides {δ : ℝ≥0∞} (hide : LeafHides leaf saltBits δ)
    (x y : D → MaskedMessages D F F S)
    (E : D → ZerocheckResponse F S → LincheckResponse F S → Prop) :
    let prob := fun m : D → MaskedMessages D F F S => prCoin fun r : Tape =>
      let d := padsRoot node leaf unpack point {r.pads with h := closePads S r.h}
      let a := cover (closePads S r.h) (m d)
      E d a.zerocheck a.lincheck
    prob x ≤ prob y + 2 * (N : ℕ) * δ := by
  let view := fun (m : D → MaskedMessages D F F S) d h =>
    let a := cover (closePads S h) (m d)
    E d a.zerocheck a.lincheck
  choose move same using fun d => checks_perm S (x d) (y d)
  refine padsRoot_hides node leaf unpack point S saltBits hide (view x) (view y) move ?_
  intro d h
  exact congrArg₂ (E d) (same d h).1 (same d h).2

open FlockSoundness.ZK (Strategy Responder run)

/-- The verifier may choose each challenge from the entire prefix, with its
auxiliary input and tape fixed. For fixed answers, both provers must render
their messages from the two covered checks by the same public rule. The rule
can include refusal or a stop and the event can inspect all answers. -/
theorem adaptiveChecks_hides {δ : ℝ≥0∞} (hide : LeafHides leaf saltBits δ)
    {M C : Type} [Inhabited M] {n : ℕ}
    (P Q : D → Strategy (Fin (K) → F) M C n) (V : D → Responder M C n)
    (render : D → (Fin n → C) → ZerocheckResponse F S → LincheckResponse F S → Fin n → M)
    (checks : ∀ d a, ∃ x y : MaskedMessages D F F S, ∀ h,
      let b := cover (closePads S h) x
      let c := cover (closePads S h) y
      (P d).msg h a = render d a b.zerocheck b.lincheck ∧
      (Q d).msg h a = render d a c.zerocheck c.lincheck)
    (E : D → (Fin n → M) → (Fin n → C) → Prop) :
    let prob := fun R : D → Strategy (Fin (K) → F) M C n => prCoin fun r : Tape =>
      let d := padsRoot node leaf unpack point {r.pads with h := closePads S r.h}
      let msgs := run (R d) (V d) r.h
      E d msgs ((V d).ans msgs)
    prob P ≤ prob Q + 2 * (N : ℕ) * δ := by
  have pair (d : D) (a : Fin n → C) :
      ∃ f : Equiv.Perm (Fin (K) → F), ∀ h, (Q d).msg (f h) a = (P d).msg h a := by
    obtain ⟨x, y, laws⟩ := checks d a
    obtain ⟨f, eq⟩ := checks_perm S x y
    refine ⟨f, fun h => ?_⟩
    rw [(laws (f h)).2, (laws h).1, (eq h).1, (eq h).2]
  choose move same using fun d => Claims.ZKMal.run_perm (P d) (Q d) (V d) (pair d)
  let view := fun (R : D → Strategy (Fin (K) → F) M C n) d h =>
    let msgs := run (R d) (V d) h
    E d msgs ((V d).ans msgs)
  refine padsRoot_hides node leaf unpack point S saltBits hide (view P) (view Q) move ?_
  intro d h
  simp only [view, same]

omit [Fintype F] in
/-- For each fixed challenge list the actual prover has one underlying
message independent of all the pads. This supplies the factorization used
by adaptiveChecks_hides, before any observation of the inner argument. -/
theorem maskedRepetition_cover [Extension F] [DecidableEq F]
    (lagrange : F → Fin 64 → F) (skip : SkipDomain F) (pinned : Fin 7 → F)
    (packing : Packing F) (ω : ℕ → F) (tauLeaf : Word → List Bool → D) (low : F → ℕ)
    (w : Witness S) (cm : Committed D) (bl : Blinds F) (rep : ℕ)
    (links : Fin (2 * S.regions.length) → Claim F F S) (c : MaskedCoins F S) :
    ∃ m : MaskedMessages D F F S, ∀ p : Pads F (K),
      let r := (maskedRepetitionResponse lagrange skip pinned packing ω node leaf tauLeaf saltBits
        point low S w cm bl rep links p c).1.2
      r.pads = padsRoot node leaf packing.bit point {p with h := closePads S p.h} ∧
      r.covered = cover (closePads S p.h) m := by
  let front := honestFront lagrange skip pinned packing S w.table links c.plain
  let r := (hiddenOpening ω node leaf low saltBits packing.pack packing.bit S w cm bl rep front.1.1 c.opening).2
  exact ⟨⟨front.2.1, front.2.2.1, front.2.2.2, r⟩, fun _ => ⟨rfl, rfl⟩⟩

end Constructions.FlockTyped
