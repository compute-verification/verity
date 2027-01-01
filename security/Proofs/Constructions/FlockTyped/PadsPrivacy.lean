module

public import Proofs.Constructions.FlockTyped.CapPrivacy
public import Proofs.Constructions.FlockTyped.ZkSlots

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
    unfold root padsRoot padsLayers digest
    apply congrArg (fun l => ((Common.Merkle.layersUp node (innerDepth (K)) l).getLastD []).getD 0 default)
    apply List.ext_getElem (by simp)
    intro i hi _
    have lt : i < N := by simpa using hi
    simp only [List.getElem_map, List.getElem_range, List.getElem_ofFn, columnLeaf,
      PadsWindow.pads, extendFin, lt, ↓reduceDIte]
    rfl
  rw [law E, law G]
  exact LeafHides.compare leaf saltBits hide cols cols (view E) (view G) perm
    (fun ds r => eq (digest ds) r.h)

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
  let move := fun d => Equiv.addLeft (fun i : Fin (K) => (x d).at 0 i.val - (y d).at 0 i.val)
  refine padsRoot_hides node leaf unpack point S saltBits hide (view x) (view y) move ?_
  intro d h
  have cancel (a b c : F) : b + (a - b + c) = a + c := by abel
  simp [view, cover, MaskedMessages.over, closePads, Slot.index_injective.eq_iff,
    move, MaskedMessages.at_index, MaskedMessages.get, cancel]

end Constructions.FlockTyped
