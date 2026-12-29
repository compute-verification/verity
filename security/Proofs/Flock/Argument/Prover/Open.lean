import Proofs.Flock.Claims.Complete.Zk.Ligerito
import evidence.Constructions.Flock.Prover.OpenSteps
import evidence.Constructions.Flock.Prover.CommitAccepts

/-! The prover's Core graphs are the deployed prover model's commitment and
    openings (`FlockComplete.commitP`, `encodeRows`, `openP`). -/
set_option autoImplicit false
set_option linter.unusedSimpArgs false
namespace Verity.Flock.Argument.Prover
open _root_.Flock

/-- The model's record of a commitment. -/
def Committed.model (cm : Committed) : FlockComplete.Commit := ⟨cm.rows,cm.salts,cm.layers,cm.cap⟩

theorem novel_eq (sv : Array F128) (q cols : Nat) : novel sv q cols = FlockComplete.xhats sv q cols := rfl

/-- **The codeword** is the model's. -/
theorem codeword_eq (lv : Level) (g : Array F128) : codeword lv g = FlockComplete.encodeRows lv g := rfl

variable (ms : MerkleScheme)

/-- **The openings** of a query list are the model's. -/
theorem openings_eq (cm : Committed) (lv : Level) (pos : Array Nat) :
    openings ms cm (lv.d - lv.cap) pos.size pos = FlockComplete.openP ms cm.model lv pos := by
  unfold FlockComplete.openP Committed.model
  have each : ∀ (l : List Nat) (o : LevelProof) (k : Nat), (∀ j < l.length, pos[k + j]! = l[j]!) →
      (List.range' k l.length).foldl (fun o j => answer ms cm (lv.d - lv.cap) pos j o) o =
        ⟨o.rows ++ (l.map fun p => cm.rows[p]!).toArray,
         l.foldl (fun acc p => acc ++ (Array.range (lv.d - lv.cap)).map fun h => (cm.layers[h]!)[(p >>> h) ^^^ 1]!) o.siblings,
         if ms.saltBytes = 0 then o.salts else o.salts ++ (l.map fun p => cm.salts[p]!).toArray⟩ := by
    intro l
    induction l with
    | nil => intro o k _; cases o; simp
    | cons p l ih =>
      intro o k h
      have hp : pos[k]! = p := by simpa using h 0 (by simp)
      rw [List.length_cons,List.range'_succ,List.foldl_cons,ih _ (k + 1) fun j hj => by
        simpa [Nat.add_assoc,Nat.add_comm 1] using h (j + 1) (by simp; omega)]
      simp only [answer,hp,siblingAt,List.map_cons,List.foldl_cons]
      refine LevelProof.mk.injEq _ _ _ _ _ _ ▸ ⟨?_,rfl,?_⟩
      · simp
      · split <;> simp
  have whole := each pos.toList ⟨#[],#[],#[]⟩ 0 (fun j hj => by simp [getElem!_def])
  rw [Array.length_toList] at whole
  unfold openings
  rw [whole]
  simp only [Array.empty_append,List.map_toArray,Array.foldl_toList]
  congr 1
  all_goals first | rfl | (apply Array.ext'; simp; done) | (by_cases h : ms.saltBytes = 0 <;> simp only [h,↓reduceIte] <;> first | rfl | (apply Array.ext'; simp; done))

/-- The model's layer above, which counts its nodes by the layer's size. -/
theorem layers_model (d : Nat) (bottom : Array ByteArray) (size : bottom.size = 2 ^ d) (w : Nat) (fits : w ≤ d) :
    (List.range' 0 w).foldl (fun (s : Array (Array ByteArray) × Array ByteArray) _ =>
      (s.1.push ((Array.range (s.2.size / 2)).map fun i => ms.node s.2[2 * i]! s.2[2 * i + 1]!),
       (Array.range (s.2.size / 2)).map fun i => ms.node s.2[2 * i]! s.2[2 * i + 1]!)) (#[bottom],bottom) =
      (layersTo ms d bottom w,layerAt ms d bottom w) := by
  induction w with
  | zero => simp [layersTo,show Array.range 1 = #[0] from rfl,layerAt]
  | succ w ih =>
    rw [List.range'_concat,List.foldl_append,ih (by omega)]
    have half : (layerAt ms d bottom w).size / 2 = 2 ^ (d - w - 1) := by
      rw [layerAt_size ms d bottom size,show d - w = d - w - 1 + 1 by omega,Nat.pow_succ,Nat.mul_div_cancel _ (by omega)]
      simp
    simp only [List.foldl_cons,List.foldl_nil,half]
    simp [layersTo,layerAt,above,Array.range_succ (n := w + 1)]

/-- **The commitment** to any rows is the model's, for hashes that are the
    scheme's own leaf and node. -/
theorem commitRowsP_eq {M : Type → Type} [Monad M] [LawfulMonad M] [MonadExceptOf String M] [MonadLiftT V M] (hs : Hashes M)
    (lv : Level) (rows : Array (Array F128)) (salt : Nat → ByteArray)
    (leaf : ∀ r s, (ms.opsWith hs).leaf r s = pure (ms.leaf r s)) (node : ∀ l r, (ms.opsWith hs).node l r = pure (ms.node l r)) :
    FlockComplete.commitRowsP hs ms lv rows salt = pure (committed ms lv.cap lv.d rows
      ((Array.range (2 ^ lv.d)).map fun q => FlockComplete.fitBytes ms.saltBytes (salt q))).model := by
  unfold FlockComplete.commitRowsP
  simp only [leaf,node,Array.mapM_pure,pure_bind]
  rw [Verity.Local.forIn_steps (m := M) (lv.d - lv.cap) _
      (fun _ (s : Array (Array ByteArray) × Array ByteArray) => pure (ForInStep.yield
        (s.1.push ((Array.range (s.2.size / 2)).map fun i => ms.node s.2[2 * i]! s.2[2 * i + 1]!),
        (Array.range (s.2.size / 2)).map fun i => ms.node s.2[2 * i]! s.2[2 * i + 1]!)))
      (fun _ (s : Array (Array ByteArray) × Array ByteArray) =>
        pure (s.1.push ((Array.range (s.2.size / 2)).map fun i => ms.node s.2[2 * i]! s.2[2 * i + 1]!),
        (Array.range (s.2.size / 2)).map fun i => ms.node s.2[2 * i]! s.2[2 * i + 1]!)) (fun _ _ => (map_pure _ _).symm),
    Verity.Local.steps_pure,layers_model ms lv.d _ (by simp) _ (Nat.sub_le _ _),pure_bind]
  rfl

/-- **A level's commitment** is the model's. -/
theorem commitP_eq {M : Type → Type} [Monad M] [LawfulMonad M] [MonadExceptOf String M] [MonadLiftT V M] (hs : Hashes M)
    (lv : Level) (g : Array F128) (salt : Nat → ByteArray)
    (leaf : ∀ r s, (ms.opsWith hs).leaf r s = pure (ms.leaf r s)) (node : ∀ l r, (ms.opsWith hs).node l r = pure (ms.node l r)) :
    FlockComplete.commitP hs ms lv g salt = pure (committed ms lv.cap lv.d (codeword lv g)
      ((Array.range (2 ^ lv.d)).map fun q => FlockComplete.fitBytes ms.saltBytes (salt q))).model :=
  commitRowsP_eq ms hs lv (codeword lv g) salt leaf node

end Verity.Flock.Argument.Prover
