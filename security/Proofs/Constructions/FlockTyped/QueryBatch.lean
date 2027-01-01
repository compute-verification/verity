module

public import Proofs.Constructions.FlockTyped.WireQuery

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open Common Verity.Circuit Word64 Constructions.FlockTyped.Frame
open Shape (axis prod)
open scoped Program

variable {n : Nat}

abbrev Addresses (c k q : Nat) := prod (axis q) (Limb.sum (axis (c+k)))
abbrev BatchInputs (n c k q : Nat) := (fieldsOutput n (buffer n)).sum
  ((Addresses c k q).sum (((buffer n).sum (buffer n)).sum (buffer n)))

def addressBits (c k : Nat) (xs : List Nat) : (Addresses c k xs.length).Pos → Bool :=
  fun (j,t) => Sum.elim (fun _ => decide (xs[j.val] >>> k < 2^c))
    (Merkle.address id (c+k) xs[j.val]) t

def batchInputs (c k : Nat) (xs : List Nat) (roots : Block n)
    (rows salts paths : (buffer n).Pos → Bool) : (BatchInputs n c k xs.length).Pos → Bool :=
  Sum.elim roots (Sum.elim (addressBits c k xs) (Sum.elim (Sum.elim rows salts) paths))

def selectEntry (n c k : Nat) {q : Nat} (j : Fin q) :
    Wiring (BatchInputs n c k q) (BatchEntry n c k) :=
  .append (.left _ (.id _)) (.right _ (.append
    (.left _ (.ofFn fun t => (j,t))) (.right _ (.id _))))

theorem selectEntry_eq (c k : Nat) (xs : List Nat) (j : Fin xs.length) (roots : Block n)
    (rows salts paths : (buffer n).Pos → Bool) :
    Program.feed (selectEntry n c k j) (Word64.bit ∘ batchInputs (n := n) c k xs roots rows salts paths) =
      Word64.bit ∘ queryBits (A := fieldsOutput n (buffer n)) (B := buffer n)
        (C := buffer n) (D := buffer n) c k xs[j.val] roots rows salts paths := by
  simp -index only [selectEntry, Program.inputs_pair, Program.inputs_left, Program.inputs_right,
    Program.inputs_id, batchInputs, queryBits, Sum.comp_elim, Sum.elim_inl, Sum.elim_inr]
  funext t
  rcases t with t | (t | t)
  · rfl
  · simp [Program.feed, Wiring.get_ofFn, addressBits]
    cases t <;> rfl
  · rfl

def entries (n c d w q : Nat) : Code (BatchInputs n c (d-c) q) Limb :=
  allChecks (fun j : Fin q =>
    if h : j.val ≤ n then .ret (selectEntry n c (d-c) j) ≫ entryProgram c d w j.val h
    else literal _ 0) (List.finRange q)

theorem entries_eq (c d w : Nat) (xs : List Nat) (roots : Block n)
    (rows salts paths : (buffer n).Pos → Bool) :
    (Word64.run (entries n c d w xs.length)
      (Word64.bit ∘ batchInputs (n := n) c (d-c) xs roots rows salts paths) 0 != 0) =
    xs.zipIdx.all fun (i,j) =>
      if h : j ≤ n then checkEntry c d w i j h roots rows salts paths else false := by
  have enumerated : xs.zipIdx = (List.finRange xs.length).map fun j => (xs[j.val],j.val) := by
    apply List.ext_getElem <;> simp [List.getElem_zipIdx]
  rw [entries, allChecks_eq, enumerated, List.all_map]
  apply congrArg (List.all (List.finRange xs.length))
  funext j
  simp only [Function.comp_apply]
  split
  · unfold Word64.run
    rw [Program.run_seq, Program.run_ret, selectEntry_eq]
    rfl
  · simp [literal, Word64.run, Program.run_let, Program.run_prim, Program.run_ret, Program.feed, Word64.eval]

abbrev BatchReply (n c k q : Nat) :=
  (fieldsOutput n (buffer n)).sum ((Addresses c k q).sum (buffer n))

abbrev Failures := Limb.sum (Limb.sum Limb)

def separate (n c k q : Nat) : Program BoolGate (BatchReply n c k q)
    (Failures.sum (BatchInputs n c k q)) :=
  program (roots,addresses,rows) do
    let (r,salts) ← loop (block n 128) rows
    let (s,paths) ← loop (block n 1) salts
    let (p,rest) ← loop (block n 512) paths
    return ((r,s,p),roots,addresses,(rows,salts),paths)

theorem separate_eq (c k q : Nat) (roots : Block n) (addresses : (Addresses c k q).Pos → Bool)
    (rows : (buffer n).Pos → Bool) :
    let r := (loop (block n 128)).run @BoolGate.eval id rows
    let s := (loop (block n 1)).run @BoolGate.eval id (r ∘ Sum.inr)
    let p := (loop (block n 512)).run @BoolGate.eval id (s ∘ Sum.inr)
    (separate n c k q).run @BoolGate.eval id (Sum.elim roots (Sum.elim addresses rows)) =
      Sum.elim (Sum.elim (r ∘ Sum.inl) (Sum.elim (s ∘ Sum.inl) (p ∘ Sum.inl)))
        (Sum.elim roots (Sum.elim addresses (Sum.elim (Sum.elim rows (r ∘ Sum.inr)) (s ∘ Sum.inr)))) := by
  simp -index only [separate, Program.run_let, Program.run_ret, Program.inputs_left,
    Program.inputs_right, Program.inputs_pair, Program.inputs_id, Sum.elim_inl, Sum.elim_inr,
    Function.comp_def]

def validBatch (n c k q : Nat) :
    Program BoolGate (Failures.sum (BatchInputs n c k q)) Limb :=
  let sizes : Program BoolGate (BatchInputs n c k q) Limb :=
    program (roots,addresses,(rows,salts),paths) do
      let ok ← batchShape n (2^c) q (roots,rows,salts,paths)
      return ok
  both (both (.prim .not) (both (.prim .not) (.prim .not))) sizes

theorem validBatch_eq (c k q : Nat) (roots : Block n) (addresses : (Addresses c k q).Pos → Bool)
    (rows salts paths : (buffer n).Pos → Bool) (r s p : Limb.Pos → Bool) :
    (validBatch n c k q).run @BoolGate.eval id
      (Sum.elim (Sum.elim r (Sum.elim s p)) (Sum.elim roots
        (Sum.elim addresses (Sum.elim (Sum.elim rows salts) paths)))) 0 =
      ((!r 0 && (!s 0 && !p 0)) && batchFits (n := n) (2^c) q roots rows salts paths) := by
  simp -index only [validBatch, both_eq]
  simp only [Program.run_prim, BoolGate.eval,
    Program.run_let, Program.run_ret, Program.inputs_left, Program.inputs_right, Program.inputs_pair,
    Program.inputs_id, Sum.elim_inl, Sum.elim_inr, batchFits, runCheck_eq]

def batchProgram (n c d w q : Nat) : Code (BatchReply n c (d-c) q) Limb :=
  (separate n c (d-c) q).expand @boolean ≫
    guardBits (validBatch n c (d-c) q) (.ret (.right _ (.id _)) ≫ entries n c d w q)

theorem batchProgram_eq (lv : Level) (w : Nat) (xs : List Nat) (roots : Block n)
    (rows : (buffer n).Pos → Bool) :
    (Word64.run (batchProgram n lv.cap lv.d w xs.length)
      (Word64.bit ∘ Sum.elim roots (Sum.elim (addressBits lv.cap (lv.d-lv.cap) xs) rows)) 0 != 0) =
      checkBatch (n := n) lv w xs roots rows := by
  rw [batchProgram, run_boolean_seq, separate_eq, guardBits_eq, validBatch_eq]
  unfold Word64.run
  simp only [Program.run_seq, Program.run_ret, Program.inputs_right, Program.inputs_id,
    Function.comp_apply, Sum.elim_inr]
  have checks := entries_eq lv.cap lv.d w xs roots
  unfold Word64.run batchInputs at checks
  simp only [Function.comp_def] at checks
  simp only [Function.comp_def]
  rw [checks]
  unfold checkBatch afterBlocks remaining
  simp only [Function.comp_def]
  clear checks
  split <;> simp_all [guard]
  split <;> simp_all
  split <;> simp_all
  split <;> simp_all

def batchDecision (lv : Level) (w : Nat) (xs : List Nat) (roots : Block n)
    (rows : (buffer n).Pos → Bool) : Bool :=
  let p := batchProgram n lv.cap lv.d w xs.length
  let input := Sum.elim roots (Sum.elim (addressBits lv.cap (lv.d-lv.cap) xs) rows)
  Word64.run p (Word64.bit ∘ input) 0 != 0

open _root_.Flock (F128)
open FlockSoundness.Refine (slotsOf)

theorem positionCount (lv : Level) (xs : List F128) :
    (positions low lv xs).length = min lv.queries xs.length := by
  unfold positions
  rw [List.length_map, List.length_zip]
  erw [slots_length]

def addressesFrom (lv : Level) (q : Nat) :=
  slotAddresses q 128 64 (lv.cap + (lv.d-lv.cap)) fun i =>
    if h : i.val < lv.queries then querySlot lv ⟨i.val,h⟩ else (0,0)

theorem addressesFrom_eq (lv : Level) (q : Nat) (xs : List F128) (fit : q ≤ xs.length)
    (bound : q ≤ lv.queries)
    (j : Fin q) :
    let x := fun (p : Fin q × Fin 128) =>
      packing.bit (xs.get ⟨p.1.val,p.1.isLt.trans_le fit⟩) p.2
    let i := (positions low lv xs).getD j.val 0
    (fun t => (addressesFrom lv q).run @BoolGate.eval id x (j,t)) =
      Sum.elim (fun _ => decide (i >>> (lv.d-lv.cap) < 2^lv.cap))
        (Merkle.address id (lv.cap + (lv.d-lv.cap)) i) := by
  dsimp only [addressesFrom]
  rw [slotAddresses_eq]
  have hj := j.isLt.trans_le bound
  simp only [hj, ↓reduceDIte]
  refine Eq.trans ?_ (queryAddress_eq lv ⟨j.val,hj⟩ xs (j.isLt.trans_le fit))
  simp only [queryAddress, Program.run_let, Program.inputs_id, Program.run_ret,
    Program.inputs_pair, Program.inputs_left, Program.inputs_right, Sum.elim_inl, Sum.elim_inr]
  funext t
  rcases t with b|b
  · have : b = 0 := Subsingleton.elim _ _
    subst b
    exact (Frame.verdict_eq _ _ _).symm
  · rfl

def challengeBatch (n : Nat) (lv : Level) (w : Nat) :
    Code ((fieldsOutput n (buffer n)).sum ((ChallengeWords lv.queries 128).sum (buffer n))) Limb :=
  let prepare := Program.parallel (.ret (.id (fieldsOutput n (buffer n))))
    ((addressesFrom lv lv.queries).parallel (.ret (.id (buffer n))))
  prepare.expand @boolean ≫ batchProgram n lv.cap lv.d w lv.queries

theorem batchProgram_of_addresses (lv : Level) (w : Nat) (xs : List Nat)
    {q : Nat} (len : xs.length = q) (roots : Block n) (rows : (buffer n).Pos → Bool)
    (a : (Addresses lv.cap (lv.d-lv.cap) q).Pos → Bool)
    (same : ∀ j : Fin q,
      let i := xs.getD j.val 0
      (fun t => a (j,t)) = Sum.elim (fun _ => decide (i >>> (lv.d-lv.cap) < 2^lv.cap))
        (Merkle.address id (lv.cap + (lv.d-lv.cap)) i)) :
    (Word64.run (batchProgram n lv.cap lv.d w q)
      (Word64.bit ∘ Sum.elim roots (Sum.elim a rows)) 0 != 0) =
      checkBatch (n := n) lv w xs roots rows := by
  subst q
  have eq : a = addressBits lv.cap (lv.d-lv.cap) xs := by
    funext jt
    obtain ⟨j,t⟩ := jt
    simpa only [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem j.isLt, Option.getD_some,
      addressBits] using congrFun (same j) t
  rw [eq, batchProgram_eq]

theorem challengeBatch_eq (lv : Level) (w : Nat) (xs : List F128) (fit : lv.queries ≤ xs.length)
    (roots : Block n) (rows : (buffer n).Pos → Bool) :
    let x := fun (p : Fin lv.queries × Fin 128) =>
      packing.bit (xs.get ⟨p.1.val,p.1.isLt.trans_le fit⟩) p.2
    (Word64.run (challengeBatch n lv w)
        (Word64.bit ∘ Sum.elim roots (Sum.elim x rows)) 0 != 0) =
      checkBatch (n := n) lv w (positions low lv xs) roots rows := by
  have len : (positions low lv xs).length = lv.queries := by
    rw [positionCount, min_eq_left fit]
  dsimp only [challengeBatch]
  rw [run_boolean_seq]
  simp -index only [Program.run_parallel, Program.run_ret, Program.inputs_id]
  apply batchProgram_of_addresses lv w _ len
  intro j
  exact addressesFrom_eq lv _ xs fit (Nat.le_refl _) j

def readBatch (n : Nat) (lv : Level) (w : Nat) :
    Code ((buffer n).sum ((ChallengeWords lv.queries 128).sum (buffer n))) Limb :=
  let parse := (withFields 512 (n := n) (O := buffer n) (.ret (.id _))).parallel
    (.ret (.id ((ChallengeWords lv.queries 128).sum (buffer n))))
  parse.expand @boolean ≫ challengeBatch n lv w

theorem readBatch_eq (lv : Level) (w : Nat) (xs : List F128) (fit : lv.queries ≤ xs.length)
    (cap reply : Rounds.Message) (hc : cap.length ≤ n) (hr : reply.length ≤ n) :
    let x := fun (p : Fin lv.queries × Fin 128) =>
      packing.bit (xs.get ⟨p.1.val,p.1.isLt.trans_le fit⟩) p.2
    (Word64.run (readBatch n lv w)
      (Word64.bit ∘ Sum.elim (delivered n cap) (Sum.elim x (delivered n reply))) 0 != 0) =
      match (Format.fixedList digestCodec 512).read cap,
          (Format.queried (Format.paths digestCodec 512)).read reply with
      | some (roots,_), some (o,_) =>
        pathsAt sizedNode sizedLeaf 1536 w lv roots (positions low lv xs) o
      | _, _ => false := by
  refine Eq.trans ?_ (checkBatch_read lv w (positions low lv xs) cap reply hc hr)
  refine Eq.trans ?_ (challengeBatch_eq lv w xs fit (fields n 512 (delivered n cap)) (delivered n reply))
  dsimp only [readBatch]
  rw [run_boolean_seq]
  simp -index only [Program.run_parallel, Program.run_ret, Program.inputs_id, fields]

end Constructions.FlockTyped.Deployed
