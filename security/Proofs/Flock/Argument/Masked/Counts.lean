import Proofs.Flock.Argument.Masked.Complete
import Proofs.Flock.Soundness.Discharge.ZkExec.RunsFrames
import Proofs.Flock.Soundness.Discharge.ZkExec.Verify

/-!
# The coins of an accepted masked repetition's rounds

`rep_counts_of_accept`: where `Zk.verifyRep` accepts a repetition on rounds that kept their bytes, round `k` drew the
`k`-th count of the masked plan (`planZk`). The verifier's run emitted the repetition's frames (`zk_rep_emitted`), each
round closing on a squeeze of its own count, and the frames' squeezes are the plan's (`sqs_repFrames`).
-/

set_option autoImplicit false

namespace FlockArgument.Masked

open FlockSoundness.Refine FlockSoundness.Discharge.Exec FlockSoundness.Discharge.ZkExec
open _root_.Flock (Setup LigeritoProof SessionSpec RunRecord StreamRec)

/-- The counts a list of frames squeezes, in order. -/
def sqs : List Frame → List ℕ
  | [] => []
  | .sq _ n :: fs => n :: sqs fs
  | _ :: fs => sqs fs

section
variable (fs : List Frame)
theorem sqs_nil : sqs [] = [] := rfl
theorem sqs_sq (k : UInt8) (n : ℕ) : sqs (.sq k n :: fs) = n :: sqs fs := rfl
theorem sqs_dom (b : ByteArray) : sqs (.dom b :: fs) = sqs fs := rfl
theorem sqs_label (b : ByteArray) : sqs (.label b :: fs) = sqs fs := rfl
theorem sqs_one (v : _root_.Flock.F128) : sqs (.one v :: fs) = sqs fs := rfl
theorem sqs_vec (v : List _root_.Flock.F128) : sqs (.vec v :: fs) = sqs fs := rfl
theorem sqs_bytes (b : ByteArray) : sqs (.bytes b :: fs) = sqs fs := rfl
end

/-- The count a chunk closes on. -/
def closing (c : List Frame) : Option ℕ :=
  match c.getLast? with
  | some (.sq _ n) => some n
  | _ => none

theorem sqs_append (a b : List Frame) : sqs (a ++ b) = sqs a ++ sqs b := by
  induction a with
  | nil => rfl
  | cons f a ih => cases f <;> simp [sqs, ih]

/-- **The chunks of a list of frames close on its squeezes**, in order; a squeeze of no coins closes none. -/
theorem chunks_sqs : ∀ fs : List Frame, (chunks fs).1.map closing = ((sqs fs).filter (· != 0)).map some := by
  intro fs
  induction fs with
  | nil => rfl
  | cons f fs ih =>
    have open_ : closes f = false → (chunks (f :: fs)).1.map closing = (chunks fs).1.map closing := by
      intro hf
      simp only [chunks, hf, Bool.false_eq_true, ↓reduceIte]
      cases hc : (chunks fs).1 with
      | nil => rfl
      | cons c cs =>
        cases c with
        | nil =>
          rw [hc] at ih
          cases hs : (sqs fs).filter (· != 0) <;> rw [hs] at ih <;> simp [closing] at ih
        | cons d ds => simp [closing]
    cases f with
    | sq kind n =>
      by_cases hn : n = 0
      · subst hn
        rw [open_ (by simp [closes]), ih]
        simp [sqs]
      · simp [chunks, closes, sqs, hn, ih, closing]
    | _ => exact (open_ rfl).trans ih

/-- **The rounds of an emitted run draw its frames' squeezes.** -/
theorem emitted_counts {t t' : _root_.Flock.Transcript} {fs : List Frame} (h : Emitted t t' fs) (h0 : t.k = 0)
    (hk : t'.k = t.rounds.size) : t.rounds.toList.map (·.n) = (sqs fs).filter (· != 0) := by
  have hlen : (chunks fs).1.length = t.rounds.size := by have := h.k; omega
  have hc := chunks_sqs fs
  have hl : ((sqs fs).filter (· != 0)).length = t.rounds.size := by
    have := congrArg List.length hc
    simp only [List.length_map] at this
    omega
  apply List.ext_getElem (by simp [hl])
  intro i h1 h2
  have hi : i < t.rounds.size := by simpa using h1
  obtain ⟨c, kind, e⟩ := h.count i (by omega)
  have hi' : i < (chunks fs).1.length := by omega
  have := congrArg (·[i]?) hc
  simp only [List.getElem?_map, List.getElem?_eq_getElem hi', List.getElem?_eq_getElem h2, Option.map_some,
    Option.some.injEq] at this
  rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hi', Option.getD_some] at e
  rw [e, h0, Nat.zero_add, getElem!_pos t.rounds i hi] at this
  simpa [closing] using this

/-! ## The frames' squeezes -/

theorem sqs_kFr (m : _root_.Flock.F256 × _root_.Flock.F256) : sqs (kFr m) = [] := rfl

theorem sqs_chFr (p : LigeritoProof) : ∀ k msg, sqs (chFr p msg k) = List.replicate k 2
  | 0, _ => rfl
  | k + 1, msg => by
    rw [chFr, sqs_append, sqs_chFr p k]
    rfl

theorem sqs_introFr (p : LigeritoProof) (a b c d : ℕ) : sqs (introFr p a b c d) = [a, 1] := rfl

theorem sqs_queryFr (p : LigeritoProof) (lv : _root_.Flock.Level) (a b : ℕ) :
    sqs (queryFr p lv a b) = [lv.q, (lv.q - 1).log2 + 1] := rfl

/-- The counts of a recursive level. -/
def levelSq (sch : _root_.Flock.Schedule) (i : ℕ) : List ℕ :=
  List.replicate 4 2 ++
    if i + 1 < sch.levels.size - 1 then
      let c := (sch.levels.getD (i + 1) default).cols + 1
      let q := (sch.levels.getD (i + 1) default).q
      [c, 1, c, 1, q, (q - 1).log2 + 1, 1]
    else
      let q := (sch.levels.getD (sch.levels.size - 1) default).q
      [q, (q - 1).log2 + 1, 1]

theorem sqs_ones : ∀ l : List _root_.Flock.F128, sqs (l.map .one) = []
  | [] => rfl
  | _ :: l => sqs_ones l

theorem sqs_levelFr (sch : _root_.Flock.Schedule) (p : LigeritoProof) (i : ℕ) :
    sqs (levelFr sch p i) = levelSq sch i := by
  unfold levelFr levelSq
  rw [sqs_append, sqs_chFr]
  congr 1
  split
  · show sqs ([capFr _] ++ _) = _
    simp only [sqs_append]
    rfl
  · simp only [sqs_append, sqs_queryFr, sqs_ones]
    rfl

theorem sqs_flatMap {α : Type} (f : α → List Frame) (g : α → List ℕ) (h : ∀ a, sqs (f a) = g a) :
    ∀ l : List α, sqs (l.flatMap f) = l.flatMap g
  | [] => rfl
  | a :: l => by rw [List.flatMap_cons, sqs_append, h, sqs_flatMap f g h l, List.flatMap_cons]

/-- Ligerito's counts with level 0's hiding, and the inner proof's, as the frames squeeze them. -/
def tailSq (sch : _root_.Flock.Schedule) : List ℕ :=
  [sch.n, 1] ++ (List.replicate (sch.k0 - 1) 2 ++ [2, 2, 2]) ++
    [sch.n - sch.k0 + 1, 1, sch.n - sch.k0 + 1, 1, (sch.levels.getD 0 default).q,
      ((sch.levels.getD 0 default).q - 1).log2 + 1, 1] ++
    (List.range' 0 (sch.levels.size - 1)).flatMap (levelSq sch) ++ [1, 10, 1, _root_.Flock.Zk.Q]

theorem sqs_tail (sch : _root_.Flock.Schedule) (T : _root_.Flock.F128) (cap : Array ByteArray) (p : LigeritoProof)
    (z : _root_.Flock.Zk.Level0Msgs) (pr : _root_.Flock.Zk.InnerProof) (c : _root_.Flock.F128) :
    sqs (ligFramesZ sch T cap p z ++ innerFr pr c 10) = tailSq sch := by
  have hl := sqs_flatMap (levelFr sch p) (levelSq sch) (sqs_levelFr sch p) (List.range' 0 (sch.levels.size - 1))
  have hc : ∀ x fs, sqs (capFr x :: fs) = sqs fs := fun _ _ => rfl
  unfold ligFramesZ tailSq
  simp only [sqs_append, hc, hl, sqs_chFr, sqs_introFr, sqs_queryFr, sqs_kFr, sqs_sq, sqs_label, sqs_one, sqs_vec,
    sqs_bytes, sqs_nil, l0Fr, innerFr]
  simp

set_option maxRecDepth 100000 in
theorem tailSq_eq {wide : Bool} {m : ℕ} {sch : _root_.Flock.Schedule} {tPad : ℕ}
    (h : _root_.Flock.Zk.schedule wide m = .ok (sch, tPad)) : tailSq sch = (tailCoins sch).toList := by
  obtain ⟨h1, h2⟩ := FlockSoundness.Discharge.ZkHidden.schedule_range h
  have key : ∀ (w : Bool) (k : Fin 11), (match _root_.Flock.Zk.schedule w (k.val + 25) with
      | .ok (sch, _) => decide (tailSq sch = (tailCoins sch).toList)
      | .error _ => true) = true := by decide +kernel
  have := key wide ⟨m - 25, by omega⟩
  simp only [show m - 25 + 25 = m by omega, h, decide_eq_true_eq] at this
  exact this

theorem flatMap_const {α β : Type} (x : β) : ∀ l : List α, l.flatMap (fun _ => [x]) = List.replicate l.length x
  | [] => rfl
  | _ :: l => by rw [List.flatMap_cons, flatMap_const x l]; rfl

/-- **The frames of a masked repetition squeeze the masked plan.** -/
theorem sqs_repFrames (t : _root_.Flock.Stmt) {sch : _root_.Flock.Schedule} {tPad : ℕ}
    (h : _root_.Flock.Zk.schedule t.wideLeaf t.m = .ok (sch, tPad)) (dom : ByteArray) (n : ℕ)
    (zp : _root_.Flock.Zk.ZkProof) (T : _root_.Flock.F128) :
    sqs (repFramesZ (Setup.ofCircuit t) sch dom n zp T) = planZk t sch n := by
  unfold repFramesZ restFramesZ zcTailZ lcFrames rsFrames planZk
  rw [replayCoins_toList]
  simp only [sqs_append, sqs_dom, sqs_label]
  rw [← sqs_append (ligFramesZ _ _ _ _ _), sqs_tail, tailSq_eq h, sqs_flatMap _ (fun _ => [1]) (fun _ => rfl),
    sqs_flatMap _ (fun _ => [1]) (fun _ => rfl), sqs_flatMap _ (fun _ => [7]) (fun _ => rfl)]
  simp only [flatMap_const, List.length_range']
  simp [zcHeadZ, Setup.ofCircuit, sqs_nil, sqs_sq, sqs_label, sqs_one, sqs_vec, sqs_bytes]

/-- **An accepted masked repetition's rounds draw the masked plan**, where they kept their bytes. -/
theorem rep_counts_of_accept {spec : SessionSpec} {t : _root_.Flock.Stmt} {sch : _root_.Flock.Schedule} {tPad : ℕ}
    (hsch : _root_.Flock.Zk.schedule t.wideLeaf t.m = .ok (sch, tPad)) {sess : RunRecord} {i r : ℕ}
    {bytes c : ByteArray} {stream : StreamRec} {e : Array _root_.Flock.Claim}
    (h : _root_.Flock.Zk.verifyRep spec (Setup.ofCircuit t) sch tPad sess i r bytes = .ok c)
    (hf : sess.streams.find? (·.name == s!"{spec.tables[i]!}/rep{r}") = some stream)
    (he : (Setup.ofCircuit t).extra sess.points = .ok e) (hret : AllRetained stream.rounds) :
    stream.rounds.toList.map (·.n) = planZk t sch (2 + e.size) := by
  obtain ⟨s₀, ex, zp, tr, hf₀, hex, -, -, -, hrun, hk, -⟩ := zk_verifyRep_ok _ _ _ _ _ _ _ _ _ h
  obtain rfl : s₀ = stream := Option.some.inj (hf₀.symm.trans hf)
  obtain rfl : ex = e := Except.ok.inj (hex.symm.trans he)
  obtain ⟨T, hE⟩ := zk_rep_emitted (Setup.ofCircuit t) sch tPad r ex zp _ _ tr hsch hrun hret
  have hc := emitted_counts hE rfl hk
  rw [sqs_repFrames t hsch, List.filter_eq_self.2 fun c hc => by simpa using planZk_ne_zero hsch (by omega) c hc] at hc
  exact hc

end FlockArgument.Masked
