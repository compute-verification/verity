module

public import Proofs.Constructions.Flock.Complete.Setting
public import Proofs.Flock.SpotFlock.ReadsCheck
public import Batteries.Tactic.OpenPrivate

/-!
# Completeness of Flock for a fitted session

`complete_of_fitted`: the executable computes the frame length from the circuit, so nothing is asked of the frames. The
remaining condition on the setting, `Served`, is decidable.
-/

@[expose] public section

namespace FlockArgument

open Verity.Flock Verity.Flock.Argument
open FlockDeploy (sha512)
open FlockComplete (Tape)
open Lean (Json)
open Rounds (Message)
open Std.DTreeMap.Internal (Impl)
open SpotFlock.ReadsJson (balancedTree balanced_of)
open private word header from evidence.Constructions.Flock.Frames

variable {s : Setting} {t : _root_.Flock.Stmt}

/-- The bytes a frame needs: a tag byte, the table's name, the repetition and the two lengths in four bytes each, and
the proof file at the statement's shape. -/
def frameSize (s : Setting) (t : _root_.Flock.Stmt) : ℕ :=
  13 + s.profile.files.tags.table.toUTF8.size +
    FlockVBridge.Family.fileBound (FlockComplete.shapeOf (_root_.Flock.Setup.ofCircuit t) (levelsOf t)
      (s.spec.points * t.regions.size))

theorem word_size (x : ℕ) : (word x).size = 4 := by
  simp [word, ByteArray.size]

/-- A proof file fits its frame where the frame's tag, the table's name, three four-byte words and the file are at most
the schedule's length, itself under `2^32`. -/
theorem frame_fits {run : Session} {r : ℕ} (hr : r < 2)
    (h : 13 + s.profile.files.tags.table.toUTF8.size + (run.proofs.getD r .empty).size ≤ s.schedule.bound)
    (hb : s.schedule.bound < 2 ^ 32) : (run.frame s r).isSome = true := by
  unfold Session.frame
  generalize run.proofs.getD r .empty = p at h ⊢
  have e : (ByteArray.mk #[5]).size = 1 := rfl
  obtain ⟨tag, htag, hsize⟩ : ∃ tag, header s.profile.files.tags.table r = some tag ∧
      tag.size = 9 + s.profile.files.tags.table.toUTF8.size := by
    refine ⟨ByteArray.mk #[5] ++ word s.profile.files.tags.table.toUTF8.size ++ s.profile.files.tags.table.toUTF8 ++
      word r, ?_, ?_⟩
    · have hg : (decide (s.profile.files.tags.table.toUTF8.size < 2 ^ 32) && decide (r < 2 ^ 32)) = true := by
        rw [Bool.and_eq_true, decide_eq_true_eq, decide_eq_true_eq]
        omega
      unfold header
      dsimp only
      rw [guard, ite_eq_left hg]
      rfl
    · rw [ByteArray.size_append, ByteArray.size_append, ByteArray.size_append, word_size, word_size, e]
      omega
  have hg : (decide (p.size < 2 ^ 32) && decide (tag.size + 4 + p.size ≤ s.schedule.bound)) = true := by
    rw [Bool.and_eq_true, decide_eq_true_eq, decide_eq_true_eq]
    omega
  unfold Verity.Flock.encodeProof
  rw [htag]
  dsimp only [bind, Option.bind]
  rw [guard, ite_eq_left hg]
  rfl

/-- The honest proof files fit frames of at least `frameSize` bytes, on every witness, tape and coins. -/
theorem framesFit_of_size (B : Built s t) (h : frameSize s t ≤ s.schedule.bound) (hb : s.schedule.bound < 2 ^ 32) :
    FramesFit s t := by
  intro w hw ρ ω r hr
  have hx : (honestExtras s t ω).size = s.spec.points * t.regions.size := by
    rw [FlockComplete.JsonRT.extraClaims_size (honestExtras_ok B ω)]
    simp [linkPoints, FlockComplete.JsonRT.ptsOf, Nat.mul_comm]
  have hle := FlockVBridge.Family.encodeProof_size_le _ _ (proof_shaped B w ρ ω r).2.2.2
  rw [← (session_files B w hw ρ ω).2 r hr, hx] at hle
  have hfile : (honestSession sha512 s t w ρ ω).files[r]! = (honestSession sha512 s t w ρ ω).proofs.getD r .empty := by
    rcases (show r = 0 ∨ r = 1 by omega) with rfl | rfl <;> simp [Session.files]
  rw [hfile] at hle
  exact frame_fits hr (by unfold frameSize at h; omega) hb

theorem levelBytes_eq (H : ℕ) (sl : Option ℕ) (l : _root_.Flock.Level) (w : ℕ) :
    levelBytes H sl l w = FlockVBridge.Family.levelSize H sl l w := by
  unfold levelBytes FlockVBridge.Family.levelSize FlockVBridge.Family.saltsSize
  cases sl <;> ring

theorem proofBytes_eq (sh : _root_.Flock.Shape) : proofBytes sh = FlockVBridge.Family.fileBound sh := by
  simp only [proofBytes, FlockVBridge.Family.fileBound, FlockVBridge.Family.schedPart, levelBytes_eq]
  ring

/-- The executable's frame length is the one the honest files need. -/
theorem frameBytes_eq (s : Setting) (t : _root_.Flock.Stmt) : frameBytes s.profile s.spec t = frameSize s t := by
  unfold frameBytes frameSize
  rw [proofBytes_eq]
  rfl

/-- A mode's fitted session is `settingWith`'s at its statement's frame length. -/
theorem settingWith_of_fitted (o : Verity.Flock.Argument.Ops) {p : Plain.Profile} {sample : Json} {s : Setting}
    (h : fittedWith o p sample = .ok s) :
    ∃ bound, settingWith o p sample bound = .ok s ∧ s.schedule.bound = bound ∧ bound < 2 ^ 32 ∧
      ∃ t, o.setup s.profile s.sample = .ok (s.spec, t) ∧ bound = o.frameBytes s.profile s.spec t := by
  unfold fittedWith at h
  obtain ⟨⟨spec, t⟩, hs, h⟩ := FlockSoundness.except_bind_ok h
  dsimp only at h
  split at h
  case isFalse => cases h
  rename_i hlt
  have hset := h
  obtain ⟨t', -, hs', hp, hsm, -, -, -, -, hbound⟩ := settingWith_ok o hset
  rw [hp, hsm, hs] at hs'
  obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Except.ok.inj hs')
  refine ⟨_, hset, hbound, hlt, t, by rw [hp, hsm]; exact hs, ?_⟩
  rw [hp]

/-- A fitted session is `Session.setting`'s at its statement's frame length. -/
theorem setting_of_fitted {p : Plain.Profile} {sample : Json} {s : Setting} (h : fitted p sample = .ok s) :
    ∃ bound, setting p sample bound = .ok s ∧ s.schedule.bound = bound ∧ bound < 2 ^ 32 ∧
      ∃ t, Plain.setup s.profile s.sample = .ok (s.spec, t) ∧ bound = frameSize s t := by
  obtain ⟨bound, h1, h2, h3, t, h4, h5⟩ := settingWith_of_fitted Plain.ops h
  exact ⟨bound, h1, h2, h3, t, h4, h5.trans (frameBytes_eq s t)⟩

/-- A fitted session's frames hold the honest proof files. -/
theorem framesFit_of_fitted {p : Plain.Profile} {sample : Json} (h : fitted p sample = .ok s) (B : Built s t) :
    FramesFit s t := by
  obtain ⟨bound, -, rfl, hlt, ht⟩ := setting_of_fitted h
  exact framesFit_of_size B (at_statement B.setup ht).ge hlt

/-- Completeness of Flock at Core's run, for a fitted session: a probability over the live coins, on every witness of
the statement and every tape. No assumption; `PlanAgrees` and `Served` are decidable. -/
theorem complete_of_fitted {p : Plain.Profile} {sample : Json} {s : Setting} (h : fitted p sample = .ok s)
    (hT : FlockTags s.profile.files.tags) (hc : s.profile.files.count ≤ 1) (hserved : Served s) :
    ∃ t, Plain.setup s.profile s.sample = .ok (s.spec, t) ∧
      (PlanAgrees t.m t.c.kLog (2 + s.spec.points * t.regions.size) →
        ∀ first : Message, first.length = 8 * 320 - 1 →
          RunComplete s (Traced t) (honestReply sha512 s t) first (2 * ((t.m - 13 : ℕ) : ℝ) / 2 ^ 128)) := by
  obtain ⟨bound, hset, -⟩ := setting_of_fitted h
  obtain ⟨t, hs, hB⟩ := built_of_setting hset hT hc hserved.written.sample.good
  exact ⟨t, hs, fun ha => at_statement hs (complete_of_setting hset hT hc hserved) ha (framesFit_of_fitted h (hB ha))⟩

/-- A map's tree is well formed where it is balanced and its keys ascend. -/
theorem wf_iff (m : Std.TreeMap.Raw String Json) :
    m.WF ↔ balancedTree m.inner.inner = true ∧ m.toList.Pairwise fun a b => compare a.1 b.1 = .lt := by
  obtain ⟨⟨t⟩⟩ := m
  have hb : balancedTree t = true ↔ t.Balanced := ⟨balanced_of t, fun h => by
    induction h with
    | leaf => rfl
    | inner _ _ hb hs hl hr => simpa [balancedTree, hl, hr, hs, Impl.BalancedAtRoot, Std.DTreeMap.Internal.delta] using hb⟩
  change _ ↔ _ ∧ (Impl.Const.toList t).Pairwise _
  rw [hb, Impl.Const.toList_eq_toListModel_map, List.pairwise_map]
  exact ⟨fun h => ⟨h.out.out.balanced, h.out.out.ordered⟩, fun ⟨hb, ho⟩ => ⟨⟨.wf hb ho⟩⟩⟩

/-- Whether a JSON value is of printable ASCII. -/
def asciiJ : Json → Bool
  | .null | .bool _ => true
  | .num ⟨_, e⟩ => e == 0
  | .str x => decide (Printable x)
  | .arr a => a.attach.all fun x => asciiJ x.1
  | .obj m => balancedTree m.inner.inner && decide (m.toList.Pairwise fun a b => compare a.1 b.1 = .lt) &&
      m.toArray.attach.all fun p => decide (Printable p.1.1) && asciiJ p.1.2
termination_by j => sizeOf j
decreasing_by
  · exact FlockDeploy.sizeOf_lt_of_mem_arr x.2
  · exact _root_.Flock.sizeOf_lt_of_mem_toArray p.2

theorem asciiJ_iff : ∀ j : Json, asciiJ j = true ↔ PrintableJson j := by
  refine FlockDeploy.json_ind (by simp [asciiJ, PrintableJson.null]) (by simp [asciiJ, PrintableJson.bool])
    (fun ⟨m, e⟩ => ?_) (fun x => ?_) (fun a ih => ?_) fun m ih => ?_
  · simp only [asciiJ, beq_iff_eq]
    exact ⟨fun h => h ▸ .num m, fun h => by cases h; rfl⟩
  · simp only [asciiJ, decide_eq_true_eq]
    exact ⟨.str, fun h => by cases h; assumption⟩
  · rw [asciiJ, Array.all_eq_true']
    exact ⟨fun h => .arr fun x hx => (ih x hx).1 (h ⟨x, hx⟩ (Array.mem_attach _ _)), fun h x _ => by
      cases h with | arr h => exact (ih _ x.2).2 (h _ x.2)⟩
  · rw [asciiJ, Bool.and_eq_true, Bool.and_eq_true, decide_eq_true_eq, ← wf_iff, Array.all_eq_true']
    have hget (hm : m.WF) (k : String) (v : Json) : m.get? k = some v ↔ (k, v) ∈ m.toList := by
      rw [Std.TreeMap.Raw.get?_eq_getElem?, Std.TreeMap.Raw.mem_toList_iff_getElem?_eq_some hm]
    have harr (p : String × Json) : p ∈ m.toArray ↔ p ∈ m.toList := by
      rw [← Array.mem_toList_iff, Std.TreeMap.Raw.toList_toArray]
    simp only [Bool.and_eq_true, decide_eq_true_eq]
    constructor
    · rintro ⟨hm, h⟩
      have h' (k v) (hv : m.get? k = some v) := h ⟨(k, v), (harr _).2 ((hget hm k v).1 hv)⟩ (Array.mem_attach _ _)
      exact .obj hm (fun k v hv => (h' k v hv).1) fun k v hv => (ih _ ((hget hm k v).1 hv)).1 (h' k v hv).2
    · intro h
      cases h with
      | obj hm hk h => exact ⟨hm, fun ⟨p, hp⟩ _ => have hv := (hget hm p.1 p.2).2 ((harr _).1 hp)
          ⟨hk _ _ hv, (ih _ ((harr _).1 hp)).2 (h _ _ hv)⟩⟩

instance instDecidablePrintableJson (j : Json) : Decidable (PrintableJson j) := decidable_of_iff _ (asciiJ_iff j)

instance instDecidableWritten (tags : _root_.Flock.Tags) (s : Setting) : Decidable (Written tags s) :=
  decidable_of_iff (_ ∧ _ ∧ _) ⟨fun ⟨a, b, c⟩ => ⟨a, b, c⟩, fun ⟨a, b, c⟩ => ⟨a, b, c⟩⟩

instance instDecidableServedAt (tags : _root_.Flock.Tags) (zk : Bool) (s : Setting) : Decidable (ServedAt tags zk s) :=
  decidable_of_iff (_ ∧ _ ∧ _ ∧ _ ∧ _) ⟨fun ⟨a, b, c, d, e⟩ => ⟨a, b, c, d, e⟩, fun ⟨a, b, c, d, e⟩ => ⟨a, b, c, d, e⟩⟩

end FlockArgument
