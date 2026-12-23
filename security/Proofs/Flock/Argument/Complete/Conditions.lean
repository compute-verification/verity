import Proofs.Flock.Argument.Complete.Setting
import Batteries.Tactic.OpenPrivate

/-!
# The conditions on a setting are computations

Two premises of completeness at Core's run are the setting's own, and each is discharged at a concrete setting by
evaluation:

* `framesFit_of_size`: the honest proof files fit the frames (`FramesFit`) where `frameSize`, a number read off the
  setting and its statement, is at most the frame length. A file's length depends on the shape alone, but for its
  parameters, which take at most 41 bytes.
* `complete_of_fitted`: a session `Session.fitted` builds has frames of that length (`framesFit_of_fitted`), so its
  completeness takes no premise on them.
* `Decidable (Served s)`: every field is an equality of computed values or a check of finitely many characters, and the
  sample's is `asciiJ` (`asciiJ_iff`).
-/

set_option autoImplicit false

namespace FlockArgument

open Verity.Flock Verity.Flock.Argument
open FlockDeploy (sha512)
open FlockComplete (Tape)
open Lean (Json)
open Rounds (Message)
open Std.DTreeMap.Internal (Impl)
open private word header from evidence.Constructions.Flock.Frames

variable {s : Setting} {t : _root_.Flock.Stmt}

/-! ## The frames -/

/-- **The bytes a frame needs**: a tag byte, the table's name, the repetition and the two lengths in four bytes each, and
the proof file at the statement's shape. -/
def frameSize (s : Setting) (t : _root_.Flock.Stmt) : ℕ :=
  13 + s.profile.files.tags.table.toUTF8.size +
    FlockVBridge.Family.fileBound (FlockComplete.shapeOf (_root_.Flock.Setup.ofCircuit t) (levelsOf t)
      (s.spec.points * t.regions.size))

theorem word_size (x : ℕ) : (word x).size = 4 := by
  simp [word, ByteArray.size]

/-- **A proof file fits its frame** where the frame's tag, the table's name, four words and the file are at most the
schedule's length, itself under `2^32`. -/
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

/-- **The honest proof files fit frames of at least `frameSize` bytes**, on every witness, tape and coins. The frame
writes its lengths in four bytes, so its own is under `2^32`. -/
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

/-! ## A session whose frames are its circuit's -/

theorem levelBytes_eq (H : ℕ) (sl : Option ℕ) (l : _root_.Flock.Level) (w : ℕ) :
    levelBytes H sl l w = FlockVBridge.Family.levelSize H sl l w := by
  unfold levelBytes FlockVBridge.Family.levelSize FlockVBridge.Family.saltsSize
  cases sl <;> ring

theorem proofBytes_eq (sh : _root_.Flock.Shape) : proofBytes sh = FlockVBridge.Family.fileBound sh := by
  simp only [proofBytes, FlockVBridge.Family.fileBound, FlockVBridge.Family.schedPart, levelBytes_eq]
  ring

/-- **The executable's frame length is the one the honest files need.** -/
theorem frameBytes_eq (s : Setting) (t : _root_.Flock.Stmt) : frameBytes s.profile s.spec t = frameSize s t := by
  unfold frameBytes frameSize
  rw [proofBytes_eq]
  rfl

/-- What a setting `Session.setting` builds holds of its inputs. -/
theorem setting_inputs {p : Plain.Profile} {sample : Json} {bound : ℕ} {s : Setting}
    (h : setting p sample bound = .ok s) : s.profile = p ∧ s.sample = sample ∧ s.schedule.bound = bound := by
  unfold setting at h
  obtain ⟨⟨spec, t⟩, -, h⟩ := FlockSoundness.except_bind_ok h
  obtain ⟨hello, -, h⟩ := FlockSoundness.except_bind_ok h
  split at h
  · obtain rfl := Except.ok.inj h
    exact ⟨rfl, rfl, rfl⟩
  · cases h

/-- **A mode's fitted session is `settingWith`'s at its statement's frame length.** -/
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

/-- **A fitted session is `Session.setting`'s at its statement's frame length.** -/
theorem setting_of_fitted {p : Plain.Profile} {sample : Json} {s : Setting} (h : fitted p sample = .ok s) :
    ∃ bound, setting p sample bound = .ok s ∧ s.schedule.bound = bound ∧ bound < 2 ^ 32 ∧
      ∃ t, Plain.setup s.profile s.sample = .ok (s.spec, t) ∧ bound = frameSize s t := by
  obtain ⟨bound, h1, h2, h3, t, h4, h5⟩ := settingWith_of_fitted Plain.ops h
  exact ⟨bound, h1, h2, h3, t, h4, h5.trans (frameBytes_eq s t)⟩

/-- **A fitted session's frames hold the honest proof files.** -/
theorem framesFit_of_fitted {p : Plain.Profile} {sample : Json} (h : fitted p sample = .ok s) (B : Built s t) :
    FramesFit s t := by
  obtain ⟨bound, -, hb, hlt, t', hs, he⟩ := setting_of_fitted h
  obtain rfl : t' = t := (Prod.mk.inj (Except.ok.inj (hs.symm.trans B.setup))).2
  exact framesFit_of_size B (by rw [hb, he]) (by rw [hb]; exact hlt)

/-- **Completeness of the plain argument at Core's run, for a fitted session** (`complete_of_setting`): the executable
computes the frame length from the circuit, so nothing is asked of the frames. The other premises and who discharges
them are `complete_of_setting`'s. -/
theorem complete_of_fitted {p : Plain.Profile} {sample : Json} {s : Setting} (h : fitted p sample = .ok s)
    (hT : PlainTags s.profile.files.tags) (hc : s.profile.files.count ≤ 1) (hserved : Served s) :
    ∃ t, Plain.setup s.profile s.sample = .ok (s.spec, t) ∧
      (PlanAgrees t.m t.c.kLog (2 + s.spec.points * t.regions.size) →
        ∀ first : Message, first.length = 8 * 320 - 1 →
          RunComplete s (Traced t) (honestReply sha512 s t) first (2 * ((t.m - 13 : ℕ) : ℝ) / 2 ^ 128)) := by
  obtain ⟨bound, hset, -⟩ := setting_of_fitted h
  obtain ⟨t, hs, hB⟩ := built_of_setting hset hT hc hserved.sample.good
  obtain ⟨t', hs', hC⟩ := complete_of_setting hset hT hc hserved
  obtain rfl : t' = t := (Prod.mk.inj (Except.ok.inj (hs'.symm.trans hs))).2
  exact ⟨t', hs', fun ha => hC ha (framesFit_of_fitted h (hB ha))⟩

/-! ## The sample -/

/-- A tree's sizes are right and its sides balanced. -/
def balancedB : Impl String (fun _ => Json) → Bool
  | .leaf => true
  | .inner sz _ _ l r => balancedB l && balancedB r &&
      decide (l.size + r.size ≤ 1 ∨ (l.size ≤ Std.DTreeMap.Internal.delta * r.size ∧
        r.size ≤ Std.DTreeMap.Internal.delta * l.size)) && decide (sz = l.size + 1 + r.size)

theorem balancedB_iff (t : Impl String (fun _ => Json)) : balancedB t = true ↔ t.Balanced := by
  induction t with
  | leaf => exact ⟨fun _ => .leaf, fun _ => rfl⟩
  | inner sz k v l r ihl ihr =>
    simp only [balancedB, Bool.and_eq_true, decide_eq_true_eq, ihl, ihr]
    exact ⟨fun ⟨⟨⟨a, b⟩, c⟩, d⟩ => .inner a b c d, fun h => by cases h with | inner a b c d => exact ⟨⟨⟨a, b⟩, c⟩, d⟩⟩

/-- **A map's tree is well formed where it is balanced and its keys ascend.** -/
theorem wf_iff (t : Impl String (fun _ => Json)) :
    (⟨⟨t⟩⟩ : Std.TreeMap.Raw String Json compare).WF ↔
      balancedB t = true ∧ (Impl.Const.toList t).Pairwise fun a b => compare a.1 b.1 = .lt := by
  rw [balancedB_iff, Impl.Const.toList_eq_toListModel_map, List.pairwise_map]
  exact ⟨fun h => ⟨h.out.out.balanced, h.out.out.ordered⟩, fun ⟨hb, ho⟩ => ⟨⟨.wf hb ho⟩⟩⟩

mutual
/-- **Whether a JSON value is of printable ASCII** (`PrintableJson`). -/
def asciiJ : Json → Bool
  | .null => true
  | .bool _ => true
  | .num ⟨_, e⟩ => e == 0
  | .str x => decide (Printable x)
  | .arr ⟨a⟩ => asciiL a
  | .obj ⟨⟨t⟩⟩ => (balancedB t && decide ((Impl.Const.toList t).Pairwise fun a b => compare a.1 b.1 = .lt)) && asciiF t

/-- `asciiJ` elementwise. -/
def asciiL : List Json → Bool
  | [] => true
  | a :: as => asciiJ a && asciiL as

/-- An object's keys and values, each of printable ASCII. -/
def asciiF : Impl String (fun _ => Json) → Bool
  | .leaf => true
  | .inner _ k v l r => (decide (Printable k) && asciiJ v) && (asciiF l && asciiF r)
end

theorem asciiL_iff (l : List Json) : asciiL l = true ↔ ∀ x ∈ l, asciiJ x = true := by
  induction l with
  | nil => simp [asciiL]
  | cons a as ih => simp [asciiL, ih]

theorem asciiF_iff (t : Impl String (fun _ => Json)) :
    asciiF t = true ↔ ∀ p ∈ Impl.Const.toList t, Printable p.1 ∧ asciiJ p.2 = true := by
  rw [Impl.Const.toList_eq_toListModel_map]
  induction t with
  | leaf => simp [asciiF]
  | inner _ k v l r ihl ihr =>
    simp only [asciiF, Bool.and_eq_true, decide_eq_true_eq, ihl, ihr, Impl.toListModel_inner, List.map_append,
      List.map_cons, List.mem_append, List.mem_cons]
    constructor
    · rintro ⟨hv, hl, hr⟩ p (h | rfl | h)
      exacts [hl p h, hv, hr p h]
    · intro h
      exact ⟨h (k, v) (.inr (.inl rfl)), fun p hp => h p (.inl hp), fun p hp => h p (.inr (.inr hp))⟩

theorem asciiJ_sound : ∀ (n : ℕ) (j : Json), sizeOf j < n → asciiJ j = true → PrintableJson j
  | 0, _, hn, _ => absurd hn (Nat.not_lt_zero _)
  | n + 1, j, hn, h => by
    cases j with
    | null => exact .null
    | bool b => exact .bool b
    | num x =>
      obtain ⟨m, e⟩ := x
      obtain rfl : e = 0 := by simpa [asciiJ] using h
      exact .num m
    | str x => exact .str (by simpa [asciiJ] using h)
    | arr a =>
      obtain ⟨a⟩ := a
      refine .arr fun x hx => asciiJ_sound n x ?_ ((asciiL_iff a).1 (by simpa only [asciiJ] using h) x (by simpa using hx))
      have hlt := Array.sizeOf_lt_of_mem hx
      simp only [Json.arr.sizeOf_spec] at hn
      omega
    | obj m =>
      obtain ⟨⟨t⟩⟩ := m
      simp only [asciiJ, Bool.and_eq_true, decide_eq_true_eq] at h
      have hm := (wf_iff t).2 h.1
      have hf := (asciiF_iff t).1 h.2
      have hmem : ∀ k v, (⟨⟨t⟩⟩ : Std.TreeMap.Raw String Json compare).get? k = some v →
          (k, v) ∈ (⟨⟨t⟩⟩ : Std.TreeMap.Raw String Json compare).toList := fun k v hv => by
        rw [Std.TreeMap.Raw.get?_eq_getElem?] at hv
        exact (Std.TreeMap.Raw.mem_toList_iff_getElem?_eq_some hm).2 hv
      refine .obj hm (fun k v hv => (hf _ (hmem k v hv)).1) fun k v hv => asciiJ_sound n v ?_ (hf _ (hmem k v hv)).2
      have hlt := _root_.Flock.sizeOf_lt_of_mem_toArray (kvs := ⟨⟨t⟩⟩) (p := (k, v)) (by
        rw [← Array.mem_toList_iff, Std.TreeMap.Raw.toList_toArray]
        exact hmem k v hv)
      dsimp only at hlt
      omega

/-- **`asciiJ` decides `PrintableJson`.** -/
theorem asciiJ_iff (j : Json) : asciiJ j = true ↔ PrintableJson j := by
  refine ⟨asciiJ_sound _ j (Nat.lt_succ_self _), fun h => ?_⟩
  induction h with
  | null => rfl
  | bool b => rfl
  | num m => rfl
  | str h => simpa [asciiJ] using h
  | @arr a _ ih =>
    obtain ⟨a⟩ := a
    simp only [asciiJ]
    exact (asciiL_iff a).2 fun x hx => ih x (by simpa using hx)
  | @obj m hm hk _ ih =>
    obtain ⟨⟨t⟩⟩ := m
    simp only [asciiJ, Bool.and_eq_true, decide_eq_true_eq]
    refine ⟨(wf_iff t).1 hm, (asciiF_iff t).2 fun p hp => ?_⟩
    have hv : (⟨⟨t⟩⟩ : Std.TreeMap.Raw String Json compare).get? p.1 = some p.2 := by
      rw [Std.TreeMap.Raw.get?_eq_getElem?]
      exact (Std.TreeMap.Raw.mem_toList_iff_getElem?_eq_some hm).1 hp
    exact ⟨hk _ _ hv, ih _ _ hv⟩

instance (j : Json) : Decidable (PrintableJson j) := decidable_of_iff _ (asciiJ_iff j)

/-- **Whether `Plain.verify`'s own checks take a setting is decidable.** -/
instance (s : Setting) : Decidable (Served s) :=
  decidable_of_iff (_ ∧ _ ∧ _ ∧ _ ∧ _ ∧ _ ∧ _)
    ⟨fun ⟨a, b, c, d, e, f, g⟩ => ⟨a, b, c, d, e, f, g⟩, fun ⟨a, b, c, d, e, f, g⟩ => ⟨a, b, c, d, e, f, g⟩⟩

end FlockArgument
