module

public import Proofs.Constructions.FlockTyped.Verify

/-! **The coin counts a run's frames ask for.** Each round a run consumes issues the coins of the squeeze that closes
its chunk of frames (`Emitted.count`), so the rounds' counts are the frames' squeeze sizes in order (`sizes`,
`emitted_sizes`). A rep's frames squeeze the three phases' counts and the opening's (`repFrames_sizes`). -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open FlockSoundness FlockSoundness.Refine FlockSoundness.Discharge.Exec Verity
open _root_.Flock (F128 Stmt Setup Round)

/-- The sizes of the squeezes that close rounds, in order. -/
def sizes : List Frame → List ℕ
  | [] => []
  | .sq _ n :: fs => if n ≠ 0 then n :: sizes fs else sizes fs
  | _ :: fs => sizes fs

/-- The size of the squeeze a chunk ends with. -/
def lastSize (c : List Frame) : ℕ :=
  match c.getLast? with
  | some (.sq _ n) => n
  | _ => 0

theorem sizes_append (a b : List Frame) : sizes (a ++ b) = sizes a ++ sizes b := by
  induction a with
  | nil => rfl
  | cons f a ih =>
    cases f <;> simp only [List.cons_append, sizes, ih]
    split <;> simp

theorem closes_sizes (f : Frame) (fs : List Frame) :
    sizes (f :: fs) = if closes f then lastSize [f] :: sizes fs else sizes fs := by
  cases f <;> simp [sizes, closes, lastSize, bne]

theorem lastSize_cons (f : Frame) (c : List Frame) (hc : c ≠ []) : lastSize (f :: c) = lastSize c := by
  obtain ⟨g, c', rfl⟩ := List.exists_cons_of_ne_nil hc
  unfold lastSize; rw [List.getLast?_cons_cons]

theorem chunks_ne_nil : ∀ (fs : List Frame), ∀ c ∈ (chunks fs).1, c ≠ []
  | [], c, hc => by simp [chunks] at hc
  | f :: fs, c, hc => by
    simp only [chunks] at hc
    split at hc
    · rcases List.mem_cons.1 hc with rfl | hc
      · simp
      · exact chunks_ne_nil fs c hc
    · split at hc
      · simp at hc
      · rename_i c₀ cs h
        rcases List.mem_cons.1 hc with rfl | hc
        · simp
        · exact chunks_ne_nil fs c (h ▸ List.mem_cons_of_mem _ hc)

/-- **The chunks close at the squeeze sizes**: chunk i ends with the i-th squeeze. -/
theorem chunks_sizes : ∀ fs : List Frame, (chunks fs).1.map lastSize = sizes fs
  | [] => rfl
  | f :: fs => by
    have ih := chunks_sizes fs
    rw [closes_sizes]
    simp only [chunks]
    split
    · simp [ih]
    · split
      · rename_i h; rw [← ih, h]
      · rename_i c cs h
        have hne := chunks_ne_nil fs c (by rw [h]; exact List.mem_cons_self ..)
        rw [← ih, h]
        simp [lastSize_cons f c hne]

/-- **A run's rounds issue its frames' squeeze sizes**: on a record whose rounds hold the coins they issued. -/
theorem emitted_sizes {t t' : _root_.Flock.Transcript} {fs : List Frame} (e : Emitted t t' fs) (wf : RoundsWF t.rounds)
    (fill : t.k + (chunks fs).1.length ≤ t.rounds.size) :
    (sizes fs).length = (chunks fs).1.length ∧
      ∀ i < (chunks fs).1.length, (t.rounds[t.k + i]!).coins.size = (sizes fs)[i]! := by
  have hs := chunks_sizes fs
  refine ⟨by rw [← hs, List.length_map], fun i hi => ?_⟩
  obtain ⟨c, kind, hc⟩ := e.count i hi
  rw [wf _ (by omega), ← hs, List.getElem!_eq_getElem?_getD, List.getElem?_map,
    List.getElem?_eq_getElem hi]
  simp only [Option.map_some, Option.getD_some]
  rw [← List.getD_eq_getElem _ [] hi, hc]
  simp [lastSize]

/-- **A rep's program, run on rounds that retain their bytes, emits the rep's frames**, at the ring switch's `T`:
`rep_rounds`' walk, at the program and with its phases named. -/
theorem repProg_emitted (st : Setup) (sch : _root_.Flock.Schedule) (p : _root_.Flock.Proof)
    (extras : Array _root_.Flock.Claim) (rounds : Array Round) (domain : ByteArray) (hm : 14 ≤ st.m) (hdim : DimSeam sch)
    (hlv : ∀ i < sch.levels.size, LevelSeam (sch.levels.getD i default)) (hret : AllRetained rounds)
    {t' : _root_.Flock.Transcript} (h : repProg st sch p extras (_root_.Flock.Transcript.init rounds domain) = .ok ((), t')) :
    ∃ (zc : _root_.Flock.ZcOut) (lc : _root_.Flock.LcOut) (T : F128) (sws : Array _root_.Flock.Switched)
      (t₁ t₂ t₃ : _root_.Flock.Transcript),
      _root_.Flock.bindAndZerocheck st.m st.digest (p.cap.foldl (· ++ ·) ByteArray.empty) p.zerocheck
        (_root_.Flock.Transcript.init rounds domain) = .ok (zc, t₁) ∧
      _root_.Flock.lincheck st.fold zc p.lincheck t₁ = .ok (lc, t₂) ∧
      _root_.Flock.ringSwitch st.m (_root_.Flock.abcClaims st.m st.kLog zc lc ++ extras) p.ringSwitches t₂ =
        .ok ((T, sws), t₃) ∧
      _root_.Flock.ligerito st.merkle sch T p.cap p.ligerito (_root_.Flock.basis sws) t₃ = .ok ((), t') ∧
      Emitted ⟨rounds, 0, ByteArray.empty⟩ t' (repFrames st sch domain (2 + extras.size) p T) := by
  unfold repProg at h
  obtain ⟨zc, t₁, h₁, h⟩ := bind_ok h
  obtain ⟨lc, t₂, h₂, h⟩ := bind_ok h
  obtain ⟨⟨T, sws⟩, t₃, h₃, h₄⟩ := bind_ok h
  refine ⟨zc, lc, T, sws, t₁, t₂, t₃, h₁, h₂, h₃, h₄, ?_⟩
  have e₀ : Emitted ⟨rounds, 0, ByteArray.empty⟩ (_root_.Flock.Transcript.init rounds domain) [.dom domain] :=
    emitted_absorb rfl rfl rfl (by rw [init_enc]; rfl)
  have r₀ : AllRetained (_root_.Flock.Transcript.init rounds domain).rounds := hret
  have e₁ := zerocheck_emitted st.m hm _ _ _ _ _ zc r₀ h₁
  have e₂ := lincheck_emitted _ _ _ _ _ lc (e₁.retained r₀) h₂
  have hsz : (_root_.Flock.abcClaims st.m st.kLog zc lc ++ extras).size = 2 + extras.size := by
    simp [_root_.Flock.abcClaims]
  have e₃ := ringSwitch_emitted _ _ _ (by rw [hsz]; omega) _ _ _ (e₂.retained (e₁.retained r₀)) h₃
  rw [hsz] at e₃
  have e₄ := ligerito_frames _ sch _ _ _ _ hdim hlv (e₃.retained (e₂.retained (e₁.retained r₀))) h₄
  have e := e₀.trans (e₁.trans (e₂.trans (e₃.trans e₄)))
  have hfr : [Frame.dom domain] ++ (zcFrames st.m st.digest (p.cap.foldl (· ++ ·) ByteArray.empty) p.zerocheck ++
      (lcFrames st.fold.kLog p.lincheck ++ (rsFrames (2 + extras.size) p.ringSwitches ++
        ligFrames sch T p.cap p.ligerito))) = repFrames st sch domain (2 + extras.size) p T := by
    simp [repFrames, List.append_assoc]
  rwa [hfr] at e

/-! ## The squeezes of a rep's frames -/

theorem sizes_flatMap {α : Type} (f : α → List Frame) : ∀ L : List α, sizes (L.flatMap f) = L.flatMap (sizes ∘ f)
  | [] => rfl
  | a :: L => by rw [List.flatMap_cons, sizes_append, sizes_flatMap f L]; rfl

theorem sizes_map_one (l : List F128) : sizes (l.map Frame.one) = [] := by
  induction l with
  | nil => rfl
  | cons a l ih => simpa [sizes] using ih

theorem sizes_chFr (p : _root_.Flock.LigeritoProof) : ∀ (msg k : ℕ), sizes (chFr p msg k) = List.replicate k 2
  | _, 0 => rfl
  | msg, k + 1 => by
    rw [chFr, List.cons_append, sizes, ite_eq_left (by decide), sizes_append, sizes_chFr p (msg + 1) k]
    simp [kFr, sizes, List.replicate_succ]

/-- The three phases' squeeze sizes: the zerocheck's six and m − 13 coins, z and its m − 6 rounds; the lincheck's α,
    β, its k_log − 6 rounds and its last; n ring switches of seven and the batch's n. -/
def phaseSizes (m kLog n : ℕ) : List ℕ :=
  [6, m - 13, 1] ++ List.replicate (m - 6) 1 ++ ([1, 1] ++ List.replicate (kLog - 6) 1 ++ [1]) ++
    (List.replicate n 7 ++ [n])

theorem flatMap_const (x : ℕ) (s : ℕ) : ∀ n, (List.range' s n).flatMap (fun _ => [x]) = List.replicate n x
  | 0 => rfl
  | n + 1 => by rw [List.range'_succ, List.flatMap_cons, flatMap_const x (s + 1) n]; rfl

theorem phases_sizes (m kLog n : ℕ) (digest cap : ByteArray) (zp : _root_.Flock.ZerocheckProof)
    (lp : _root_.Flock.LincheckProof) (rs : Array (Array F128)) (hm : 14 ≤ m) (hn : n ≠ 0) :
    sizes (zcFrames m digest cap zp ++ lcFrames kLog lp ++ rsFrames n rs) = phaseSizes m kLog n := by
  have h13 : m - 13 ≠ 0 := by omega
  simp [zcFrames, lcFrames, rsFrames, phaseSizes, sizes_append, sizes_flatMap, sizes, h13, hn, Function.comp_def, flatMap_const]

/-- A level's squeeze sizes: its queries and consistency coins and the batching coin. -/
def querySizes (lv : _root_.Flock.Level) : List ℕ := [lv.q, Nat.log2 (lv.q - 1) + 1, 1]

/-- The level loop's iteration i: four lane coins; below the last level, the next level's two samples, each of its
    columns and one more with a batching coin, and its queries; at the last, its queries. -/
def levelSizes (sch : _root_.Flock.Schedule) (i : ℕ) : List ℕ :=
  List.replicate 4 2 ++ if i + 1 < sch.levels.size - 1 then
    [(sch.levels.getD (i + 1) default).cols + 1, 1, (sch.levels.getD (i + 1) default).cols + 1, 1] ++
      querySizes (sch.levels.getD (i + 1) default)
  else querySizes (sch.levels.getD (sch.levels.size - 1) default)

/-- The opening's squeeze sizes: level 0's point and batching coin, its lanes, its two samples and queries, then the
    level loop's. -/
def ligSizes (sch : _root_.Flock.Schedule) : List ℕ :=
  [sch.n, 1] ++ List.replicate sch.k0 2 ++ [sch.n - sch.k0 + 1, 1, sch.n - sch.k0 + 1, 1] ++
    querySizes (sch.levels.getD 0 default) ++ (List.range' 0 (sch.levels.size - 1)).flatMap (levelSizes sch)

/-- After level zero, plain and masked openings request exactly the same challenges. -/
theorem levelFrames_sizes (sch : _root_.Flock.Schedule) (p : _root_.Flock.LigeritoProof)
    (hq : ∀ l < sch.levels.size, (sch.levels.getD l default).q ≠ 0) (two : 2 ≤ sch.levels.size) :
    (List.range' 0 (sch.levels.size - 1)).flatMap (sizes ∘ levelFr sch p) =
      (List.range' 0 (sch.levels.size - 1)).flatMap (levelSizes sch) := by
  have hL := hq (sch.levels.size - 1) (by omega)
  refine List.flatMap_congr fun i hi => ?_
  have hi : i < sch.levels.size - 1 := by simpa using hi
  have hq₁ := hq (i + 1) (by omega)
  simp only [Function.comp_apply, levelFr, levelSizes, queryFr, querySizes, introFr, kFr, capFr, sizes_append,
    sizes_chFr, List.cons_append, List.nil_append]
  have g₁ : i + 1 < sch.levels.size := by omega
  have g₂ : sch.levels.size - 1 < sch.levels.size := by omega
  have e₁ : sch.levels.getD (i + 1) default = sch.levels[i + 1] := by simp [Array.getD, g₁]
  have e₂ : sch.levels.getD (sch.levels.size - 1) default = sch.levels[sch.levels.size - 1] := by simp [Array.getD, g₂]
  rw [e₁] at hq₁
  rw [e₂] at hL
  split
  · simp [sizes, List.replicate_succ, hq₁]
  · simp [sizes, sizes_append, sizes_map_one, List.replicate_succ, hL]

theorem lig_sizes (sch : _root_.Flock.Schedule) (T : F128) (cap : Array ByteArray) (p : _root_.Flock.LigeritoProof)
    (hn : sch.n ≠ 0) (hq : ∀ l < sch.levels.size, (sch.levels.getD l default).q ≠ 0) (two : 2 ≤ sch.levels.size) :
    sizes (ligFrames sch T cap p) = ligSizes sch := by
  have h0 := hq 0 (by omega)
  simp only [ligFrames, ligSizes, introFr, queryFr, querySizes, kFr, capFr, sizes_append, sizes_flatMap,
    sizes_chFr, List.cons_append, List.nil_append, sizes, hn, h0, ne_eq, not_false_eq_true, ite_true, Nat.add_one_ne_zero,
    List.append_assoc, levelFrames_sizes sch p hq two]

theorem repFrames_sizes (st : Setup) (sch : _root_.Flock.Schedule) (domain : ByteArray) (n : ℕ) (p : _root_.Flock.Proof)
    (T : F128) (hm : 14 ≤ st.m) (hn : n ≠ 0) (hsn : sch.n ≠ 0)
    (hq : ∀ l < sch.levels.size, (sch.levels.getD l default).q ≠ 0) (two : 2 ≤ sch.levels.size) :
    sizes (repFrames st sch domain n p T) = phaseSizes st.m st.fold.kLog n ++ ligSizes sch := by
  have e : ∀ fs, sizes (Frame.dom domain :: fs) = sizes fs := fun _ => rfl
  rw [repFrames, e, sizes_append, phases_sizes _ _ _ _ _ _ _ _ hm hn, lig_sizes _ _ _ _ hsn hq two]

end Constructions.FlockTyped.Deployed
