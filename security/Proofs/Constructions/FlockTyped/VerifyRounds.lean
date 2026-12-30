import Proofs.Constructions.FlockTyped.Verify

/-! **The coin counts a run's frames ask for.** Each round a run consumes issues the coins of the squeeze that closes
its chunk of frames (`Emitted.count`), so the rounds' counts are the frames' squeeze sizes in order (`sizes`,
`emitted_sizes`). A rep's frames squeeze the three phases' counts and the opening's (`repFrames_sizes`), which are
`PhaseCoins` and `Converse.Answered` (`counted_of_sizes`). -/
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
    rw [chFr, List.cons_append, sizes, if_pos (by decide), sizes_append, sizes_chFr p (msg + 1) k]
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

theorem lig_sizes (sch : _root_.Flock.Schedule) (T : F128) (cap : Array ByteArray) (p : _root_.Flock.LigeritoProof)
    (hn : sch.n ≠ 0) (hq : ∀ l < sch.levels.size, (sch.levels.getD l default).q ≠ 0) (two : 2 ≤ sch.levels.size) :
    sizes (ligFrames sch T cap p) = ligSizes sch := by
  have h0 := hq 0 (by omega)
  have hL := hq (sch.levels.size - 1) (by omega)
  simp only [ligFrames, ligSizes, introFr, queryFr, querySizes, kFr, capFr, sizes_append, sizes_flatMap,
    sizes_chFr, List.cons_append, List.nil_append, sizes, hn, h0, ne_eq, not_false_eq_true, ite_true, Nat.add_one_ne_zero,
    List.append_assoc]
  congr 10
  refine List.flatMap_congr fun i hi => ?_
  have hi : i < sch.levels.size - 1 := by simpa using hi
  have hq₁ := hq (i + 1) (by omega)
  simp only [Function.comp_apply, levelFr, levelSizes, queryFr, querySizes, introFr, kFr, capFr, sizes_append,
    sizes_chFr, sizes_map_one, List.cons_append, List.nil_append, sizes, hL, hq₁, ne_eq, not_false_eq_true, ite_true,
    Nat.add_one_ne_zero]
  have g₁ : i + 1 < sch.levels.size := by omega
  have g₂ : sch.levels.size - 1 < sch.levels.size := by omega
  have e₁ : sch.levels.getD (i + 1) default = sch.levels[i + 1] := by simp [Array.getD, g₁]
  have e₂ : sch.levels.getD (sch.levels.size - 1) default = sch.levels[sch.levels.size - 1] := by simp [Array.getD, g₂]
  rw [e₁] at hq₁
  rw [e₂] at hL
  split
  · simp [sizes, List.replicate_succ, Array.getElem?_eq_getElem g₁, hq₁]
  · simp [sizes, sizes_append, sizes_map_one, List.replicate_succ, Array.getElem?_eq_getElem g₂, hL]

theorem repFrames_sizes (st : Setup) (sch : _root_.Flock.Schedule) (domain : ByteArray) (n : ℕ) (p : _root_.Flock.Proof)
    (T : F128) (hm : 14 ≤ st.m) (hn : n ≠ 0) (hsn : sch.n ≠ 0)
    (hq : ∀ l < sch.levels.size, (sch.levels.getD l default).q ≠ 0) (two : 2 ≤ sch.levels.size) :
    sizes (repFrames st sch domain n p T) = phaseSizes st.m st.fold.kLog n ++ ligSizes sch := by
  have e : ∀ fs, sizes (Frame.dom domain :: fs) = sizes fs := fun _ => rfl
  rw [repFrames, e, sizes_append, phases_sizes _ _ _ _ _ _ _ _ hm hn, lig_sizes _ _ _ _ hsn hq two]

/-! ## The counts the sizes give -/

/-- The coins from round k on have the sizes ns. -/
def Sized (C : Array (Array F128)) (k : ℕ) (ns : List ℕ) : Prop := ∀ i < ns.length, (C[k + i]!).size = ns[i]!

theorem Sized.left {C : Array (Array F128)} {k : ℕ} {a b : List ℕ} (h : Sized C k (a ++ b)) : Sized C k a :=
  fun i hi => by
    have := h i (by simp; omega)
    rwa [List.getElem!_eq_getElem?_getD, List.getElem?_append_left hi, ← List.getElem!_eq_getElem?_getD] at this

theorem Sized.right {C : Array (Array F128)} {k : ℕ} {a b : List ℕ} (h : Sized C k (a ++ b)) :
    Sized C (k + a.length) b := fun i hi => by
  have := h (a.length + i) (by simp; omega)
  rwa [List.getElem!_eq_getElem?_getD, List.getElem?_append_right (by omega), Nat.add_sub_cancel_left,
    ← List.getElem!_eq_getElem?_getD, ← Nat.add_assoc] at this

theorem Sized.at {C : Array (Array F128)} {k : ℕ} {ns : List ℕ} (h : Sized C k ns) {i : ℕ} (hi : i < ns.length)
    {v : ℕ} (hv : ns[i]! = v) : (C[k + i]!).size = v := (h i hi).trans hv

theorem Sized.rep {C : Array (Array F128)} {k n x : ℕ} (h : Sized C k (List.replicate n x)) {i : ℕ} (hi : i < n) :
    (C[k + i]!).size = x :=
  h.at (by simpa using hi) (by simp [List.getElem!_eq_getElem?_getD, hi])

theorem Sized.flatMap {C : Array (Array F128)} {f : ℕ → List ℕ} {w : ℕ} :
    ∀ {k N : ℕ}, (∀ i < N, (f i).length = w) → Sized C k ((List.range' 0 N).flatMap f) → ∀ i < N, Sized C (k + w * i) (f i)
  | _, 0, _, _, i, hi => absurd hi (Nat.not_lt_zero i)
  | k, N + 1, hw, h, i, hi => by
    rw [List.range'_concat, List.flatMap_append] at h
    by_cases hiN : i < N
    · exact Sized.flatMap (fun j hj => hw j (by omega)) h.left i hiN
    · have hi' : i = N := by omega
      subst hi'
      have := h.right
      simp only [List.flatMap_cons, List.flatMap_nil, List.append_nil, Nat.zero_add] at this
      have len : ((List.range' 0 i).flatMap f).length = w * i := by
        rw [List.length_flatMap]
        rw [List.map_congr_left (fun j hj => hw j (by simp at hj; omega))]
        simp [List.sum_replicate, Nat.mul_comm]
      rwa [len, Nat.one_mul] at this

/-- **The phases' sizes are their counts.** -/
theorem phaseCoins_of_sized {C : Array (Array F128)} {m kLog n : ℕ} (h : Sized C 0 (phaseSizes m kLog n)) :
    PhaseCoins m kLog n C 0 := by
  unfold phaseSizes at h
  have z := h.left.left
  have zr := h.left.left.right
  have l := h.left.right
  have r := h.right
  simp only [List.length_append, List.length_cons, List.length_nil, List.length_replicate] at zr l r
  refine ⟨z.at (i := 0) (by simp) rfl, z.at (i := 1) (by simp) rfl, z.at (i := 2) (by simp) rfl, fun i hi => ?_,
    ?_, ?_, fun j hj => ?_, ?_, fun i hi => ?_, ?_⟩
  · have := zr.rep hi; rwa [show 0 + (0 + 1 + 1 + 1) + i = 0 + 3 + i by omega] at this
  · have := l.left.left.at (i := 0) (by simp) rfl; rwa [show 0 + (0 + 1 + 1 + 1 + (m - 6)) + 0 = 0 + 3 + (m - 6) by omega] at this
  · have := l.left.left.at (i := 1) (by simp) rfl; rwa [show 0 + (0 + 1 + 1 + 1 + (m - 6)) + 1 = 0 + 3 + (m - 6) + 1 by omega] at this
  · have := l.left.right.rep hj; simp only [List.length_cons, List.length_nil] at this
    rwa [show 0 + (0 + 1 + 1 + 1 + (m - 6)) + (0 + 1 + 1) + j = 0 + 3 + (m - 6) + 2 + j by omega] at this
  · have := l.right.at (i := 0) (by simp) rfl
    simp only [List.length_append, List.length_cons, List.length_nil, List.length_replicate] at this
    rwa [show 0 + (0 + 1 + 1 + 1 + (m - 6)) + (0 + 1 + 1 + (kLog - 6)) + 0 = 0 + 3 + (m - 6) + 2 + (kLog - 6) by omega] at this
  · have := r.left.rep hi
    rwa [show 0 + (0 + 1 + 1 + 1 + (m - 6) + (0 + 1 + 1 + (kLog - 6) + (0 + 1))) + i =
      0 + 3 + (m - 6) + 3 + (kLog - 6) + i by omega] at this
  · have := r.right.at (i := 0) (by simp) rfl
    simp only [List.length_replicate] at this
    rwa [show 0 + (0 + 1 + 1 + 1 + (m - 6) + (0 + 1 + 1 + (kLog - 6) + (0 + 1))) + n + 0 =
      0 + 3 + (m - 6) + 3 + (kLog - 6) + n by omega] at this

theorem levelSizes_below {sch : _root_.Flock.Schedule} {i : ℕ} (hi : i + 1 < sch.levels.size - 1) :
    levelSizes sch i = List.replicate 4 2 ++ ([(sch.levels.getD (i + 1) default).cols + 1, 1,
      (sch.levels.getD (i + 1) default).cols + 1, 1] ++ querySizes (sch.levels.getD (i + 1) default)) := by
  rw [levelSizes, if_pos hi]

theorem levelSizes_last {sch : _root_.Flock.Schedule} {i : ℕ} (hi : ¬ i + 1 < sch.levels.size - 1) :
    levelSizes sch i = List.replicate 4 2 ++ querySizes (sch.levels.getD (sch.levels.size - 1) default) := by
  rw [levelSizes, if_neg hi]

theorem size_at {C : Array (Array F128)} {a b v : ℕ} (h : (C[a]!).size = v) (e : a = b) : (C[b]!).size = v :=
  e ▸ h

/-- **The opening's sizes are its counts**, at a schedule that matches the typed one. -/
theorem answered_of_sized {C : Array (Array F128)} {m k : ℕ} {sch : _root_.Flock.Schedule} (M : Matches m sch)
    (h : Sized C k (ligSizes sch)) : Converse.Answered m C k := by
  obtain ⟨hn, hk0, -, hL, hdim, three, lv⟩ := M
  obtain ⟨-, -, -, hc0, -⟩ := hdim
  unfold ligSizes at h
  have p01 := h.left.left.left.left
  have p1 := h.left.left.left.right
  have p2 := h.left.left.right
  have p3 := h.left.right
  have p4 := h.right
  simp only [List.length_append, List.length_cons, List.length_nil, List.length_replicate, querySizes] at p1 p2 p3 p4
  rw [show sch.levels.size - 1 = (sch.levels.size - 2) + 1 by omega, List.range'_concat, List.flatMap_append] at p4
  have below := Sized.flatMap (w := 11) (fun i hi => by rw [levelSizes_below (by omega)]; simp [querySizes]) p4.left
  have last := p4.right
  simp only [List.flatMap_cons, List.flatMap_nil, List.append_nil, Nat.zero_add, Nat.one_mul] at last
  rw [levelSizes_last (by omega), List.length_flatMap,
    List.map_congr_left (fun j hj => by rw [levelSizes_below (by simp at hj; omega)])] at last
  simp only [List.length_append, List.length_replicate, List.length_cons, List.length_nil, querySizes, List.map_const',
    List.length_range', List.sum_replicate, smul_eq_mul] at last
  have get : ∀ l < levelsAt m, sch.levels.getD l default = sch.levels.getD l default := fun _ _ => rfl
  clear get
  refine ⟨?_, p01.at (i := 1) (by simp) rfl, fun l hl i hi => ?_, fun l hl => ?_, fun l hl => ?_⟩
  · exact size_at (p01.at (i := 0) (by simp) hn) (by omega)
  · obtain ⟨-, -, -, -, -, -, -, -, hlanes, -⟩ := lv l hl
    by_cases l0 : l = 0
    · subst l0
      rw [hlanes, if_pos rfl, ← hk0] at hi
      exact size_at (p1.rep hi) (by simp [startAt] <;> omega)
    · rw [hlanes, if_neg l0] at hi
      by_cases lL : l + 1 < levelsAt m
      · exact size_at ((below (l - 1) (by omega)).left.rep hi) (by simp [startAt, l0, hk0] <;> omega)
      · exact size_at (last.left.rep hi) (by simp [startAt, l0, hk0] <;> omega)
  · obtain ⟨-, -, hc, -, -, -, -, -, hlanes, -⟩ := lv l (by omega)
    by_cases l0 : l = 0
    · subst l0
      rw [hlanes, if_pos rfl, ← hk0, ← hc, hc0]
      refine ⟨size_at (p2.at (i := 0) (by simp) rfl) ?_, size_at (p2.at (i := 1) (by simp) rfl) ?_,
        size_at (p2.at (i := 2) (by simp) rfl) ?_, size_at (p2.at (i := 3) (by simp) rfl) ?_⟩ <;>
        simp [startAt] <;> omega
    · rw [hlanes, if_neg l0, ← hc]
      have b := below (l - 1) (by omega)
      rw [levelSizes_below (by omega), show l - 1 + 1 = l by omega] at b
      have b₁ := b.right.left
      simp only [List.length_replicate] at b₁
      refine ⟨size_at (b₁.at (i := 0) (by simp) rfl) ?_, size_at (b₁.at (i := 1) (by simp) rfl) ?_,
        size_at (b₁.at (i := 2) (by simp) rfl) ?_, size_at (b₁.at (i := 3) (by simp) rfl) ?_⟩ <;>
        simp [startAt, l0, hk0] <;> omega
  · obtain ⟨-, hq, -, -, -, -, -, -, hlanes, -⟩ := lv l hl
    by_cases l0 : l = 0
    · subst l0
      rw [← hq]
      refine ⟨size_at (p3.at (i := 0) (by simp) rfl) ?_, size_at (p3.at (i := 1) (by simp) rfl) ?_,
        size_at (p3.at (i := 2) (by simp) rfl) ?_⟩ <;>
        simp [Converse.queryAt, startAt, hlanes, hk0, show 1 < levelsAt m by omega] <;> omega
    · by_cases lL : l + 1 < levelsAt m
      · have b := below (l - 1) (by omega)
        rw [levelSizes_below (by omega), show l - 1 + 1 = l by omega] at b
        have b₂ := b.right.right
        simp only [List.length_replicate, List.length_cons, List.length_nil, querySizes] at b₂
        rw [← hq]
        refine ⟨size_at (b₂.at (i := 0) (by simp) rfl) ?_, size_at (b₂.at (i := 1) (by simp) rfl) ?_,
          size_at (b₂.at (i := 2) (by simp) rfl) ?_⟩ <;>
          simp [Converse.queryAt, startAt, hlanes, l0, lL, hk0] <;> omega
      · have b₂ := last.right
        simp only [List.length_replicate] at b₂
        rw [show sch.levels.size - 1 = l by omega] at b₂
        rw [← hq]
        refine ⟨size_at (b₂.at (i := 0) (by simp) rfl) ?_, size_at (b₂.at (i := 1) (by simp) rfl) ?_,
          size_at (b₂.at (i := 2) (by simp) rfl) ?_⟩ <;>
          simp [Converse.queryAt, startAt, hlanes, l0, lL, hk0] <;> omega

theorem sized_of_emitted {rounds : Array Round} {t' : _root_.Flock.Transcript} {fs : List Frame}
    (e : Emitted ⟨rounds, 0, ByteArray.empty⟩ t' fs) (wf : RoundsWF rounds) (hk : t'.k = rounds.size) :
    Sized (rounds.map (·.coins)) 0 (sizes fs) := by
  have len : (chunks fs).1.length = rounds.size := by have := e.k; simp at this; omega
  obtain ⟨hl, hs⟩ := emitted_sizes e wf (by simp [len])
  intro i hi
  have hi' : i < rounds.size := by omega
  have := hs i (by omega)
  simp only [Nat.zero_add] at this ⊢
  rw [← this, getElem!_pos _ i (by simpa using hi'), getElem!_pos rounds i hi', Array.getElem_map]

section statement
variable (st : Stmt) (h : StmtWF st) (wf : RegionsWF st)

/-- **An accepted rep's rounds have the schedule's counts**: the rounds a run of the rep's program consumes, on a
    record whose rounds hold the coins they issued, all of them, have the phases' and the opening's counts. -/
theorem counted_of_emitted (sch : _root_.Flock.Schedule) (fast : _root_.Flock.fast100 st.m = some sch)
    (p : _root_.Flock.Proof) (domain : ByteArray) (T : F128) (rounds : Array Round) (wfr : RoundsWF rounds)
    {t' : _root_.Flock.Transcript}
    (e : Emitted ⟨rounds, 0, ByteArray.empty⟩ t' (repFrames (Setup.ofCircuit st) sch domain
      (constraintsOf st h wf).claims p T)) (hk : t'.k = rounds.size) :
    Counted st (constraintsOf st h wf) (rounds.map (·.coins)) := by
  have m : (constraintsOf st h wf).m = st.m := constraintsOf_m st h wf
  have low := exec_fast100_ge fast
  have high := fast100_le fast
  have M := matches_of st.m low high sch fast
  obtain ⟨hn, -, -, hL, -, three, lv⟩ := M
  have sz := sized_of_emitted e wfr hk
  have sm : (Setup.ofCircuit st).m = st.m := rfl
  have sk : (Setup.ofCircuit st).fold.kLog = st.c.kLog := rfl
  rw [repFrames_sizes _ _ _ _ _ _ (by rw [sm]; omega) (by unfold Constraints.claims; omega) (by omega)
    (fun l hl => by
      obtain ⟨-, hq, -, -, -, -, -, two, -⟩ := lv l (by omega)
      omega) (by omega), sm, sk] at sz
  refine ⟨phaseCoins_of_sized sz.left, ?_⟩
  have a := answered_of_sized (matches_of st.m low high sch fast) sz.right
  rw [m]
  convert a using 2
  have kl : (constraintsOf st h wf).kLog = st.c.kLog := rfl
  simp only [phaseSizes, openingStart, m, kl, List.length_append, List.length_cons, List.length_nil,
    List.length_replicate]
  omega

end statement

end Constructions.FlockTyped.Deployed
