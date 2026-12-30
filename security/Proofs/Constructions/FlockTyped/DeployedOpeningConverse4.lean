import Proofs.Constructions.FlockTyped.DeployedOpeningConverse3

/-! A level's deployed state beside the typed one: what the deployed run carries into a level and the typed state there
(`Pre`), kept by a level below the last (`pre_step`), and with the loop's split dimension, previous cap and levels, the
loop's invariant (`sim_of_pre`). -/
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed.Converse
open Constructions.FlockTyped Constructions.FlockTyped.Deployed
open _root_.Flock (F128 F256 LigeritoProof Round LState Poly OodCtx ConsCtx)

/-- **What the deployed run carries into level l** beside the typed state s there: the claim tracked, the proof's
cursors, and the samples and queries as the typed ones. -/
def Pre (m l : ℕ) (st : LState) (s : Carried F128 F128) : Prop :=
  Tracks s.claim st.s st.q ∧ st.msg = msgAt m l ∧ st.ood = 2 * l + 1 ∧ st.cbn = 3 * l + 1 ∧ st.qn = l ∧ st.cn = l ∧
    st.oods = (s.samples.map oodCtx).toArray ∧ st.conss = (s.cons.map consCtx).toArray

theorem msgAt_succ (m l : ℕ) : msgAt m (l + 1) = msgAt m l + (levelAt m l).lanes + 3 := by
  rcases l with _ | l
  · simp [msgAt, levelAt]
    omega
  · simp [msgAt, levelAt]
    omega

theorem levelArrays_append (L : List (List (Wide F128))) (x : List (Wide F128)) :
    levelArrays (L ++ [x]) = (levelArrays L).push (wides x) := by
  simp [levelArrays]

section step
variable (pack : Word → F128) (word : F128 → Word) (hpw : ∀ x, pack (word x) = x)

include hpw in
/-- **A level below the last keeps the deployed state beside the typed one**: on the values the deployed run read
(its lane rounds' messages and coins, the two samples, the queries' rows, coins and batch), the deployed state after
the level is the typed state after it. -/
theorem pre_step (m : ℕ) (p : LigeritoProof) (C : Array (Array F128)) (k l : ℕ) (s : Carried F128 F128)
    (sum : F256) (q0 : Poly) (htr : Tracks s.claim sum q0)
    (oods0 : Array OodCtx) (hoods0 : oods0 = (s.samples.map oodCtx).toArray)
    (conss0 : Array ConsCtx) (hconss0 : conss0 = (s.cons.map consCtx).toArray)
    (ms : List (Said F128)) (hms : ms = (foldAt m p l).rounds)
    (ws : List (Wide F128)) (hws : ws = lanesOf m (roundsOf C) k l)
    (y₁ y₂ : F128) (hy₁ : p.oodValues[2 * l + 1]! = y₁) (hy₂ : p.oodValues[2 * l + 2]! = y₂)
    (m₁ m₂ mq : F256 × F256) (hm₁ : p.messages[msgAt m l + (levelAt m l).lanes]! = m₁)
    (hm₂ : p.messages[msgAt m l + (levelAt m l).lanes + 1]! = m₂)
    (hmq : p.messages[msgAt m l + (levelAt m l).lanes + 2]! = mq)
    (z₁ z₂ : Array F128) (hz₁ : C[startAt m k l + (levelAt m l).lanes]! = z₁)
    (hz₂ : C[startAt m k l + (levelAt m l).lanes + 2]! = z₂)
    (β₁ β₂ bq : F128) (hβ₁ : (C[startAt m k l + (levelAt m l).lanes + 1]!).getD 0 0 = β₁)
    (hβ₂ : (C[startAt m k l + (levelAt m l).lanes + 3]!).getD 0 0 = β₂)
    (hbq : (C[startAt m k l + (levelAt m l).lanes + 4 + 2]!).getD 0 0 = bq)
    (rows : Array (Array F128)) (q : ℕ) (hrows : ((openingsOf m word p).getD l ⟨[], [], []⟩).rows =
      rows.toList.map (·.toList.map word)) (hrq : rows.size = q) (hrl : ∀ j < q, rows[j]!.size = 2 ^ ws.length)
    (alpha : Array F128) (halpha : C[startAt m k l + (levelAt m l).lanes + 4 + 1]! = alpha)
    (hqa : q ≤ 2 ^ alpha.size) (fold : Array F256) (hfold : fold = (ws.map wide).toArray)
    (pos : Array ℕ) (hpos : pos.toList = positions (fun x : F128 => x.lo.toNat) (levelAt m l)
      (coinsAt (roundsOf C) (startAt m k l + (levelAt m l).lanes + 4)).toList)
    (cols : ℕ) (hcols : cols = (levelAt m l).cols)
    (st' : LState)
    (hs : st'.s = (laneFold ms ws (sum, q0)).1 + (F256.ofF y₁).smul β₁ + (F256.ofF y₂).smul β₂ +
      (FlockSoundness.Refine.consE rows q alpha fold).smul bq)
    (hq : st'.q = (((laneFold ms ws (sum, q0)).2.addScaled (Poly.ofMsg m₁ (F256.ofF y₁)) β₁).addScaled
      (Poly.ofMsg m₂ (F256.ofF y₂)) β₂).addScaled (Poly.ofMsg mq (FlockSoundness.Refine.consE rows q alpha fold)) bq)
    (hmsg : st'.msg = msgAt m (l + 1)) (hood : st'.ood = 2 * (l + 1) + 1) (hcbn : st'.cbn = 3 * (l + 1) + 1)
    (hqn : st'.qn = l + 1) (hcn : st'.cn = l + 1)
    (hoods : st'.oods = (oods0.push ⟨z₁, β₁, some l⟩).push ⟨z₂, β₂, some l⟩)
    (hconss : st'.conss = conss0.push ⟨cols, pos, alpha, bq, l⟩) :
    Pre m (l + 1) st' (levelT pack word m p (roundsOf C) k s l).1 := by
  have hl : ms.length = ws.length := by
    rw [hms, hws, lanesOf_length]
    simp [foldAt]
  have hE : FlockSoundness.Refine.consE rows q alpha fold =
      wide (enforced pack ws alpha.toList ((openingsOf m word p).getD l ⟨[], [], []⟩).rows) := by
    rw [hrows, hfold, ← wide_lift, ← enforced_level pack hpw ws alpha.toList rows q hrq hrl (by simpa using hqa)]
    simp
  have t := level_tracks htr ms ws hl y₁ y₂ (unsaid m₁) (unsaid m₂) β₁ β₂
    (enforced pack ws alpha.toList ((openingsOf m word p).getD l ⟨[], [], []⟩).rows) (unsaid mq) bq
  simp only [said_unsaid, ← hE] at t
  rw [levelT_eq]
  subst hms hws hy₁ hy₂ hm₁ hm₂ hmq hz₁ hz₂ hβ₁ hβ₂ hbq halpha hfold hcols hoods0 hconss0
  refine ⟨?_, hmsg, hood, hcbn, hqn, hcn, ?_, ?_⟩
  · rw [hs, hq]
    simpa [oneAt, coinsAt_roundsOf] using t
  · rw [hoods]
    simp [oodCtx, coinsAt_roundsOf, oneAt]
  · rw [hconss]
    simp only [List.map_append, List.map_cons, List.map_nil]
    have hp : pos = (positions (fun x : F128 => x.lo.toNat) (levelAt m l)
        (coinsAt (roundsOf C) (startAt m k l + (levelAt m l).lanes + 4)).toList).toArray := by
      rw [← hpos]
    simp [consCtx, coinsAt_roundsOf, oneAt, hp]

include hpw in
/-- **The last level ends the deployed state at the typed one**: on the values the deployed run read (its lane rounds'
messages and coins, the queries' rows, coins and batch), its sum is the typed claim and its samples and queries the
typed ones. -/
theorem last_step (m : ℕ) (cap : Array ByteArray) (p : LigeritoProof) (C : Array (Array F128)) (k : ℕ) (T : F128)
    (sum : F256) (q0 : Poly)
    (htr : Tracks (typedAt pack word m cap p (roundsOf C) k T (levelsAt m - 1)).1.claim sum q0)
    (oods0 : Array OodCtx)
    (hoods0 : oods0 = ((typedAt pack word m cap p (roundsOf C) k T (levelsAt m - 1)).1.samples.map oodCtx).toArray)
    (conss0 : Array ConsCtx)
    (hconss0 : conss0 = ((typedAt pack word m cap p (roundsOf C) k T (levelsAt m - 1)).1.cons.map consCtx).toArray)
    (ms : List (Said F128)) (hms : ms = msgsFrom p (msgAt m (levelsAt m - 1)) 4)
    (ws : List (Wide F128)) (hws : ws = widesFrom (roundsOf C) (startAt m k (levelsAt m - 1)) 4)
    (bq : F128) (hbq : (C[startAt m k (levelsAt m - 1) + 4 + 2]!).getD 0 0 = bq)
    (rows : Array (Array F128)) (q : ℕ)
    (hrows : ((openingsOf m word p).getD (levelsAt m - 1) ⟨[], [], []⟩).rows = rows.toList.map (·.toList.map word))
    (hrq : rows.size = q) (hrl : ∀ j < q, rows[j]!.size = 2 ^ ws.length)
    (alpha : Array F128) (halpha : C[startAt m k (levelsAt m - 1) + 4 + 1]! = alpha) (hqa : q ≤ 2 ^ alpha.size)
    (fold : Array F256) (hfold : fold = (ws.map wide).toArray)
    (pos : Array ℕ) (hpos : pos.toList = positions (fun x : F128 => x.lo.toNat) (levelAt m (levelsAt m - 1))
      (coinsAt (roundsOf C) (startAt m k (levelsAt m - 1) + 4)).toList)
    (cols : ℕ) (hcols : cols = (levelAt m (levelsAt m - 1)).cols) (st' : LState)
    (hs : st'.s = (laneFold ms ws (sum, q0)).1 + (FlockSoundness.Refine.consE rows q alpha fold).smul bq)
    (hoods : st'.oods = oods0) (hconss : st'.conss = conss0.push ⟨cols, pos, alpha, bq, levelsAt m - 1⟩) :
    st'.s = wide (lastT pack word m cap p (roundsOf C) k T).1.claim.1 ∧
      st'.oods = ((lastT pack word m cap p (roundsOf C) k T).1.samples.map oodCtx).toArray ∧
      st'.conss = ((lastT pack word m cap p (roundsOf C) k T).1.cons.map consCtx).toArray := by
  have hl : ms.length = ws.length := by rw [hms, hws]; simp [msgsFrom, widesFrom]
  have hE : FlockSoundness.Refine.consE rows q alpha fold =
      wide (enforced pack ws alpha.toList ((openingsOf m word p).getD (levelsAt m - 1) ⟨[], [], []⟩).rows) := by
    rw [hrows, hfold, ← wide_lift, ← enforced_level pack hpw ws alpha.toList rows q hrq hrl (by simpa using hqa)]
    simp
  have t := lanes_tracks ms ws _ sum q0 hl htr
  subst hms hws hbq halpha hfold hcols hoods0 hconss0
  refine ⟨?_, hoods, ?_⟩
  · rw [hs, hE]
    unfold laneFold
    rw [t.1]
    simp only [lastT, query, wide_add, wide_smul, wide_lift, queryCoinsAt, oneAt, coinsAt_roundsOf]
  · rw [hconss]
    have hp : pos = (positions (fun x : F128 => x.lo.toNat) (levelAt m (levelsAt m - 1))
        (coinsAt (roundsOf C) (startAt m k (levelsAt m - 1) + 4)).toList).toArray := by
      rw [← hpos]
    simp [lastT, query, consCtx, queryCoinsAt, coinsAt_roundsOf, oneAt, hp]

end step

/-- Level 0's start, at the values the deployed run read. -/
theorem start_tracks (p : LigeritoProof) (C : Array (Array F128)) (k : ℕ) (T y : F128) (m₀ : F256 × F256) (hy : p.oodValues[0]! = y)
    (hm : p.messages[0]! = m₀) :
    Tracks (startT p (roundsOf C) k T).claim (F256.ofF T + (F256.ofF y).smul ((C[k + 1]!).getD 0 0))
      (Poly.ofMsg m₀ (F256.ofF T + (F256.ofF y).smul ((C[k + 1]!).getD 0 0))) := by
  have := begin_tracks T y (unsaid m₀) (coinsAt (roundsOf C) k).toList (oneAt (roundsOf C) (k + 1))
  rw [said_unsaid] at this
  unfold startT
  rw [hy, hm]
  simpa [oneAt, coinsAt_roundsOf] using this

theorem start_oods (p : LigeritoProof) (C : Array (Array F128)) (k : ℕ) (T : F128) :
    (#[] : Array OodCtx).push ⟨C[k]!, (C[k + 1]!).getD 0 0, none⟩ =
      ((startT p (roundsOf C) k T).samples.map oodCtx).toArray := by
  simp [startT, begin, oodCtx, oneAt, coinsAt_roundsOf]

theorem pre_of_sim {m : ℕ} {p : LigeritoProof} {rs : Array Round} {k l : ℕ}
    {v : ℕ × Array ByteArray × Array (Array F256) × ℕ} {st : LState} {t : _root_.Flock.Transcript}
    {s : Carried F128 F128} (h : Sim m p rs k l v st t s) : Pre m l st s :=
  ⟨h.tracks, h.msg, h.ood, h.cbn, h.qn, h.cn, h.samples, h.cons⟩

theorem sim_of_pre {m : ℕ} {p : LigeritoProof} {rs : Array Round} {k l kk : ℕ}
    {v : ℕ × Array ByteArray × Array (Array F256) × ℕ} {st : LState} {s : Carried F128 F128} (h : Pre m l st s)
    (hk : kk = startAt m k l) (split : v.1 = (levelAt m l).cols + 4) (prev : v.2.1 = p.recursiveCaps[l - 1]!)
    (levels : v.2.2.1 = levelArrays s.levels) (lsize : v.2.2.1.size = l - 1) (lanes : ∀ x ∈ v.2.2.1.toList, x.size = 4) :
    Sim m p rs k l v st ⟨rs, kk, ByteArray.empty⟩ s :=
  ⟨rfl, hk, h.1, h.2.1, h.2.2.1, h.2.2.2.1, h.2.2.2.2.1, h.2.2.2.2.2.1, h.2.2.2.2.2.2.1, h.2.2.2.2.2.2.2, split,
    prev, levels, lsize, lanes⟩

end Constructions.FlockTyped.Deployed.Converse
