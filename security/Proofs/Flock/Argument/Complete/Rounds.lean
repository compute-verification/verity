import Proofs.Flock.Argument.Complete.Session

/-!
# The recorded rounds are the prover's

`rounds_recorded`: read as a record's reader reads a round, each repetition's rounds in the honest run's messages are the
rounds of the prover's transcript. A repetition's rounds are its sends, each with the coins of its answer
(`JsonRT.repP_rec`), and round `k` draws the plan's `k`-th count of coins (`rep_counts`): the counts of the prover's
closed forms (`Zc.tEnd`, `Lc.tEnd`, `Rs.tEnd`, `Lg.out`) are the table game's coins (`repCoins`), which `PlanAgrees` says
are the plan.
-/

set_option autoImplicit false

namespace FlockArgument

open Verity Verity.Flock Verity.Flock.Argument
open FlockDeploy (sha512)
open FlockComplete (Tape Trace flat packed coinOf)
open FlockComplete.JsonRT (Rec RoundIs Recs roundRec)
open FlockComplete.Replay
open _root_.Flock (F128 F256 Transcript Claim ZcOut)
open Rounds (Message)

/-! ## The coins each round draws -/

/-- How many coins each round of a transcript draws. -/
def counts (t : Transcript) : List ℕ := t.rounds.toList.map (·.n)

theorem counts_sq (t : Transcript) (kind : UInt8) (n : ℕ) (coin : ℕ → F128) :
    counts (afterSq t kind n coin) = counts t ++ [n] := by
  simp [counts, afterSq, FlockComplete.Replay.sent]

theorem counts_of (R : Array _root_.Flock.Round) (k k' : ℕ) (P P' : ByteArray) :
    counts ⟨R, k, P⟩ = counts ⟨R, k', P'⟩ := rfl

theorem counts_ap (f : ByteArray → ByteArray) (t : Transcript) : counts (Lg.ap f t) = counts t := rfl

theorem counts_zc_loop (m : ℕ) (cs : Zc.Challenges) (tr : Trace) (t : Transcript) :
    ∀ i, counts (Zc.loopT m cs tr t i) = counts t ++ List.replicate i 1
  | 0 => by simp [Zc.loopT]
  | i + 1 => by
    simp only [Zc.loopT]
    rw [counts_sq, counts_of _ _ (Zc.loopT m cs tr t i).k _ (Zc.loopT m cs tr t i).pending, counts_zc_loop m cs tr t i,
      List.append_assoc, List.replicate_succ']

/-- The zerocheck draws `zerocheckCoins`. -/
theorem counts_zc (m : ℕ) (digest cap : ByteArray) (cs : Zc.Challenges) (tr : Trace) (t : Transcript) :
    counts (Zc.tEnd m digest cap cs tr t) = counts t ++ zerocheckCoins m := by
  have h : counts (Zc.tEnd m digest cap cs tr t) = counts (Zc.loopT m cs tr (Zc.t₅ m digest cap cs tr t) (m - 6)) := rfl
  have h5 : counts (Zc.t₅ m digest cap cs tr t) = counts (Zc.t₃ m digest cap cs t) ++ [1] := counts_sq _ _ _ _
  have h2 : counts (Zc.t₂ digest cap cs t) = counts t ++ [6] := counts_sq _ _ _ _
  rw [h, counts_zc_loop, h5, show counts (Zc.t₃ m digest cap cs t) = _ from counts_sq _ _ _ _, h2]
  simp [zerocheckCoins]

theorem counts_lc_loop (c : _root_.Flock.CircuitFold) (m : ℕ) (tr : Trace) (zc : ZcOut) (full : Array F128)
    (cs : Lc.Challenges) (t : Transcript) :
    ∀ i, counts (Lc.loopT c m tr zc full cs t i) = counts t ++ [1, 1] ++ List.replicate i 1
  | 0 => by
    have h2 : counts (Lc.t₂ cs t) = counts t ++ [1] := counts_sq _ _ _ _
    simp only [Lc.loopT, List.replicate_zero, List.append_nil]
    rw [show counts (Lc.t₃ cs t) = _ from counts_sq _ _ _ _, h2]
    simp
  | i + 1 => by
    simp only [Lc.loopT]
    rw [counts_sq, counts_of _ _ (Lc.loopT c m tr zc full cs t i).k _ (Lc.loopT c m tr zc full cs t i).pending,
      counts_lc_loop c m tr zc full cs t i, List.append_assoc, List.replicate_succ']

/-- The lincheck draws `lincheckCoins`. -/
theorem counts_lc (c : _root_.Flock.CircuitFold) (m : ℕ) (tr : Trace) (zc : ZcOut) (full : Array F128)
    (cs : Lc.Challenges) (t : Transcript) :
    counts (Lc.tEnd c m tr zc full cs t) = counts t ++ lincheckCoins c.kLog := by
  have h4 : counts (Lc.t₄ c m tr zc full cs t) = counts (Lc.loopT c m tr zc full cs t (c.kLog - 6)) := rfl
  rw [show counts (Lc.tEnd c m tr zc full cs t) = _ from counts_sq _ _ _ _, h4, counts_lc_loop]
  simp [lincheckCoins]

theorem counts_rs_loop (tr : Trace) (claims : Array Claim) (cs : Rs.Challenges) (t : Transcript) :
    ∀ i, counts (Rs.loopT tr claims cs t i) = counts t ++ List.replicate i 7
  | 0 => by simp [Rs.loopT, Rs.t₁, counts]
  | i + 1 => by
    simp only [Rs.loopT]
    rw [counts_sq, show counts (Rs.absorbed tr claims (Rs.loopT tr claims cs t i) i) =
      counts (Rs.loopT tr claims cs t i) from rfl, counts_rs_loop tr claims cs t i, List.append_assoc,
      List.replicate_succ']

/-- The ring switch draws `openingCoins`. -/
theorem counts_rs (tr : Trace) (claims : Array Claim) (cs : Rs.Challenges) (t : Transcript) :
    counts (Rs.tEnd tr claims cs t) = counts t ++ openingCoins claims.size := by
  rw [show counts (Rs.tEnd tr claims cs t) = _ from counts_sq _ _ _ _, counts_rs_loop]
  simp [openingCoins]

section Lg

variable (p : _root_.Flock.LigeritoProof) (cf : ℕ → ℕ → F128) (sch : _root_.Flock.Schedule)

theorem counts_chals (acc : Array F256) (st : _root_.Flock.LState) (t : Transcript) :
    ∀ j, counts (Lg.chals p cf acc st t j).2.2 = counts t ++ List.replicate j 2
  | 0 => by simp [Lg.chals]
  | j + 1 => by
    simp only [Lg.chals, Lg.chal, counts_ap, counts_sq]
    rw [counts_chals acc st t j, List.append_assoc, List.replicate_succ']

/-- The coins of the level loop's step `j`: four challenges, two out-of-domain samples unless it is the last, and its
query. -/
def stepCounts (j : ℕ) : List ℕ :=
  let lv := sch.levels.getD (j + 1) default
  let d := sch.n - sch.k0 + 1 - 3 * j - 4 + 1
  [2, 2, 2, 2] ++ (if j + 1 < sch.levels.size - 1 then [d, 1, d, 1] else []) ++ [lv.q, Nat.log2 (lv.q - 1) + 1, 1]

/-- The coins of the executable's Ligerito on its schedule. -/
def lgCounts : List ℕ :=
  let lv := sch.levels.getD 0 default
  [sch.n, 1] ++ List.replicate sch.k0 2 ++
    [sch.n - sch.k0 + 1, 1, sch.n - sch.k0 + 1, 1, lv.q, Nat.log2 (lv.q - 1) + 1, 1] ++
    (List.range (sch.levels.size - 1)).flatMap (stepCounts sch)

theorem counts_pre (T : F128) (cap : Array ByteArray) (t : Transcript) :
    counts (Lg.pre p cf sch T cap t).2.2 = counts t ++ ([sch.n, 1] ++ List.replicate sch.k0 2 ++
      [sch.n - sch.k0 + 1, 1, sch.n - sch.k0 + 1, 1, (sch.levels.getD 0 default).q,
        Nat.log2 ((sch.levels.getD 0 default).q - 1) + 1, 1]) := by
  simp only [Lg.pre, Lg.lv0, Lg.close, Lg.query, Lg.ood, counts_ap, counts_sq, counts_chals, Lg.head, Lg.start]
  simp

theorem counts_stepN (j : ℕ) (x : Lg.Vars × _root_.Flock.LState × Transcript) (hj : j + 1 < sch.levels.size - 1)
    (hx : x.1.1 = sch.n - sch.k0 + 1 - 3 * j) :
    counts (Lg.stepN p cf sch j x).2.2 = counts x.2.2 ++ stepCounts sch j := by
  simp only [Lg.stepN, Lg.close, Lg.query, Lg.ood, counts_ap, counts_sq, counts_chals, stepCounts, hx]
  rw [ite_eq_left hj]
  simp [List.replicate_succ]

theorem counts_stepL (j : ℕ) (x : Lg.Vars × _root_.Flock.LState × Transcript) (hj : j + 1 = sch.levels.size - 1) :
    counts (Lg.stepL p cf sch x).2.2 = counts x.2.2 ++ stepCounts sch j := by
  simp only [Lg.stepL, Lg.closeLast, Lg.query, counts_ap, counts_sq, counts_chals, stepCounts]
  rw [ite_eq_right (by omega), hj]
  simp [List.replicate_succ]

theorem counts_loop (T : F128) (cap : Array ByteArray) (t : Transcript) (hL : 2 ≤ sch.levels.size)
    (hsd : sch.k0 + 3 * (sch.levels.size - 1) ≤ sch.n) : ∀ j, j ≤ sch.levels.size - 1 →
      counts (Lg.loop p cf sch (Lg.x₀ p cf sch T cap t) j).2.2 =
        counts (Lg.pre p cf sch T cap t).2.2 ++ (List.range j).flatMap (stepCounts sch)
  | 0, _ => by simp [Lg.loop, Lg.x₀]
  | j + 1, hj => by
    have ih := counts_loop T cap t hL hsd j (by omega)
    rw [List.range_succ, List.flatMap_append, List.flatMap_cons, List.flatMap_nil, List.append_nil, ← List.append_assoc,
      ← ih]
    by_cases hlt : j + 1 < sch.levels.size - 1
    · rw [Lg.loop_stepN p cf sch _ hlt]
      exact counts_stepN p cf sch j _ hlt (Lg.inv_loop p cf sch T cap t hL hsd j (by omega)).sd
    · rw [Lg.loop_stepL p cf sch _ hlt]
      exact counts_stepL p cf sch j _ (by omega)

theorem counts_lg (T : F128) (cap : Array ByteArray) (t : Transcript) (hL : 2 ≤ sch.levels.size)
    (hsd : sch.k0 + 3 * (sch.levels.size - 1) ≤ sch.n) :
    counts (Lg.out p cf sch T cap t).2.2 = counts t ++ lgCounts sch := by
  unfold Lg.out
  rw [counts_loop p cf sch T cap t hL hsd _ le_rfl, counts_pre, List.append_assoc]
  rfl

end Lg

/-- **The executable's Ligerito coins are the table game's**, at every size `fast100` schedules. -/
theorem lgCounts_eq {m : ℕ} {a : FlockSoundness.Accounting.Schedule} {b : _root_.Flock.Schedule}
    (ha : FlockSoundness.Accounting.fast100 m = some a) (hb : _root_.Flock.fast100 m = some b) :
    lgCounts b = ligeritoCoins a := by
  have key : ∀ m : Fin 40, ∀ a ∈ FlockSoundness.Accounting.fast100 m.val, ∀ b ∈ _root_.Flock.fast100 m.val,
      decide (lgCounts b = ligeritoCoins a) = true := by decide +kernel
  exact of_decide_eq_true (key ⟨m, fast100_lt hb⟩ a ha b hb)

variable {s : Setting} {t : _root_.Flock.Stmt} (B : Built s t) (w : Claims.Flock.Wit) (ρ : ByteArray × Tape) (ω : Live s)
include B

/-- **Round `k` of a repetition draws the plan's `k`-th count of coins.** -/
theorem rep_counts (r : ℕ) : (honestRounds s t w ρ ω r).toList.map (·.n) = s.schedule.plan := by
  obtain ⟨t', h, hr⟩ := honestRep_ok B w ρ ω r
  have hm : 14 ≤ (_root_.Flock.Setup.ofCircuit t).m := by have := B.size.1; show 14 ≤ t.m; omega
  obtain ⟨hn, hL, hsd, hq, -⟩ := fast100_ligerito B.levels
  obtain ⟨full, hfold⟩ := repP_fold (liveAnswers s ω) _ _ _ _ _ _ _ _ _ hm _ _ h
  obtain ⟨-, -, ht', -⟩ := repP_ligerito (liveAnswers s ω) _root_.Flock.Sha512.hash _ _ _ _ _ _ _ _ hm hn hL hq _ rfl _
    hfold h
  have hx : (honestExtras s t ω).size = s.spec.points * t.regions.size := by
    rw [FlockComplete.JsonRT.extraClaims_size (honestExtras_ok B ω)]
    simp [linkPoints, FlockComplete.JsonRT.ptsOf, Nat.mul_comm]
  obtain ⟨rounds, hrr, hplan⟩ := B.plan
  obtain ⟨sch, rounds', hs, hr', e⟩ := B.agrees
  obtain rfl := Option.some.inj (hrr.symm.trans hr')
  rw [← hr, show t'.rounds.toList.map (·.n) = counts t' from rfl, ht', counts_lg _ _ _ _ _ _ hL hsd, counts_rs, counts_lc,
    counts_zc, hplan, ← e, lgCounts_eq hs B.levels]
  simp only [repCoins, Array.size_append, _root_.Flock.abcClaims, List.size_toArray, List.length_cons, List.length_nil, hx]
  simp [counts, _root_.Flock.Transcript.init, _root_.Flock.Setup.ofCircuit, _root_.Flock.Stmt.circuitFold]

/-! ## The rounds in the messages -/

omit B in
/-- Round `k` of rounds that are sends is send `k`, with the coins of its answer. -/
theorem recs_get {resp : ℕ → Hash.Msg} : ∀ {i : ℕ} {rs : List _root_.Flock.Round} {bs : List Hash.Msg},
    Recs resp i rs bs → ∀ (k : ℕ) (hk : k < rs.length), ∃ b, bs[k]? = some b ∧ RoundIs resp (i + k) b rs[k]
  | _, _ :: _, b :: _, h, 0, _ => ⟨b, rfl, h.1⟩
  | i, _ :: rs, _ :: bs, h, k + 1, hk => by
    obtain ⟨b, hb, hr⟩ := recs_get h.2 k (by simpa using hk)
    exact ⟨b, by simpa using hb, by rw [show i + (k + 1) = i + 1 + k by omega]; exact hr⟩
  | _, [], [], _, _, hk => by simp at hk
  | _, [], _ :: _, h, _, _ => h.elim
  | _, _ :: _, [], h, _, _ => h.elim

/-- **Round `k` of repetition `r`** is the session's send `1 + (r |plan| + k)`, with the coins its answer holds. -/
theorem round_send {r : ℕ} (hr : r < 2) {k : ℕ} (hk : k < (honestRounds s t w ρ ω r).size) :
    ∃ b, (honestSession sha512 s t w ρ ω).2[1 + (r * s.schedule.plan.length + k)]? = some b ∧
      RoundIs (liveAnswers s ω) (1 + (r * s.schedule.plan.length + k)) b (honestRounds s t w ρ ω r)[k] := by
  have hstep : ∀ r, ∃ bs, (sendsBefore s t w ρ ω (r + 1)).toList = (sendsBefore s t w ρ ω r).toList ++ bs ∧
      Recs (liveAnswers s ω) (sendsBefore s t w ρ ω r).size (honestRounds s t w ρ ω r).toList bs := fun r => by
    obtain ⟨t', h, hrr⟩ := honestRep_ok B w ρ ω r
    obtain ⟨rs, bs, hrs, hl, hrec⟩ := Rec.go (FlockComplete.JsonRT.repP_rec (liveAnswers s ω) _root_.Flock.Sha512.hash
      _ _ _ _ _ _ _ _) h
    refine ⟨bs, hl, ?_⟩
    rw [← hrr, show t'.rounds.toList = rs by simpa [_root_.Flock.Transcript.init] using hrs]
    exact hrec
  obtain ⟨bs, hl, hrec⟩ := hstep r
  obtain ⟨b, hb, hround⟩ := recs_get hrec k (by simpa using hk)
  have hsize := sendsBefore_size B w ρ ω r
  have hat : (sendsBefore s t w ρ ω (r + 1))[1 + (r * s.schedule.plan.length + k)]? = some b := by
    rw [← Array.getElem?_toList, hl, List.getElem?_append_right (by rw [Array.length_toList, hsize]; omega),
      Array.length_toList, hsize, show 1 + (r * s.schedule.plan.length + k) - (1 + r * s.schedule.plan.length) = k by omega]
    exact hb
  refine ⟨b, ?_, by
    rw [show 1 + (r * s.schedule.plan.length + k) = (sendsBefore s t w ρ ω r).size + k by rw [hsize]; omega]
    simpa using hround⟩
  rw [(honest_reps B w ρ ω).1]
  rcases (show r = 0 ∨ r = 1 by omega) with rfl | rfl
  · obtain ⟨bs', hl', -⟩ := hstep 1
    have hlt := (Array.getElem?_eq_some_iff.1 hat).1
    rw [← Array.getElem?_toList, hl', List.getElem?_append_left (by simpa using hlt), Array.getElem?_toList]
    exact hat
  · exact hat

omit B in
/-- **The bytes of a run's round**: the session's send, then the coins its answer holds. -/
theorem runByte_round {first : Message} {n : ByteArray} {run : Session} {j : ℕ} (hj : j < (rounds s).length) :
    runByte s first ω n run (5 + 2 * j) =
        bytesOf (run.2[1 + j]?.map fun body => ofBytes (Claims.ofMsg body)) ∧
      runByte s first ω n run (6 + 2 * j) = bytesOf (RoundCoins.message (rounds s) ω.2 j) := by
  unfold runByte honestAt
  constructor
  · rw [ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega),
      show (5 + 2 * j - 5) / 2 = j by omega]
  · rw [ite_eq_right (by omega), ite_eq_left (by omega), ite_eq_right (by omega), ite_eq_right (by omega),
      ite_eq_right (by omega), ite_eq_right (by omega), coinAt_round]

omit B in
/-- **The recorded rounds are the prover's**, for any session's run: where the prover's rounds `R` of repetition `r` draw
the plan's counts and round `k` is the session's send `1 + (r |plan| + k)` with the coins its answer holds. -/
theorem recorded_of {first : Message} {n : ByteArray} {run : Session} {r : ℕ} (hr : r < 2)
    {R : Array _root_.Flock.Round} (hc : R.toList.map (·.n) = s.schedule.plan)
    (hsend : ∀ (k : ℕ) (hk : k < R.size), ∃ b, run.2[1 + (r * s.schedule.plan.length + k)]? = some b ∧
      RoundIs (liveAnswers s ω) (1 + (r * s.schedule.plan.length + k)) b R[k]) :
    (recordRounds s (runBytes s first ω n run) r).map
        (FlockComplete.JsonRT.roundRec s.spec _root_.Flock.Sha512.hash) =
      R.map (FlockComplete.JsonRT.roundRec s.spec _root_.Flock.Sha512.hash) := by
  have hsz : R.size = s.schedule.plan.length := by
    rw [← hc, List.length_map, Array.length_toList]
  apply Array.ext (by simp [recordRounds, hsz])
  intro k h1 h2
  have hk : k < R.size := by simpa using h2
  have hkp : k < s.schedule.plan.length := by omega
  obtain ⟨b, hb, c, hbytes, rfl, -, hcoins⟩ := hsend k hk
  have hn : s.schedule.plan[k] = (R[k]).n := by
    have : s.schedule.plan[k]? = some (R[k]).n := by
      rw [← hc, List.getElem?_map, Array.getElem?_toList, Array.getElem?_eq_getElem hk]
      rfl
    rw [List.getElem?_eq_getElem hkp] at this
    exact Option.some.inj this
  have hj : r * s.schedule.plan.length + k < (rounds s).length := by
    rw [rounds_length]
    rcases (show r = 0 ∨ r = 1 by omega) with rfl | rfl <;> omega
  obtain ⟨hmsg, hcoin⟩ := runByte_round ω (first := first) (n := n) (run := run) hj
  have hturn := turns_length (s := s)
  simp only [recordRounds, Array.getElem_map, Array.getElem_mapIdx, List.getElem_toArray, Schedule.place]
  rw [runBytes_getD (by omega), runBytes_getD (by omega), hmsg,
    show 5 + 2 * (r * s.schedule.plan.length + k) + 1 = 6 + 2 * (r * s.schedule.plan.length + k) by omega, hcoin, hb]
  simp only [Option.map_some, bytesOf_some (toBytes_ofBytes _), roundRec, hbytes, hcoins, hn, Option.getD_some]
  rw [show 1 + (r * s.schedule.plan.length + k) = r * s.schedule.plan.length + k + 1 by omega]
  rfl

/-- **The recorded rounds are the prover's**. -/
theorem rounds_recorded :
    ∀ w, Traced t w → ∀ (ρ : ByteArray × Tape) (first : Message), first.length = 8 * 320 - 1 → ∀ (ω : Live s), ∀ r < 2,
      (recordRounds s (honestBytes sha512 s t w ρ first ω) r).map
          (FlockComplete.JsonRT.roundRec s.spec _root_.Flock.Sha512.hash) =
        (honestRounds s t w ρ ω r).map (FlockComplete.JsonRT.roundRec s.spec _root_.Flock.Sha512.hash) :=
  fun w _ ρ _ _ ω r hr => recorded_of ω hr (rep_counts B w ρ ω r) fun _ hk => round_send B w ρ ω hr hk

end FlockArgument
