import evidence.Constructions.Flock.Prover.RingSwitchGraph
import Proofs.Flock.Argument.Prover.ReduceCut

/-!
# The ring-switch phase is the deployed prover models'

`switchPhase` (`evidence/Constructions/Flock/Prover/RingSwitch.lean`) at `clear` is plain Flock's honest ring switch
(`FlockComplete.ringSwitchP`), at `behind lay h` masked Flock's rank check then the same ring switch (`rankCheckP`,
`ringSwitchP`), and at `cutSending lay mk sv` the simulator's (`ringSwitchCut`) and the ZK server's own copy
(`Flock.ZkServer.Finish.ringSwitchP`, whose rank check is its frame's). Each is run on a channel's answers. After the
reduce phase it is a masked repetition up to its opening: `piopPZk`, and `piopCut` on any trace.
-/

set_option autoImplicit false

namespace FlockArgument.Prover

open Flock Transcript
open Verity.Flock.Argument.Prover
open Verity.Flock.Argument.Verifier (Reducing maskedReducing absorbSlices transposed)

variable {C : Type} (ch : Channel C)

/-- The masked prover's rank test: the mask slot's `words` have full rank at the points. -/
@[reducible] def deployedTest (words : List Nat) : RankTest := some fun points =>
  FlockComplete.MaskRank.maskRankOk points words

/-- The simulator's sends: `cutOf`'s masked values, and the vectors `sv`. -/
@[reducible] def cutSending (lay : Zk.PadLayout) (mk : Nat → F128) (sv : Nat → Array F128) : Sends :=
  { cutOf lay mk with vector := fun k _ => sv k }

theorem rankCheckP_eq (st : Reducing) (prior : Array (List F128)) (words : List Nat) :
    (FlockComplete.rankCheckP st.m st.kLog prior words : PM C Unit) = (do
      let t ← get
      liftM (rankCheck (deployedTest words) prior (roundPoints st.m st.kLog t.rounds))) := by
  unfold FlockComplete.rankCheckP rankCheck
  refine bind_congr fun t => ?_
  change (if FlockComplete.MaskRank.maskRankOk (prior ++ roundPoints st.m st.kLog t.rounds) words = true
    then _ else _) = _
  dsimp only
  split <;> rfl

/-- The models' ring switch sends vectors it is given, as the program does where its sends make them so. -/
theorem ringSwitchCut_eq (send : Sends) (sv : Nat → Array F128) (tr : Table) (claims : Array Claim)
    (same : ∀ k, send.vector k (switchVec tr claims[k]!) = sv k) :
    FlockComplete.ringSwitchCut (asksOf ch) sv claims = Verity.Flock.Argument.Prover.ringSwitch ch send tr claims := by
  unfold FlockComplete.ringSwitchCut Verity.Flock.Argument.Prover.ringSwitch
  simp only [sampleVecP_eq, bind_assoc, pure_bind]
  refine bind_congr fun _ => ?_
  refine (forIn_follow_bind (fun s => (s.2.1,s.2.2,s.1)) _ (#[],#[],#[]) _
    (switchClaim ch send tr claims) _ fun k s _ => ?_).trans ?_
  · simp only [switchClaim, switchCoins, absorbSlices, same, map_eq_pure_bind, bind_assoc, pure_bind]
    rfl
  · rfl

/-- The honest ring switch is that text at the trace's own vectors, plain or masked. -/
theorem ringSwitchP_eq (send : Sends) (tr : FlockComplete.Trace) (claims : Array Claim)
    (own : ∀ k v, send.vector k v = v) :
    FlockComplete.ringSwitchP (asksOf ch) tr claims =
      Verity.Flock.Argument.Prover.ringSwitch ch send (tableOf tr) claims :=
  ringSwitchCut_eq ch send (fun k => FlockComplete.switchVec tr claims[k]!) (tableOf tr) claims fun k => own k _

/-- The server's copy is the simulator's text. -/
theorem ringSwitchFw_eq (lay : Zk.PadLayout) (mk : Nat → F128) (sv : Nat → Array F128) (tr : Table)
    (claims : Array Claim) :
    _root_.Flock.ZkServer.Finish.ringSwitchP (serverAsks ch) sv claims =
      Verity.Flock.Argument.Prover.ringSwitch ch (cutSending lay mk sv) tr claims :=
  ringSwitchCut_eq ch (cutSending lay mk sv) sv tr claims fun _ => rfl

theorem switchPhase_none (send : Sends) (st : Reducing) (prior : Array (List F128)) (tr : Table) (r : Reduced)
    (extras : Array Claim) :
    switchPhase ch send st none prior tr r extras =
      Verity.Flock.Argument.Prover.ringSwitch ch send tr (claimsOf st r extras) := rfl

/-- The deployed model's masked ring-switch phase, as `repPZk` runs it. -/
def maskedSwitch (st : Reducing) (prior : Array (List F128)) (words : List Nat) (tr : FlockComplete.Trace)
    (r : Reduced) (extras : Array Claim) : PM C (Array (Array F128) × F128 × Array Switched) := do
  FlockComplete.rankCheckP st.m st.kLog prior words
  FlockComplete.ringSwitchP (asksOf ch) tr (abcClaims st.m st.kLog r.zc r.lc ++ extras)

/-- The simulator's, as `piopCut` runs it. -/
def cutSwitch (st : Reducing) (prior : Array (List F128)) (words : List Nat) (sv : Nat → Array F128)
    (r : Reduced) (extras : Array Claim) : PM C (Array (Array F128) × F128 × Array Switched) := do
  FlockComplete.rankCheckP st.m st.kLog prior words
  FlockComplete.ringSwitchCut (asksOf ch) sv (abcClaims st.m st.kLog r.zc r.lc ++ extras)

theorem maskedSwitch_eq (st : Reducing) (lay : Zk.PadLayout) (h : Array F128) (prior : Array (List F128))
    (words : List Nat) (tr : FlockComplete.Trace) (r : Reduced) (extras : Array Claim) :
    maskedSwitch ch st prior words tr r extras =
      switchPhase ch (behind lay h) st (deployedTest words) prior (tableOf tr) r extras := by
  simp only [maskedSwitch, switchPhase, claimsOf, rankCheckP_eq, bind_assoc,
    ringSwitchP_eq ch (behind lay h) tr _ fun _ _ => rfl]

theorem cutSwitch_eq (st : Reducing) (lay : Zk.PadLayout) (mk : Nat → F128) (prior : Array (List F128))
    (words : List Nat) (sv : Nat → Array F128) (tr : Table) (r : Reduced) (extras : Array Claim) :
    cutSwitch ch st prior words sv r extras =
      switchPhase ch (cutSending lay mk sv) st (deployedTest words) prior tr r extras := by
  simp only [cutSwitch, switchPhase, claimsOf, rankCheckP_eq, bind_assoc,
    ringSwitchCut_eq ch (cutSending lay mk sv) sv tr _ fun _ => rfl]

section Graphs
variable (truth : Verity.Local.Val (Kind.type C) → Option Bool) (st : Reducing) (prior : Array (List F128))
  (r : Reduced) (extras : Array Claim) (s : Talk C) (x : SwitchWire → Verity.Local.Val (Kind.type C))
  (hp : x .prior = ⟨.points, prior⟩) (hr : x .reduced = ⟨.reduced, r⟩) (he : x .extras = ⟨.claims, extras⟩)
  (hs : x .talk = ⟨.talk, s⟩)
include hp hr he hs

/-- **Plain Flock's honest ring switch is the graph at `clear`**, with no rank test. -/
theorem plain_switchFlow (tr : FlockComplete.Trace) (ht : x .table = ⟨.table, tableOf tr⟩) :
    Verity.Local.Flow.eval truth (switchFlow ch clear st none extras.size) x =
      switchedOut <$> go (FlockComplete.ringSwitchP (asksOf ch) tr
        (abcClaims st.m st.kLog r.zc r.lc ++ extras)) s := by
  rw [switchFlow_eval ch clear truth st none prior (tableOf tr) r extras s x hp ht hr he hs, switchPhase_none,
    ringSwitchP_eq ch clear tr _ fun _ _ => rfl]
  rfl

/-- **Masked Flock's rank check and honest ring switch are the same graph at `behind lay h`.** -/
theorem masked_switchFlow (lay : Zk.PadLayout) (h : Array F128) (words : List Nat) (tr : FlockComplete.Trace)
    (ht : x .table = ⟨.table, tableOf tr⟩) :
    Verity.Local.Flow.eval truth (switchFlow ch (behind lay h) st (deployedTest words) extras.size) x =
      switchedOut <$> go (maskedSwitch ch st prior words tr r extras) s := by
  rw [switchFlow_eval ch _ truth st _ prior (tableOf tr) r extras s x hp ht hr he hs, maskedSwitch_eq ch st lay h]

/-- **The simulator's are the same graph at `cutSending lay mk sv`**, on any trace. -/
theorem cut_switchFlow (lay : Zk.PadLayout) (mk : Nat → F128) (sv : Nat → Array F128) (words : List Nat) (tr : Table)
    (ht : x .table = ⟨.table, tr⟩) :
    Verity.Local.Flow.eval truth (switchFlow ch (cutSending lay mk sv) st (deployedTest words) extras.size) x =
      switchedOut <$> go (cutSwitch ch st prior words sv r extras) s := by
  rw [switchFlow_eval ch _ truth st _ prior tr r extras s x hp ht hr he hs, cutSwitch_eq ch st lay mk _ _ _ tr]

/-- **The ZK server's ring switch is the same graph** with no rank test, which its frame makes. -/
theorem server_switchFlow (lay : Zk.PadLayout) (mk : Nat → F128) (sv : Nat → Array F128) (tr : Table)
    (ht : x .table = ⟨.table, tr⟩) :
    Verity.Local.Flow.eval truth (switchFlow ch (cutSending lay mk sv) st none extras.size) x =
      switchedOut <$> go (_root_.Flock.ZkServer.Finish.ringSwitchP (serverAsks ch) sv
        (abcClaims st.m st.kLog r.zc r.lc ++ extras)) s := by
  rw [switchFlow_eval ch _ truth st none prior tr r extras s x hp ht hr he hs, switchPhase_none,
    ringSwitchFw_eq ch lay mk sv tr]
  rfl

end Graphs

/-! ## With the reduce phase before it -/

/-- Where the vectors are given, a claim is read at its point alone. -/
theorem ringSwitch_points (lay : Zk.PadLayout) (mk : Nat → F128) (sv : Nat → Array F128) (tr : Table)
    (a b : Array Claim) (size : a.size = b.size) (same : ∀ k : Nat, a[k]!.x = b[k]!.x) :
    Verity.Flock.Argument.Prover.ringSwitch ch (cutSending lay mk sv) tr a =
      Verity.Flock.Argument.Prover.ringSwitch ch (cutSending lay mk sv) tr b := by
  have : switchClaim ch (cutSending lay mk sv) tr a = switchClaim ch (cutSending lay mk sv) tr b := by
    funext k now
    simp only [switchClaim, same]
  simp only [Verity.Flock.Argument.Prover.ringSwitch, size, this]

/-- **A masked repetition up to its opening** is the reduce phase then the ring-switch phase. -/
theorem piopPZk_eq (st : Setup) (lay : Zk.PadLayout) (h : Array F128) (tr : FlockComplete.Trace)
    (cap root : ByteArray) (extras : Array Claim) (prior : Array (List F128)) (words : List Nat) :
    FlockComplete.piopPZk (asksOf ch) st lay h tr cap root extras prior words = (do
      let r ← reduce ch (behind lay h) (maskedReducing st) (some root) cap (tableOf tr)
      let s ← switchPhase ch (behind lay h) (maskedReducing st) (deployedTest words) prior (tableOf tr) r extras
      return (r.zerocheck, r.lincheck, s)) := by
  simp only [← maskedSwitch_eq, ← maskedStage_eq, maskedStage, maskedSwitch, bind_assoc, pure_bind]
  rfl

/-- **The simulator's is the same program**, on any trace. -/
theorem piopCut_eq (st : Setup) (lay : Zk.PadLayout) (src : FlockComplete.RepSrc) (cap root : ByteArray)
    (extras : Array Claim) (prior : Array (List F128)) (words : List Nat) (tr : Table) :
    FlockComplete.piopCut (asksOf ch) st lay src cap root extras prior words = (do
      let send := cutSending lay src.masked src.sv
      let r ← reduce ch send (maskedReducing st) (some root) cap tr
      let s ← switchPhase ch send (maskedReducing st) (deployedTest words) prior tr r extras
      return (r.zerocheck, r.lincheck, s)) := by
  have points : ∀ (zc : ZcOut) (lc : LcOut) (k : Nat),
      (abcClaims st.m st.kLog (cutOut zc) { lc with w := 0 } ++ extras)[k]!.x =
        (abcClaims st.m st.kLog zc lc ++ extras)[k]!.x := by
    intro zc lc k
    rcases k with _ | _ | k <;>
      simp [abcClaims, cutOut, getElem!_def, Array.getElem?_append]
  unfold FlockComplete.piopCut
  rw [show FlockComplete.zerocheckCut (asksOf ch) st.m st.digest cap root lay src.masked = _ from
    zerocheckCut_eq ch (maskedReducing st) cap root lay src.masked tr]
  simp only [reduce, switchPhase, map_eq_pure_bind, bind_assoc, pure_bind]
  refine bind_congr fun z => ?_
  rw [show FlockComplete.lincheckCut (asksOf ch) st.fold st.m lay src.masked (cutOut z.2) = _ from
    lincheckCut_eq ch (maskedReducing st) lay src.masked tr (cutOut z.2)]
  simp only [map_eq_pure_bind, bind_assoc, pure_bind]
  refine bind_congr fun l => ?_
  rw [show (FlockComplete.rankCheckP st.m st.kLog prior words : PM C Unit) = _ from
    rankCheckP_eq (maskedReducing st) prior words]
  simp only [bind_assoc]
  refine bind_congr fun t => bind_congr fun _ => ?_
  rw [ringSwitchCut_eq ch (cutSending lay src.masked src.sv) src.sv tr _ fun _ => rfl,
    ringSwitch_points ch lay src.masked src.sv tr _ (claimsOf (maskedReducing st) ⟨z.1, l.1, z.2, l.2⟩ extras)
      (by simp [claimsOf, abcClaims]) (points z.2 l.2)]
  rfl

end FlockArgument.Prover
