import evidence.Constructions.Flock.Prover.ReduceGraph
import Proofs.Flock.Claims.Complete.Zk.Piop

/-!
# The reduce phase is the deployed prover model's

`reduce` (`evidence/Constructions/Flock/Prover/Reduce.lean`) at `clear` is plain Flock's honest zerocheck and lincheck
(`FlockComplete.zerocheckP`, `lincheckP`), and at `behind lay h` masked Flock's (`zerocheckPZk`, `lincheckPZk`), each run
on a channel's answers (`asksOf`).
-/

set_option autoImplicit false

namespace FlockArgument.Prover

open Flock Transcript
open Verity.Flock.Argument.Prover
open Verity.Flock.Argument.Verifier (Reducing)
open Verity.Local (steps forIn_follow)

variable {C : Type} (ch : Channel C)

/-- The deployed model's sends, answered by the channel. -/
def asksOf : FlockComplete.Asks (StateT C V) := ⟨fun _ _ => pure fun _ => 0, ch.round⟩

def tableOf (tr : FlockComplete.Trace) : Table := ⟨tr.z, tr.az, tr.bz⟩

theorem sampleP_eq : FlockComplete.sampleP (asksOf ch) = sample ch := rfl
theorem sampleVecP_eq (n : Nat) : FlockComplete.sampleVecP (asksOf ch) n = sampleVec ch n := rfl
theorem sumF_eq : FlockComplete.sumF = sumF := rfl
theorem skipHat_eq : FlockComplete.skipHat = skipHat := rfl
theorem foldLow_eq : FlockComplete.foldLow = foldLow := rfl

/-- A loop whose state is laid out from a fold's, then the rest. -/
theorem forIn_follow_bind {m : Type → Type} [Monad m] [LawfulMonad m] {σ ρ β : Type} (f : σ → ρ) (n : Nat) (s : σ)
    (body : Nat → ρ → m (ForInStep ρ)) (step : Nat → σ → m σ) (K : ρ → m β)
    (each : ∀ i s, i < n → body i (f s) = (fun s => ForInStep.yield (f s)) <$> step i s) :
    (forIn [0:n] (f s) body >>= K) = steps step n s >>= fun s => K (f s) := by
  rw [forIn_follow (fun _ => f) n s body step each, map_eq_pure_bind, bind_assoc]
  simp only [pure_bind]

theorem zerocheckP_eq (st : Reducing) (cap : ByteArray) (tr : FlockComplete.Trace) :
    FlockComplete.zerocheckP (asksOf ch) st.m st.digest cap tr = zerocheck ch clear st none cap (tableOf tr) := by
  unfold FlockComplete.zerocheckP zerocheck bindStatement outerPoint firstCoin finals
  simp only [sampleP_eq, sumF_eq, skipHat_eq, foldLow_eq, bind_assoc, pure_bind]
  refine bind_congr fun _ => bind_congr fun _ => bind_congr fun _ => bind_congr fun _ => bind_congr fun _ =>
    bind_congr fun x => bind_congr fun _ => bind_congr fun _ => bind_congr fun z => ?_
  refine (forIn_follow_bind (fun s => (s.1.1,s.1.2,s.2.2,s.2.1)) _ (zerocheckTables st (tableOf tr) z,#[],#[]) _
    (Sumcheck.round ch clear (zerocheckRounds st.m) (pinned ++ x)) _ fun i s _ => ?_).trans ?_
  · simp only [Sumcheck.round, Verity.Flock.Argument.Prover.challenge, zerocheckRounds, map_eq_pure_bind, bind_assoc,
      pure_bind]
  · rfl

theorem lincheckP_eq (st : Reducing) (tr : FlockComplete.Trace) (zc : ZcOut) :
    FlockComplete.lincheckP (asksOf ch) st.fold st.m tr zc = Verity.Flock.Argument.Prover.lincheck ch clear st (tableOf tr) zc := by
  unfold FlockComplete.lincheckP Verity.Flock.Argument.Prover.lincheck lincheckCoins lincheckTables lastCoin
  simp only [sampleP_eq, sumF_eq, bind_assoc, pure_bind]
  refine bind_congr fun _ => bind_congr fun alpha => bind_congr fun beta => ?_
  cases h : st.fold.fold alpha (skipWeights zc.z) (zc.rho.extract 0 (st.fold.kLog - 6)) with
  | error e => rfl
  | ok full =>
    refine (forIn_follow_bind (fun s => (s.1.1,s.1.2,s.2.2,s.2.1)) _ ((full.modify st.fold.pin (· + beta),
      (Array.range (2 ^ st.fold.kLog)).map fun col =>
        sumF (eqTable (zc.rho.extract (st.fold.kLog - 6) (st.m - 6))).size fun o =>
          if tr.z[col + 2 ^ st.fold.kLog * o]! then (eqTable (zc.rho.extract (st.fold.kLog - 6) (st.m - 6)))[o]! else 0),
      #[],#[]) _ (Sumcheck.round ch clear lincheckRounds zc.rRest) _ fun i s _ => ?_).trans ?_
    · simp only [Sumcheck.round, Verity.Flock.Argument.Prover.challenge, lincheckRounds, map_eq_pure_bind, bind_assoc,
        pure_bind]
    · rfl

theorem zerocheckPZk_eq (st : Reducing) (cap root : ByteArray) (lay : Zk.PadLayout) (h : Array F128)
    (tr : FlockComplete.Trace) :
    FlockComplete.zerocheckPZk (asksOf ch) st.m st.digest cap root lay h tr =
      zerocheck ch (behind lay h) st (some root) cap (tableOf tr) := by
  unfold FlockComplete.zerocheckPZk zerocheck bindStatement outerPoint firstCoin finals
  simp only [sampleP_eq, sumF_eq, skipHat_eq, foldLow_eq, bind_assoc, pure_bind]
  refine bind_congr fun _ => bind_congr fun _ => bind_congr fun _ => bind_congr fun _ => bind_congr fun _ =>
    bind_congr fun _ => bind_congr fun _ => bind_congr fun x => bind_congr fun _ => bind_congr fun _ =>
    bind_congr fun z => ?_
  refine (forIn_follow_bind (fun s => (s.1.1,s.1.2,s.2.2,s.2.1)) _ (zerocheckTables st (tableOf tr) z,#[],#[]) _
    (Sumcheck.round ch (behind lay h) (zerocheckRounds st.m) (pinned ++ x)) _ fun i s _ => ?_).trans ?_
  · simp only [Sumcheck.round, Verity.Flock.Argument.Prover.challenge, zerocheckRounds, map_eq_pure_bind, bind_assoc,
      pure_bind]
    rfl
  · rfl

theorem lincheckPZk_eq (st : Reducing) (lay : Zk.PadLayout) (h : Array F128) (tr : FlockComplete.Trace) (zc : ZcOut) :
    FlockComplete.lincheckPZk (asksOf ch) st.fold st.m lay h tr zc = Verity.Flock.Argument.Prover.lincheck ch (behind lay h) st (tableOf tr) zc := by
  unfold FlockComplete.lincheckPZk Verity.Flock.Argument.Prover.lincheck lincheckCoins lincheckTables lastCoin
  simp only [sampleP_eq, sumF_eq, bind_assoc, pure_bind]
  refine bind_congr fun _ => bind_congr fun alpha => bind_congr fun beta => ?_
  cases e : st.fold.fold alpha (skipWeights zc.z) (zc.rho.extract 0 (st.fold.kLog - 6)) with
  | error e => rfl
  | ok full =>
    refine (forIn_follow_bind (fun s => (s.1.1,s.1.2,s.2.2,s.2.1)) _ ((full.modify st.fold.pin (· + beta),
      (Array.range (2 ^ st.fold.kLog)).map fun col =>
        sumF (eqTable (zc.rho.extract (st.fold.kLog - 6) (st.m - 6))).size fun o =>
          if tr.z[col + 2 ^ st.fold.kLog * o]! then (eqTable (zc.rho.extract (st.fold.kLog - 6) (st.m - 6)))[o]! else 0),
      #[],#[]) _ (Sumcheck.round ch (behind lay h) lincheckRounds zc.rRest) _ fun i s _ => ?_).trans ?_
    · simp only [Sumcheck.round, Verity.Flock.Argument.Prover.challenge, lincheckRounds, map_eq_pure_bind, bind_assoc,
        pure_bind]
      rfl
    · rfl

/-- The deployed model's plain reduce phase, as `repP` runs it. -/
def plainStage (st : Reducing) (cap : ByteArray) (tr : FlockComplete.Trace) : PM C Reduced := do
  let (zp, zc) ← FlockComplete.zerocheckP (asksOf ch) st.m st.digest cap tr
  let (lp, lc) ← FlockComplete.lincheckP (asksOf ch) st.fold st.m tr zc
  return ⟨zp, lp, zc, lc⟩

/-- The deployed model's masked reduce phase, as `repPZk` runs it. -/
def maskedStage (st : Reducing) (cap root : ByteArray) (lay : Zk.PadLayout) (h : Array F128)
    (tr : FlockComplete.Trace) : PM C Reduced := do
  let (zp, zc) ← FlockComplete.zerocheckPZk (asksOf ch) st.m st.digest cap root lay h tr
  let (lp, lc) ← FlockComplete.lincheckPZk (asksOf ch) st.fold st.m lay h tr zc
  return ⟨zp, lp, zc, lc⟩

theorem plainStage_eq (st : Reducing) (cap : ByteArray) (tr : FlockComplete.Trace) :
    plainStage ch st cap tr = reduce ch clear st none cap (tableOf tr) := by
  simp only [plainStage, reduce, zerocheckP_eq, lincheckP_eq]

theorem maskedStage_eq (st : Reducing) (cap root : ByteArray) (lay : Zk.PadLayout) (h : Array F128)
    (tr : FlockComplete.Trace) :
    maskedStage ch st cap root lay h tr = reduce ch (behind lay h) st (some root) cap (tableOf tr) := by
  simp only [maskedStage, reduce, zerocheckPZk_eq, lincheckPZk_eq]

/-- **Plain Flock's honest reduce phase is the graph at `clear`.** -/
theorem plain_reduceFlow (truth : Verity.Local.Val (Kind.type C) → Option Bool) (st : Reducing) (cap : ByteArray)
    (tr : FlockComplete.Trace) (s : Talk C) (x : ReduceWire → Verity.Local.Val (Kind.type C))
    (hr : x .table = ⟨.table, tableOf tr⟩) (hs : x .talk = ⟨.talk, s⟩) :
    Verity.Local.Flow.eval truth (reduceFlow ch clear st none cap) x = settled <$> go (plainStage ch st cap tr) s := by
  rw [plainStage_eq, reduceFlow_eval ch clear truth st none cap (tableOf tr) s x hr hs]

/-- **Masked Flock's honest reduce phase is the same graph at `behind lay h`.** -/
theorem masked_reduceFlow (truth : Verity.Local.Val (Kind.type C) → Option Bool) (st : Reducing) (cap root : ByteArray)
    (lay : Zk.PadLayout) (h : Array F128) (tr : FlockComplete.Trace) (s : Talk C)
    (x : ReduceWire → Verity.Local.Val (Kind.type C)) (hr : x .table = ⟨.table, tableOf tr⟩) (hs : x .talk = ⟨.talk, s⟩) :
    Verity.Local.Flow.eval truth (reduceFlow ch (behind lay h) st (some root) cap) x =
      settled <$> go (maskedStage ch st cap root lay h tr) s := by
  rw [maskedStage_eq, reduceFlow_eval ch (behind lay h) truth st (some root) cap (tableOf tr) s x hr hs]

end FlockArgument.Prover
