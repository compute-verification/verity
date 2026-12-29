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

theorem lift_ok {α β : Type} (a : α) (k : α → PM C β) : (liftM (Except.ok a : V α) : PM C α) >>= k = k a := rfl

theorem lift_bind {α β : Type} (x : V α) (k : α → β) :
    (liftM (x >>= fun a => pure (k a)) : PM C β) = liftM x >>= fun a => pure (k a) := by
  cases x <;> rfl

/-- The program's rounds, then its end, are a text's loop, whose state is `f` of theirs, then the text's end. -/
theorem steps_as {T ρ β : Type} (f : Rounds T → ρ) {n : Nat} {s : Rounds T} {body : Nat → ρ → PM C (ForInStep ρ)}
    {step : Nat → Rounds T → PM C (Rounds T)} {K : ρ → PM C β} {K' : Rounds T → PM C β}
    (each : ∀ i s, body i (f s) = (fun s => ForInStep.yield (f s)) <$> step i s) (last : ∀ s, K (f s) = K' s) :
    steps step n s >>= K' = forIn [0:n] (f s) body >>= K := by
  rw [forIn_follow_bind f n s body step K fun i s _ => each i s]
  exact bind_congr fun s => (last s).symm

/-- **One proof for every deployed text of the reduce phase.** Step by step it is `zerocheck` or `lincheck` as `Sends`
sends it, its loop's state `f` of the program's rounds. -/
macro "reads_as " f:term : tactic => `(tactic| (
  simp only [zerocheck, Verity.Flock.Argument.Prover.lincheck, bindStatement, outerPoint, firstCoin, finals, lincheckCoins,
    lincheckTables, lastCoin, sampleP_eq, sumF_eq, skipHat_eq, foldLow_eq, lift_bind, map_eq_pure_bind,
    bind_assoc, pure_bind]
  repeat refine bind_congr fun _ => ?_
  -- a refused fold of the circuit ends both; past it, the loop
  try (split <;> rename_i fold <;> rw [fold]; rotate_left; rfl; rw [lift_ok])
  symm
  refine steps_as (T := Array F128 × Array F128) $f (fun i s => ?_) fun s => ?_
  · simp only [Sumcheck.round, Verity.Flock.Argument.Prover.challenge, zerocheckRounds, lincheckRounds, map_eq_pure_bind,
      bind_assoc, pure_bind] <;> rfl
  · rfl))

theorem zerocheckP_eq (st : Reducing) (cap : ByteArray) (tr : FlockComplete.Trace) :
    FlockComplete.zerocheckP (asksOf ch) st.m st.digest cap tr = zerocheck ch clear st none cap (tableOf tr) := by
  unfold FlockComplete.zerocheckP
  reads_as (fun s => (s.1.1,s.1.2,s.2.2,s.2.1))

theorem lincheckP_eq (st : Reducing) (tr : FlockComplete.Trace) (zc : ZcOut) :
    FlockComplete.lincheckP (asksOf ch) st.fold st.m tr zc = Verity.Flock.Argument.Prover.lincheck ch clear st (tableOf tr) zc := by
  unfold FlockComplete.lincheckP
  reads_as (fun s => (s.1.1,s.1.2,s.2.2,s.2.1))

theorem zerocheckPZk_eq (st : Reducing) (cap root : ByteArray) (lay : Zk.PadLayout) (h : Array F128)
    (tr : FlockComplete.Trace) :
    FlockComplete.zerocheckPZk (asksOf ch) st.m st.digest cap root lay h tr =
      zerocheck ch (behind lay h) st (some root) cap (tableOf tr) := by
  unfold FlockComplete.zerocheckPZk
  reads_as (fun s => (s.1.1,s.1.2,s.2.2,s.2.1))

theorem lincheckPZk_eq (st : Reducing) (lay : Zk.PadLayout) (h : Array F128) (tr : FlockComplete.Trace) (zc : ZcOut) :
    FlockComplete.lincheckPZk (asksOf ch) st.fold st.m lay h tr zc = Verity.Flock.Argument.Prover.lincheck ch (behind lay h) st (tableOf tr) zc := by
  unfold FlockComplete.lincheckPZk
  reads_as (fun s => (s.1.1,s.1.2,s.2.2,s.2.1))

/-- The deployed model's plain reduce phase, as `repP` runs it. -/
def plainPhase (st : Reducing) (cap : ByteArray) (tr : FlockComplete.Trace) : PM C Reduced := do
  let (zp, zc) ← FlockComplete.zerocheckP (asksOf ch) st.m st.digest cap tr
  let (lp, lc) ← FlockComplete.lincheckP (asksOf ch) st.fold st.m tr zc
  return ⟨zp, lp, zc, lc⟩

/-- The deployed model's masked reduce phase, as `repPZk` runs it. -/
def maskedPhase (st : Reducing) (cap root : ByteArray) (lay : Zk.PadLayout) (h : Array F128)
    (tr : FlockComplete.Trace) : PM C Reduced := do
  let (zp, zc) ← FlockComplete.zerocheckPZk (asksOf ch) st.m st.digest cap root lay h tr
  let (lp, lc) ← FlockComplete.lincheckPZk (asksOf ch) st.fold st.m lay h tr zc
  return ⟨zp, lp, zc, lc⟩

theorem plainPhase_eq (st : Reducing) (cap : ByteArray) (tr : FlockComplete.Trace) :
    plainPhase ch st cap tr = reduce ch clear st none cap (tableOf tr) := by
  simp only [plainPhase, reduce, zerocheckP_eq, lincheckP_eq]

theorem maskedPhase_eq (st : Reducing) (cap root : ByteArray) (lay : Zk.PadLayout) (h : Array F128)
    (tr : FlockComplete.Trace) :
    maskedPhase ch st cap root lay h tr = reduce ch (behind lay h) st (some root) cap (tableOf tr) := by
  simp only [maskedPhase, reduce, zerocheckPZk_eq, lincheckPZk_eq]

/-- **Plain Flock's honest reduce phase is the graph at `clear`.** -/
theorem plain_reduceFlow (truth : Verity.Local.Val (Kind.type C) → Option Bool) (st : Reducing) (cap : ByteArray)
    (tr : FlockComplete.Trace) (s : Talk C) (x : ReduceWire → Verity.Local.Val (Kind.type C))
    (hr : x .table = ⟨.table, tableOf tr⟩) (hs : x .talk = ⟨.talk, s⟩) :
    Verity.Local.Flow.eval truth (reduceFlow ch clear st none cap) x = settled <$> go (plainPhase ch st cap tr) s := by
  rw [plainPhase_eq, reduceFlow_eval ch clear truth st none cap (tableOf tr) s x hr hs]

/-- **Masked Flock's honest reduce phase is the same graph at `behind lay h`.** -/
theorem masked_reduceFlow (truth : Verity.Local.Val (Kind.type C) → Option Bool) (st : Reducing) (cap root : ByteArray)
    (lay : Zk.PadLayout) (h : Array F128) (tr : FlockComplete.Trace) (s : Talk C)
    (x : ReduceWire → Verity.Local.Val (Kind.type C)) (hr : x .table = ⟨.table, tableOf tr⟩) (hs : x .talk = ⟨.talk, s⟩) :
    Verity.Local.Flow.eval truth (reduceFlow ch (behind lay h) st (some root) cap) x =
      settled <$> go (maskedPhase ch st cap root lay h tr) s := by
  rw [maskedPhase_eq, reduceFlow_eval ch (behind lay h) truth st (some root) cap (tableOf tr) s x hr hs]

end FlockArgument.Prover
