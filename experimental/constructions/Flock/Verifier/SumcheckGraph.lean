import constructions.Flock.Verifier.Variant
import evidence.Constructions.Flows.Loops

/-! The sumchecks as a Core dataflow, one graph for both variants. The
    zerocheck and the lincheck are one round body at two arguments, run as
    loops whose carry is the claim, the coins so far and the transcript. -/
set_option autoImplicit false
namespace Verity.Flock.Argument.Verifier
open _root_.Flock
open _root_.Flock.Transcript
open Verity.Local

inductive ReduceWire where
  | transcript | proof | pair | coordinates | z | point | claim | first | second | third | coins | folds
  | comb | skip | zerocheck | lincheck | constraints | reduced
  deriving DecidableEq

/-- A sumcheck's carry. -/
inductive Running where
  | claim | point | transcript
  deriving DecidableEq

inductive RoundWire where
  | claim | point | transcript | proof | coordinates | message | coin
  deriving DecidableEq

variable (v : Variant)

/-- What a draw leaves: its value, and the transcript after it. -/
@[reducible] def oneDrawn : Drawn (Kind.type v) := ⟨.drawnElement,.element,.transcript,Prod.fst,Prod.snd,"transcript"⟩
@[reducible] def manyDrawn : Drawn (Kind.type v) := ⟨.drawnElements,.elements,.transcript,Prod.fst,Prod.snd,"transcript"⟩
@[reducible] def pairDrawn : Drawn (Kind.type v) := ⟨.drawnMessage,.message,.transcript,Prod.fst,Prod.snd,"transcript"⟩

/-- Round i: read its message, send it, draw the coin, move the claim. -/
def roundFlow (s : Sumcheck v.Value) (i : Nat) : Flow (Kind.type v) RoundWire Running :=
  Flow.bind .message (.unary "round message" .proof .message fun (p : v.Proof) => pure (s.message (v.inner p) i)) #v[.proof] <|
  Flow.bind2 (oneDrawn v) .coin .transcript "coin"
    (.binary "round coin" .message .transcript .drawnElement fun (g : F128 × F128) (t : Transcript) =>
      (challenge g).run t) #v[.message,.transcript] <|
  Flow.bind .claim (.quaternary "round claim" .elements .value .message .element .value
    fun (cs : Array F128) (a : v.Value) (g : F128 × F128) (r : F128) => pure (s.next i cs a g r))
    #v[.coordinates,.claim,.message,.coin] <|
  Flow.bind .point (.binary "extend point" .elements .element .elements fun (rs : Array F128) (r : F128) => pure (rs.push r))
    #v[.point,.coin] <|
  .ret fun | .claim => .claim | .point => .point | .transcript => .transcript

def running (s : (v.Value × Array F128) × Transcript) : Running → Val (Kind.type v)
  | .claim => ⟨.value,s.1.1⟩
  | .point => ⟨.elements,s.1.2⟩
  | .transcript => ⟨.transcript,s.2⟩

/-- The wires a round reads: its carry, and two of the outer graph's. -/
def roundReads : RoundWire → Running ⊕ ReduceWire
  | .claim => .inl .claim
  | .point => .inl .point
  | .transcript => .inl .transcript
  | .coordinates => .inr .coordinates
  | _ => .inr .proof

theorem round_eval (truth : Val (Kind.type v) → Option Bool) (s : Sumcheck v.Value) (i : Nat) (p : v.Proof)
    (coordinates : Array F128) (now : (v.Value × Array F128) × Transcript) (x : ReduceWire → Val (Kind.type v))
    (hp : x .proof = ⟨.proof,p⟩) (hc : x .coordinates = ⟨.elements,coordinates⟩) :
    Flow.eval truth (roundFlow v s i) (Sum.elim (running v now) x ∘ roundReads) =
      running v <$> (s.round coordinates (v.inner p) i now.1).run now.2 := by
  evaluate [roundFlow,Flow.eval_bind2,roundReads,running,Sum.elim_inl,Sum.elim_inr,hp,hc,Sumcheck.round,StateT.run_bind,StateT.run_pure]
  same_wires

inductive Settled where
  | reduced | transcript
  deriving DecidableEq

def settled (r : Reduced v.Value × Transcript) : Settled → Val (Kind.type v)
  | .reduced => ⟨.reduced,r.1⟩
  | .transcript => ⟨.transcript,r.2⟩

/-- One sumcheck's n rounds as a loop, its carry read and left at `carry`:
    the zerocheck and the lincheck are this loop at two arguments. -/
def sumcheckLoop (s : Sumcheck v.Value) (n : Nat) (carry : Running → ReduceWire)
    (rest : Flow (Kind.type v) ReduceWire Settled) : Flow (Kind.type v) ReduceWire Settled :=
  Flow.rounds (n := n) (fun i => roundFlow v s i.val) roundReads carry (home carry [.claim,.point,.transcript]) rest

/-- **The loop**: n rounds of a sumcheck, n = 0 included, are the verifier's
    n rounds on the claim, the coins and the transcript, each message sent
    before its coin; the rest reads the carry they leave. -/
theorem sumcheckLoop_eval (truth : Val (Kind.type v) → Option Bool) (s : Sumcheck v.Value) (n : Nat)
    (carry : Running → ReduceWire) (rest : Flow (Kind.type v) ReduceWire Settled) (p : v.Proof)
    (coordinates : Array F128) (now : (v.Value × Array F128) × Transcript) (x : ReduceWire → Val (Kind.type v))
    (hp : x .proof = ⟨.proof,p⟩) (hc : x .coordinates = ⟨.elements,coordinates⟩) (start : x ∘ carry = running v now) :
    Flow.eval truth (sumcheckLoop v s n carry rest) x =
      (steps (s.round coordinates (v.inner p)) n now.1).run now.2 >>= fun after =>
        Flow.eval truth rest fun w => match home carry [.claim,.point,.transcript] w with
          | some c => running v after c
          | none => x w := by
  rw [sumcheckLoop,steps_run,Flow.eval_rounds truth (running v) (fun i s' => (s.round coordinates (v.inner p) i s'.1).run s'.2)
    _ _ _ _ _ _ now start (fun i s' => round_eval v truth s i.val p coordinates s' x hp hc)]
  refine bind_congr fun after => congrArg _ (funext fun w => ?_)
  cases home carry [.claim,.point,.transcript] w <;> rfl

/-- Where the zerocheck's and the lincheck's carries are read and left in the outer graph. -/
def zerocheckCarry : Running → ReduceWire
  | .claim => .claim | .point => .point | .transcript => .transcript

def lincheckCarry : Running → ReduceWire
  | .claim => .claim | .point => .folds | .transcript => .transcript

/-- The two sumchecks, from the transcript and the proof. -/
def sumcheckFlow (h : Held v.Value) (st : Reducing) : Flow (Kind.type v) ReduceWire Settled :=
  Flow.bind .transcript (.binary "bind statement" .proof .transcript .transcript fun (p : v.Proof) (t : Transcript) =>
    (·.2) <$> (bindStatement st (v.pads p) (v.inner p)).run t) #v[.proof,.transcript] <|
  Flow.bind2 (manyDrawn v) .coordinates .transcript "coordinates"
    (.unary "outer point" .transcript .drawnElements fun (t : Transcript) => (outerPoint st).run t) #v[.transcript] <|
  Flow.bind2 (oneDrawn v) .z .transcript "z"
    (.binary "first coin" .proof .transcript .drawnElement fun (p : v.Proof) (t : Transcript) =>
      (firstCoin (v.inner p)).run t) #v[.proof,.transcript] <|
  Flow.bind .first (.binary "c at z" .proof .element .constraints fun (p : v.Proof) (z : F128) =>
    h.tie .cEval (valueC h (v.inner p) z) (finalC h (v.inner p))) #v[.proof,.z] <|
  Flow.bind .claim (.binary "zerocheck claim" .proof .element .value fun (p : v.Proof) (z : F128) =>
    pure (zerocheckClaim h (v.inner p) z)) #v[.proof,.z] <|
  Flow.bind .point (.const "no coins" .elements (pure #[])) #v[] <|
  sumcheckLoop v (zerocheckRounds h) (st.m - 6) zerocheckCarry <|
  Flow.bind .second (.binary "zerocheck final" .proof .value .constraints fun (p : v.Proof) (claim : v.Value) =>
    h.tie .zerocheckFinal claim (h.product (v.inner p).zerocheck.finalA (v.inner p).zerocheck.finalB)) #v[.proof,.claim] <|
  Flow.bind2 (pairDrawn v) .coins .transcript "alpha, beta"
    (.binary "lincheck coins" .proof .transcript .drawnMessage fun (p : v.Proof) (t : Transcript) =>
      (lincheckCoins (v.inner p)).run t) #v[.proof,.transcript] <|
  Flow.bind .claim (.binary "lincheck claim" .proof .message .value fun (p : v.Proof) (coins : F128 × F128) =>
    pure (lincheckClaim h (v.inner p) coins)) #v[.proof,.coins] <|
  Flow.bind .folds (.const "no coins" .elements (pure #[])) #v[] <|
  sumcheckLoop v (lincheckRounds h) (st.kLog - 6) lincheckCarry <|
  Flow.bind .comb (.quaternary "folded circuit" .element .elements .message .elements .elements
    fun (z : F128) (point : Array F128) (coins : F128 × F128) (ts : Array F128) => foldedCircuit st z point coins ts)
    #v[.z,.point,.coins,.folds] <|
  Flow.bind .third (.ternary "lincheck final" .proof .value .elements .constraints
    fun (p : v.Proof) (claim : v.Value) (comb : Array F128) =>
      h.tie .lincheckFinal claim (h.combine comb (partials h (v.inner p)))) #v[.proof,.claim,.comb] <|
  Flow.bind2 (oneDrawn v) .skip .transcript "skip"
    (.binary "last coin" .proof .transcript .drawnElement fun (p : v.Proof) (t : Transcript) =>
      (lastCoin (v.inner p)).run t) #v[.proof,.transcript] <|
  Flow.bind .zerocheck (.ternary "zerocheck point" .element .elements .elements .zerocheckPoint
    fun (z : F128) (rs : Array F128) (cs : Array F128) => pure (ZerocheckPoint.mk z rs cs)) #v[.z,.point,.coordinates] <|
  Flow.bind .lincheck (.binary "lincheck point" .element .elements .lincheckPoint
    fun (s : F128) (ts : Array F128) => pure (LincheckPoint.mk s ts.reverse)) #v[.skip,.folds] <|
  Flow.bind .constraints (.ternary "constraints" .constraints .constraints .constraints .constraints
    fun (a b c : Array (String × v.Value)) => pure (a ++ b ++ c)) #v[.first,.second,.third] <|
  Flow.bind .reduced (.quaternary "reduced" .proof .zerocheckPoint .lincheckPoint .constraints .reduced
    fun (p : v.Proof) (zc : ZerocheckPoint) (lc : LincheckPoint) (cs : Array (String × v.Value)) =>
      pure (reduced h (v.inner p) zc lc cs)) #v[.proof,.zerocheck,.lincheck,.constraints] <|
  .ret fun | .reduced => .reduced | .transcript => .transcript

/-- A test of held numbers reads no transcript. -/
theorem lift_run {α : Type} (x : V α) (t : Transcript) : (liftM x : TM α).run t = x >>= fun a => pure (a,t) := by
  cases x <;> rfl

theorem sumcheckFlow_eval (truth : Val (Kind.type v) → Option Bool) (h : Held v.Value) (st : Reducing) (p : v.Proof)
    (t : Transcript) (x : ReduceWire → Val (Kind.type v)) (hp : x .proof = ⟨.proof,p⟩)
    (ht : x .transcript = ⟨.transcript,t⟩) :
    Flow.eval truth (sumcheckFlow v h st) x = settled v <$> (sumchecks h st (v.pads p) (v.inner p)).run t := by
  unfold sumcheckFlow sumchecks
  evaluate [Flow.eval_bind2,hp,ht,StateT.run_bind,lift_run]
  refine bind_congr fun t1 => bind_congr fun outer => bind_congr fun z => bind_congr fun first => ?_
  rw [sumcheckLoop_eval v truth _ _ _ _ p outer.1 ((zerocheckClaim h (v.inner p) z.1,#[]),z.2)]
  case hp => exact hp
  case hc => rfl
  case start => funext w; cases w <;> rfl
  refine bind_congr fun zc => ?_
  evaluate [home,zerocheckCarry,Flow.eval_bind2,hp,running]
  refine bind_congr fun second => bind_congr fun coins => ?_
  rw [sumcheckLoop_eval v truth _ _ _ _ p outer.1 ((lincheckClaim h (v.inner p) coins.1,#[]),coins.2)]
  case hp => exact hp
  case hc => rfl
  case start => funext w; cases w <;> rfl
  refine bind_congr fun lc => ?_
  evaluate [home,zerocheckCarry,lincheckCarry,Flow.eval_bind2,hp,running,StateT.run_pure]
  same_wires

end Verity.Flock.Argument.Verifier
