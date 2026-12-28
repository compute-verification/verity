import evidence.Constructions.Flock.Verifier.Variant

/-! The sumchecks as a Core dataflow, one graph for both variants. The
    zerocheck and the lincheck are one round body at two arguments, run as
    loops whose carry is the claim, the coins so far and the transcript. -/
set_option autoImplicit false
namespace Verity.Flock.Argument.Verifier
open _root_.Flock
open _root_.Flock.Transcript
open Verity.Local

inductive ReduceWire where
  | transcript | proof | drawn | pair | coordinates | z | point | claim | first | second | third | coins | folds
  | comb | skip | zerocheck | lincheck | constraints | reduced
  deriving DecidableEq

/-- A sumcheck's carry. -/
inductive Running where
  | claim | point | transcript
  deriving DecidableEq

inductive RoundWire where
  | claim | point | transcript | proof | coordinates | message | drawn | coin
  deriving DecidableEq

variable (v : Variant)

/-- Take a drawn result apart: its value on w, the transcript after it on t. -/
def split {I O : Type} [DecidableEq I] (name : String) (d k : Kind) (value : d.type v → k.type v)
    (after : d.type v → Transcript) (drawn w t : I) (rest : Flow (Kind.type v) I O) : Flow (Kind.type v) I O :=
  Flow.bind w (.unary name d k fun x => pure (value x)) #v[drawn] <|
  Flow.bind t (.unary "transcript" d .transcript fun x => pure (after x)) #v[drawn] rest

/-- Round i: read its message, send it, draw the coin, move the claim. -/
def roundFlow (s : Sumcheck v.Value) (i : Nat) : Flow (Kind.type v) RoundWire Running :=
  Flow.bind .message (.unary "round message" .proof .message fun (p : v.Proof) => pure (s.message (v.inner p) i)) #v[.proof] <|
  Flow.bind .drawn (.binary "round coin" .message .transcript .drawnElement fun (g : F128 × F128) (t : Transcript) =>
    (challenge g).run t) #v[.message,.transcript] <|
  split v "coin" .drawnElement .element Prod.fst Prod.snd .drawn .coin .transcript <|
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
  evaluate [roundFlow,split,roundReads,running,Sum.elim_inl,Sum.elim_inr,hp,hc,Sumcheck.round,StateT.run_bind,StateT.run_pure]
  refine bind_congr fun d => congrArg Except.ok ?_
  funext w
  cases w <;> rfl

/-- Where a sumcheck's carry is read and left in the outer graph. -/
def zerocheckCarry : Running → ReduceWire
  | .claim => .claim | .point => .point | .transcript => .transcript

def zerocheckLeaves : ReduceWire → Option Running
  | .claim => some .claim | .point => some .point | .transcript => some .transcript | _ => none

def lincheckCarry : Running → ReduceWire
  | .claim => .claim | .point => .folds | .transcript => .transcript

def lincheckLeaves : ReduceWire → Option Running
  | .claim => some .claim | .folds => some .point | .transcript => some .transcript | _ => none

inductive Settled where
  | reduced | transcript
  deriving DecidableEq

def settled (r : Reduced v.Value × Transcript) : Settled → Val (Kind.type v)
  | .reduced => ⟨.reduced,r.1⟩
  | .transcript => ⟨.transcript,r.2⟩

/-- The two sumchecks, from the transcript and the proof. -/
def sumcheckFlow (h : Held v.Value) (st : Reducing) : Flow (Kind.type v) ReduceWire Settled :=
  Flow.bind .transcript (.binary "bind statement" .proof .transcript .transcript fun (p : v.Proof) (t : Transcript) =>
    (·.2) <$> (bindStatement st (v.pads p) (v.inner p)).run t) #v[.proof,.transcript] <|
  Flow.bind .drawn (.unary "outer point" .transcript .drawnElements fun (t : Transcript) => (outerPoint st).run t)
    #v[.transcript] <|
  split v "coordinates" .drawnElements .elements Prod.fst Prod.snd .drawn .coordinates .transcript <|
  Flow.bind .drawn (.binary "first coin" .proof .transcript .drawnElement fun (p : v.Proof) (t : Transcript) =>
    (firstCoin (v.inner p)).run t) #v[.proof,.transcript] <|
  split v "z" .drawnElement .element Prod.fst Prod.snd .drawn .z .transcript <|
  Flow.bind .first (.binary "c at z" .proof .element .constraints fun (p : v.Proof) (z : F128) =>
    h.tie .cEval (valueC h (v.inner p) z) (finalC h (v.inner p))) #v[.proof,.z] <|
  Flow.bind .claim (.binary "zerocheck claim" .proof .element .value fun (p : v.Proof) (z : F128) =>
    pure (zerocheckClaim h (v.inner p) z)) #v[.proof,.z] <|
  Flow.bind .point (.const "no coins" .elements (pure #[])) #v[] <|
  Flow.rounds (n := st.m - 6) (fun i => roundFlow v (zerocheckRounds h) i.val) roundReads zerocheckCarry zerocheckLeaves <|
  Flow.bind .second (.binary "zerocheck final" .proof .value .constraints fun (p : v.Proof) (claim : v.Value) =>
    h.tie .zerocheckFinal claim (h.product (v.inner p).zerocheck.finalA (v.inner p).zerocheck.finalB)) #v[.proof,.claim] <|
  Flow.bind .drawn (.binary "lincheck coins" .proof .transcript .drawnMessage fun (p : v.Proof) (t : Transcript) =>
    (lincheckCoins (v.inner p)).run t) #v[.proof,.transcript] <|
  split v "alpha, beta" .drawnMessage .message Prod.fst Prod.snd .drawn .coins .transcript <|
  Flow.bind .claim (.binary "lincheck claim" .proof .message .value fun (p : v.Proof) (coins : F128 × F128) =>
    pure (lincheckClaim h (v.inner p) coins)) #v[.proof,.coins] <|
  Flow.bind .folds (.const "no coins" .elements (pure #[])) #v[] <|
  Flow.rounds (n := st.kLog - 6) (fun i => roundFlow v (lincheckRounds h) i.val) roundReads lincheckCarry lincheckLeaves <|
  Flow.bind .comb (.quaternary "folded circuit" .element .elements .message .elements .elements
    fun (z : F128) (point : Array F128) (coins : F128 × F128) (ts : Array F128) => foldedCircuit st z point coins ts)
    #v[.z,.point,.coins,.folds] <|
  Flow.bind .third (.ternary "lincheck final" .proof .value .elements .constraints
    fun (p : v.Proof) (claim : v.Value) (comb : Array F128) =>
      h.tie .lincheckFinal claim (h.combine comb (partials h (v.inner p)))) #v[.proof,.claim,.comb] <|
  Flow.bind .drawn (.binary "last coin" .proof .transcript .drawnElement fun (p : v.Proof) (t : Transcript) =>
    (lastCoin (v.inner p)).run t) #v[.proof,.transcript] <|
  split v "skip" .drawnElement .element Prod.fst Prod.snd .drawn .skip .transcript <|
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
  evaluate [split,hp,ht,StateT.run_bind,steps_run,lift_run]
  refine bind_congr fun t1 => bind_congr fun outer => bind_congr fun z => bind_congr fun first => ?_
  rw [Flow.eval_rounds truth (running v) (fun i s => ((zerocheckRounds h).round outer.1 (v.inner p) i s.1).run s.2)
    _ _ _ _ _ _ ((zerocheckClaim h (v.inner p) z.1,#[]),z.2) (by funext w; cases w <;> rfl)
    (fun i s => by exact round_eval v truth _ _ p outer.1 s _ hp rfl)]
  refine bind_congr fun zc => ?_
  evaluate [split,hp,zerocheckLeaves,running]
  refine bind_congr fun second => bind_congr fun coins => ?_
  rw [Flow.eval_rounds truth (running v) (fun i s => ((lincheckRounds h).round outer.1 (v.inner p) i s.1).run s.2)
    _ _ _ _ _ _ ((lincheckClaim h (v.inner p) coins.1,#[]),coins.2) (by funext w; cases w <;> rfl)
    (fun i s => by exact round_eval v truth _ _ p outer.1 s _ hp rfl)]
  refine bind_congr fun lc => ?_
  evaluate [split,hp,zerocheckLeaves,lincheckLeaves,running,StateT.run_pure]
  refine bind_congr fun comb => bind_congr fun third => bind_congr fun skip => congrArg Except.ok ?_
  funext w
  cases w <;> rfl

/-- One round's steps, whichever sumcheck it is of. -/
def roundNames : List String := ["round message","round coin","coin","transcript","round claim","extend point"]

theorem round_names (s : Sumcheck v.Value) (i : Nat) : Flow.names (roundFlow v s i) = roundNames := by
  simp only [roundFlow,split,names_bind,names_ret,roundNames,Step.unary,Step.binary,Step.quaternary]

/-- The sumchecks' work: 25 steps, and 6 a round. -/
theorem sumcheck_names (h : Held v.Value) (st : Reducing) : Flow.names (sumcheckFlow v h st) =
    ["bind statement","outer point","coordinates","transcript","first coin","z","transcript","c at z",
      "zerocheck claim","no coins"] ++ (List.replicate (st.m - 6) roundNames).flatten ++
    ["zerocheck final","lincheck coins","alpha, beta","transcript","lincheck claim","no coins"] ++
    (List.replicate (st.kLog - 6) roundNames).flatten ++
    ["folded circuit","lincheck final","last coin","skip","transcript","zerocheck point","lincheck point",
      "constraints","reduced"] := by
  simp only [sumcheckFlow,split,names_bind,names_ret,names_rounds _ _ _ _ _ _ fun _ => round_names v _ _,
    Step.unary,Step.binary,Step.ternary,Step.quaternary,Step.const,List.append_assoc,List.cons_append,List.nil_append]

theorem sumcheck_count (h : Held v.Value) (st : Reducing) :
    (Flow.names (sumcheckFlow v h st)).length = 25 + 6*(st.m - 6) + 6*(st.kLog - 6) := by
  rw [sumcheck_names]
  simp [roundNames]
  omega

end Verity.Flock.Argument.Verifier
