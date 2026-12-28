import evidence.Constructions.Flock.Verifier.SumcheckGraph

/-! The ring switch as a Core loop over the claims. Each round tests one
    claim against the proof's slices and draws its seven coins; one more
    draw batches them. -/
set_option autoImplicit false
namespace Verity.Flock.Argument.Verifier
open _root_.Flock
open _root_.Flock.Transcript
open Verity.Local

variable (v : Variant)

inductive SwitchWire where
  | claims | proof | transcript | unit | betas | points | drawn | gamma | switched
  | claim | slices | coins | beta
  deriving DecidableEq

inductive SwitchCarry where
  | betas | points | transcript
  deriving DecidableEq

def absorbSlices (s : Array F128) : TM Unit := do
  label "flock-ring-switch-v0"
  absorbSlice s

/-- Claim k's equation: its slices, weighted at its point, sum to its value. -/
def sliceEquation (k : Nat) (c : Claim) (s : Array F128) : V Unit :=
  let x0 := c.x[0]!
  let w := (Array.range 128).map fun v => c.skip[v % 64]! * (if v / 64 == 1 then x0 else 1 + x0)
  if dot w s == c.value then pure () else throw s!"opening: ring-switch claim {k} mismatch"

/-- The transposed slices at a claim's seven coins. -/
def transposed (coins s : Array F128) : F128 :=
  let t := (Array.range 128).map fun u =>
    (Array.range 128).foldl (fun acc v => if (s[v]!).bit u then acc + F128.monomial v else acc) (0 : F128)
  dot (eqTable coins) t

/-- One claim, on what the claims before it left. -/
def switchStep (claims : Array Claim) (rs : Array (Array F128)) (k : Nat)
    (now : Array F128 × Array (Array F128 × Array F128)) : TM (Array F128 × Array (Array F128 × Array F128)) := do
  absorbSlices rs[k]!
  liftM (sliceEquation k claims[k]! rs[k]!)
  let coins ← sampleVec 7
  return (now.1.push (transposed coins rs[k]!),now.2.push (coins,claims[k]!.x.extract 1 claims[k]!.x.size))

def switchedBy (n : Nat) (gamma betas : Array F128) (points : Array (Array F128 × Array F128)) : F128 × Array Switched :=
  (dot gamma betas,(Array.range n).map fun k => { gamma := gamma[k]!, rpp := (points[k]!).1, z := (points[k]!).2 })

theorem ringSwitch_eq (m : Nat) (claims : Array Claim) (rs : Array (Array F128)) :
    ringSwitch m claims rs = (do
      label "flock-pcs-open-batch-v0"
      let now ← steps (switchStep claims rs) claims.size (#[],#[])
      let gamma ← sampleVec claims.size
      return switchedBy claims.size gamma now.1 now.2) := by
  unfold ringSwitch
  refine bind_congr fun _ => ?_
  dsimp only
  rw [forIn_steps _ _ _ (switchStep claims rs) (fun k s => by
    simp only [switchStep,absorbSlices,sliceEquation,lift_refuse,bind_assoc,pure_bind,map_eq_pure_bind,transposed])]
  rfl

def claimFlow (k : Nat) : Flow (Kind.type v) SwitchWire SwitchCarry :=
  Flow.bind .claim (.unary "claim" .claims .claim fun (cs : Array Claim) => pure cs[k]!) #v[.claims] <|
  Flow.bind .slices (.unary "slices" .proof .elements fun (p : v.Proof) => pure (v.inner p).ringSwitches[k]!) #v[.proof] <|
  Flow.bind .transcript (.binary "absorb slices" .elements .transcript .transcript fun (s : Array F128) (t : Transcript) =>
    (·.2) <$> (absorbSlices s).run t) #v[.slices,.transcript] <|
  Flow.bind .unit (.binary "slice equation" .claim .elements .unit (sliceEquation k)) #v[.claim,.slices] <|
  Flow.bind .drawn (.unary "switch coins" .transcript .drawnElements fun (t : Transcript) => (sampleVec 7).run t)
    #v[.transcript] <|
  split v "coins" .drawnElements .elements Prod.fst Prod.snd .drawn .coins .transcript <|
  Flow.bind .beta (.binary "transposed value" .elements .elements .element
    fun (coins s : Array F128) => pure (transposed coins s)) #v[.coins,.slices] <|
  Flow.bind .betas (.binary "extend values" .elements .element .elements
    fun (bs : Array F128) (b : F128) => pure (bs.push b)) #v[.betas,.beta] <|
  Flow.bind .points (.ternary "extend points" .switches .elements .claim .switches
    fun (ps : Array (Array F128 × Array F128)) (coins : Array F128) (c : Claim) =>
      pure (ps.push (coins,c.x.extract 1 c.x.size))) #v[.points,.coins,.claim] <|
  .ret fun | .betas => .betas | .points => .points | .transcript => .transcript

def switchWires (s : (Array F128 × Array (Array F128 × Array F128)) × Transcript) : SwitchCarry → Val (Kind.type v)
  | .betas => ⟨.elements,s.1.1⟩
  | .points => ⟨.switches,s.1.2⟩
  | .transcript => ⟨.transcript,s.2⟩

def switchReads : SwitchWire → SwitchCarry ⊕ SwitchWire
  | .betas => .inl .betas
  | .points => .inl .points
  | .transcript => .inl .transcript
  | w => .inr w

def switchCarry : SwitchCarry → SwitchWire
  | .betas => .betas
  | .points => .points
  | .transcript => .transcript

def switchLeaves : SwitchWire → Option SwitchCarry
  | .betas => some .betas
  | .points => some .points
  | .transcript => some .transcript
  | _ => none

theorem claim_eval (t : Val (Kind.type v) → Option Bool) (k : Nat) (claims : Array Claim) (p : v.Proof)
    (s : (Array F128 × Array (Array F128 × Array F128)) × Transcript) (x : SwitchWire → Val (Kind.type v))
    (hc : x .claims = ⟨.claims,claims⟩) (hp : x .proof = ⟨.proof,p⟩) :
    Flow.eval t (claimFlow v k) (Sum.elim (switchWires v s) x ∘ switchReads) =
      switchWires v <$> (switchStep claims (v.inner p).ringSwitches k s.1).run s.2 := by
  evaluate [claimFlow,split,switchReads,switchWires,Sum.elim_inl,Sum.elim_inr,hc,hp,switchStep,StateT.run_bind,
    StateT.run_pure,lift_run]
  refine bind_congr fun _ => bind_congr fun _ => bind_congr fun coins => congrArg Except.ok ?_
  funext w
  cases w <;> rfl

/-- The ring switch of n claims. -/
def ringSwitchFlow (n : Nat) : Flow (Kind.type v) SwitchWire Unit :=
  Flow.bind .transcript (.unary "batch label" .transcript .transcript fun (t : Transcript) =>
    (·.2) <$> (label "flock-pcs-open-batch-v0").run t) #v[.transcript] <|
  Flow.bind .betas (.const "no values" .elements (pure #[])) #v[] <|
  Flow.bind .points (.const "no points" .switches (pure #[])) #v[] <|
  Flow.rounds (n := n) (fun k => claimFlow v k.val) switchReads switchCarry switchLeaves <|
  Flow.bind .drawn (.unary "batching coins" .transcript .drawnElements fun (t : Transcript) => (sampleVec n).run t)
    #v[.transcript] <|
  split v "gamma" .drawnElements .elements Prod.fst Prod.snd .drawn .gamma .transcript <|
  Flow.bind .switched (.quaternary "batched claim" .elements .elements .switches .transcript .switched
    fun (gamma betas : Array F128) (ps : Array (Array F128 × Array F128)) (t : Transcript) =>
      pure (switchedBy n gamma betas ps,t)) #v[.gamma,.betas,.points,.transcript] <|
  .ret fun _ => .switched

theorem ringSwitchFlow_eval (truth : Val (Kind.type v) → Option Bool) (m n : Nat) (claims : Array Claim) (p : v.Proof)
    (t : Transcript) (size : claims.size = n) (x : SwitchWire → Val (Kind.type v)) (hc : x .claims = ⟨.claims,claims⟩)
    (hp : x .proof = ⟨.proof,p⟩) (ht : x .transcript = ⟨.transcript,t⟩) :
    Flow.eval truth (ringSwitchFlow v n) x =
      (fun s _ => (⟨.switched,s⟩ : Val (Kind.type v))) <$> (ringSwitch m claims (v.inner p).ringSwitches).run t := by
  subst size
  rw [ringSwitch_eq]
  evaluate [ringSwitchFlow,ht,StateT.run_bind,StateT.run_pure,steps_run]
  refine bind_congr fun t => ?_
  refine (Flow.eval_rounds truth (switchWires v)
    (fun k s => (switchStep claims (v.inner p).ringSwitches k s.1).run s.2) _ _ _ _ _ _ ((#[],#[]),t.2)
    (by funext w; cases w <;> rfl) (fun k s => by exact claim_eval v truth _ claims p s _ hc hp)).trans ?_
  refine bind_congr fun now => ?_
  evaluate [split,switchLeaves,switchWires]
  rfl

end Verity.Flock.Argument.Verifier
