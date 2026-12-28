import evidence.Constructions.Flock.Prover.ReduceGraph
import evidence.Constructions.Flock.Prover.RingSwitch

/-! The ring-switch phase as a Core dataflow, one graph for plain and masked
    Flock: the rank check is a step that may refuse, then a loop over the
    claims, whose round sits against the verifier's `claimFlow`. -/
set_option autoImplicit false
namespace Verity.Flock.Argument.Prover
open _root_.Flock
open _root_.Flock.Transcript
open Verity.Local
open Verity.Flock.Argument.Verifier (Reducing transposed switchedBy)

variable {C : Type} (ch : Channel C) (send : Sends)

inductive SwitchWire where
  | talk | table | reduced | extras | prior | own | unit | claims | vectors | betas | points | drawn | gamma | switched
  | claim | vector | sent | coins | beta
  deriving DecidableEq

/-- What a claim's round passes on. -/
inductive Switching where
  | vectors | betas | points | talk
  deriving DecidableEq

/-- Claim k: compute its vector, send it, draw its coins, extend what follows from them. -/
def claimFlow (k : Nat) : Flow (Kind.type C) SwitchWire Switching :=
  Flow.bind .claim (.unary "claim" .claims .claim fun (cs : Array Claim) => pure cs[k]!) #v[.claims] <|
  Flow.bind .vector (.binary "switched vector" .table .claim .elements fun (tr : Table) (c : Claim) =>
    pure (switchVec tr c)) #v[.table,.claim] <|
  Flow.bind .sent (.unary "send vector" .elements .elements fun (s : Array F128) => pure (send.vector k s)) #v[.vector] <|
  Flow.bind .drawn (.binary "switch coins" .elements .talk .drawnElements fun (s : Array F128) (a : Talk C) =>
    go (switchCoins ch s) a) #v[.sent,.talk] <|
  split "coins" .drawnElements .elements (fun r => r.1.1) after_ .drawn .coins .talk <|
  Flow.bind .beta (.binary "transposed value" .elements .elements .element fun (coins s : Array F128) =>
    pure (transposed coins s)) #v[.coins,.sent] <|
  Flow.bind .vectors (.binary "record vector" .vectors .elements .vectors fun (ss : Array (Array F128))
    (s : Array F128) => pure (ss.push s)) #v[.vectors,.sent] <|
  Flow.bind .betas (.binary "extend values" .elements .element .elements fun (bs : Array F128) (b : F128) =>
    pure (bs.push b)) #v[.betas,.beta] <|
  Flow.bind .points (.ternary "extend points" .switches .elements .claim .switches
    fun (ps : Array (Array F128 × Array F128)) (coins : Array F128) (c : Claim) =>
      pure (ps.push (coins,c.x.extract 1 c.x.size))) #v[.points,.coins,.claim] <|
  .ret fun | .vectors => .vectors | .betas => .betas | .points => .points | .talk => .talk

def switching (r : (Switches × Transcript) × C) : Switching → Val (Kind.type C)
  | .vectors => ⟨.vectors,r.1.1.1⟩
  | .betas => ⟨.elements,r.1.1.2.1⟩
  | .points => ⟨.switches,r.1.1.2.2⟩
  | .talk => ⟨.talk,after_ r⟩

def switchReads : SwitchWire → Switching ⊕ SwitchWire
  | .vectors => .inl .vectors
  | .betas => .inl .betas
  | .points => .inl .points
  | .talk => .inl .talk
  | w => .inr w

def switchCarry : Switching → SwitchWire
  | .vectors => .vectors | .betas => .betas | .points => .points | .talk => .talk

def switchLeaves : SwitchWire → Option Switching
  | .vectors => some .vectors | .betas => some .betas | .points => some .points | .talk => some .talk | _ => none

theorem claim_eval (truth : Val (Kind.type C) → Option Bool) (k : Nat) (tr : Table) (claims : Array Claim)
    (now : (Switches × Transcript) × C) (x : SwitchWire → Val (Kind.type C)) (hr : x .table = ⟨.table,tr⟩)
    (hc : x .claims = ⟨.claims,claims⟩) :
    Flow.eval truth (claimFlow ch send k) (Sum.elim (switching now) x ∘ switchReads) =
      switching <$> go (switchClaim ch send tr claims k now.1.1) (after_ now) := by
  evaluate [claimFlow,split,switchReads,switching,Sum.elim_inl,Sum.elim_inr,hr,hc,switchClaim,go_bind,go_pure]
  refine bind_congr fun d => congrArg Except.ok ?_
  funext w
  cases w <;> rfl

inductive SwitchedWire where
  | switched | talk
  deriving DecidableEq

def switchedOut (r : ((Array (Array F128) × F128 × Array Switched) × Transcript) × C) :
    SwitchedWire → Val (Kind.type C)
  | .switched => ⟨.switched,r.1.1⟩
  | .talk => ⟨.talk,after_ r⟩

/-- **The ring-switch phase** of a statement that adds `links` claims, from what
    the reduce phase left, the trace, and the points of the table's earlier
    repetition. -/
def switchFlow (st : Reducing) (full : RankTest) (links : Nat) : Flow (Kind.type C) SwitchWire SwitchedWire :=
  Flow.bind .own (.unary "claim points" .talk .points fun (a : Talk C) => pure (roundPoints st.m st.kLog a.1.rounds))
    #v[.talk] <|
  Flow.bind .unit (.binary "rank check" .points .points .unit (rankCheck full)) #v[.prior,.own] <|
  Flow.bind .claims (.binary "claims" .reduced .claims .claims fun (r : Reduced) (extras : Array Claim) =>
    pure (claimsOf st r extras)) #v[.reduced,.extras] <|
  Flow.bind .talk (.unary "batch label" .talk .talk fun (a : Talk C) =>
    after_ <$> go (liftTM (label "flock-pcs-open-batch-v0")) a) #v[.talk] <|
  Flow.bind .vectors (.const "no vectors" .vectors (pure #[])) #v[] <|
  Flow.bind .betas (.const "no values" .elements (pure #[])) #v[] <|
  Flow.bind .points (.const "no points" .switches (pure #[])) #v[] <|
  Flow.rounds (n := 2 + links) (fun k => claimFlow ch send k.val) switchReads switchCarry switchLeaves <|
  Flow.bind .drawn (.unary "batching coins" .talk .drawnElements fun (a : Talk C) => go (sampleVec ch (2 + links)) a)
    #v[.talk] <|
  split "gamma" .drawnElements .elements (fun r => r.1.1) after_ .drawn .gamma .talk <|
  Flow.bind .switched (.quaternary "batched claim" .vectors .elements .elements .switches .switched
    fun (ss : Array (Array F128)) (gamma betas : Array F128) (ps : Array (Array F128 × Array F128)) =>
      pure (ss,switchedBy (2 + links) gamma betas ps)) #v[.vectors,.gamma,.betas,.points] <|
  .ret fun | .switched => .switched | .talk => .talk

theorem claimsOf_size (st : Reducing) (r : Reduced) (extras : Array Claim) :
    (claimsOf st r extras).size = 2 + extras.size := by
  simp [claimsOf,abcClaims]

theorem switchFlow_eval (truth : Val (Kind.type C) → Option Bool) (st : Reducing) (full : RankTest)
    (prior : Array (List F128)) (tr : Table) (r : Reduced) (extras : Array Claim) (s : Talk C)
    (x : SwitchWire → Val (Kind.type C)) (hp : x .prior = ⟨.points,prior⟩) (ht : x .table = ⟨.table,tr⟩)
    (hr : x .reduced = ⟨.reduced,r⟩) (he : x .extras = ⟨.claims,extras⟩) (hs : x .talk = ⟨.talk,s⟩) :
    Flow.eval truth (switchFlow ch send st full extras.size) x =
      switchedOut <$> go (switchPhase ch send st full prior tr r extras) s := by
  have get_ : go (get : PM C Transcript) s = pure ((s.1,s.1),s.2) := rfl
  unfold switchFlow switchPhase ringSwitch
  evaluate [hp,ht,hr,he,hs,get_,go_bind,go_pure,go_steps,go_lift,claimsOf_size]
  refine bind_congr fun _ => bind_congr fun t => ?_
  rw [Flow.eval_rounds truth switching
    (fun k r' => go (switchClaim ch send tr (claimsOf st r extras) k r'.1.1) (after_ r'))
    _ _ _ _ _ _ (((#[],#[],#[]),t.1.2),t.2) (by funext w; cases w <;> rfl)
    (fun k r' => claim_eval ch send truth _ tr _ r' _ (by exact ht) rfl)]
  refine bind_congr fun now => ?_
  evaluate [split,switchLeaves,switching,go_bind,go_pure]
  refine bind_congr fun gamma => congrArg Except.ok ?_
  funext w
  cases w <;> rfl

/-- One claim's steps. -/
def claimNames : List String :=
  ["claim","switched vector","send vector","switch coins","coins","talk","transposed value","record vector",
    "extend values","extend points"]

theorem claim_names (k : Nat) : Flow.names (claimFlow ch send k) = claimNames := by
  simp only [claimFlow,split,names_bind,names_ret,claimNames,Step.unary,Step.binary,Step.ternary]

theorem switch_names (st : Reducing) (full : RankTest) (links : Nat) :
    Flow.names (switchFlow ch send st full links) =
    ["claim points","rank check","claims","batch label","no vectors","no values","no points"] ++
    (List.replicate (2 + links) claimNames).flatten ++ ["batching coins","gamma","talk","batched claim"] := by
  simp only [switchFlow,split,names_bind,names_ret,names_rounds _ _ _ _ _ _ fun _ => claim_names ch send _,
    Step.unary,Step.binary,Step.quaternary,Step.const,List.cons_append,List.nil_append]

/-- **The phase's work**: 11 steps, and 10 a claim. -/
theorem switch_steps (st : Reducing) (full : RankTest) (links : Nat) :
    (Flow.names (switchFlow ch send st full links)).length = 11 + 10 * (2 + links) := by
  rw [switch_names]
  simp [claimNames]
  omega

end Verity.Flock.Argument.Prover
