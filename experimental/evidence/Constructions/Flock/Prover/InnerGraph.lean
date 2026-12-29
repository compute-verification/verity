import evidence.Constructions.Flock.Prover.ReduceGraph
import evidence.Constructions.Flock.Prover.Inner

/-! The inner proof as a Core dataflow: four draws, and two steps that may
    refuse, the batched constraint on the pads and β = 0. -/
set_option autoImplicit false
namespace Verity.Flock.Argument.Prover
open _root_.Flock
open _root_.Flock.Transcript
open _root_.Flock.Zk (PadLayout Lin InnerProof tauCommitment)
open Verity.Local

variable {C : Type} (ch : Channel C)

inductive InnerWire where
  | talk | pads | padded | finalC | constraints | eps | triple | gammas | form | tau | commit | beta | y | coins | proof
  deriving DecidableEq

section Commit
inductive PadWire where
  | pads | row | rows | salts | tree | padded | unit
  deriving DecidableEq

def padTree : TreeWire → PadWire
  | .rows => .rows
  | .salts => .salts
  | _ => .unit

/-- **The pads' commitment**, of n = 2^d columns: a row for each, then a table's tree. -/
def padsFlow (n d : Nat) (salt : Nat → ByteArray) : Flow (Kind.type C) PadWire Unit :=
  Flow.bind .rows (.const "no rows" .rows (pure #[])) #v[] <|
  Flow.fold (n := n) .rows (fun j =>
    Flow.bind .row (.unary "pad column" .pads .elements fun (p : PadsZk) => pure (padColumn p j.val)) #v[.pads] <|
    Flow.bind .rows (.binary "add row" .rows .elements .rows fun (rows : Array (Array F128)) (row : Array F128) =>
      pure (rows.push row)) #v[.rows,.row] <|
    .ret fun _ => .rows) <|
  Flow.bind .salts (.const "pad salts" .files (pure ((Array.range n).map fun j => fitBytes 192 (salt j)))) #v[] <|
  Flow.sub (treeFlow .hm96Sha512 0 d) padTree (onto .tree) <|
  Flow.bind .padded (.unary "padded" .committed .padded fun (cm : Commit) => pure (paddedOf cm)) #v[.tree] <|
  .ret fun _ => .padded

theorem padsFlow_eval (p : PadsZk) (salt : Nat → ByteArray) (x : PadWire → Val (Kind.type C)) (hp : x .pads = ⟨.pads,p⟩) :
    Flow.eval truth (padsFlow (columns p) (Nat.log2 (columns p)) salt) x = .ok fun _ => ⟨.padded,padsCommitted p salt⟩ := by
  evaluate [padsFlow]
  rw [Flow.eval_fold truth PadWire.rows .rows (fun j rows => pure (rows.push (padColumn p j))) _ _ _ #[] (by rfl)
    (fun j rows => by evaluate [hp]; rfl),steps_pure,pushes]
  evaluate [Array.empty_append]
  rw [Flow.eval_sub,tree_eval _ _ _ _ _ _ (by rfl) (by rfl)]
  evaluate [ok_bind,onto,padsCommitted_tree]
end Commit

/-- What a phase that ends in a proof leaves: the proof, and what the prover holds after it. -/
inductive Proved where
  | proof | talk
  deriving DecidableEq

def proved (k : Kind) (r : (k.type C × Transcript) × C) : Proved → Val (Kind.type C)
  | .proof => ⟨k,r.1.1⟩
  | .talk => ⟨.talk,after_ r⟩

/-- **The inner proof** of the constraints on `.constraints`, for the pads
    on `.pads` committed as `.padded`. -/
def innerFlow (lay : PadLayout) : Flow (Kind.type C) InnerWire Proved :=
  Flow.bind2 oneDrawn .eps .talk "epsilon" (.binary "sacrifice coin" .element .talk .drawnElement
    fun (finalC : F128) (a : Talk C) => go (epsilon ch finalC) a) #v[.finalC,.talk] <|
  Flow.bind .triple (.binary "triple openings" .pads .element .message fun (p : PadsZk) (eps : F128) =>
    pure (tripleOpened lay p eps)) #v[.pads,.eps] <|
  Flow.bind .constraints (.ternary "with the triple" .constraints .element .message .constraints
    fun (cons : Array (String × Lin)) (eps : F128) (r : F128 × F128) => pure (withTriple lay cons eps r))
    #v[.constraints,.eps,.triple] <|
  Flow.bind2 manyDrawn .gammas .talk "gammas" (.ternary "batching coins" .message .constraints .talk .drawnElements
    fun (r : F128 × F128) (all : Array (String × Lin)) (a : Talk C) => go (batching ch r all.size) a)
    #v[.triple,.constraints,.talk] <|
  Flow.bind .form (.ternary "batched constraint" .constraints .elements .pads .form (batchedForm lay))
    #v[.constraints,.gammas,.pads] <|
  Flow.bind .tau (.binary "tau" .form .pads .element fun (l : Lin) (p : PadsZk) => pure (dot l.a p.mu)) #v[.form,.pads] <|
  Flow.bind .commit (.binary "tau's commitment" .element .pads .bytes fun (tau : F128) (p : PadsZk) =>
    pure (tauCommitment tau p.tauSalt)) #v[.tau,.pads] <|
  Flow.bind2 oneDrawn .beta .talk "beta" (.binary "beta coin" .bytes .talk .drawnElement
    fun (commit : ByteArray) (a : Talk C) => go (betaAfter ch commit) a) #v[.commit,.talk] <|
  Flow.bind .beta (.unary "beta is nonzero" .element .element nonzero) #v[.beta] <|
  Flow.bind .y (.binary "rows combined" .pads .element .elements fun (p : PadsZk) (beta : F128) => pure (combined p beta))
    #v[.pads,.beta] <|
  Flow.bind2 manyDrawn .coins .talk "column coins" (.binary "draw columns" .elements .talk .drawnElements
    fun (y : Array F128) (a : Talk C) => go (columnCoins ch y) a) #v[.y,.talk] <|
  Flow.bind .proof (.quaternary "sent so far" .pads .message .element .elements .innerProof
    fun (p : PadsZk) (r : F128 × F128) (tau : F128) (y : Array F128) => pure (innerSent p r tau y)) #v[.pads,.triple,.tau,.y] <|
  Flow.bind .proof (.ternary "open columns" .padded .elements .innerProof .innerProof
    fun (ic : InnerCommit) (coins : Array F128) (pr : InnerProof) => pure (openColumns ic coins pr)) #v[.padded,.coins,.proof] <|
  .ret fun | .proof => .proof | .talk => .talk

/-- **The inner proof's graph is its program**, for every layout and every list of constraints. -/
theorem innerFlow_eval (truth : Val (Kind.type C) → Option Bool) (lay : PadLayout) (p : PadsZk) (ic : InnerCommit) (finalC : F128)
    (cons : Array (String × Lin)) (s : Talk C) (x : InnerWire → Val (Kind.type C)) (hp : x .pads = ⟨.pads,p⟩)
    (hi : x .padded = ⟨.padded,ic⟩) (hf : x .finalC = ⟨.element,finalC⟩) (hc : x .constraints = ⟨.constraints,cons⟩)
    (hs : x .talk = ⟨.talk,s⟩) :
    Flow.eval truth (innerFlow ch lay) x = proved .innerProof <$> go (innerOf ch lay p ic finalC cons) s := by
  unfold innerFlow innerOf
  evaluate [Flow.eval_bind2,hp,hi,hf,hc,hs,go_bind,go_pure,go_lift]
  refine bind_congr fun _ => bind_congr fun _ => bind_congr fun _ => bind_congr fun _ => bind_congr fun _ =>
    bind_congr fun _ => congrArg Except.ok ?_
  funext w
  cases w <;> rfl

end Verity.Flock.Argument.Prover
