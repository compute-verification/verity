import evidence.Constructions.Flock.Verifier.Inner
import evidence.Constructions.Flock.Verifier.LanePhase
import evidence.Constructions.Flock.Verifier.MerkleCheck
import evidence.Constructions.Flock.Verifier.SumcheckGraph

/-! The inner proof as a Core dataflow, after level 0's lane phase. The lane
    rounds and the columns are loops, and a column climbs the path a Merkle
    query climbs. -/
set_option autoImplicit false
namespace Verity.Flock.Argument.Verifier
open _root_.Flock
open _root_.Flock.Transcript
open _root_.Flock.Zk (Lin Lin2 PadLayout InnerProof L0Rec Q)
open Verity.Local

variable (v : Variant)

inductive InnerWire where
  | proof | reduced | opened | transcript | lane | inner | forms | unit | drawn | eps | gammas | form | beta | words | positions
  deriving DecidableEq

/-- Column k: its position and values, the codeword's equation, its path. -/
def columnFlow (lay : PadLayout) (k : Nat) : Flow (Kind.type v) QueryWire Empty :=
  Flow.bind .position (.unary "position" .indices .index fun (ps : Array Nat) => pure ps[k]!) #v[.positions] <|
  Flow.bind .pair (.unary "column" .inner .message fun (pr : InnerProof) => pure pr.opened[k]!) #v[.inner] <|
  Flow.bind .unit (.quaternary "column equation" .inner .element .index .message .unit
    fun (pr : InnerProof) (beta : F128) (j : Nat) (ab : F128 × F128) => columnOk pr beta j ab)
    #v[.inner,.coin,.position,.pair] <|
  Flow.bind .siblings (.unary "path" .inner .files fun (pr : InnerProof) => pure pr.paths[k]!) #v[.inner] <|
  Flow.bind .unit (.unary "path depth" .files .unit (pathDepthOk (innerDepth lay))) #v[.siblings] <|
  Flow.bind .digest (.binary "leaf" .inner .message .bytes fun (pr : InnerProof) (ab : F128 × F128) =>
    pure (columnLeaf pr k ab)) #v[.inner,.pair] <|
  pathFlow v .hm96Sha512 (innerDepth lay) 0 <|
  Flow.bind .unit (.ternary "root" .inner .index .bytes .unit columnRootOk) #v[.inner,.position,.digest] <|
  .ret Empty.elim

def columnReads : QueryWire → Empty ⊕ InnerWire
  | .inner => .inr .inner
  | .coin => .inr .beta
  | .positions => .inr .positions
  | _ => .inr .unit

/-- Lane round j. -/
def maskedLaneFlow (lay : PadLayout) (j : Nat) : Flow (Kind.type v) InnerWire Unit :=
  Flow.bind .lane (.ternary "lane round" .proof .opened .lane .lane
    fun (p : v.Proof) (o : L0Rec × Transcript) (claim : Lin2) =>
      pure (maskedLaneRound lay j (v.inner p).ligerito.messages[j]! o.1.challenges[j]! claim)) #v[.proof,.opened,.lane] <|
  .ret fun _ => .lane

def maskedLaneReads : InnerWire → Unit ⊕ InnerWire
  | .lane => .inl ()
  | w => .inr w

def maskedLaneLeaves : InnerWire → Option Unit
  | .lane => some ()
  | _ => none

/-- The constraints, then the inner proof that they hold. -/
def closeFlow (c : Closing v.Proof v.Value) (st : Setup) (sch : _root_.Flock.Schedule) :
    Flow (Kind.type v) InnerWire Unit :=
  let lay := c.layout st sch
  Flow.bind .unit (.binary "lane record" .proof .opened .unit fun (p : v.Proof) (o : L0Rec × Transcript) =>
    maskedLaneShape lay o.1 (v.inner p).ligerito) #v[.proof,.opened] <|
  Flow.bind .lane (.binary "lane claim" .proof .opened .lane fun (p : v.Proof) (o : L0Rec × Transcript) =>
    pure (maskedLaneClaim lay o.1 (v.inner p).ligerito)) #v[.proof,.opened] <|
  Flow.rounds (n := lay.k0) (fun j => maskedLaneFlow v lay j.val) maskedLaneReads (fun _ => .lane) maskedLaneLeaves <|
  Flow.bind .forms (.ternary "lane end" .proof .opened .lane .forms
    fun (p : v.Proof) (o : L0Rec × Transcript) (claim : Lin2) => pure (maskedLaneEnd lay o.1 (c.level0 p) claim))
    #v[.proof,.opened,.lane] <|
  Flow.bind .forms (.ternary "constraints" .proof .reduced .forms .forms
    fun (p : v.Proof) (r : Reduced v.Value) (lanes : Array (String × Lin)) => pure (c.constraints st sch p r ++ lanes))
    #v[.proof,.reduced,.forms] <|
  Flow.bind .inner (.unary "inner proof" .proof .inner fun (p : v.Proof) => pure (c.inner p)) #v[.proof] <|
  Flow.bind .unit (.unary "inner shape" .inner .unit (innerShape lay)) #v[.inner] <|
  Flow.bind .drawn (.binary "sacrifice coin" .proof .transcript .drawnElement fun (p : v.Proof) (t : Transcript) =>
    (sacrificeCoin (v.inner p).zerocheck.finalC).run t) #v[.proof,.transcript] <|
  split v "epsilon" .drawnElement .element Prod.fst Prod.snd .drawn .eps .transcript <|
  Flow.bind .forms (.ternary "triple" .forms .element .inner .forms
    fun (cs : Array (String × Lin)) (eps : F128) (pr : InnerProof) =>
      pure (cs ++ _root_.Flock.Zk.triple lay eps pr.rho pr.sigma)) #v[.forms,.eps,.inner] <|
  Flow.bind .drawn (.ternary "batching coins" .inner .forms .transcript .drawnElements
    fun (pr : InnerProof) (cs : Array (String × Lin)) (t : Transcript) => (batchCoins pr cs).run t)
    #v[.inner,.forms,.transcript] <|
  split v "gamma" .drawnElements .elements Prod.fst Prod.snd .drawn .gammas .transcript <|
  Flow.bind .form (.binary "batched constraint" .forms .elements .form
    fun (cs : Array (String × Lin)) (gammas : Array F128) => pure (batched lay cs gammas)) #v[.forms,.gammas] <|
  Flow.bind .drawn (.binary "tau coin" .inner .transcript .drawnElement fun (pr : InnerProof) (t : Transcript) =>
    (tauCoin pr).run t) #v[.inner,.transcript] <|
  split v "beta" .drawnElement .element Prod.fst Prod.snd .drawn .beta .transcript <|
  Flow.bind .unit (.unary "beta nonzero" .element .unit tauCoinOk) #v[.beta] <|
  Flow.bind .drawn (.binary "column coins" .inner .transcript .drawnElements fun (pr : InnerProof) (t : Transcript) =>
    (columnCoins pr).run t) #v[.inner,.transcript] <|
  split v "column words" .drawnElements .elements Prod.fst Prod.snd .drawn .words .transcript <|
  Flow.bind .positions (.unary "columns" .elements .indices fun (ws : Array F128) => pure (columns lay ws)) #v[.words] <|
  Flow.bind .unit (.unary "tau" .inner .unit tauOk) #v[.inner] <|
  Flow.bind .unit (.ternary "batched equation" .inner .form .element .unit batchOk) #v[.inner,.form,.beta] <|
  Flow.rounds (S := Empty) (n := Q) (fun k => columnFlow v lay k.val) columnReads Empty.elim (fun _ => none) <|
  .ret fun _ => .transcript

theorem list_of_path (path : Array ByteArray) (n : Nat) (size : path.size = n) :
    ((List.range' 0 n).map fun i => path[0+i]!) = path.toList := by
  subst size
  apply List.ext_getElem
  · simp
  · intro i a b
    simp at a
    simp [a]

theorem column_eval (lay : PadLayout) (pr : InnerProof) (beta : F128) (qs : Array Nat) (k : Nat)
    (x : QueryWire → Val (Kind.type v)) (hi : x .inner = ⟨.inner,pr⟩) (hc : x .coin = ⟨.element,beta⟩)
    (hp : x .positions = ⟨.indices,qs⟩) :
    Flow.eval (truth v) (columnFlow v lay k) x = (fun _ => Empty.elim) <$> columnCheck lay pr beta qs k := by
  evaluate [columnFlow,columnCheck,hi,hc,hp]
  refine bind_congr fun _ => ?_
  unfold pathDepthOk unlessRefused
  by_cases d : ((pr.paths[k]!).size == innerDepth lay) = true
  · simp only [d,↓reduceIte,pure_bind]
    rw [path_eval v .hm96Sha512 _ 0 _ _ (columnLeaf pr k pr.opened[k]!) qs[k]! pr.paths[k]! (by rfl) (by rfl) (by rfl),
      list_of_path _ _ (by simpa using d)]
    evaluate [hi]
    exact bind_congr fun _ => congrArg Except.ok (funext fun i => i.elim)
  · simp only [d]
    rfl

theorem closeFlow_eval (c : Closing v.Proof v.Value) (closing : v.closing = some c) (st : Setup)
    (sch : _root_.Flock.Schedule) (p : v.Proof) (r : Reduced v.Value) (o : L0Rec × Transcript) (t : Transcript)
    (x : InnerWire → Val (Kind.type v)) (hp : x .proof = ⟨.proof,p⟩) (hr : x .reduced = ⟨.reduced,r⟩)
    (ho : x .opened = ⟨.opened,o⟩) (ht : x .transcript = ⟨.transcript,t⟩) :
    Flow.eval (truth v) (closeFlow v c st sch) x =
      (fun d _ => (⟨.transcript,d.2⟩ : Val (Kind.type v))) <$> (v.close st sch p r o.1).run t := by
  unfold Variant.close
  simp only [closing,verifyInner_eq,innerProof,ligeritoConstraints_eq,lanePhase]
  evaluate [closeFlow,split,hp,hr,ho,ht,StateT.run_bind,steps_run,lift_run]
  refine bind_congr fun _ => ?_
  rw [Flow.eval_rounds (truth v) (fun (claim : Lin2) (_ : Unit) => (⟨.lane,claim⟩ : Val (Kind.type v)))
    (fun j claim => pure (maskedLaneRound (c.layout st sch) j (v.inner p).ligerito.messages[j]! o.1.challenges[j]! claim))
    _ _ _ _ _ _ (maskedLaneClaim (c.layout st sch) o.1 (v.inner p).ligerito) (by rfl)
    (fun j claim => by
      evaluate [maskedLaneFlow,maskedLaneReads,Sum.elim_inl,Sum.elim_inr,hp,ho]
      rfl)]
  evaluate [maskedLaneLeaves,split,hp,hr,ho,ht,StateT.run_bind,steps_run,lift_run]
  refine bind_congr fun _ => bind_congr fun _ => bind_congr fun eps => bind_congr fun gammas => bind_congr fun beta =>
    bind_congr fun _ => bind_congr fun ws => bind_congr fun _ => bind_congr fun _ => ?_
  let step : Nat → Unit → V Unit := fun k _ => columnCheck (c.layout st sch) (c.inner p) beta.1 (columns (c.layout st sch) ws.1) k
  have still := steps_map (m := V) (fun u : Unit => (u,ws.2)) Q () step
    (fun k (s : Unit × Transcript) => step k s.1 >>= fun a => pure (a,s.2)) fun _ _ => (map_eq_pure_bind ..).symm
  refine Eq.trans ?_ (congrArg (fun d => (fun (d : Unit × Transcript) _ => (⟨.transcript,d.2⟩ : Val (Kind.type v))) <$> d) still).symm
  rw [Flow.eval_rounds (truth v) (fun _ => Empty.elim) step _ _ _ _ _ _ () (by funext i; exact i.elim)
    (fun k _ => by exact column_eval v _ (c.inner p) beta.1 (columns (c.layout st sch) ws.1) _ _ (by rfl) (by rfl) (by rfl))]
  evaluate []
  rfl

end Verity.Flock.Argument.Verifier
