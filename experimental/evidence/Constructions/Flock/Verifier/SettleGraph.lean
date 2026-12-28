import evidence.Constructions.Flock.Verifier.Settle
import evidence.Constructions.Flock.Verifier.Recorded

/-! The final check as a Core dataflow: a loop over the out-of-domain
    samples, a loop over the levels and in it one over their queries, whose
    carry is the last word's weights. -/
set_option autoImplicit false
namespace Verity.Flock.Argument.Verifier
open _root_.Flock
open _root_.Flock.Transcript
open Verity.Local

variable (v : Variant)

inductive SettleWire where
  | proof | switched | lanes | levels | live | unit | point | weights | normalisers | sample | folded
  | claim | coins | rows | values | factor | sum | opened
  deriving DecidableEq

/-- A loop's one carried wire. -/
def carried (w : Array F256) (_ : Unit) : Val (Kind.type v) := ⟨.words,w⟩

def weightsReads : SettleWire → Unit ⊕ SettleWire
  | .weights => .inl ()
  | w => .inr w

def weightsLeaves : SettleWire → Option Unit
  | .weights => some ()
  | _ => none

def rowsReads : SettleWire → Unit ⊕ SettleWire
  | .rows => .inl ()
  | w => .inr w

def rowsLeaves : SettleWire → Option Unit
  | .rows => some ()
  | _ => none

/-- Out-of-domain sample i: test its dimension, add its weights. -/
def sampleFlow (ext i : Nat) : Flow (Kind.type v) SettleWire Unit :=
  Flow.bind .sample (.unary "sample" .live .sample fun (s : LState × Transcript) => pure s.1.oods[i]!) #v[.live] <|
  Flow.bind .folded (.ternary "sample fold" .words .levels .sample .folded
    fun (point : Array F256) (ls : Array (Array F256)) (o : OodCtx) => pure (oodFold point ls o)) #v[.point,.levels,.sample] <|
  Flow.bind .unit (.binary "sample dimension" .sample .folded .unit (oodDimension ext)) #v[.sample,.folded] <|
  Flow.bind .weights (.ternary "sample weights" .sample .folded .words .words
    fun (o : OodCtx) (f : Array F256 × F256) (res : Array F256) => pure (oodWeights ext o f res)) #v[.sample,.folded,.weights] <|
  .ret fun _ => .weights

/-- Query j of a level: its basis values, its factor, its weights. -/
def rowFlow (ext j : Nat) : Flow (Kind.type v) SettleWire Unit :=
  Flow.bind .values (.binary "basis values" .elements .rowClaim .elements
    fun (sv : Array F128) (cs : ConsCtx) => pure (basisValues sv cs j)) #v[.normalisers,.claim] <|
  Flow.bind .factor (.ternary "row factor" .words .elements .elements .sum
    fun (point : Array F256) (coins wh : Array F128) => pure (rowFactor point coins j wh)) #v[.folded,.coins,.values] <|
  Flow.bind .rows (.quaternary "row weights" .words .elements .sum .words .words
    fun (point : Array F256) (wh : Array F128) (c : F256) (add : Array F256) => pure (rowWeights ext point.size wh c add))
    #v[.folded,.values,.factor,.rows] <|
  .ret fun _ => .rows

/-- Level c's n queries, then their weights in the level's own. -/
def rowsFlow (ext n c : Nat) : Flow (Kind.type v) SettleWire Unit :=
  Flow.bind .claim (.unary "level" .live .rowClaim fun (s : LState × Transcript) => pure s.1.conss[c]!) #v[.live] <|
  Flow.bind .folded (.binary "level fold" .levels .rowClaim .words
    fun (ls : Array (Array F256)) (cs : ConsCtx) => pure (rowPoint ls cs)) #v[.levels,.claim] <|
  Flow.bind .unit (.binary "level dimension" .rowClaim .words .unit (rowDimension ext)) #v[.claim,.folded] <|
  Flow.bind .coins (.unary "row coins" .rowClaim .elements fun (cs : ConsCtx) => pure (eqTable cs.alpha)) #v[.claim] <|
  Flow.bind .rows (.const "no rows" .words (pure (Array.replicate (2 ^ ext) 0))) #v[] <|
  Flow.rounds (n := n) (fun j => rowFlow v ext j.val) rowsReads (fun _ => .rows) rowsLeaves <|
  Flow.bind .weights (.quaternary "level weights" .levels .rowClaim .words .words .words
    fun (ls : Array (Array F256)) (cs : ConsCtx) (add res : Array F256) => pure (levelWeights ext ls cs add res))
    #v[.levels,.claim,.rows,.weights] <|
  .ret fun _ => .weights

/-- The final check of the opening at the batched claim. -/
def settleFlow (sch : _root_.Flock.Schedule) : Flow (Kind.type v) SettleWire Unit :=
  let ext := lastSize sch
  Flow.bind .point (.binary "point" .lanes .levels .words
    fun (l : Lanes) (ls : Array (Array F256)) => pure (pointOf l.1 ls)) #v[.lanes,.levels] <|
  Flow.bind .unit (.unary "point dimension" .words .unit (pointDimension sch.n ext)) #v[.point] <|
  Flow.bind .weights (.ternary "basis residual" .switched .words .levels .words
    fun (sw : (F128 × Array Switched) × Transcript) (point : Array F256) (ls : Array (Array F256)) =>
      basisResidual (basis sw.1.2) ext point ls) #v[.switched,.point,.levels] <|
  Flow.rounds (n := oodCount sch) (fun i => sampleFlow v ext i.val) weightsReads (fun _ => .weights) weightsLeaves <|
  Flow.bind .normalisers (.const "normalisers" .elements (pure (svTable (sch.n + 1)))) #v[] <|
  Flow.rounds (n := rowCount sch) (fun c => rowsFlow v ext (queryCount (lvl sch c.val)) c.val) weightsReads
    (fun _ => .weights) weightsLeaves <|
  Flow.bind .sum (.binary "word sum" .proof .words .sum
    fun (p : v.Proof) (res : Array F256) => pure (wordSum ext (ligeritoOf v p) res)) #v[.proof,.weights] <|
  Flow.bind .unit (.binary "final equation" .sum .live .unit
    fun (lhs : F256) (s : LState × Transcript) => finalEquation lhs s.1) #v[.sum,.live] <|
  Flow.bind .unit (.binary "nothing left" .proof .live .unit
    fun (p : v.Proof) (s : LState × Transcript) => nothingLeft (ligeritoOf v p) s.1) #v[.proof,.live] <|
  Flow.bind .opened (.quaternary "level 0's record" .switched .proof .lanes .live .opened
    fun (sw : (F128 × Array Switched) × Transcript) (p : v.Proof) (l : Lanes) (s : LState × Transcript) =>
      pure (levelZero sw.1.1 (ligeritoOf v p) l s.1,s.2)) #v[.switched,.proof,.lanes,.live] <|
  .ret fun _ => .opened

section Evaluation
variable (t : Val (Kind.type v) → Option Bool) (x : SettleWire → Val (Kind.type v)) (s : LState × Transcript)
  (levels : Array (Array F256))

theorem sample_eval (ext i : Nat) (point res : Array F256) (hs : x .live = ⟨.live,s⟩) (hl : x .levels = ⟨.levels,levels⟩)
    (hp : x .point = ⟨.words,point⟩) :
    Flow.eval t (sampleFlow v ext i) (Sum.elim (carried v res) x ∘ weightsReads) =
      carried v <$> oodStep ext point levels s.1.oods[i]! res := by
  evaluate [sampleFlow,weightsReads,carried,Sum.elim_inl,Sum.elim_inr,hs,hl,hp,oodStep]
  rfl

theorem row_eval (ext j : Nat) (sv coins : Array F128) (cs : ConsCtx) (point add : Array F256)
    (hn : x .normalisers = ⟨.elements,sv⟩) (hc : x .claim = ⟨.rowClaim,cs⟩) (hp : x .folded = ⟨.words,point⟩)
    (hw : x .coins = ⟨.elements,coins⟩) :
    Flow.eval t (rowFlow v ext j) (Sum.elim (carried v add) x ∘ rowsReads) =
      carried v <$> rowStep ext sv cs point coins j add := by
  evaluate [rowFlow,rowsReads,carried,Sum.elim_inl,Sum.elim_inr,hn,hc,hp,hw,rowStep]
  rfl

theorem rows_eval (ext n c : Nat) (sv : Array F128) (res : Array F256) (hs : x .live = ⟨.live,s⟩)
    (hl : x .levels = ⟨.levels,levels⟩) (hn : x .normalisers = ⟨.elements,sv⟩) (count : (s.1.conss[c]!).pos.size = n) :
    Flow.eval t (rowsFlow v ext n c) (Sum.elim (carried v res) x ∘ weightsReads) =
      carried v <$> levelStep ext sv levels s.1.conss[c]! res := by
  subst count
  evaluate [rowsFlow,weightsReads,carried,Sum.elim_inl,Sum.elim_inr,hs,hl,levelStep]
  refine bind_congr fun _ => ?_
  rw [Flow.eval_rounds t (carried v) (rowStep ext sv s.1.conss[c]! (rowPoint levels s.1.conss[c]!) (eqTable s.1.conss[c]!.alpha))
    _ _ _ _ _ _ (Array.replicate (2 ^ ext) 0) (by funext w; rfl)
    (fun j add => by exact row_eval v t _ ext _ sv _ _ _ add hn rfl rfl rfl)]
  refine bind_congr fun add => ?_
  evaluate [rowsLeaves,carried,weightsReads,Sum.elim_inl,Sum.elim_inr,hl]
  rfl

/-- The graph is the deployed final check, on a state as large as the schedule says. -/
theorem settleFlow_eval (sch : _root_.Flock.Schedule) (p : v.Proof) (sw : (F128 × Array Switched) × Transcript)
    (l : Lanes) (held : Recorded sch s.1) (hp : x .proof = ⟨.proof,p⟩) (hw : x .switched = ⟨.switched,sw⟩)
    (hl : x .lanes = ⟨.lanes,l⟩) (hv : x .levels = ⟨.levels,levels⟩) (hs : x .live = ⟨.live,s⟩) :
    Flow.eval t (settleFlow v sch) x =
      (fun d _ => (⟨.opened,(d.1.1,d.2)⟩ : Val (Kind.type v))) <$>
        go (settle sch sw.1.1 (ligeritoOf v p) (basis sw.1.2) l levels) s := by
  rw [settle_eq]
  have read : ∀ {α : Type} (f : LState → LM α), go (get >>= f) s = go (f s.1) s := fun _ => rfl
  simp only [read,go_bind,go_demand]
  evaluate [settleFlow,hp,hw,hl,hv,hs,settleCheck,go_pure]
  refine bind_congr fun _ => bind_congr fun res => ?_
  rw [Flow.eval_rounds t (carried v) (fun i => oodStep (lastSize sch) (pointOf l.1 levels) levels s.1.oods[i]!)
    _ _ _ _ _ _ res (by funext w; rfl) (fun i res => by exact sample_eval v t _ s levels _ _ _ res hs hv rfl),held.oods]
  refine bind_congr fun res => ?_
  evaluate [weightsLeaves,carried,hp,hw,hl,hv,hs]
  rw [Flow.eval_rounds t (carried v) (fun c => levelStep (lastSize sch) (svTable (sch.n + 1)) levels s.1.conss[c]!)
    _ _ _ _ _ _ res (by funext w; rfl)
    (fun c res => by exact rows_eval v t _ s levels _ _ _ _ res hs hv rfl (held.queries _ c.isLt)),held.rows]
  refine bind_congr fun res => ?_
  evaluate [weightsLeaves,carried,hp,hw,hl,hv,hs]
  rfl
end Evaluation

end Verity.Flock.Argument.Verifier
