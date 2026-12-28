import evidence.Constructions.Flock.Verifier.LevelEnds
import evidence.Constructions.Flock.Verifier.SettleGraph

/-! The opening as a Core dataflow: level 0's lane rounds and queries, a loop
    over the levels above, then the final check. Plain and masked Flock run
    this graph; a hidden level 0 is `v.blinding`. -/
set_option autoImplicit false
namespace Verity.Flock.Argument.Verifier
open _root_.Flock
open _root_.Flock.Transcript
open _root_.Flock.Zk (Level0 L0Rec)
open Verity.Local

variable (v : Variant)

/-- What a level passes on: the coins of every level so far, and the state. -/
inductive LevelCarry where
  | levels | live
  deriving DecidableEq

def queriedLeaves : OpeningWire → Option Queried
  | .queries => some .queries
  | .sum => some .sum
  | .live => some .live
  | _ => none

/-- One level's cap and rows, then its queries. -/
def openLevel {O : Type} (ms : MerkleScheme) (lv : Level) (lanes : Nat) (width : Array F128 → Nat)
    (cap : v.Proof → Array ByteArray) (rows : LigeritoProof → LevelProof) (rest : Flow (Kind.type v) OpeningWire O) :
    Flow (Kind.type v) OpeningWire O :=
  Flow.bind .cap (.unary "cap" .proof .files fun (p : v.Proof) => pure (cap p)) #v[.proof] <|
  Flow.bind .openings (.unary "openings" .proof .openings fun (p : v.Proof) => pure (rows (ligeritoOf v p))) #v[.proof] <|
  Flow.sub (queriesFlow v ms lv lanes width) id queriedLeaves rest

/-- Batch the enforced sum into the claim. -/
def batchSum {O : Type} (name : String) (x : LigeritoProof → F256 → Queries → LM Unit)
    (rest : Flow (Kind.type v) OpeningWire O) : Flow (Kind.type v) OpeningWire O :=
  Flow.bind .live (.quaternary name .proof .sum .queries .live .live
    fun (p : v.Proof) (e : F256) (q : Queries) (s : LState × Transcript) => after_ <$> go (x (ligeritoOf v p) e q) s)
    #v[.proof,.sum,.queries,.live] rest

/-- Level i+1 of the schedule. -/
def levelsFlow (ms : MerkleScheme) (sch : _root_.Flock.Schedule) (i : Nat) : Flow (Kind.type v) OpeningWire LevelCarry :=
  let ext := remaining sch i - 4
  let R := sch.levels.size - 1
  let last : Flow (Kind.type v) OpeningWire LevelCarry :=
    Flow.bind .levels (.binary "extend levels" .levels .lanes .levels
      fun (ls : Array (Array F256)) (l : Lanes) => pure (ls.push l.1)) #v[.levels,.lanes] <|
    .ret fun | .levels => .levels | .live => .live
  Flow.bind .unit (.const "variables left" .unit
    (if remaining sch i < 4 then throw "ligerito: split_dim < k" else pure ())) #v[] <|
  lanesFlow v (fun _ => none) 4 (fun _ => false) <|
  if i + 1 < R then
    nextFlow v (fun p => p.recursiveCaps[i+1]!) (ext + 1) (i + 1) <|
    openLevel v ms (lvl sch (i+1)) (2 ^ (lvl sch (i+1)).lanes) Array.size (fun p => (ligeritoOf v p).recursiveCaps[i]!)
      (fun p => p.recursiveProofs[i]!) <|
    batchSum v "batch" (fun p e q => batch p e ext (i + 1) q) <|
    Flow.bind .unit (.const "lanes left" .unit
      (if ext + 1 < 4 then throw "ligerito: split_dim < lanes" else pure ())) #v[] last
  else
    wordFlow v ext <|
    openLevel v ms (lvl sch R) (2 ^ (lvl sch R).lanes) Array.size (fun p => (ligeritoOf v p).recursiveCaps[i]!)
      finalOpenings <|
    batchSum v "batch last" (fun p e q => batchLast p e ext R q) last

def levelWires (r : (Array (Array F256) × LState) × Transcript) : LevelCarry → Val (Kind.type v)
  | .levels => ⟨.levels,r.1.1⟩
  | .live => ⟨.live,after_ r⟩

def levelReads : OpeningWire → LevelCarry ⊕ OpeningWire
  | .levels => .inl .levels
  | .live => .inl .live
  | w => .inr w

def levelCarry : LevelCarry → OpeningWire
  | .levels => .levels
  | .live => .live

def levelLeaves : OpeningWire → Option LevelCarry
  | .levels => some .levels
  | .live => some .live
  | _ => none

theorem level_step (ms : MerkleScheme) (sch : _root_.Flock.Schedule) (i : Nat) (p : v.Proof)
    (r : (Array (Array F256) × LState) × Transcript) (x : OpeningWire → Val (Kind.type v)) (hp : x .proof = ⟨.proof,p⟩) :
    Flow.eval (truth v) (levelsFlow v ms sch i) (Sum.elim (levelWires v r) x ∘ levelReads) =
      levelWires v <$> go (levelRound ms sch (ligeritoOf v p) i r.1.1) (after_ r) := by
  unfold levelsFlow levelRound fourLanes
  evaluate [go_bind,go_demand]
  refine bind_congr fun _ => ?_
  rw [lanes_eval v (truth v) _ 4 _ _ p (after_ r) _ (by exact hp) (by rfl)]
  refine bind_congr fun lanes => ?_
  by_cases h : i + 1 < sch.levels.size - 1
  · simp only [h,↓reduceIte,openLevel,batchSum]
    rw [next_eval v _ _ _ _ p (after_ lanes) _ (by exact hp) (by rfl)]
    evaluate [Flow.eval_sub,go_bind,go_demand,go_pure,levelReads,Sum.elim_inr,hp,laneLeaves,laneWires]
    refine bind_congr fun s => ?_
    rw [queries_eval v ms _ _ _ p (after_ s) _ _ lanes.1.1 _ (by exact hp) (by rfl) (by rfl) (by rfl) (by rfl)]
    evaluate [queriedLeaves,queried,levelReads,Sum.elim_inl,Sum.elim_inr,hp,laneLeaves,laneWires,levelWires]
    refine bind_congr fun q => bind_congr fun b => bind_congr fun _ => congrArg Except.ok ?_
    funext w
    cases w <;> rfl
  · simp only [h,↓reduceIte,openLevel,batchSum]
    rw [word_eval v _ _ p (after_ lanes) _ (by exact hp) (by rfl)]
    evaluate [Flow.eval_sub,go_bind,go_demand,go_pure,levelReads,Sum.elim_inr,hp,laneLeaves,laneWires]
    refine bind_congr fun s => ?_
    rw [queries_eval v ms _ _ _ p (after_ s) _ _ lanes.1.1 _ (by exact hp) (by rfl) (by rfl) (by rfl) (by rfl)]
    evaluate [queriedLeaves,queried,levelReads,Sum.elim_inl,Sum.elim_inr,hp,laneLeaves,laneWires,levelWires]
    refine bind_congr fun q => bind_congr fun b => congrArg Except.ok ?_
    funext w
    cases w <;> rfl

/-- The lanes a hidden level 0 adds to its rows, and those its sum folds. -/
def Variant.rowLanes (lv : Level) : Nat := 2 ^ lv.lanes + match v.blinding with
  | none => 0
  | some _ => _root_.Flock.Zk.EXTRA_LANES

def Variant.sumLanes (lv : Level) (row : Array F128) : Nat := match v.blinding with
  | none => row.size
  | some _ => 2 ^ lv.lanes

theorem row_lanes (tPad r : Nat) (p : v.Proof) (lv : Level) :
    2 ^ lv.lanes + extraLanes (v.hide tPad r p) = v.rowLanes lv := by
  unfold extraLanes Variant.hide Variant.rowLanes
  cases v.blinding <;> rfl

theorem sum_lanes (tPad r : Nat) (p : v.Proof) (lv : Level) : foldedLanes (v.hide tPad r p) lv = v.sumLanes lv := by
  funext row
  unfold foldedLanes Variant.hide Variant.sumLanes
  cases v.blinding <;> rfl

def settleReads : SettleWire → OpeningWire
  | .proof => .proof
  | .switched => .switched
  | .lanes => .lanes
  | .levels => .levels
  | .live => .live
  | _ => .unit

def settleLeaves : OpeningWire → Option Unit
  | .opened => some ()
  | _ => none

/-- The opening of repetition r at the batched claim. -/
def openingFlow (ms : MerkleScheme) (sch : _root_.Flock.Schedule × Nat) (r : Nat) :
    Flow (Kind.type v) OpeningWire Unit :=
  let lv := lvl sch.1 0
  let hide := v.hide sch.2 r
  Flow.bind .live (.binary "opening start" .proof .switched .live
    fun (p : v.Proof) (sw : (F128 × Array Switched) × Transcript) =>
      (fun t => (openingInit sw.1.1,t.2)) <$> (openingStart (hide p) sw.1.1 (v.inner p).cap (ligeritoOf v p)).run sw.2)
    #v[.proof,.switched] <|
  advance v "first sample" (fun p => firstSample p sch.1.n) <|
  lanesFlow v hide sch.1.k0 (fun j => j + 1 == sch.1.k0) <|
  nextFlow v (fun p => p.recursiveCaps[0]!) (remaining sch.1 0) 0 <|
  openLevel v ms lv (v.rowLanes lv) (v.sumLanes lv) (fun p => (v.inner p).cap) (fun p => p.initialProof) <|
  hiddenFlow v lv r <|
  batchSum v "batch" (fun p e q => batch p e (sch.1.n - sch.1.k0) 0 q) <|
  Flow.bind .levels (.const "no levels" .levels (pure #[])) #v[] <|
  Flow.rounds (n := sch.1.levels.size - 1) (fun i => levelsFlow v ms sch.1 i.val) levelReads levelCarry levelLeaves <|
  Flow.sub (settleFlow v sch.1) settleReads settleLeaves <|
  .ret fun _ => .opened

/-- The state an accepted opening brings to its final check. -/
theorem opening_records (hide : Option Level0) (ms : MerkleScheme) (sch : _root_.Flock.Schedule) (T : F128) (t : Transcript)
    (p : LigeritoProof) (cap : Array ByteArray) (rows : LevelProof) (lanes : Nat) (width : Array F128 → Nat)
    (sum : Lanes → Queries × F256 → F256)
    {first lanesLeft next left batched levels}
    (h₁ : go (firstSample p sch.n) (openingInit T,t) = .ok first)
    (h₂ : go (steps (fun j => laneRound hide p (j + 1 == sch.k0)) sch.k0 (#[],(0,0))) (after_ first) = .ok lanesLeft)
    (h₃ : go (nextLevel p p.recursiveCaps[0]! (remaining sch 0) 0) (after_ lanesLeft) = .ok next)
    (h₄ : go (queries ms p (lvl sch 0) cap rows lanes width lanesLeft.1.1.1) (after_ next) = .ok left)
    (h₅ : go (batch p (sum lanesLeft.1.1 left.1.1) (sch.n - sch.k0) 0 left.1.1.1) (after_ left) = .ok batched)
    (h₆ : go (steps (levelRound ms sch p) (sch.levels.size - 1) #[]) (after_ batched) = .ok levels) :
    Recorded sch levels.1.2 := by
  refine recorded sch T _ ?_
  have a := records_first p _ sch.n first h₁
  have b := records_quiet _ (fun _ _ _ => records_lane p _ hide _ _) _ _ _ h₂
  have c := records_next p _ _ _ _ _ h₃
  have d := records_queries p _ ms _ _ _ _ _ _ _ h₄
  have e := records_batch p _ _ _ _ _ _ h₅
  have f := records_steps _ _ _ _ (fun i levels s below => records_level p s ms sch i below levels) _ _ h₆
  rw [queries_count p _ _ _ _ _ _ _ _ _ h₄] at e
  have all := ((((a.trans b).trans c).trans d).trans e).trans f
  simpa using all

theorem openingFlow_eval (ms : MerkleScheme) (sch : _root_.Flock.Schedule × Nat) (r : Nat) (p : v.Proof)
    (sw : (F128 × Array Switched) × Transcript) (x : OpeningWire → Val (Kind.type v))
    (hp : x .proof = ⟨.proof,p⟩) (hs : x .switched = ⟨.switched,sw⟩) :
    Flow.eval (truth v) (openingFlow v ms sch r) x =
      (fun o _ => (⟨.opened,o⟩ : Val (Kind.type v))) <$>
        (opening (v.hide sch.2 r p) ms sch.1 sw.1.1 (v.inner p).cap (ligeritoOf v p) (basis sw.1.2)).run sw.2 := by
  unfold openingFlow opening
  have body : ∀ (x : LM L0Rec) (s : LState) (t : Transcript),
      ((fun r => r.1) <$> x.run s : TM L0Rec).run t = (fun d => (d.1.1,d.2)) <$> go x (s,t) := by
    intro x s t
    simp only [go,StateT.run_map]
  rw [StateT.run_bind]
  simp only [body]
  unfold openingBody
  simp only [go_bind,row_lanes,sum_lanes]
  evaluate [advance,hp,hs]
  refine bind_congr fun t => bind_congr_ok fun s h₁ => ?_
  refine (lanes_eval v (truth v) _ sch.1.k0 _ _ p (after_ s) _ (by exact hp) (by rfl)).trans ?_
  refine bind_congr_ok fun lanes h₂ => ?_
  rw [next_eval v _ _ _ _ p (after_ lanes) _ (by exact hp) (by rfl)]
  evaluate [openLevel,Flow.eval_sub,laneLeaves,laneWires,hp]
  refine bind_congr_ok fun s h₃ => ?_
  rw [queries_eval v ms _ _ _ p (after_ s) _ _ lanes.1.1 _ (by exact hp) (by rfl) (by rfl) (by rfl) (by rfl)]
  simp only [map_eq_pure_bind,bind_assoc,pure_bind]
  refine bind_congr_ok fun q h₄ => ?_
  refine hidden_eval v _ sch.2 r _ p _ lanes.1.1 q.1.1.1 q.1.1.2 (queries_count _ _ _ _ _ _ _ _ _ _ h₄) _ _
    (by exact hp) (by rfl) (by rfl) (by rfl) (by rfl) fun y summed kept => ?_
  have y₁ : y .proof = ⟨.proof,p⟩ := (kept _ (by simp)).trans hp
  have y₂ : y .switched = ⟨.switched,sw⟩ := (kept _ (by simp)).trans hs
  have y₃ : y .lanes = ⟨.lanes,lanes.1.1⟩ := kept _ (by simp)
  have y₄ : y .queries = ⟨.queries,q.1.1.1⟩ := kept _ (by simp)
  have y₅ : y .live = ⟨.live,after_ q⟩ := kept _ (by simp)
  evaluate [batchSum,summed,y₁,y₄,y₅]
  refine bind_congr_ok fun b h₅ => ?_
  refine (Flow.eval_rounds (truth v) (levelWires v)
    (fun i r => go (levelRound ms sch.1 (ligeritoOf v p) i r.1.1) (after_ r)) _ _ _ _ _ _ ((#[],(after_ b).1),(after_ b).2)
    (by funext w; cases w <;> rfl) (fun i r => by exact level_step v ms sch.1 _ p r _ y₁)).trans ?_
  rw [go_steps]
  refine bind_congr_ok fun ls h₆ => ?_
  rw [← go_steps] at h₆
  have held := opening_records (v.hide sch.2 r p) ms sch.1 sw.1.1 t.2 (ligeritoOf v p) _ _ _ _
    (fun l q => withHidden (v.hide sch.2 r p) (lvl sch.1 0) (ligeritoOf v p).initialProof l.2 q.1 q.2) h₁ h₂ h₃ h₄ h₅ h₆
  rw [Flow.eval_sub,settleFlow_eval v (truth v) _ (after_ ls) ls.1.1 sch.1 p sw lanes.1.1 held (by exact y₁) (by exact y₂)
    (by exact y₃) (by rfl) (by rfl)]
  evaluate [settleLeaves]
  rfl

end Verity.Flock.Argument.Verifier
