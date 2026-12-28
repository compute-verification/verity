import evidence.Constructions.Flock.Verifier.Opening

/-! The final check in its parts. The weights of the last word start from the
    basis's residual; each out-of-domain sample and each level's queries add
    their own; then one equation ties the word to the claim. -/
set_option autoImplicit false
namespace Verity.Flock.Argument.Verifier
open _root_.Flock
open _root_.Flock.Transcript
open _root_.Flock.Zk (L0Rec)
open Verity.Local

/-- Every challenge but the levels' first ones. -/
def pointOf (initCh : Array F256) (levels : Array (Array F256)) : Array F256 :=
  levels.foldl (fun acc l => acc ++ l.extract 1 l.size) initCh

/-- The factor the first challenges of the levels from a on leave. -/
def scaleFrom (levels : Array (Array F256)) (a : Nat) : F256 :=
  let heads := levels.map (fun l => l[0]!)
  (heads.extract a heads.size).foldl (fun acc c => acc * cff c) (1 : F256)

def pointDimension (n ext : Nat) (point : Array F256) : V Unit :=
  if point.size + ext != n then throw "ligerito: |orig| + ext ≠ n" else pure ()

def basisResidual (basisAt : Array F256 → Nat → Array F256) (ext : Nat) (point : Array F256)
    (levels : Array (Array F256)) : V (Array F256) :=
  if (basisAt point ext).size != 2 ^ ext then throw "ligerito: basis residual length"
  else pure ((basisAt point ext).map (· * scaleFrom levels 0))

/-- The challenges an out-of-domain sample is folded at, and their factor. -/
def oodFold (point : Array F256) (levels : Array (Array F256)) (o : OodCtx) : Array F256 × F256 :=
  match o.split with
  | none => (point,scaleFrom levels 0)
  | some s => (levels.extract s levels.size |>.foldl (fun acc l => if acc.isEmpty then l else acc ++ l.extract 1 l.size) #[],
      scaleFrom levels (s + 1))

def oodDimension (ext : Nat) (o : OodCtx) (f : Array F256 × F256) : V Unit :=
  if o.z.size != f.1.size + ext then throw "ligerito: ood dimension" else pure ()

/-- Add a sample's weights. -/
def oodWeights (ext : Nat) (o : OodCtx) (f : Array F256 × F256) (res : Array F256) : Array F256 :=
  let head := (Array.range f.1.size).foldl (fun acc t => acc * ((1 : F256) + F256.ofF o.z[t]! + f.1[t]!)) (1 : F256)
  let c := (head * f.2).smul o.beta
  (Array.range (2 ^ ext)).map fun y =>
    let tail := (Array.range ext).foldl (fun acc j =>
      let zj := o.z[f.1.size + j]!
      acc * (if (y >>> j) % 2 == 1 then zj else (1 : F128) + zj)) (1 : F128)
    res[y]! + c.smul tail

def oodStep (ext : Nat) (point : Array F256) (levels : Array (Array F256)) (o : OodCtx) (res : Array F256) :
    V (Array F256) := do
  oodDimension ext o (oodFold point levels o)
  return oodWeights ext o (oodFold point levels o) res

/-- The challenges a level's queries are folded at. -/
def rowPoint (levels : Array (Array F256)) (cs : ConsCtx) : Array F256 :=
  (levels.extract cs.start levels.size).foldl (fun acc l => acc ++ l.extract 1 l.size) #[]

def rowDimension (ext : Nat) (cs : ConsCtx) (point : Array F256) : V Unit :=
  if point.size + ext != cs.cols then throw "ligerito: consistency dimension" else pure ()

/-- A query's basis values at its position. -/
def basisValues (sv : Array F128) (cs : ConsCtx) (j : Nat) : Array F128 := whats sv cs.pos[j]! cs.cols

/-- A query's factor: its basis values at the folded challenges, by its coin. -/
def rowFactor (point : Array F256) (weights : Array F128) (j : Nat) (wh : Array F128) : F256 :=
  ((Array.range point.size).foldl (fun acc i => acc * ((1 : F256) + point[i]! * F256.ofF ((1 : F128) + wh[i]!))) (1 : F256)).smul
    weights[j]!

/-- Add one query's weights, whose point has k folded coordinates. -/
def rowWeights (ext k : Nat) (wh : Array F128) (coef : F256) (add : Array F256) : Array F256 :=
  (Array.range (2 ^ ext)).map fun y =>
    let tj := (Array.range ext).foldl (fun acc i => if (y >>> i) % 2 == 1 then acc * wh[k + i]! else acc) (1 : F128)
    add[y]! + coef.smul tj

def rowStep (ext : Nat) (sv : Array F128) (cs : ConsCtx) (point : Array F256) (weights : Array F128) (j : Nat)
    (add : Array F256) : V (Array F256) :=
  pure (rowWeights ext point.size (basisValues sv cs j) (rowFactor point weights j (basisValues sv cs j)) add)

/-- Add a level's weights, by its factor and its batching coin. -/
def levelWeights (ext : Nat) (levels : Array (Array F256)) (cs : ConsCtx) (add res : Array F256) : Array F256 :=
  (Array.range (2 ^ ext)).map fun y => res[y]! + (add[y]! * scaleFrom levels cs.start).smul cs.beta

def levelStep (ext : Nat) (sv : Array F128) (levels : Array (Array F256)) (cs : ConsCtx) (res : Array F256) :
    V (Array F256) := do
  rowDimension ext cs (rowPoint levels cs)
  let add ← steps (rowStep ext sv cs (rowPoint levels cs) (eqTable cs.alpha)) cs.pos.size (Array.replicate (2 ^ ext) 0)
  return levelWeights ext levels cs add res

/-- The last word against its weights. -/
def wordSum (ext : Nat) (p : LigeritoProof) (res : Array F256) : F256 :=
  let yr := p.finalProof.yr
  (Array.range (2 ^ ext)).foldl (fun acc y => acc + res[y]! * ⟨yr[2 * y]!, yr[2 * y + 1]!⟩) (0 : F256)

def finalEquation (lhs : F256) (st : LState) : V Unit :=
  if lhs != st.s then throw "ligerito: final check failed" else pure ()

/-- Every list of the proof was read to its end. -/
def nothingLeft (p : LigeritoProof) (st : LState) : V Unit :=
  if st.ood != p.oodValues.size || st.qn != p.queryNonces.size || st.cn != p.consistencyNonces.size
      || st.cbn != p.claimNonces.size then throw "ligerito: leftover proof lists" else pure ()

/-- The record of level 0 that masked Flock's constraints read. -/
def levelZero (T : F128) (p : LigeritoProof) (lanes : Lanes) (st : LState) : L0Rec :=
  { target := T, ood := #[((st.oods[0]!).beta, p.oodValues[0]!)], challenges := lanes.1, rho := lanes.2 }

/-- The final check on the state the opening left. -/
def settleCheck (sch : _root_.Flock.Schedule) (p : LigeritoProof) (basisAt : Array F256 → Nat → Array F256)
    (initCh : Array F256) (levels : Array (Array F256)) (st : LState) : V Unit := do
  let ext := lastSize sch
  let point := pointOf initCh levels
  pointDimension sch.n ext point
  let res ← basisResidual basisAt ext point levels
  let res ← steps (fun i => oodStep ext point levels st.oods[i]!) st.oods.size res
  let res ← steps (fun i => levelStep ext (svTable (sch.n + 1)) levels st.conss[i]!) st.conss.size res
  finalEquation (wordSum ext p res) st
  nothingLeft p st

section Laws
theorem demand_bind {α β : Type} (x : V α) (f : α → V β) : demand (x >>= f) = demand x >>= fun a => demand (f a) := by
  cases x <;> rfl

theorem demand_steps {σ : Type} (f : Nat → σ → V σ) (n : Nat) (s : σ) :
    steps (fun i s => demand (f i s)) n s = demand (steps f n s) := by
  unfold steps
  induction List.range' 0 n generalizing s with
  | nil => rfl
  | cons i l ih => simp only [List.foldlM_cons,demand_bind,ih]

/-- A refusal in the deployed text is a pure check that may refuse. -/
theorem lm_check {α β : Type} (c : Prop) [Decidable c] (e : String) (a : α) (x : LM β) (f : α → LM β) (same : x = f a) :
    (if c then throw e >>= (fun _ : Unit => x) else x) = demand (if c then throw e else pure a) >>= f := by
  split
  · rfl
  · exact same

theorem bind_same {α β : Type} {x y : LM α} {f g : α → LM β} (h : x = y) (k : ∀ a, f a = g a) :
    (x >>= f) = y >>= g := by
  rw [h]; exact bind_congr k

/-- The deployed text of the final check is its parts in sequence. -/
theorem settle_eq (sch : _root_.Flock.Schedule) (T : F128) (p : LigeritoProof) (basisAt : Array F256 → Nat → Array F256)
    (lanes : Lanes) (levels : Array (Array F256)) :
    settle sch T p basisAt lanes levels = (do
      let st ← get
      demand (settleCheck sch p basisAt lanes.1 levels st)
      return levelZero T p lanes st) := by
  unfold settle finalCheck settleCheck
  refine bind_congr fun st => ?_
  simp only [demand_bind,bind_assoc]
  refine lm_check _ _ _ _ _ (lm_check _ _ _ _ _ (bind_same ?_ fun res => bind_same ?_ fun res =>
    lm_check _ _ _ _ _ (lm_check _ _ _ _ _ rfl)))
  · rw [← demand_steps]
    refine forIn_places _ _ _ (fun o res => demand (oodStep (lastSize sch) (pointOf lanes.1 levels) levels o res))
      fun o res => ?_
    unfold oodStep
    rw [demand_bind,map_bind]
    exact lm_check _ _ _ _ _ rfl
  · rw [← demand_steps]
    refine forIn_places _ _ _ (fun cs res => demand (levelStep (lastSize sch) (svTable (sch.n + 1)) levels cs res))
      fun cs res => ?_
    unfold levelStep
    rw [demand_bind,map_bind]
    refine lm_check _ _ _ _ _ ?_
    rw [demand_bind,← demand_steps,map_bind]
    exact bind_same (forIn_steps (m := LM) _ _ _ _ fun _ _ => rfl) fun _ => rfl

end Laws
end Verity.Flock.Argument.Verifier
