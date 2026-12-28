import evidence.Constructions.Flock.Verifier.Carry
import evidence.Constructions.Flock.Session

/-! The steps of the deployed `Record.decode`, S1 to S14, as functions of
    the parsed record. Each is a fragment of its text, named. -/
set_option autoImplicit false
namespace Verity.Flock.Argument.Verifier
open _root_.Flock
open _root_.Flock.Record
open Verity.Local
open Lean (Json)

section Lists
variable {α β γ : Type}

/-- One more item on the list, the i-th of xs. -/
def nextItem [Inhabited α] (f : Nat → α → V β) (push : γ → β → γ) (xs : Array α) (i : Nat) (s : γ) : V γ := do
  return push s (← f i xs[i]!)

theorem mapIdx_steps [Inhabited α] (f : Nat → α → V β) (xs : Array α) :
    xs.mapIdxM f = steps (nextItem f Array.push xs) xs.size #[] := by
  have go : ∀ (i j : Nat) (inv : i + j = xs.size) (ys : Array β),
      Array.mapFinIdxM.map xs (fun i a _ => f i a) i j inv ys =
        (List.range' j i).foldlM (fun s i => nextItem f Array.push xs i s) ys := by
    intro i
    induction i with
    | zero => intro j inv ys; rfl
    | succ i ih =>
      intro j inv ys
      have below : j < xs.size := by omega
      rw [Array.mapFinIdxM.map,List.range'_succ,List.foldlM_cons,nextItem,getElem!_pos xs j below]
      simp only [bind_assoc,pure_bind]
      exact bind_congr fun b => ih (j+1) (by omega) _
  exact go xs.size 0 rfl _

theorem map_steps [Inhabited α] (f : α → V β) (xs : Array α) :
    xs.mapM f = steps (nextItem (fun _ => f) Array.push xs) xs.size #[] := by
  have go : ∀ (l : List α) (k : Nat) (ys : Array β), xs.toList.drop k = l →
      l.foldlM (fun ys a => ys.push <$> f a) ys =
        (List.range' k l.length).foldlM (fun s i => nextItem (fun _ => f) Array.push xs i s) ys := by
    intro l
    induction l with
    | nil => intro k ys _; rfl
    | cons a l ih =>
      intro k ys h
      have here : xs[k]! = a := by
        have := congrArg List.head? h
        simp only [List.head?_drop,List.head?_cons,Array.getElem?_toList] at this
        simp [getElem!_def,this]
      have next : xs.toList.drop (k+1) = l := by rw [← List.drop_drop,h]; rfl
      simp only [List.length_cons,List.range'_succ,List.foldlM_cons,nextItem,here,map_eq_pure_bind,bind_assoc,pure_bind]
      exact bind_congr fun b => ih (k+1) _ next
  rw [Array.mapM_eq_foldlM,← Array.foldlM_toList]
  exact go xs.toList 0 #[] rfl
end Lists

def parseRecord (text : String) : V Json :=
  match JsonParse.parse text with
  | .ok j => pure j
  | .error e => throw s!"record: not JSON: {e}"

/-- S1. -/
def kindOk (j : Json) : V Unit := do
  check ((← str j "kind") == "flock-live-session/v1") "S1: not a flock-live-session/v1 record"
  check (isNull j "aborted") "S1: the live session aborted"

/-- S2. -/
def helloOk (spec : SessionSpec) (j : Json) : V Unit := do
  match spec.coinTree with
  | none => check ((← str j "hello") == spec.hello) "S2/R7: the session parameters are not the verifier's"
  | some ct =>
    let some own := (JsonParse.parse spec.hello).toOption | throw "S2/R7: the verifier's Hello is not JSON"
    let nonce ← CoinTree.checkHello own (← str j "hello")
    let _ ← CoinTree.checkRecord ct nonce (← fld j "coin_tree")

/-- S3 on the record's own fields. -/
def exchangeOk (j : Json) : V Unit := do
  let cfg ← fld j "config"
  check ((← fld cfg "require_link") matches Json.bool true) "S3/F1: require_link is not true"
  check ((← str j "link_mode") == "exchange") "S3/E1: link_mode is not exchange"

/-- The link exchange, S3 and S4. -/
def linkOf (spec : SessionSpec) (j : Json) : V Json := do
  let l ← fld j "link"
  check ((← str l "mode") == "exchange") "S3/E1: link.mode is not exchange"
  check ((← str l "sigma") == hexOf spec.sigma) "S4: the record's Σ is not the statement's"
  pure l

/-- U1 to U3. -/
def drawOk (spec : SessionSpec) (j : Json) : V Unit :=
  Draw.check (match j.getObjVal? "unit_draw" with
    | .ok Json.null => none
    | .ok d => some d
    | .error _ => none) spec.unitSample spec.instances

/-- S5: table t's root. -/
def rootOf (t : String) (l : Json) : V ByteArray := do
  let rb ← unhex (← str (← fld l "root_b") t)
  check (rb.size > 0) s!"S5: {t}: empty root_B"
  pure rb

def rootDigestOk (spec : SessionSpec) (t : String) (l : Json) (rb : ByteArray) : V Unit := do
  check ((← str (← fld l s!"root_b_{spec.dk}") t) == hexOf (spec.dg rb)) s!"S5: {t}: root_b differs from root_b_{spec.dk}"

/-- S6. -/
def freeRoot (l : Json) : V ByteArray := do
  let rootF ← unhex (← str l "root_f")
  check (rootF.size > 0) "S6: empty root_F"
  pure rootF

def freeRootOk (spec : SessionSpec) (l : Json) (rootF : ByteArray) : V Unit := do
  check ((← str l s!"root_f_{spec.dk}") == hexOf (spec.dg rootF)) s!"S6: root_f differs from root_f_{spec.dk}"
  check (rootF == spec.sigma) "S6/D1: root_F is not Σ"

/-- S7: table t's public words. -/
def publicOf (t : String) (pubs : Json) : V ByteArray := do
  if isNull pubs t then pure ByteArray.empty else unhex (← str pubs t)

def publicDigestOk (spec : SessionSpec) (t : String) (shas : Json) (p : ByteArray) : V Unit := do
  if !(p.size == 0 && isNull shas t) then
    check ((← str shas t) == hexOf (spec.dg p)) s!"S7: {t}: publics differ from publics_{spec.dk}"

/-- S9: a link point's coordinates. -/
def pointItems (p : Json) : V (Array Json) :=
  match p.getArr? with
  | .ok a => pure a
  | .error _ => .error "record: a link point is not a list"

def element (x : Json) : V F128 :=
  match x.getStr? with
  | .ok s => f128OfHex s
  | .error _ => .error "record: an F128 is not a hex string"

/-- A link point. -/
def linkPoint (p : Json) : V (Array F128) := do
  let coordinates ← pointItems p
  coordinates.mapM element

def pointsOk (spec : SessionSpec) (pts : Array (Array F128)) : V Unit :=
  check (pts.size == spec.points && pts.all (·.size == spec.mPts)) "S9: the link points are not the configured shape"

/-- S10. -/
def valuesOk (spec : SessionSpec) (y : Array F128) : V Unit :=
  check (y.size == spec.points * spec.tables.size && y.all (·.isZero)) "S10: y is not the configured shape, or not zero"

/-- S12: round k of a stream. -/
def roundOrderOk (name : String) (k : Nat) (r : Json) : V Unit := do
  check ((← nat r "k") == k) s!"S12: {name}: rounds out of order"

def roundDigest (spec : SessionSpec) (r : Json) : V ByteArray := do unhex (← str r s!"msg_{spec.dk}")

def roundOk (spec : SessionSpec) (name : String) (k : Nat) (r : Json) (n : Nat) (sha : ByteArray) (coins : Array F128) :
    V Unit := do
  check (1 ≤ n && n ≤ 65536 && coins.size == n && sha.size == (spec.dg ByteArray.empty).size) s!"S12: {name} round {k} is malformed"
  check (!spec.retainRounds || !isNull r "msg") s!"S12: {name} round {k}: the statement retains round bytes and the record has none"

/-- A round's framed bytes, when the server retained them. -/
def retained (spec : SessionSpec) (name : String) (k : Nat) (r : Json) (sha : ByteArray) : V (Option ByteArray) := do
  if isNull r "msg" then pure none else do
    let b ← unhex (← str r "msg")
    check (spec.dg b == sha && b.size == (← nat r "msg_len")) s!"S12: {name} round {k}: the retained bytes are not the recorded digest's"
    pure (some b)

def roundOf (spec : SessionSpec) (name : String) (k : Nat) (r : Json) : V Round := do
  roundOrderOk name k r
  let n ← nat r "n"
  let sha ← roundDigest spec r
  let coins ← (← arr r "coins").mapM element
  roundOk spec name k r n sha coins
  let bytes ← retained spec name k r sha
  pure ⟨n,sha,coins,bytes⟩

/-- A stream of the record, its rounds decoded. -/
def streamWith (spec : SessionSpec) (s : Json) (name : String) (rounds : Array Round) : V StreamRec := do
  let rootSha := match (← fld s s!"root_{spec.dk}").getStr? with
    | .ok x => some x
    | .error _ => none
  pure (⟨name, ← str s "parent", ← str s "label", ← nat s "at", rootSha, rounds⟩ : StreamRec)

def streamIn (spec : SessionSpec) (s : Json) : V StreamRec := do
  let name ← str s "stream"
  let rounds ← (← arr s "rounds").mapIdxM (roundOf spec name)
  streamWith spec s name rounds

/-- S11: the streams are the tables' repetitions'. -/
def streamsOk (spec : SessionSpec) (streams : Array StreamRec) : V Unit :=
  check (streams.size == spec.repStreams.size && spec.repStreams.all (fun (_, _, w) => streams.any (·.name == w)))
    "S11/D2: the streams are not exactly the tables' rep streams"

def streamNamed (name : String) (streams : Array StreamRec) : V StreamRec :=
  match streams.find? (·.name == name) with
  | some s => pure s
  | none => throw s!"S11: no stream {name}"

def rootStreamOk (spec : SessionSpec) (w : Nat × Nat × String) (s : StreamRec) : V Unit :=
  check (s.parent == "" && s.at_ == 0 && s.label == spec.domain spec.tables[w.1]! w.2.1 && s.rounds.size > 0)
    s!"S11: {s.name} is not a root stream of this statement"

/-- S13. -/
def boundRootOk (spec : SessionSpec) (w : Nat × Nat × String) (s : StreamRec) (rootB : Array ByteArray) : V Unit :=
  check (s.rootSha == some (hexOf (spec.dg rootB[w.1]!))) s!"S13/R1: {s.name} bound a root other than the committed root_B"

def repStreamOk (spec : SessionSpec) (streams : Array StreamRec) (rootB : Array ByteArray) (w : Nat × Nat × String) : V Unit := do
  let s ← streamNamed w.2.2 streams
  rootStreamOk spec w s
  boundRootOk spec w s rootB

/-- S14: the bytes of the link exchange, the roots in the tables' lexicographic order. -/
def exchanged (spec : SessionSpec) (rootF : ByteArray) (rootB : Array ByteArray) (pts : Array (Array F128)) (y : Array F128) :
    V ByteArray := do
  let mut lb := rootF
  for (_, rb) in (spec.tables.zip rootB).qsort (·.1 < ·.1) do lb := lb ++ rb
  for p in pts do
    for c in p do lb := F128.pushBytes lb c
  for c in y do lb := F128.pushBytes lb c
  return lb

def exchangedOk (spec : SessionSpec) (j : Json) (lb : ByteArray) : V Unit := do
  check ((← str j s!"link_{spec.dk}") == hexOf (spec.dg lb)) s!"S14: link_{spec.dk} is not the exchange it covers"

def proofDigest (spec : SessionSpec) (p : Json) : V (String × String) := do
  pure ((← str p "stream"), (← str p spec.dk))

/-- `Record.decode` as its steps in sequence. -/
def decodeSteps (spec : SessionSpec) (text : String) : V RunRecord := do
  let j ← parseRecord text
  kindOk j
  helloOk spec j
  exchangeOk j
  let l ← linkOf spec j
  drawOk spec j
  let rootB ← spec.tables.mapM fun t => do
    let rb ← rootOf t l
    rootDigestOk spec t l rb
    pure rb
  let rootF ← freeRoot l
  freeRootOk spec l rootF
  let pubs ← fld l "publics"
  let shas ← fld l s!"publics_{spec.dk}"
  let publics ← spec.tables.mapM fun t => do
    let p ← publicOf t pubs
    publicDigestOk spec t shas p
    pure p
  let points ← (← arr l "points").mapM linkPoint
  pointsOk spec points
  let y ← (← arr l "y").mapM element
  valuesOk spec y
  let streams ← (← arr j "streams").mapM (streamIn spec)
  streamsOk spec streams
  steps (fun i _ => repStreamOk spec streams rootB spec.repStreams[i]!) spec.repStreams.size ()
  let lb ← exchanged spec rootF rootB points y
  exchangedOk spec j lb
  let proofSha ← (← arr j s!"proof_{spec.dk}").mapM (proofDigest spec)
  return { rootF, rootB, publics, points, y, streams, proofSha }

theorem refused {α β : Type} (e : String) (f : α → V β) : ((throw e : V α) >>= f) = throw e := rfl

theorem bind_both {α β : Type} {x y : V α} {f g : α → V β} (h : x = y) (k : ∀ a, f a = g a) : (x >>= f) = y >>= g := by
  rw [h,funext k]

theorem table_public (spec : SessionSpec) (t : String) (pubs shas : Json) : (do
    let p ← if isNull pubs t then pure ByteArray.empty else unhex (← str pubs t)
    if !(p.size == 0 && isNull shas t) then
      check ((← str shas t) == hexOf (spec.dg p)) s!"S7: {t}: publics differ from publics_{spec.dk}"
    pure p) = (do
      let p ← publicOf t pubs
      publicDigestOk spec t shas p
      pure p : V ByteArray) := by
  have test : ∀ (p : ByteArray), (do
      if !(p.size == 0 && isNull shas t) then
        check ((← str shas t) == hexOf (spec.dg p)) s!"S7: {t}: publics differ from publics_{spec.dk}"
      pure p : V ByteArray) = (do publicDigestOk spec t shas p; pure p) := by
    intro p
    unfold publicDigestOk
    split
    · simp only [bind_assoc]
    · rfl
  unfold publicOf
  split
  · exact test _
  · simp only [bind_assoc]
    exact bind_congr fun _ => bind_congr fun p => test p

theorem round_text (spec : SessionSpec) (name : String) (k : Nat) (r : Json) : (do
    check ((← nat r "k") == k) s!"S12: {name}: rounds out of order"
    let n ← nat r "n"
    let sha ← unhex (← str r s!"msg_{spec.dk}")
    let coins ← f128s (← arr r "coins")
    check (1 ≤ n && n ≤ 65536 && coins.size == n && sha.size == (spec.dg ByteArray.empty).size) s!"S12: {name} round {k} is malformed"
    check (!spec.retainRounds || !isNull r "msg") s!"S12: {name} round {k}: the statement retains round bytes and the record has none"
    let bytes ← if isNull r "msg" then pure none else do
      let b ← unhex (← str r "msg")
      check (spec.dg b == sha && b.size == (← nat r "msg_len")) s!"S12: {name} round {k}: the retained bytes are not the recorded digest's"
      pure (some b)
    pure (⟨n, sha, coins, bytes⟩ : Round)) = roundOf spec name k r := by
  unfold roundOf roundOrderOk roundDigest roundOk retained f128s element
  simp only [bind_assoc]
  refine bind_congr fun _ => bind_congr fun _ => bind_congr fun _ => bind_congr fun _ => bind_congr fun _ =>
    bind_congr fun _ => bind_congr fun _ => bind_congr fun _ => bind_congr fun _ => ?_
  split <;> simp only [bind_assoc]

theorem point_text (p : Json) : (match p.getArr? with
    | .ok a => f128s a
    | .error _ => .error "record: a link point is not a list") = linkPoint p := by
  unfold linkPoint pointItems
  cases p.getArr? <;> rfl

theorem reps_text (spec : SessionSpec) (streams : Array StreamRec) (rootB : Array ByteArray) :
    (forIn spec.repStreams PUnit.unit fun (w : Nat × Nat × String) (_ : PUnit) => (do
      let some s := streams.find? (·.name == w.2.2) | throw s!"S11: no stream {w.2.2}"
      check (s.parent == "" && s.at_ == 0 && s.label == spec.domain spec.tables[w.1]! w.2.1 && s.rounds.size > 0)
        s!"S11: {s.name} is not a root stream of this statement"
      check (s.rootSha == some (hexOf (spec.dg rootB[w.1]!))) s!"S13/R1: {s.name} bound a root other than the committed root_B"
      pure (ForInStep.yield PUnit.unit) : V (ForInStep PUnit))) =
      steps (fun i _ => repStreamOk spec streams rootB spec.repStreams[i]!) spec.repStreams.size () := by
  refine forIn_places (m := V) _ _ _ (fun w _ => repStreamOk spec streams rootB w) fun w u => ?_
  unfold repStreamOk streamNamed rootStreamOk boundRootOk
  cases streams.find? (·.name == w.2.2) with
  | none => rfl
  | some s => simp only [pure_bind,map_eq_pure_bind,bind_assoc]

/-- The deployed text against the steps, one at a time. -/
macro "same_steps" : tactic => `(tactic| repeat' first
  | with_reducible rfl
  | refine bind_congr fun _ => ?_
  | refine bind_both (congrArg (fun f => Array.mapM f _) (funext fun _ => ?_)) fun _ => ?_
  | refine bind_both (congrArg (fun f => Array.mapIdxM f _) (funext fun _ => funext fun _ => ?_)) fun _ => ?_
  | exact table_public _ _ _ _
  | exact round_text _ _ _ _
  | refine bind_both (reps_text _ _ _) fun _ => ?_
  | exact point_text _
  | rfl)

theorem decode_steps (spec : SessionSpec) (text : String) : Record.decode spec text = decodeSteps spec text := by
  unfold Record.decode decodeSteps
  unfold parseRecord kindOk helloOk exchangeOk linkOf drawOk rootOf rootDigestOk freeRoot freeRootOk
    pointsOk valuesOk streamIn streamWith streamsOk exchanged exchangedOk proofDigest f128s element
  cases JsonParse.parse text with
  | error e => simp only [refused]
  | ok j =>
    cases spec.coinTree with
    | none =>
      simp only [bind_assoc,pure_bind]
      same_steps
    | some ct =>
      cases (JsonParse.parse spec.hello).toOption with
      | none => simp only [bind_assoc,pure_bind,refused]
      | some own =>
        simp only [bind_assoc,pure_bind]
        same_steps

end Verity.Flock.Argument.Verifier
