import evidence.Constructions.Flock.Verifier.QueriesGraph
import evidence.Constructions.Flock.Verifier.Recorded

/-! The parts of a level around its queries as Core dataflows: the next
    level's commitment with its two samples, the last word, and the lanes
    that hide level 0. -/
set_option autoImplicit false
namespace Verity.Flock.Argument.Verifier
open _root_.Flock
open _root_.Flock.Transcript
open _root_.Flock.Zk (Level0 Level0Msgs padAt)
open Verity.Local

variable (v : Variant)

section Next
def absorbCap (cap : Array ByteArray) : LM Unit := lift (absorbBytes (cap.foldl (· ++ ·) ByteArray.empty))

def nextFlow {O : Type} (cap : LigeritoProof → Array ByteArray) (dim level : Nat) (rest : Flow (Kind.type v) OpeningWire O) :
    Flow (Kind.type v) OpeningWire O :=
  advance v "next cap" (fun p => absorbCap (cap p)) <|
  advances v "out-of-domain sample" 2 (fun p _ => oodIntro p dim level) rest

theorem nextLevel_eq (p : LigeritoProof) (cap : Array ByteArray) (dim level : Nat) :
    nextLevel p cap dim level = absorbCap cap >>= fun _ => steps (fun _ _ => oodIntro p dim level) 2 () := by
  unfold nextLevel absorbCap steps
  refine bind_congr fun _ => ?_
  simp [List.range'_succ]

theorem next_eval {O : Type} (cap : LigeritoProof → Array ByteArray) (dim level : Nat)
    (rest : Flow (Kind.type v) OpeningWire O) (p : v.Proof) (s : LState × Transcript)
    (x : OpeningWire → Val (Kind.type v)) (hp : x .proof = ⟨.proof,p⟩) (hs : x .live = ⟨.live,s⟩) :
    Flow.eval (truth v) (nextFlow v cap dim level rest) x =
      go (nextLevel (ligeritoOf v p) (cap (ligeritoOf v p)) dim level) s >>= fun r =>
        Flow.eval (truth v) rest (bound x .live ⟨.live,after_ r⟩) := by
  rw [nextLevel_eq]
  evaluate [nextFlow,advance,hp,hs,go_bind]
  refine bind_congr fun s => ?_
  rw [advances_eval v (truth v) _ _ _ _ p (after_ s) _ (by exact hp) (by rfl)]
  refine bind_congr fun r => ?_
  congr 1
  funext i
  cases i <;> rfl
end Next

section Word
def messagesRead (p : LigeritoProof) (st : LState) : V Unit :=
  if st.msg != p.messages.size then throw "ligerito: leftover sumcheck messages" else pure ()

def wordSize (ext : Nat) (p : LigeritoProof) : V Unit :=
  if p.finalProof.yr.size != 2 ^ (ext + 1) then throw "ligerito: |yr|" else pure ()

def wordFlow {O : Type} (ext : Nat) (rest : Flow (Kind.type v) OpeningWire O) : Flow (Kind.type v) OpeningWire O :=
  Flow.bind .unit (.binary "messages read" .proof .live .unit fun (p : v.Proof) (s : LState × Transcript) =>
    messagesRead (ligeritoOf v p) s.1) #v[.proof,.live] <|
  Flow.bind .unit (.unary "word size" .proof .unit fun (p : v.Proof) => wordSize ext (ligeritoOf v p)) #v[.proof] <|
  advances v "absorb word" (2 ^ (ext + 1)) (fun p i => lift (absorbF p.finalProof.yr[i]!)) rest

theorem finalWord_eq (p : LigeritoProof) (ext : Nat) : finalWord p ext = (do
    let st ← get
    demand (messagesRead p st)
    demand (wordSize ext p)
    steps (fun i _ => lift (absorbF p.finalProof.yr[i]!)) (2 ^ (ext + 1)) ()) := by
  unfold finalWord messagesRead wordSize
  refine bind_congr fun st => ?_
  dsimp only
  split
  · rfl
  · split
    · rfl
    · rename_i size
      have size : p.finalProof.yr.size = 2 ^ (ext + 1) := by simpa using size
      rw [forIn_places (m := LM) _ _ _ (fun w _ => lift (absorbF w)) fun _ _ => (map_eq_pure_bind ..).symm,size]
      exact bind_pure _

theorem word_eval {O : Type} (ext : Nat) (rest : Flow (Kind.type v) OpeningWire O) (p : v.Proof) (s : LState × Transcript)
    (x : OpeningWire → Val (Kind.type v)) (hp : x .proof = ⟨.proof,p⟩) (hs : x .live = ⟨.live,s⟩) :
    Flow.eval (truth v) (wordFlow v ext rest) x =
      go (finalWord (ligeritoOf v p) ext) s >>= fun r =>
        Flow.eval (truth v) rest (bound (bound x .unit ⟨.unit,()⟩) .live ⟨.live,after_ r⟩) := by
  have read : ∀ {α : Type} (f : LState → LM α), go (get >>= f) s = go (f s.1) s := fun _ => rfl
  rw [finalWord_eq]
  simp only [read,go_bind,go_demand]
  evaluate [wordFlow,hp,hs]
  refine bind_congr fun _ => bind_congr fun _ => ?_
  rw [advances_eval v (truth v) _ _ _ _ p s _ (by exact hp) (by exact hs)]
  refine bind_congr fun r => ?_
  congr 1
  funext i
  cases i <;> rfl
end Word

section Hidden
/-- The padding's codeword at query j. -/
def paddingAt (lv : Level) (sv : Array F128) (q : Queries) (msgs : Level0Msgs) (j : Nat) : F256 :=
  padAt (whats sv q.1[j]! (lv.cols + 1)) lv.cols msgs.ybar

/-- A row's own pair of lanes for repetition r, by the lanes' coins. -/
def pairOf (lv : Level) (r : Nat) (rho : F256 × F256) (row : Array F128) : F256 :=
  rho.1.smul row[2 ^ lv.lanes + 2 * r]! + rho.2.smul row[2 ^ lv.lanes + 2 * r + 1]!

def hiddenRow (msgs : v.Proof → Level0Msgs) (lv : Level) (r j : Nat) : Flow (Kind.type v) OpeningWire Unit :=
  Flow.bind .value (.ternary "padding" .proof .elements .queries .sum fun (p : v.Proof) (sv : Array F128) (q : Queries) =>
    pure (paddingAt lv sv q (msgs p) j)) #v[.proof,.normalisers,.queries] <|
  Flow.bind .value (.ternary "hidden row" .openings .lanes .sum .sum fun (o : LevelProof) (l : Lanes) (pad : F256) =>
    pure (pairOf lv r l.2 o.rows[j]! + pad)) #v[.openings,.lanes,.value] <|
  Flow.bind .extra (.ternary "add row" .sum .sum .elements .sum fun (e a : F256) (weights : Array F128) =>
    pure (e + a.smul weights[j]!)) #v[.extra,.value,.weights] <|
  .ret fun _ => .extra

def extraReads : OpeningWire → Unit ⊕ OpeningWire
  | .extra => .inl ()
  | w => .inr w

def extraLeaves : OpeningWire → Option Unit
  | .extra => some ()
  | _ => none

/-- Add what a hidden level 0 owes to the enforced sum. -/
def hiddenFlow {O : Type} (lv : Level) (r : Nat) (rest : Flow (Kind.type v) OpeningWire O) :
    Flow (Kind.type v) OpeningWire O :=
  match v.blinding with
  | none => rest
  | some msgs =>
    Flow.bind .weights (.unary "row weights" .queries .elements fun (q : Queries) => pure (eqTable q.2)) #v[.queries] <|
    Flow.bind .normalisers (.const "normalisers" .elements (pure (svTable (lv.cols + 1)))) #v[] <|
    Flow.bind .extra (.const "no rows" .sum (pure 0)) #v[] <|
    Flow.rounds (n := queryCount lv) (fun j => hiddenRow v msgs lv r j.val) extraReads (fun _ => .extra) extraLeaves <|
    Flow.bind .sum (.binary "hidden sum" .sum .sum .sum fun (e extra : F256) => pure (e + extra)) #v[.sum,.extra] rest

/-- The rest may not tell the wires the hidden lanes used. -/
theorem hidden_eval {O : Type} (lv : Level) (tPad r : Nat) (rest : Flow (Kind.type v) OpeningWire O) (p : v.Proof)
    (o : LevelProof) (l : Lanes) (q : Queries) (e : F256) (size : q.1.size = queryCount lv) (k : V (O → Val (Kind.type v)))
    (x : OpeningWire → Val (Kind.type v)) (hp : x .proof = ⟨.proof,p⟩) (ho : x .openings = ⟨.openings,o⟩)
    (hl : x .lanes = ⟨.lanes,l⟩) (hq : x .queries = ⟨.queries,q⟩) (he : x .sum = ⟨.sum,e⟩)
    (same : ∀ y, y .sum = ⟨.sum,withHidden (v.hide tPad r p) lv o l.2 q e⟩ →
      (∀ w, w ∈ [.proof,.switched,.lanes,.queries,.live] → y w = x w) → Flow.eval (truth v) rest y = k) :
    Flow.eval (truth v) (hiddenFlow v lv r rest) x = k := by
  unfold hiddenFlow
  split
  · rename_i none
    exact same x (by simp [he,withHidden,Variant.hide,none]) fun _ _ => rfl
  · rename_i msgs blinding
    evaluate [hq]
    rw [Flow.eval_rounds (truth v) (summed v) (fun j e => pure (e + (pairOf lv r l.2 o.rows[j]! +
      paddingAt lv (svTable (lv.cols + 1)) q (msgs p) j).smul (eqTable q.2)[j]!)) _ _ _ _ _ _ 0 (by funext w; rfl)
      (fun j e => by
        evaluate [hiddenRow,extraReads,summed,Sum.elim_inl,Sum.elim_inr,hp,ho,hl,hq]
        rfl),steps_pure]
    evaluate [extraLeaves,summed,he]
    refine same _ ?_ ?_
    · simp only [bound_self,withHidden,Variant.hide,blinding,Option.map_some,hidden,size]
      rfl
    · intro w h
      simp only [List.mem_cons,List.not_mem_nil,or_false] at h
      rcases h with h | h | h | h | h <;> subst h <;> rfl
end Hidden

end Verity.Flock.Argument.Verifier
