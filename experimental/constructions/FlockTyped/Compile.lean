module

public import constructions.FlockTyped.IOP
public import constructions.FlockTyped.PlainSession

/-! Apply the same table compiler at each publication. Fusing this pass
with the IOP prover gives the existing streaming Flock implementation.
All equalities are of complete typed messages, including salts and paths. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.IOP
open Verity Verity.Security Common

variable {E D : Type} [Inhabited D] (node : D → D → D) (leaf : Row → List Bool → D)
  (saltBits : Nat) (low : E → Nat)

section
variable {M : Type → Type} [Monad M] {H : Type}
    (prepare : Level → Codeword → List (List Bool) → M H)
    (cap : H → List D) (answer : H → Level → List Nat → M (Queried D))

def publishM (sch : List Level) (tape : List Bool) (l : Nat) (rows : Codeword) :=
  prepare (sch.getD l noLevel) rows (saltsAt saltBits sch tape l)

/-- One request opens the current tree after the next cap is fixed. -/
def consumeRequestM (sch : List Level) (tape : List Bool)
    (state : H × List (Fold D E) × Openings D)
    (x : (Level × List Nat) × Nat) (message : Fold Row E) : M (H × List (Fold D E) × Openings D) := do
  let (tree,fs,os) := state
  let ((lv,is),l) := x
  let next ← publishM saltBits prepare sch tape (l+1) message.cap
  let m := ⟨message.rounds,cap next,message.samples,message.batch⟩
  let o ← answer tree lv is
  return (next,fs ++ [m],os ++ [o])

/-- The only challenge-dependent input is the same ordered list of
addresses that the ideal IOP reads. Even the final request is mandatory. -/
def compileReadsM (sch : List Level) (tape : List Bool) (initial : H)
    (qs : List (Level × List Nat)) (nonempty : qs ≠ [])
    (r : OpeningResponse Row E) : M (Openings D × OpeningResponse D E) := do
  let (last,fs,os) ← (qs.dropLast.zipIdx.zip r.folds).foldlM
    (fun acc (x,m) => consumeRequestM saltBits prepare cap answer sch tape acc x m) (initial,[],[])
  let (lv,is) := qs.getLast nonempty
  let o ← answer last lv is
  return (os ++ [o],⟨r.value,r.first,fs,r.last,r.word⟩)

def compileOpeningM (sch : List Level) (tape : List Bool) (initial : H)
    (c : OpeningCoins E) (r : OpeningResponse Row E) : M (Openings D × OpeningResponse D E) :=
  compileReadsM saltBits prepare cap answer sch tape initial (requests low sch c) (by simp [requests]) r

omit [Inhabited D] in
/-- Equal ordered addresses give the same opening computation, including
the effects of preparing and reading each tree. -/
theorem compileOpeningM_congr {sch : List Level} {a b : OpeningCoins E}
    (same : requests low sch a = requests low sch b)
    (tape : List Bool) (initial : H) (r : OpeningResponse Row E) :
    compileOpeningM saltBits low prepare cap answer sch tape initial a r =
      compileOpeningM saltBits low prepare cap answer sch tape initial b r := by
  simp only [compileOpeningM,same]

def consumeM (sch : List Level) (tape : List Bool)
    (state : H × List (Fold D E) × Openings D) (x : Nat × FoldCoins E) :=
  consumeRequestM saltBits prepare cap answer sch tape state (requestAt low sch x.1 x.2.query,x.1)

omit [Inhabited D] in
/-- For fusion with a streaming prover, each request can be generated
just before its answer. This also holds for partial and stateful trees. -/
theorem compileOpeningM_eq (sch : List Level) (tape : List Bool) (initial : H)
    (c : OpeningCoins E) (r : OpeningResponse Row E) :
    compileOpeningM saltBits low prepare cap answer sch tape initial c r = (do
        let (last,fs,os) ← ((rounds sch c).zip r.folds).foldlM
          (fun acc (x,m) => consumeM saltBits low prepare cap answer sch tape acc x m) (initial,[],[])
        let lv := sch.getD (sch.length-1) noLevel
        let o ← answer last lv (positions low lv c.query.queries)
        return (os ++ [o],⟨r.value,r.first,fs,r.last,r.word⟩)) := by
  let ask := fun (x : Nat × FoldCoins E) => requestAt low sch x.1 x.2.query
  have idx : ((rounds sch c).map ask).zipIdx =
      (rounds sch c).map (fun x => (ask x,x.1)) := by
    apply List.ext_getElem
    · simp
    · intros; simp [rounds]
  unfold compileOpeningM compileReadsM
  simp only [requests,List.dropLast_concat,List.getLast_concat]
  dsimp only [ask] at idx
  rw [idx,List.zip_map_left,List.foldlM_map]
  rfl

def compileRepetitionM {S : Constraints} (sch : List Level) (tape : List Bool) (initial : H)
    (c : RepetitionCoins E S) (r : RepetitionResponse Row E E S) :
    M (Openings D × RepetitionResponse D E E S) := do
  let suffix ← compileOpeningM saltBits low prepare cap answer sch tape initial c.opening r.opening
  return mapResponse (⟨r.zerocheck,r.lincheck,r.ringSwitch,·⟩) suffix

/-- Prepare the initial tree once. Both repetitions share this handle,
and only the cap and the requested openings reach the transcript. -/
def compileM {S : Constraints} (tape : List Bool) (c : SessionCoins E S) (r : Transcript E S)
    (sch : List Level := schedule S.m) : M (SessionResponse D E E S) := do
  let root ← publishM saltBits prepare sch tape 0 r.initial
  let play := fun i => compileRepetitionM saltBits low prepare cap answer sch
    (repetitionTape saltBits tape i sch) root
  let (left,a) ← play 0 c.first r.first
  let (right,b) ← play 1 c.second r.second
  return ⟨cap root,a,b,left,right⟩

omit [Inhabited D] in
/-- With the IOP transcript and salt fixed, the entire Merkle computation
depends on the two ordered read lists alone. This includes failure and any
state carried by the tree implementation. -/
theorem compileM_congr {S : Constraints} (sch : List Level) (tape : List Bool) (m : Transcript E S)
    (a b : SessionCoins E S)
    (left : requests low sch a.first.opening = requests low sch b.first.opening)
    (right : requests low sch a.second.opening = requests low sch b.second.opening) :
    compileM saltBits low prepare cap answer tape a m sch =
      compileM saltBits low prepare cap answer tape b m sch := by
  simp only [compileM,compileRepetitionM,
    compileOpeningM_congr saltBits low prepare cap answer left,
    compileOpeningM_congr saltBits low prepare cap answer right]

omit [Inhabited D] in
/-- The terminal batching challenges are verifier-local for the honest
computation. Only the addresses can affect the compiled response.
The reference wire format still transmits the challenges. -/
theorem compileM_terminal {S : Constraints}
    [Zero E] [Add E] [Mul E] [OfNat E 1] [Inv E] [Extension E]
    (lagrange : E → Fin 64 → E) (skip : SkipDomain E) (pinned : Fin 7 → E)
    (packing : Packing E) (ω : Nat → E)
    (sch : List Level) (encodeTable : Level → (Nat → E) → Codeword)
    (z : Table S) (tape : List Bool) (c : SessionCoins E S) (x y : QueryCoins E)
    (left : requestAt low sch (sch.length-1) x = requestAt low sch (sch.length-1) c.first.opening.query)
    (right : requestAt low sch (sch.length-1) y = requestAt low sch (sch.length-1) c.second.opening.query) :
    let run := fun d => compileM saltBits low prepare cap answer tape d
      (prove lagrange skip pinned packing ω low S z d sch encodeTable) sch
    run {c with first.opening.query := x, second.opening.query := y} = run c := by
  dsimp only
  rw [prove_terminal]
  apply compileM_congr
  · simp only [requests,rounds,left]
  · simp only [requests,rounds,right]

end

def prepareTree (lv : Level) :=
  Merkle.publish node leaf (lv.d-lv.cap)

local notation "consume" => consumeM (M := Id) saltBits low (prepareTree node leaf) Merkle.Tree.cap answersAt

def publish := publishM (M := Id) saltBits (prepareTree node leaf)

def compileOpening := compileOpeningM (M := Id) saltBits low (prepareTree node leaf) Merkle.Tree.cap answersAt

def compile {S : Constraints} (tape : List Bool) (c : SessionCoins E S) (r : Transcript E S)
    (sch : List Level := schedule S.m) : SessionResponse D E E S :=
  compileM (M := Id) saltBits low (prepareTree node leaf) Merkle.Tree.cap answersAt tape c r sch

theorem compileOpening_eq (sch : List Level) (tape : List Bool) (initial : Committed D)
    (c : OpeningCoins E) (r : OpeningResponse Row E) :
    compileOpening node leaf saltBits low sch tape initial c r =
      let (last,fs,os) := ((rounds sch c).zip r.folds).foldl
        (fun acc (x,m) => consume sch tape acc x m) (initial,[],[])
      let lv := sch.getD (sch.length-1) noLevel
      let o := answersAt last lv (positions low lv c.query.queries)
      (os ++ [o],(⟨r.value,r.first,fs,r.last,r.word⟩ : OpeningResponse D E)) := by
  unfold compileOpening
  rw [compileOpeningM_eq,List.foldl_eq_foldlM]
  rfl

variable [Zero E] [Add E] [Mul E] [OfNat E 1] [Inv E] [Extension E]
  (lagrange : E → Fin 64 → E) (skip : SkipDomain E) (pinned : Fin 7 → E)
  (packing : Packing E) (ω : Nat → E)

/-- Run the two sides of each oracle call together. Only the publisher
uses the salt tape. The initial publication is common to both repetitions. -/
def authenticated [DecidableEq D] (sch : List Level) (tape : List Bool) (r l : Nat) (lv : Level) :=
  let bits := if l = 0 then tape else repetitionTape saltBits tape r sch
  Merkle.query node leaf lv.d (lv.d-lv.cap) (saltsAt saltBits sch bits l)

/-- For every transcript, substituting authenticated reads preserves the
entire IOP decision. The publishers answer from their fixed codewords. -/
theorem accepts_authenticated [DecidableEq D] [DecidableEq E] (S : Constraints)
    (m : Transcript E S) (c : SessionCoins E S) (sch : List Level) (tape : List Bool) :
    accepts lagrange skip pinned packing ω low S m c sch (authenticated node leaf saltBits sch tape) =
      accepts lagrange skip pinned packing ω low S m c sch := by
  have same : authenticated node leaf saltBits sch tape =
      fun _ _ (lv : Level) => Oracle.query lv.d := by
    funext r l lv
    exact Merkle.query_eq node leaf (Nat.sub_le lv.d lv.cap) _
  rw [same]

theorem openFrom_eq (encodeTable : Level → (Nat → E) → Codeword) (sch : List Level)
    (start : Front E) (value : E) (c : OpeningCoins E) :
    openFrom ω low encodeTable sch start value c =
      let (f,folds) := (rounds sch c).foldl (fun (s,ys) x =>
        let (t,y) := step (M := Id) ω low Front.halve Front.message sample encodeTable sch s x
        (t,ys ++ [y])) (start,[])
      let (last,ms) := f.rounds false c.rounds
      ⟨value,start.message,folds,ms,(List.range (2 * last.size)).map (splitOf last.word)⟩ := by
  simp only [List.foldl_eq_foldlM]
  rfl

theorem fuse (sch : List Level) (tape : List Bool) (f : Front E) (tree : Committed D)
    (c : OpeningCoins E) :
    let pureRun := (rounds sch c).foldl (fun (s,ys) x =>
      let (t,y) := step (M := Id) ω low Front.halve Front.message sample (encode packing ω) sch s x
      (t,ys ++ [y])) (f,[])
    (pureRun.1,((rounds sch c).zip pureRun.2).foldl
      (fun acc (x,m) => consume sch tape acc x m) (tree,[],[])) =
      levelsFrom ω node leaf low saltBits packing.bit sch tape f tree c.folds := by
  have h := fuse_rounds (step (M := Id) ω low Front.halve Front.message sample (encode packing ω) sch) (consume sch tape)
    f (tree,[],[]) (rounds sch c)
  refine h.trans ?_
  unfold levelsFrom rounds
  congr 1
  funext ⟨s,cm,fs,os⟩ ⟨l,fc⟩
  unfold foldLevel
  simp only [List.foldl_eq_foldlM]
  rfl

theorem compile_openTable (sch : List Level) (S : Constraints) (table : Memo E) (tree : Committed D)
    (w : Witness S) (b : Batched E E S) (c : OpeningCoins E) :
    compileOpening node leaf saltBits low sch w.tape tree c (openTable ω low (encode packing ω) sch S table b c) =
      opening ω node leaf low saltBits packing.pack packing.bit S w b c sch (table,tree) := by
  have h := fuse node leaf saltBits low packing ω sch w.tape (firstFront S table.fn b c).1 tree c
  dsimp only at h
  have start : openTable ω low (encode packing ω) sch S table b c =
      openFrom ω low (encode packing ω) sch (firstFront S table.fn b c).1 (firstFront S table.fn b c).2 c := rfl
  simp only [compileOpening_eq,start,openFrom_eq,opening,openingLevels,← h,lastLevel,ask]

theorem compile_respond (S : Constraints) (z : Table S) (tape : List Bool) (table : Memo E)
    (tree : Committed D) (links : Fin (2*S.regions.length) → Claim E E S) (c : RepetitionCoins E S) :
    compileRepetitionM (M := Id) saltBits low (prepareTree node leaf) Merkle.Tree.cap answersAt (schedule S.m) tape tree c
      (respond lagrange skip pinned packing ω low (encode packing ω) (schedule S.m) S z table links c) =
      repetition lagrange skip pinned packing ω node leaf saltBits low S ⟨z,tape⟩ links c (table,tree) := by
  have h := compile_openTable node leaf saltBits low packing ω (schedule S.m) S table tree ⟨z,tape⟩
  unfold compileOpening at h
  simp only [compileRepetitionM, respond, repetition, h]
  rfl

variable {Op : Nat → Type} {Blind : Type} {width : Nat}
  {C : CircuitDescription Op} {commit : Commitment Blind width}
  (constraints : DecidedStatement C commit → Constraints)
  (tableOf : (s : DecidedStatement C commit) → Opening C (Blind := Blind) → Table (constraints s))

/-- For every challenge stream and tape, even a short tape, the existing
prover produces exactly the compiled IOP messages. Includes the shared
initial cap, all subsequent publications, and both lists of openings. -/
theorem compile_prove (s : DecidedStatement C commit) (a : Opening C (Blind := Blind))
    (tape : List Bool) (c : SessionCoins E (constraints s)) :
    compile node leaf saltBits low tape c
      (prove lagrange skip pinned packing ω low (constraints s) (tableOf s a) c) =
    session C commit constraints tableOf lagrange skip pinned packing ω node leaf saltBits low s a tape c := by
  unfold session
  dsimp only
  rw [memo_bit]
  have same : packed packing.pack (S := constraints s) ⟨tableOf s a,[]⟩ =
      packed packing.pack (S := constraints s) ⟨tableOf s a,tape⟩ := rfl
  simp only [prove, compile, compileM, compile_respond, Witness.repetition, prepareOpening, commitLevel,
    commitRows, publishM, prepareTree, encode, same]
  rfl

/-- Composing the prover equality with verifier equality requires no
collision assumption. It preserves the decision on the same honest run. -/
theorem replay_compiled [DecidableEq D] [DecidableEq E] (s : DecidedStatement C commit)
    (a : Opening C (Blind := Blind)) (tape : List Bool) (c : SessionCoins E (constraints s)) :
    let response := prove lagrange skip pinned packing ω low (constraints s) (tableOf s a) c
    Plain.replay lagrange skip pinned packing ω node leaf saltBits low (constraints s)
        (compile node leaf saltBits low tape c response) c =
      flock C commit constraints lagrange skip pinned packing ω node leaf saltBits low s
        (session C commit constraints tableOf lagrange skip pinned packing ω node leaf saltBits low s a tape c) c := by
  dsimp only
  rw [compile_prove, Plain.flock_eq]

end Constructions.FlockTyped.IOP
