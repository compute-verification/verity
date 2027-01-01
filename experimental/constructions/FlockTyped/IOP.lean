module

public import constructions.FlockTyped.Session
public import constructions.Common.Oracle

/-! Flock before authentication. The prover fixes a table at each level.
The verifier computes the query addresses from its own challenges. There
is no prover-supplied answer separate from the table. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.IOP

abbrev Row := List Word
abbrev Codeword := List Row

/-- In the existing message layout each fold’s table field
(`cap`) holds the next codeword. The initial codeword is shared. -/
structure Transcript (E : Type) (S : Constraints) where
  initial : Codeword
  first : RepetitionResponse Row E E S
  second : RepetitionResponse Row E E S

variable {E : Type} [Zero E] [Add E] [Mul E] [OfNat E 1] [Inv E] [Extension E]
  (lagrange : E → Fin 64 → E) (skip : SkipDomain E) (pinned : Fin 7 → E)
  (packing : Packing E) (ω : Nat → E) (low : E → Nat)

def encode (lv : Level) (g : Nat → E) : Codeword :=
  (List.range (2^lv.d)).map (codeRow ω packing.bit lv g)

/-- Each nonterminal level fixes the next codeword after the lane
rounds and before the sample and consistency replies. -/
def step {M : Type → Type} [Monad M] (receive : Wide E → Front E → M (Front E))
    (send : Front E → M (Said E)) (atPoint : (Nat → E) → List E → M ((Nat → Wide E) × E))
    (encodeTable : Level → (Nat → E) → Codeword)
    (sch : List Level) (f : Front E) (x : Nat × FoldCoins E) : M (Front E × Fold Row E) := do
  let (l,c) := x
  let (next,ms) ← f.roundsM true c.rounds receive send
  let table := encodeTable (sch.getD (l+1) noLevel) next.table
  let (g,ys) ← c.samples.foldlM (fun (g,ys) (z,β) => do
    let (weight,y) ← atPoint g.table z
    let reply ← send {g with weight}
    return ((g.join weight β).tabled,ys ++ [(y,reply)])) (next,[])
  let lv := sch.getD l noLevel
  let weight := (consistencyTable ω lv (positions low lv c.query.queries) c.query.alpha).fn
  let batch ← send {g with weight}
  return ((g.join weight c.query.batch).tabled,⟨ms,table,ys,batch⟩)

def rounds (sch : List Level) (c : OpeningCoins E) :=
  (List.range (sch.length - 1)).zip c.folds

/-- The common suffix starts at the initial front in Flock and at
the split blinded word in masked Flock. -/
def openFromM {M : Type → Type} [Monad M] (receive : Wide E → Front E → M (Front E))
    (send : Front E → M (Said E)) (atPoint : (Nat → E) → List E → M ((Nat → Wide E) × E))
    (encodeTable : Level → (Nat → E) → Codeword)
    (sch : List Level) (start : Front E) (value : E) (c : OpeningCoins E) :
    M (OpeningResponse Row E) := do
  let first ← send start
  let (f,folds) ← (rounds sch c).foldlM (fun (s,ys) x => do
    let (t,y) ← step ω low receive send atPoint encodeTable sch s x
    return (t,ys ++ [y])) (start,[])
  let (last,ms) ← f.roundsM false c.rounds receive send
  return ⟨value,first,folds,ms,(List.range (2 * last.size)).map (splitOf last.word)⟩

def openFrom (encodeTable : Level → (Nat → E) → Codeword) (sch : List Level)
    (start : Front E) (value : E) (c : OpeningCoins E) : OpeningResponse Row E :=
  Id.run (openFromM ω low Front.halve Front.message sample encodeTable sch start value c)

/-- The first sample is handled by the same local operation as the
samples at later levels. Its weights stay with the prover. -/
def openTableM {M : Type → Type} [Monad M] (receive : Wide E → Front E → M (Front E))
    (send : Front E → M (Said E)) (atPoint : (Nat → E) → List E → M ((Nat → Wide E) × E))
    (encodeTable : Level → (Nat → E) → Codeword) (sch : List Level) (S : Constraints) (table : Memo E)
    (b : Batched E E S) (c : OpeningCoins E) : M (OpeningResponse Row E) := do
  let (weights,value) ← atPoint table.fn c.point
  let start := initialFront S table.fn b c.batch weights
  openFromM ω low receive send atPoint encodeTable sch start value c

def openTable (encodeTable : Level → (Nat → E) → Codeword) (sch : List Level) (S : Constraints) (table : Memo E)
    (b : Batched E E S) (c : OpeningCoins E) : OpeningResponse Row E :=
  Id.run (openTableM ω low Front.halve Front.message sample encodeTable sch S table b c)

def respond (encodeTable : Level → (Nat → E) → Codeword) (sch : List Level) (S : Constraints) (z : Table S) (table : Memo E)
    (links : Fin (2 * S.regions.length) → Claim E E S) (c : RepetitionCoins E S) :
    RepetitionResponse Row E E S :=
  let ((b,_),zr,lr,sr) := honestFront lagrange skip pinned packing S z links c
  ⟨zr,lr,sr,openTable ω low encodeTable sch S table b c.opening⟩

/-- Fix the first table before either repetition. No salts or hashes are inputs. -/
def prove (S : Constraints) (z : Table S) (c : SessionCoins E S)
    (sch : List Level := schedule S.m)
    (encodeTable : Level → (Nat → E) → Codeword := encode packing ω) : Transcript E S :=
  let table := memo (2 ^ (S.m - 7)) (packed packing.pack (S := S) ⟨z,[]⟩)
  let initial := encodeTable (sch.getD 0 noLevel) table.fn
  let play := respond lagrange skip pinned packing ω low encodeTable sch S z table (link S c.points)
  ⟨initial,play c.first,play c.second⟩

/-- The final query is a read only. It changes no table or algebraic reply,
even in the following repetition. -/
theorem prove_terminal {S : Constraints} (sch : List Level) (encodeTable : Level → (Nat → E) → Codeword)
    (z : Table S) (c : SessionCoins E S) (x y : QueryCoins E) :
    prove lagrange skip pinned packing ω low S z
      {c with first.opening.query := x, second.opening.query := y} sch encodeTable =
      prove lagrange skip pinned packing ω low S z c sch encodeTable := by
  rfl

def requestAt (sch : List Level) (l : Nat) (q : QueryCoins E) :=
  let lv := sch.getD l noLevel
  (lv,positions low lv q.queries)

/-- The final query uses the last level. Every earlier query uses the
table fixed *before* the corresponding fold. -/
def requests (sch : List Level) (c : OpeningCoins E) : List (Level × List Nat) :=
  ((rounds sch c).map fun (l,fc) => requestAt low sch l fc.query) ++
    [requestAt low sch (sch.length-1) c.query]

/-- The ideal read interface. Only addressed rows reach the algebraic check.
The two empty lists are unused fields of its shared input layout. -/
def read (fetch : Nat → Level → Codeword → List Nat → Option Codeword) (tables : List Codeword) (qs : List (Level × List Nat)) : Option (Openings Row) := do
  guard (tables.length = qs.length)
  (tables.zip qs).zipIdx.mapM fun ((table,lv,is),l) => do
    let rows ← fetch l lv table is
    guard (rows.all (·.length == 2^lv.lanes))
    return ⟨rows,[],[]⟩

def check [DecidableEq E] (fetch : Nat → Level → Codeword → List Nat → Option Codeword)
    (sch : List Level) (S : Constraints) (initial : Codeword)
    (links : Fin (2 * S.regions.length) → Claim E E S)
    (m : RepetitionResponse Row E E S) (c : RepetitionCoins E S) : Bool :=
  let r := m.opening
  let tables := initial :: r.folds.map (·.cap)
  (read fetch tables (requests low sch c.opening)).any fun answers =>
  let (b,es,p) := checkFront lagrange skip pinned packing S links m.zerocheck m.lincheck m.ringSwitch c
    (foldedRow lagrange S) (basisTable packing S)
  let (eqs,shapes,_) := checkFrom ω packing.pack low sch S initial b.sums
    r.folds r.last r.word c.opening answers (begin b.total r.value r.first c.opening.point c.opening.batch)
  shapes && ((r.folds.zipIdx.take 1).all fun (f,l) => f.Sends sch l) &&
    (es ++ eqs).all (fun e => decide (e.1 = e.2)) && decide (p.claim = p.a * p.b)

/-- The default semantics is direct access. A replacement is supplied separately
for each repetition and level. Verifier arithmetic sees only the requested rows. -/
def accepts [DecidableEq E] (S : Constraints) (m : Transcript E S) (c : SessionCoins E S)
    (sch : List Level := schedule S.m)
    (fetch : Nat → Nat → Level → Codeword → List Nat → Option Codeword :=
      fun _ _ lv => Common.Oracle.query lv.d) : Bool :=
  let test := fun r => check lagrange skip pinned packing ω low (fetch r) sch S m.initial
    (fun i => (link S c.points i).lift)
  test 0 m.first c.first && test 1 m.second c.second

end Constructions.FlockTyped.IOP
