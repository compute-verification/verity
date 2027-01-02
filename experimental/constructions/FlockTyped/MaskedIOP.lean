module

public import constructions.FlockTyped.MaskedCompile
public import constructions.FlockTyped.MaskedSession
public import constructions.FlockTyped.InnerProgram

/-! The masked prover before and after authentication. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.IOP
open Verity

variable {E D : Type} [Inhabited D] (node : D → D → D) (leaf : Row → List Bool → D)
  (tauLeaf : Word → List Bool → D) (saltBits : Nat) (point : Nat → E) (low : E → Nat)
  [Zero E] [Add E] [Mul E] [OfNat E 1] [Inv E] [Extension E] [DecidableEq E]
  (lagrange : E → Fin 64 → E) (skip : SkipDomain E) (pinned : Fin 7 → E)
  (packing : Packing E) (ω : Nat → E) (padding : E)

/-- Before authentication the scalar τ occupies the field for its commitment. -/
def inner {S : Constraints} (p : Pads E (padCount S)) (c : E)
    (rows : List (Equation (Affine E (padCount S)))) (ch : InnerCoins E) : InnerResponse E E :=
  let (ρ,σ,l) := innerBatch p rows ch
  let τ := Arithmetic.collect (M := Id) (Linear.product (padCount S))
    (Polynomial.rowInputs l.coeff (List.ofFn p.μ)) (fun out => out 0)
  let y := Polynomial.combined ch.β (withPadding p.h p.hPad) (withPadding p.μ p.μPad)
  ⟨c + p.h (Slot.c : Slot S).index,ρ,σ,τ,y⟩

omit [Inv E] [Extension E] [DecidableEq E] in
/-- The sent polynomial uses one challenge shared across all coefficients.
The separate refusal test for a zero challenge still applies. -/
theorem inner_polynomial {S : Constraints} (p : Pads E (padCount S)) (c : E)
    (rows : List (Equation (Affine E (padCount S)))) (ch : InnerCoins E) :
    (inner p c rows ch).y = List.zipWith (fun u v => u + ch.β * v)
      (withPadding p.h p.hPad) (withPadding p.μ p.μPad) :=
  Polynomial.combined_eq ..

omit [Inv E] [Extension E] [DecidableEq E] in
/-- The value committed before β depends only on the batched row and μ. -/
theorem inner_tau {S : Constraints} (p : Pads E (padCount S)) (c : E)
    (rows : List (Equation (Affine E (padCount S)))) (ch : InnerCoins E) :
    (inner p c rows ch).sealed = padDot (innerBatch p rows ch).2.2.coeff (List.ofFn p.μ) := by
  simp only [inner,Arithmetic.collect_eq,Polynomial.product_padDot]
  rfl

omit [Inhabited D] [Inv E] [Extension E] in
/-- The complete equation list on arbitrary replies. The Boolean check
independently rejects invalid lengths, openings and zero challenges. -/
theorem checkInner_equations [DecidableEq D] {S : Constraints} (root : D)
    (rows : List (Equation (Affine E (padCount S)))) (r : InnerResponse E D)
    (ch : InnerCoins E) (o : InnerOpenings E D) :
    let l := batchRows (rows ++ tripleRows (S := S) ch.sacrifice r.ρ r.σ) ch.batch
    let sides := Polynomial.rowSides l.coeff r.y ch.β l.const o.τ
    (sides (.inl 0),sides (.inr 0)) ::
      Polynomial.checks point r.y ch.β ((columnsAt (k := padCount S) low ch.columns).zip o.columns) =
      (checkInner node leaf tauLeaf saltBits packing.bit point low root rows r ch o).1 := by
  simp only [Polynomial.rowSides_eq,Polynomial.checks_eq]
  rfl

omit [Inhabited D] [Inv E] [Extension E] in
/-- The single-input circuit gives exactly the verifier's equations, with
no condition on which columns were opened or whether any check passes. -/
theorem checkInner_shared [DecidableEq D] {S : Constraints} (root : D)
    (rows : List (Equation (Affine E (padCount S)))) (r : InnerResponse E D)
    (ch : InnerCoins E) (o : InnerOpenings E D) (long : padCount S ≤ r.y.reverse.length) :
    let l := batchRows (rows ++ tripleRows (S := S) ch.sacrifice r.ρ r.σ) ch.batch
    Polynomial.innerSides point l.coeff r.y long ch.β l.const o.τ
      ((columnsAt (k := padCount S) low ch.columns).zip o.columns) =
      (checkInner node leaf tauLeaf saltBits packing.bit point low root rows r ch o).1 := by
  simp only [Polynomial.innerSides_eq]
  rfl

def compileInner {k : Nat} (p : Pads E k) (columns : List Nat) (r : InnerResponse E E) :
    D × InnerOpenings E D × InnerResponse E D :=
  let t := compilePads node leaf packing point p
  let answers := t.2 columns
  (t.1.getD 0 default,
    ⟨r.sealed,p.tauSalt,answers.map Prod.fst,answers.map (·.2.1),answers.map (·.2.2)⟩,
    ⟨r.c,r.ρ,r.σ,tauLeaf (packing.bit r.sealed) p.tauSalt,r.y⟩)

omit [Inv E] [Extension E] [DecidableEq E] in
theorem compile_inner {S : Constraints} (p : Pads E (padCount S)) (c : E)
    (rows : List (Equation (Affine E (padCount S)))) (ch : InnerCoins E) :
    compileInner node leaf tauLeaf point packing p (columnsAt (k := padCount S) low ch.columns) (inner p c rows ch) =
      (padsRoot node leaf packing.bit point p,innerResponse node leaf tauLeaf packing.bit point low p c rows ch) := by
  have h := compilePads_eq node leaf low packing point p ch.columns
  have hr := congrArg Prod.fst h
  have ha := congrArg Prod.snd h
  dsimp only at hr ha
  simp only [compileInner,hr,ha,List.map_map,inner_tau,inner_polynomial]
  rfl

/-- Private state for one repetition. Only the compiled messages and openings
are sent. In particular, the prover keeps the pads and the unqueried rows. -/
structure MaskedRound (E : Type) (S : Constraints) where
  pads : Pads E (padCount S)
  covered : MaskedMessages Row E E S
  argument : InnerResponse E E
  failed : Bool

def maskedRound (S : Constraints) (z : Table S) (bl : Blinds E) (rep : Nat)
    (links : Fin (2 * S.regions.length) → Claim E E S) (drawn : Pads E (padCount S)) (c : MaskedCoins E S) :
    MaskedRound E S :=
  let ((b,repeated),zr,lr,sr) := honestFront lagrange skip pinned packing S z links c.plain
  let r := openHidden low packing ω S z bl rep b c.opening
  let p := { drawn with h := closePads S drawn.h }
  let m := cover p.h ⟨zr,lr,sr,r⟩
  let (b,_,rows) := maskedFront lagrange skip pinned packing S links m (repeated + p.h (Slot.c : Slot S).index) c.plain
  let claim := laneClaim b.total (FlockTyped.read m).opening c.plain.opening Wide.tabulate
  let hand := handOver claim (FlockTyped.read m).opening.handOver c.pair
  ⟨p,m,inner p repeated (rows ++ hand) c.inner,innerFails p (rows ++ hand) c.inner⟩

theorem maskedRound_terminal (S : Constraints) (z : Table S) (bl : Blinds E) (rep : Nat)
    (links : Fin (2 * S.regions.length) → Claim E E S) (drawn : Pads E (padCount S))
    (c : MaskedCoins E S) (q : QueryCoins E) (u : List E) :
    let run := maskedRound low lagrange skip pinned packing ω S z bl rep links drawn
    run {c with plain.opening.query := q, inner.columns := u} = run c := by
  rfl

def compileRound {S : Constraints} (tape : List Bool) (tree : Committed D) (c : MaskedCoins E S)
    (r : MaskedRound E S) : MaskedOpenings D E × MaskedResponse D E S :=
  let m := r.covered
  let (o,a) := compileHidden node leaf saltBits low (hiddenSchedule S.m) tape tree c.plain.opening m.opening
  let (root,oi,ri) := compileInner node leaf tauLeaf point packing r.pads
    (columnsAt (k := padCount S) low c.inner.columns) r.argument
  (⟨o,oi⟩,⟨root,⟨m.zerocheck,m.lincheck,m.ringSwitch,a⟩,ri⟩)

theorem compile_maskedRound (S : Constraints) (w : Witness S) (tree : Committed D) (bl : Blinds E)
    (rep : Nat) (links : Fin (2 * S.regions.length) → Claim E E S) (drawn : Pads E (padCount S)) (c : MaskedCoins E S) :
    let r := maskedRound low lagrange skip pinned packing ω S w.table bl rep links drawn c
    (compileRound node leaf tauLeaf saltBits point low packing w.tape tree c r,r.failed) =
    maskedRepetitionResponse lagrange skip pinned packing ω node leaf tauLeaf saltBits point low S w tree bl rep links drawn c := by
  have h := compile_openHidden node leaf saltBits low packing ω S w tree bl rep
    (honestFront lagrange skip pinned packing S w.table links c.plain).1.1 c.opening
  simp only [maskedRepetitionResponse,← h,compileRound,maskedRound,compile_inner]
  simp only [maskedFront, FlockTyped.read, cover, MaskedMessages.over, HiddenResponse.over,
    compileHidden, compileOpening_eq, laneClaim, show c.opening.opening = c.plain.opening from rfl]

/-- The initial table is shared by both repetitions. -/
structure MaskedTables (E : Type) (S : Constraints) where
  initial : Codeword
  (first second : MaskedRound E S)

/-- One table computation for complete and interrupted exchanges.
On a refusal the peer may already have received some of these replies. -/
def maskedTables (S : Constraints) (sl : MaskSlot) (z : Table S) (t : MaskedTape E S)
    (c : MaskedSessionCoins E S) : MaskedTables E S :=
  let w := fillSlot sl t.slot z
  let play := fun (r : Fin 2) => maskedRound low lagrange skip pinned packing ω S w t.blinds r
    (link S c.points) (t.pads r)
  ⟨hiddenTable packing ω padding S w t.blinds,play 0 c.first,play 1 c.second⟩

def MaskedTables.failed {S : Constraints} (t : MaskedTables E S) :=
  t.first.failed || t.second.failed

/-- For a complete response both repetitions must finish. -/
def proveMasked (S : Constraints) (sl : MaskSlot) (z : Table S) (t : MaskedTape E S)
    (c : MaskedSessionCoins E S) : Option (MaskedTables E S) :=
  if c.stops packing pinned sl then none else
    let tables := maskedTables low lagrange skip pinned packing ω padding S sl z t c
    if tables.failed then none else some tables

/-- The terminal queries affect neither refusal test nor any table, even
when the prover stops after emitting a prefix of the response. -/
theorem maskedTables_terminal {S : Constraints} (sl : MaskSlot) (z : Table S) (t : MaskedTape E S)
    (c : MaskedSessionCoins E S) (x y : QueryCoins E) (u v : List E) :
    let d := {c with
      first.plain.opening.query := x, second.plain.opening.query := y,
      first.inner.columns := u, second.inner.columns := v}
    let tables := maskedTables low lagrange skip pinned packing ω padding S sl z t
    d.stops packing pinned sl = c.stops packing pinned sl ∧ tables d = tables c := by
  refine ⟨rfl,?_⟩
  simp only [maskedTables,maskedRound_terminal]

def compileMasked {S : Constraints} (tape : List Bool) (c : MaskedSessionCoins E S) (t : MaskedTables E S) :
    MaskedSessionResponse D E S :=
  let tree := publish node leaf saltBits (hiddenSchedule S.m) tape 0 t.initial
  let play := fun i => compileRound node leaf tauLeaf saltBits point low packing
    (repetitionTape saltBits tape i (schedule S.m)) tree
  let a := play 0 c.first t.first
  let b := play 1 c.second t.second
  ⟨tree.cap,a.2,b.2,a.1,b.1⟩

omit [OfNat E 1] [Inv E] [Extension E] [DecidableEq E] in
/-- Fixing the masked tables and salts leaves just two kinds of reads per
repetition. Repeated indices and their order are part of both lists. -/
theorem compileMasked_congr {S : Constraints} (tape : List Bool) (t : MaskedTables E S)
    (a b : MaskedSessionCoins E S)
    (left : requests low (hiddenSchedule S.m) a.first.plain.opening =
      requests low (hiddenSchedule S.m) b.first.plain.opening)
    (right : requests low (hiddenSchedule S.m) a.second.plain.opening =
      requests low (hiddenSchedule S.m) b.second.plain.opening)
    (pads₁ : columnsAt (k := padCount S) low a.first.inner.columns = columnsAt (k := padCount S) low b.first.inner.columns)
    (pads₂ : columnsAt (k := padCount S) low a.second.inner.columns = columnsAt (k := padCount S) low b.second.inner.columns) :
    compileMasked node leaf tauLeaf saltBits point low packing tape a t =
      compileMasked node leaf tauLeaf saltBits point low packing tape b t := by
  simp only [compileMasked,compileRound,compileHidden,compileOpening,pads₁,pads₂,
    compileOpeningM_congr (M := Id) saltBits low (prepareTree node leaf) Common.Merkle.Tree.cap answersAt left,
    compileOpeningM_congr (M := Id) saltBits low (prepareTree node leaf) Common.Merkle.Tree.cap answersAt right]

open Verity.Security
variable {Op : Nat → Type} {Blind : Type} {width : Nat}
  {C : CircuitDescription Op} {commit : Commitment Blind width}
  (constraints : DecidedStatement C commit → Constraints)
  (tableOf : (s : DecidedStatement C commit) →
    Opening C (Blind := Blind) → Table (constraints s))
  (slot : DecidedStatement C commit → MaskSlot)

/-- Compilation preserves the replies and the failure bit even when
the challenge vector forces a refusal. No shape premise is needed. -/
theorem compile_maskedTables (s : DecidedStatement C commit)
    (a : Opening C (Blind := Blind)) (t : MaskedTape E (constraints s))
    (c : MaskedSessionCoins E (constraints s)) :
    let tables := maskedTables low lagrange skip pinned packing ω padding (constraints s) (slot s) (tableOf s a) t c
    (compileMasked node leaf tauLeaf saltBits point low packing t.salts c tables,tables.failed) =
      maskedResponse C commit constraints tableOf slot lagrange skip pinned packing ω padding node leaf tauLeaf
        saltBits point low s a t c := by
  simp only [maskedResponse,← compile_maskedRound,maskedWitness,Witness.repetition]
  rfl

/-- Equality of complete optional responses for all tapes and challenges.
This includes both ways to stop and requires no assumption about hashing. -/
theorem compile_proveMasked (s : DecidedStatement C commit)
    (a : Opening C (Blind := Blind)) (t : MaskedTape E (constraints s))
    (c : MaskedSessionCoins E (constraints s)) :
    (proveMasked low lagrange skip pinned packing ω padding (constraints s) (slot s) (tableOf s a) t c).map
      (compileMasked node leaf tauLeaf saltBits point low packing t.salts c) =
    maskedSession C commit constraints tableOf slot lagrange skip pinned packing ω padding node leaf tauLeaf
      saltBits point low s a t c := by
  unfold maskedSession proveMasked
  split
  · rfl
  rw [← compile_maskedTables node leaf tauLeaf saltBits point low lagrange skip pinned packing ω padding
    constraints tableOf slot s a t c]
  dsimp only
  split
  · rfl
  rfl

/-- Substitute the compiled prover even inside a distribution or a security game. -/
theorem maskedSession_eq :
    maskedSession C commit constraints tableOf slot lagrange skip pinned packing ω padding node leaf tauLeaf
      saltBits point low =
    fun s a t c =>
      (proveMasked low lagrange skip pinned packing ω padding (constraints s) (slot s) (tableOf s a) t c).map
        (compileMasked node leaf tauLeaf saltBits point low packing t.salts c) := by
  funext s a t c
  exact (compile_proveMasked node leaf tauLeaf saltBits point low lagrange skip pinned packing ω padding
    constraints tableOf slot s a t c).symm

/-- The ordered addresses determine the whole response, including the
parts computed before a refusal. The challenges can still differ on the wire. -/
theorem maskedSession_terminal (s : DecidedStatement C commit)
    (a : Opening C (Blind := Blind)) (t : MaskedTape E (constraints s))
    (c : MaskedSessionCoins E (constraints s)) (x y : QueryCoins E) (u v : List E) :
    let sch := hiddenSchedule (constraints s).m
    let reads := fun q cs => (requestAt low sch (sch.length-1) q,columnsAt (k := padCount (constraints s)) low cs)
    let run := maskedResponse C commit constraints tableOf slot lagrange skip pinned packing ω padding
      node leaf tauLeaf saltBits point low s a t
    let session := maskedSession C commit constraints tableOf slot lagrange skip pinned packing ω padding
      node leaf tauLeaf saltBits point low s a t
    let d := {c with
      first.plain.opening.query := x, second.plain.opening.query := y,
      first.inner.columns := u, second.inner.columns := v}
    reads x u = reads c.first.plain.opening.query c.first.inner.columns →
    reads y v = reads c.second.plain.opening.query c.second.inner.columns →
    d.stops packing pinned (slot s) = c.stops packing pinned (slot s) ∧ run d = run c ∧ session d = session c := by
  intro sch reads run session d l r
  obtain ⟨left,pads₁⟩ := Prod.mk.inj l
  obtain ⟨right,pads₂⟩ := Prod.mk.inj r
  dsimp only [sch] at left right
  obtain ⟨stop,tables⟩ := maskedTables_terminal low lagrange skip pinned packing ω padding
    (slot s) (tableOf s a) t c x y u v
  have full : run d = run c := by
    dsimp only [run,d]
    rewrite [← compile_maskedTables, ← compile_maskedTables, tables]
    refine Prod.ext ?_ rfl
    refine compileMasked_congr node leaf tauLeaf saltBits point low packing t.salts _ _ c ?_ ?_ pads₁ pads₂
    · simp only [requests,rounds,left]
    · simp only [requests,rounds,right]
  refine ⟨stop,full,?_⟩
  unfold session maskedSession
  unfold run at full
  rw [full,stop]

end Constructions.FlockTyped.IOP
