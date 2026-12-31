module

public import constructions.FlockTyped.ZerocheckVerifier
public import constructions.FlockTyped.LincheckSkip
public import constructions.FlockTyped.LincheckWitness

/-! The prover starts with the three bit tables and public interpolation
data. The verifier alone starts with the challenges. The two copies of
the final evaluations are the inputs to lincheck and ring switch. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Zerocheck
open Verity.Circuit Arithmetic Linear
open Shape (axis prod)
open scoped Program

abbrev Size (n : Nat) := axis (2^n)
abbrev Matrix (n : Nat) := prod (Size n) Row
abbrev Trace (n : Nat) := (Matrix n).sum ((Matrix n).sum (Matrix n))
abbrev Samples (n : Nat) := prod Row (Tables (2^n))

/-- Extend one equality table by the next high bit, low half first. -/
def equality : (n : Nat) → Circuit (Scalar.sum (axis n)) (Size n)
  | 0 => .ret (.ofFn fun _ => .inl 0)
  | n+1 =>
    program (one,x) do
      let (earlier,last) ← (.ret (.ofFn (Sum.elim Fin.castSucc (fun _ => Fin.last n))) :
        Circuit (axis (n+1)) ((axis n).sum Scalar)) x
      let t ← equality n (one,earlier)
      let low ← add (one,last)
      let pairs ← (.ret (.ofFn fun (i,j) => Sum.elim
        (fun _ => .inl ⟨i.val % 2^n, Nat.mod_lt _ (Nat.two_pow_pos _)⟩)
        (fun _ => .inr (if i.val.testBit n then .inr 0 else .inl 0)) j) :
        Circuit ((Size n).sum Pair) (prod (Size (n+1)) Pair)) (t,low,last)
      let entries ← mul.map (2^(n+1)) pairs
      let row ← (.ret (.ofFn fun i => (i,0)) : Circuit (prod (Size (n+1)) Scalar) (Size (n+1))) entries
      return row

def outer (n : Nat) : Circuit ((axis 7).sum (axis (n-7))) (axis n) :=
  .ret (.ofFn fun i => if h : i.val < 7 then .inl ⟨i.val,h⟩ else .inr ⟨i.val-7,by omega⟩)

/-- At a public skip node compute (A·B,C) on every remaining address.
These values depend only on the table and domain, so both repetitions
can share them. -/
def sample (n : Nat) : Circuit ((Trace n).sum Row) (Tables (2^n)) :=
  program ((a,b,c),w) do
    let left ← collapse (2^n) 64 (w,a)
    let right ← collapse (2^n) 64 (w,b)
    let third ← collapse (2^n) 64 (w,c)
    let ab ← pointwise mul (2^n) (left,right)
    return (ab,third)

def weighted (n : Nat) : Circuit ((Size n).sum (Tables (2^n))) Pair :=
  program (e,ab,c) do
    let u ← product (2^n) (e,ab)
    let v ← product (2^n) (e,c)
    return (u,v)

def rows (n : Nat) : Circuit (Scalar.sum ((axis n).sum (Samples n))) (Tables 64) :=
  program (one,x,samples) do
    let e ← equality n (one,x)
    let pairs ← (weighted n).mapWith 64 (e,samples)
    let answer ← unpair 64 pairs
    return answer

/-- Reindex adjacent entries into the two halves expected by lincheck. -/
def adjacent (n : Nat) : Circuit (Tables (2^(n+1))) (Tables (2^n+2^n)) :=
  let perm (i : Fin (2^n+2^n)) : Fin (2^(n+1)) :=
    ⟨if i.val < 2^n then 2*i.val else 2*(i.val-2^n)+1, by rw [Nat.pow_succ]; split <;> omega⟩
  .ret (.ofFn (Sum.map perm perm))

def quadratic (n : Nat) :
    Circuit ((Tables (2^n+2^n)).sum (Scalar.sum (axis n))) Pair :=
  program (tables,one,x) do
    let e ← equality n (one,x)
    let columns ← (.ret (.ofFn fun (i,j) => column (2^n) i j) :
      Circuit (Tables (2^n+2^n)) (prod (Size n) Column)) tables
    let pairs ← terms.map (2^n) columns
    let uv ← unpair (2^n) pairs
    let q ← weighted n (e,uv)
    return q

abbrev Draws (n : Nat) := prod (axis n) (Pair.sum Pair)
abbrev State (n : Nat) := (Tables (2^n)).sum (Scalar.sum ((axis n).sum (Scalar.sum (Draws n))))

def rounds : (n : Nat) → Circuit (State n) (Pair.sum ((axis n).sum Scalar))
  | 0 =>
    program (ab,one,x,claim,draws) do
      return (ab,x,claim)
  | n+1 =>
    program (tables,one,x,claim,draws) do
      let (head,tail) ← Linear.split n x
      let (point,draw,rest) ← (.ret (.ofFn (Sum.elim (fun j => (0,.inl j))
        (Sum.elim (fun j => (0,.inr j)) (fun (i,j) => (i.succ,j))))) :
        Circuit (Draws (n+1)) (Pair.sum (Pair.sum (Draws n)))) draws
      let t ← adjacent n tables
      let q ← Program.annotate prover (quadratic n) (t,one,tail)
      let (next,r) ← Program.annotate verifier step (claim,q,point,draw)
      let issued ← Program.annotate prover (wires Scalar) r
      let folded ← Program.annotate prover (foldBoth (2^n)) (t,issued)
      let (ab,rs,final) ← rounds n (folded,one,tail,next,rest)
      let all ← (.ret (.ofFn fun i => Fin.cases (.inl 0) Sum.inr i) :
        Circuit (Scalar.sum (axis n)) (axis (n+1))) (issued,rs)
      return (ab,all,final)

abbrev Local (n : Nat) := ((Matrix n).sum (Matrix n)).sum (Basis.sum ((axis 7).sum (Row.sum (Samples n))))
abbrev Random (n : Nat) := (axis (n-7)).sum ((Tables 64).sum (Scalar.sum (Draws n)))
abbrev Endpoints (n : Nat) := (Scalar.sum ((axis n).sum ((axis n).sum (Pair.sum Scalar)))).sum
  (Pair.sum Pair)

def session (n : Nat) : Circuit ((Local n).sum (Random n)) (Endpoints n) :=
  program (((a,b),((scale,one),nodes),pinned,others,samples),fresh,weights,z,draws) do
    let x ← Program.annotate prover (outer n) (pinned,fresh)
    let (ab,third) ← Program.annotate prover (rows n) (one,x,samples)
    let (claim,value) ← Program.annotate verifier start ((ab,third),weights)
    let challenge ← Program.annotate prover (wires Scalar) z
    let w ← Program.annotate prover interpolate (challenge,(scale,one),nodes)
    let left ← Program.annotate prover (collapse (2^n) 64) (w,a)
    let right ← Program.annotate prover (collapse (2^n) 64) (w,b)
    let (ends,rs,final) ← rounds n ((left,right),one,x,claim,draws)
    let received ← Program.annotate verifier (wires Pair) ends
    let other ← Program.annotate prover interpolate (challenge,(scale,one),others)
    let localC ← Program.annotate prover (product 64) (third,other)
    return ((challenge,rs,x,ends,localC),received,final,value)

def source (n : Nat) := owners (A := Local n) (B := Random n)
def target (n : Nat) :=
  owners (A := Scalar.sum ((axis n).sum ((axis n).sum (Pair.sum Scalar)))) (B := Pair.sum Pair)

variable {E : Type} [Zero E] [Add E] [Mul E] [OfNat E 1] [Inv E]
  (nodes : Fin 64 → E) (scale : E) (skip : SkipDomain E) (pinned : Fin 7 → E)
  (S : Constraints) (z : Table S) (ch : ZerocheckCoins E S)

/-- Sparse matrix products are computed before any challenge, in GF(2).
The field program receives the three tables as indicators in address order. -/
def traceBits : (Trace (S.m-6)).Pos → E :=
  let table (f : Nat → Bool) : (Matrix (S.m-6)).Pos → E :=
    fun (j,s) => ones f (s.val + 64*j.val)
  let applyRows rows := bit (S := S) fun o i => rowParity (rows i) (z o)
  Sum.elim (table (applyRows S.rowsA)) (Sum.elim (table (applyRows S.rowsB)) (table (bit z)))

def sampleInput (i : Fin 64) : ((Trace (S.m-6)).sum Row).Pos → E :=
  Sum.elim (traceBits S z) (weights nodes scale 1 (skip.nodes i))

/-- Prepare the private evaluations at the 64 public nodes once per witness. The interactive
phase still needs A and B at the subsequently received challenge. -/
def prepare : Vector ((Tables (2^(S.m-6))).Pos → E) 64 :=
  Vector.ofFn fun i =>
    run (sample (S.m-6)) (sampleInput nodes scale skip S z i)

def inputsFor (samples : (Samples (S.m-6)).Pos → E) :
    ((Local (S.m-6)).sum (Random (S.m-6))).Pos → E :=
  let x := outerPoint pinned ch.outer
  let bits := traceBits (E := E) S z
  Sum.elim (Sum.elim (Sum.elim (bits ∘ Sum.inl) (bits ∘ Sum.inr ∘ Sum.inl)) (Sum.elim (basis nodes scale 1)
    (Sum.elim pinned (Sum.elim skip.nodes samples))))
    (Sum.elim (fun i => ch.outer ⟨i.val,by omega⟩)
      (Sum.elim (Sum.elim (skip.vanishing ch.z) (skip.other ch.z))
        (Sum.elim (scalar ch.z) fun (i,j) => draw (x i) (ch.ρ i) j)))

def proverResult (y : (Endpoints (S.m-6)).Pos → E) : Evaluations E E S :=
  let t := y ∘ Sum.inl
  let ab := t ∘ Sum.inr ∘ Sum.inr ∘ Sum.inr
  ⟨t (.inl 0),t ∘ Sum.inr ∘ Sum.inl,t ∘ Sum.inr ∘ Sum.inr ∘ Sum.inl,
    ab (.inl (.inl 0)),ab (.inl (.inr 0)),ab (.inr 0)⟩

def verifierResult (y : (Endpoints (S.m-6)).Pos → E) : Evaluations E E S × Product E :=
  let t := y ∘ Sum.inr
  let a := t (.inl (.inl 0))
  let b := t (.inl (.inr 0))
  (⟨ch.z,ch.ρ,outerPoint pinned ch.outer,a,b,t (.inr (.inr 0))⟩,⟨t (.inr (.inl 0)),a,b⟩)

end Constructions.FlockTyped.Zerocheck
