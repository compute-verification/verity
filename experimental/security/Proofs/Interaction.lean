import security.Proofs.Unroll
import verity.Semantics.Laws

/- Security semantics for an arbitrary bounded prover. The reference
   protocol still defines the other parties and the final verdict. -/
set_option autoImplicit false
namespace Verity.Program
open Party

inductive Fresh where
  | external (bit : Bool)
  | coin (bit : Bool)

def Fresh.event : Fresh → Event
  | .external b => .deliver .external b
  | .coin b => .deliver .randomness b

/-- A projection of the transcript at the prover's endpoint. -/
structure Round where
  outgoing : List Bool
  incoming : List (Source × Bool)

def Round.parallel : List Round → List Round → List Round
  | [], ys => ys
  | xs, [] => xs
  | x::xs, y::ys => ⟨x.outgoing ++ y.outgoing,x.incoming ++ y.incoming⟩ :: parallel xs ys

def rounds : (s : Schedule) → s.Messages → List Round
  | .empty, _ => []
  | .send p dst _, m =>
    let bits := List.ofFn m.get
    if p = prover then [⟨bits,[]⟩]
    else if prover ∈ dst then [⟨[],bits.map (Prod.mk (.message p))⟩]
    else [⟨[],[]⟩]
  | .challenge _, m => [⟨[],(List.ofFn m).map (Prod.mk .challenge)⟩]
  | .seq a b, m => rounds a m.1 ++ rounds b m.2
  | .par a b, m => Round.parallel (rounds a m.1) (rounds b m.2)

theorem round_count (s : Schedule) (m : s.Messages) : (rounds s m).length = s.rounds := by
  have len (xs ys : List Round) :
      (Round.parallel xs ys).length = max xs.length ys.length := by
    induction xs generalizing ys with
    | nil => simp [Round.parallel]
    | cons x xs ih =>
      cases ys with
      | nil => simp [Round.parallel]
      | cons y ys => simp only [Round.parallel,List.length_cons,ih]; omega
  induction s with
  | empty | challenge => rfl
  | send => simp only [rounds]; split <;> first | rfl | split <;> rfl
  | seq a b i j => simp [rounds,Schedule.rounds,i,j]
  | par a b i j => simp [rounds,Schedule.rounds,len,i,j]

/-- The environment delivers local inputs at the start of each round.
    Sends see only their widths. All simultaneous receipts arrive last. -/
def Round.events (r : Round) (fresh : List Fresh) : List Event :=
  fresh.map Fresh.event ++ List.replicate r.outgoing.length .transmit ++
    r.incoming.map (fun (s,b) => .deliver s b)

def events (rs : List Round) (fresh : Nat → List Fresh) :=
  rs.zipIdx.flatMap fun (r,i) => r.events (fresh i)

variable {Op : Nat → Type} {n : Nat} (eval : ∀ {k}, Op k → Bits k → Bool)
    (P : Program Op n) (initial : Fin n → Initial × Bool) (fresh : Nat → List Fresh)
    {O X Y : Inputs} (a : Protocol O X Y) (x : ∀ p, p ≠ prover → X p) (t : a.order.Tape O)
    (m : a.order.Messages)

/-- Check a candidate transcript against P. The program never receives
    expected answers. It may use earlier information across subprotocols.
    Mismatched, halted-too-early and unfinished sessions fail. -/
def replay : Option (State eval) :=
  let rs := rounds a.order m
  (run (start eval P initial) (events rs fresh)).filter fun q =>
    q.finished && q.history.sent == rs.flatMap Round.outgoing

end Verity.Program
