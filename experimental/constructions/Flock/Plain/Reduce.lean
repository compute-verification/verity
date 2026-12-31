module

public import constructions.Flock.Plain.Parameters

/- A shrinking table has a different type at every step. The same wiring
   iterates the zerocheck, the slices and the lanes of an opening. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.Flock.Plain
open Verity.Dataflow FlockTyped Party
open scoped Verity.Dataflow.Named
local infixr:25 " ⟶ " => Flow

section wires
variable {A B : Type} [Layout A] [Layout B]

def first (n : Nat) : Vec (n+1) A ⟶ (A × Vec n A) := Linear.split n

def prependWire (n : Nat) : (A × Vec n A) ⟶ Vec (n+1) A :=
  .ret fun (i,b) => Fin.cases (.inl b) (fun j => .inr (j,b)) i

def separate (n : Nat) : Vec n (A × B) ⟶ (Vec n A × Vec n B) :=
  .ret (Sum.elim (fun (i,b) => (i, .inl b)) (fun (i,b) => (i, .inr b)))

def receive (a : Type) [Layout a] : a ⟶ a := atParty verifier (.ret id)

def descend (T : Nat → Type) [∀ n, Layout (T n)]
    (step : ∀ n, (T (n+1) × A) ⟶ (T n × B)) : ∀ n, (T n × Vec n A) ⟶ (T 0 × Vec n B)
  | 0 => .ret (Sum.elim Sum.inl (fun (i,_) => i.elim0))
  | n+1 =>
    program (state, challenges) do
      let (r, rest) ← first (A := A) n challenges
      let (next, reply) ← step n (state, r)
      let (last, replies) ← descend T step n (next, rest)
      let all ← prependWire (A := B) n (reply, replies)
      return (last, all)
end wires

abbrev ZeroDraws (S : Constraints) := Vec (S.m - 13) E × E × Vec (S.m - 6) E
abbrev Links (S : Constraints) := Vector (PointClaim E S) (2 * S.regions.length)
abbrev SwitchDraws (S : Constraints) := Vec S.claims (Vec 7 E) × Vec S.claims E
abbrev Batch (S : Constraints) := E × Vector E (2^(S.m - 7))

namespace ZeroCheck
abbrev State (n : Nat) := Vector E n × Vector E (2^n) × Vector E (2^n)

def rows (S : Constraints) (x : Table S × Vec (S.m - 13) E) :=
  let bytes := products S x.1
  let v := skipRows (fun z => evaluateRows S bytes (interpolation z)) skip.nodes (outerPoint (m := S.m) pinned x.2)
  (entry (v.map Prod.fst), entry (v.map Prod.snd))

def start (S : Constraints) (x : Table S × Vec (S.m - 13) E × E) : State (S.m - 6) × E :=
  let (a,b,_) := evaluateRows S (products S x.1) (interpolation x.2.2)
  ((Vector.ofFn (outerPoint pinned x.2.1), Vector.ofFn (fun i => a.fn i.val), Vector.ofFn (fun i => b.fn i.val)), x.2.2)

def message (n : Nat) (s : State (n+1)) :=
  zerocheckMessageAt n (fun j => s.1[j.succ]) (entryOr 0 s.2.1) (entryOr 0 s.2.2)

def fold (n : Nat) (x : State (n+1) × E) : State n × E :=
  let ((point,a,b),r) := x
  let half (v : Vector E (2^(n+1))) := Vector.ofFn fun i : Fin (2^n) => halveLow r (entryOr 0 v) i.val
  ((Vector.ofFn (fun j : Fin n => point[j.succ]), half a, half b), r)

def step (n : Nat) : (State (n+1) × E) ⟶ (State n × (E × E) × E) :=
  program (state, r) do
    let q ← atParty prover (named "zeroMessage" (compute (message n))) state
    let sent ← receive (E × E) q
    let (next, issued) ← atParty prover (compute (fold n)) (state, r)
    return (next, sent, issued)

def saved {S : Constraints} (v : Values E S) : Values E S :=
  {v with ρ := entry (Vector.ofFn v.ρ), outer := entry (Vector.ofFn v.outer)}

def finish (S : Constraints) (x : State 0 × Row E × Vec (S.m - 13) E × E × Vec (S.m - 6) E) :
    Values E S × E × E :=
  let ((_,a,b),row,other,z,r) := x
  (saved (S := S) ⟨z,r,outerPoint pinned other,a[0],b[0],rowDot (skip.other z) row⟩,a[0],b[0])

def check (S : Constraints)
    (x : (Row E × Row E) × Vec (S.m - 6) (E × E) × (E × E) × ZeroDraws S) : Values E S × Bool :=
  let ((a,c),ms,(u,v),o,z,r) := x
  let (ev,p) := checkZerocheck skip pinned S ⟨a,c,ms,u,v⟩ ⟨o,z,r⟩
  (saved ev, decide (p.claim = p.a * p.b))
end ZeroCheck

def zerocheck (S : Constraints) : (Table S × ZeroDraws S) ⟶ (Values E S × Values E S × Bool) :=
  named "zerocheck" <|
  program (table, outer, z, challenges) do
    let (o, ab, c) ← atParty prover (compute (A := Table S × Vec (S.m - 13) E)
      fun x => (entry (Vector.ofFn x.2), ZeroCheck.rows S x)) (table, outer)
    let rows ← receive (Row E × Row E) (ab, c)
    let (state, issued) ← atParty prover (compute (ZeroCheck.start S)) (table, o, z)
    let (ends, trace) ← descend ZeroCheck.State ZeroCheck.step (S.m - 6) (state, challenges)
    let (messages, point) ← separate (A := E × E) (B := E) (S.m - 6) trace
    let (pe, values) ← atParty prover (compute (ZeroCheck.finish S)) (ends, c, o, issued, point)
    let (ve, ok) ← atParty verifier (compute (ZeroCheck.check S)) (rows, messages, values, outer, z, challenges)
    return (pe, ve, ok)

namespace Switch
abbrev Slice := Vec 128 E
def step (n : Nat) : (Vec (n+1) Slice × Vec 7 E) ⟶ (Vec n Slice × Slice × Vec 7 E) :=
  program (slices, point) do
    let (s, rest) ← first (A := Slice) n slices
    let sent ← receive Slice s
    let issued ← atParty prover (.ret id : Vec 7 E ⟶ Vec 7 E) point
    return (rest, sent, issued)

abbrev Local (S : Constraints) := Values E S × PointClaim E S × Links S
def claims (S : Constraints) (x : Local S) :=
  gather x.2.1 (x.1.cClaim weights) (entry x.2.2)
def check (S : Constraints) (x : Values E S × PointClaim E S × Links S × Vec S.claims Slice × SwitchDraws S) :
    Batch S × Bool :=
  let (ev,cl,ls,slices,points,cs) := x
  let m : RingSwitchResponse E S := ⟨cell (Vector.ofFn fun i => Vector.ofFn (slices i))⟩
  let c : RingSwitchCoins E S := ⟨cell (Vector.ofFn fun i => Vector.ofFn (points i)),entry (Vector.ofFn cs)⟩
  let (b,es) := checkRingSwitch packing S (claims S (ev,cl,ls)) m c
  ((b.total,b.basis),equationsHold es)
def unpack (S : Constraints) : Vector (Vector E 128) S.claims ⟶ Vec S.claims Slice :=
  .ret fun (i,j,b) => ⟨i,⟨j,b⟩⟩
end Switch

def ringSwitch (S : Constraints) : (Table S × Values E S × Values E S × PointClaim E S ×
    PointClaim E S × Links S × Links S × SwitchDraws S) ⟶ (Batch S × Batch S × Bool) :=
  named "ringSwitch" <|
  program (table, pe, ve, pc, vc, pl, vl, points, batch) do
    let grid ← atParty prover (compute (A := Table S × Switch.Local S)
      fun x => switchSlices S x.1 (Switch.claims S x.2)) (table, pe, pc, pl)
    let slices ← Switch.unpack S grid
    let (done, trace) ← descend (fun n => Vec n Switch.Slice) Switch.step S.claims (slices, points)
    let (sent, issued) ← separate (A := Switch.Slice) (B := Vec 7 E) S.claims trace
    let pb ← atParty prover (compute (Prod.fst ∘ Switch.check S)) (pe, pc, pl, slices, issued, batch)
    let (vb, ok) ← atParty verifier (compute (Switch.check S)) (ve, vc, vl, sent, points, batch)
    return (pb, vb, ok)
end Constructions.Flock.Plain
