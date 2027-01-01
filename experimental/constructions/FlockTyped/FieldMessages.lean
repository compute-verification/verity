module
public import constructions.FlockTyped.LincheckProgram
public import constructions.FlockTyped.Values
public import verity.runtime.Transmission

/-! The field deliveries of the three phases before opening, in order.
The endpoint tests and the proof that these deliveries parse use the same lists. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Endpoint
variable {E : Type}

namespace Linear
variable (n : Nat)

def exchange (q : E × E) (r : E) : List (Delivery Nat E) :=
  [⟨prover,verifier,q.1⟩,⟨prover,verifier,q.2⟩,⟨verifier,prover,r⟩]

/-- The prescribed conversation in chronological order, before any refusal. -/
def conversation (r : Fin n → E) (q : Fin n → E × E) :=
  (List.finRange n).flatMap fun i => exchange (q i) (r i)

def transcript (r : Fin n → E) (q : Fin n → E × E) (row : Fin 64 → E) (α β last : E) :
    List (Delivery Nat E) :=
  [⟨verifier,prover,α⟩,⟨verifier,prover,β⟩] ++ conversation n r q ++
    (List.finRange 64).map (fun i => ⟨prover,verifier,row i⟩) ++ [⟨verifier,prover,last⟩]

end Linear

namespace Network

/-- The outer challenge can be empty on small tables. -/
def zeroLog (S : Constraints) (r : ZerocheckResponse E S) (ch : ZerocheckCoins E S) :
    List (Delivery Nat E) :=
  (List.ofFn ch.outer).map (fun x => ⟨Linear.verifier,Linear.prover,x⟩) ++
  (List.ofFn r.rowAB ++ List.ofFn r.rowC).map (fun x => ⟨Linear.prover,Linear.verifier,x⟩) ++
  [⟨Linear.verifier,Linear.prover,ch.z⟩] ++ Linear.conversation (S.m-6) ch.ρ r.rounds ++
  [⟨Linear.prover,Linear.verifier,r.a⟩,⟨Linear.prover,Linear.verifier,r.b⟩]

def switchLog (S : Constraints) (r : RingSwitchResponse E S) (ch : RingSwitchCoins E S) :
    List (Delivery Nat E) :=
  (List.finRange S.claims).flatMap (fun i =>
    (List.ofFn (r.slices i)).map (fun x => ⟨Linear.prover,Linear.verifier,x⟩) ++
    (List.ofFn (ch.points i)).map (fun x => ⟨Linear.verifier,Linear.prover,x⟩)) ++
  (List.ofFn ch.batch).map (fun x => ⟨Linear.verifier,Linear.prover,x⟩)

/-- The three projected delivery lists in protocol order. -/
def frontLog (S : Constraints)
    (z : ZerocheckResponse E S) (l : LincheckResponse E S) (s : RingSwitchResponse E S)
    (x : ZerocheckCoins E S) (y : LincheckCoins E S) (w : RingSwitchCoins E S) :=
  zeroLog S z x ++ (Linear.transcript (S.kLog-6) y.rounds l.rounds l.row y.α y.β y.last ++
    switchLog S s w)

end Network
end Constructions.FlockTyped
