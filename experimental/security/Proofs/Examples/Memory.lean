import verity.Semantics.Devices

namespace Verity.Memory
open Party

/-- Eight one-bit blocks. The attester holds the registered contents in
    this small example. Fresh queries, seed and position are private
    inputs. Their distribution and independence are external assumptions. -/
abbrev Store := Bits 3 → Bool

structure Audit where
  rtt : Nat
  query : Nat → Bits 3
  seed : Bool
  position : Bool

/-- Nanoseconds from the attester's clock. -/
structure Clocks where
  elapsed : Nat → Nat
  released : Nat
  boundary : Nat
  rootReceived : Nat

def Dev : Inputs
  | prover => Store
  | attester 0 => Store × Audit
  | _ => Unit

def Obs (Net : Type) : Inputs
  | attester 0 => Clocks
  | attester 1 => Net
  | _ => Unit

variable {Net : Type}

def checkResponse (registered : Store) (a : Audit) (t : Clocks) (j : Nat)
    (i : Bits 3) (response : Bits 1) : Bool :=
  a.rtt ≤ 354000 && t.elapsed j ≤ 500000 + a.rtt && response 0 == registered i

def storage (n : Nat) : Protocol (Obs Net) Dev Done :=
  PoUS.protocol n 3 1 (fun (_,a) j => .pure (a.query j.val)) (fun store i => .pure fun _ => store i)
    fun (registered,a) t j => checkResponse registered a t j.val

private def address (i : Fin 8) : Bits 3 := fun j => i.val.testBit j.val

private def offset (position : Bool) (j : Fin 4) : Fin 8 :=
  ⟨j.val + (if position then 4 else 0), by split <;> omega⟩

/-- Send the whole vector of seeded receipts before learning which
    four consecutive blocks to reveal. This transparent encoding makes
    the lookup executable without a hash or an authentication path. -/
def receipts (store : Store) (seed : Bits 1) : Bits 8 :=
  fun i => xor (seed 0) (store (address i))

def reveal (store : Store) (q : Bits 1) : Bits 4 :=
  fun j => store (address (offset (q 0) j))

/-- One window, one pass, one sample. The grace period applies to
    receipt arrival. The opening itself has no deadline. -/
def checkPass (registered : Store) (t : Clocks) (s : Bits 1) (root : Bits 8)
    (q : Bits 1) (v : Bits 4) : Bool :=
  t.released + 20000000000 ≤ t.boundary &&
  t.released ≤ t.rootReceived && t.rootReceived ≤ t.boundary + 1000000000 &&
  (List.finRange 4).all fun j =>
    let i := offset (q 0) j
    v j == registered (address i) && root i == xor (s 0) (v j)

def bandwidth : Protocol (Obs Net) Dev Done :=
  PoUB.protocol 1 8 1 4 (fun (_,a) => .pure fun _ => a.seed) (fun d s => .pure (receipts d s))
    (fun (_,a) _ _ => .pure fun _ => a.position) (fun store _ i => .pure (reveal store i)) (fun (registered,_) => checkPass registered)

/- Deterministic fixtures. -/
def data : Store := fun i => xor (i 0) (i 2)

def audit : Audit := ⟨354000, fun j i => j.testBit i.val, true, true⟩

def inputs : (p : Party) → Dev p
  | prover => data
  | attester 0 => (data,audit)
  | verifier | attester (_+1) => ()

def clocks (timeOK : Bool) : Clocks :=
  let delay := if timeOK then 0 else 1
  ⟨fun _ => 854000 + delay, 0, 20000000000, 21000000000 + delay⟩

#guard let s := fun _ => true
       let q := fun _ => true
       let r := receipts data s
       let v := reveal data q
       let sampled := fun t r v => checkPass data t s r q v
       sampled (clocks true) r v &&
       !sampled (clocks false) r v &&
       !sampled (clocks true) r (reveal data (fun _ => false)) &&
       !sampled (clocks true) (fun i => if i == 7 then !(r i) else r i) v &&
       sampled (clocks true) (fun i => if i == 0 then !(r i) else r i) v

/-- The reference run supplies the clock record only to the memory
    attester and the measured frames only to the network attester. -/
def tape {n : Nat} (frames : Bits n) (time : Clocks) :=
  Schedule.assign (O := Obs (Bits n)) fun
    | attester 0 => time
    | attester 1 => frames
    | attester (_+2) | .prover | verifier => ()

end Verity.Memory
