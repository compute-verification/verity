import verity.Semantics.Devices
import verity.Semantics.Laws
import verity.Message.Words

namespace Verity.Store
open Party

/-- The post-setup store C* at one byte per block. The attester holds
    the registered table in place of a root and authentication paths. -/
abbrev Data := Fin 8 → Bits 8

structure Audit where
  registered : Data
  rtt : Nat
  query : Fin 2 → Bits 3
  seed : Bits 8
  position : Bits 1

/-- Local measurements in nanoseconds. -/
structure Clocks where
  elapsed : Fin 2 → Nat
  released : Nat
  boundary : Nat
  rootReceived : Nat

def Input : Inputs
  | prover => Data
  | attester 0 => Audit
  | _ => Unit

def Obs (Net : Type) : Inputs
  | attester 0 => Clocks
  | attester 1 => Net
  | _ => Unit

variable {Net : Type}

private def same {n : Nat} (x y : Bits n) : Bool :=
  (List.finRange n).all fun i => x i == y i

private theorem same_iff {n : Nat} {x y : Bits n} : same x y = true ↔ x = y := by
  simp [same,List.all_eq_true,funext_iff]

def address (q : Bits 3) : Fin 8 :=
  ⟨(if q 0 then 1 else 0) + (if q 1 then 2 else 0) + (if q 2 then 4 else 0),
    by split <;> split <;> split <;> decide⟩

def checkRead (a : Audit) (t : Clocks) (j : Fin 2) (q : Bits 3) (r : Bits 8) : Bool :=
  a.rtt ≤ 354000 && t.elapsed j ≤ 500000 + a.rtt && same r (a.registered (address q))

def storage : Protocol (Obs Net) Input Done :=
  PoUS.protocol 2 3 8 (fun a j => .pure (a.query j)) (fun d q => .pure (d (address q))) checkRead

def block (g : Fin 2) (j : Fin 4) : Fin 8 := ⟨4*g.val + j.val, by omega⟩

def position (q : Bits 1) : Fin 2 := if q 0 then 1 else 0

/-- A two-unit plan, traversed backwards when the seed's low bit is set. -/
def plan (s : Bits 8) (p : Fin 2) : Fin 2 := if s 0 then 1 - p else p

def reveal (d : Data) (g : Fin 2) : Message 32 :=
  pack (n := 4) (w := 8) fun j => Vector.ofFn (d (block g j))

private def signed (b : Bits 8) : Int :=
  let u := ((List.finRange 8).map fun i => if b i then 2^i.val else (0 : Int)).sum
  if b 7 then u - 256 else u

/-- Two rows use the two nibbles of the seed directly as sign bits.
    Each dot product is serialized as little-endian int32. -/
def sketch (s : Bits 8) (v : Bits 32) (row : Fin 2) : Vector Bool 32 :=
  let z := ((List.finRange 4).map fun j =>
    let x := signed (word (n := 4) (w := 8) v j)
    if s (block row j) then -x else x).sum
  Vector.ofFn fun i => (z % 2^32).toNat.testBit i.val

/-- A transparent receipt carries the seed, unit and sketch directly.
    The prover sends both receipts before the attester selects one. -/
def receipt (s : Bits 8) (g : Fin 2) (v : Bits 32) : Vector Bool 73 :=
  let rows := pack (n := 2) (w := 32) (sketch s v)
  Vector.ofFn fun i => if h : i.val < 8 then s ⟨_,h⟩
    else if i.val = 8 then g == 1 else rows.get ⟨i.val - 9, by omega⟩

def receipts (d : Data) (s : Bits 8) : Message 146 :=
  pack (n := 2) (w := 73) fun p =>
    let g := plan s p
    receipt s g (reveal d g).get

def checkPass (a : Audit) (t : Clocks) (s : Bits 8) (root : Bits 146)
    (q : Bits 1) (v : Bits 32) : Bool :=
  let p := position q
  let g := plan s p
  t.released + 20000000000 ≤ t.boundary &&
  t.released ≤ t.rootReceived && t.rootReceived ≤ t.boundary + 1000000000 &&
  same (word (n := 2) (w := 73) root p) (receipt s g v).get &&
  (List.finRange 4).all fun j => same (word (n := 4) (w := 8) v j) (a.registered (block g j))

def bandwidth : Protocol (Obs Net) Input Done :=
  PoUB.protocol 8 146 1 32 (fun a => .pure a.seed) receipts (fun a _ _ => .pure a.position)
    (fun d s q => reveal d (plan s (position q))) checkPass

abbrev checks := (storage (Net := Net)).keepInput.andThen bandwidth

def inspected (a : Audit) (t : (checks (Net := Net)).order.Tape (Obs Net))
    (m : (checks (Net := Net)).order.Messages) : Prop :=
  let (((i,r),(j,u)),_) := m.1
  let (s,root,q,v,_) := m.2
  let time := t.2.2.2.2.2
  let p := position q.get
  let g := plan s.get p
  i.get = a.query 0 ∧ j.get = a.query 1 ∧ a.rtt ≤ 354000 ∧
    t.1.2.elapsed 0 ≤ 500000 + a.rtt ∧ r.get = a.registered (address i.get) ∧
    t.1.2.elapsed 1 ≤ 500000 + a.rtt ∧ u.get = a.registered (address j.get) ∧
    s.get = a.seed ∧ q.get = a.position ∧
    time.released + 20000000000 ≤ time.boundary ∧ time.released ≤ time.rootReceived ∧
    time.rootReceived ≤ time.boundary + 1000000000 ∧
    word (n := 2) (w := 73) root.get p = (receipt s.get g v.get).get ∧
    ∀ k, word (n := 4) (w := 8) v.get k = a.registered (block g k)

/-- With authentic attester sends, success checks precisely the sampled
    bytes and receipt and the observed times, even for arbitrary replies. -/
theorem measured (a : Audit) (t : (checks (Net := Net)).order.Tape (Obs Net))
    (m : (checks (Net := Net)).order.Messages)
    (sent : (checks (Net := Net)).order.sent (attester 0) ((checks (Net := Net)).sends (attester 0) a)
      t ((checks (Net := Net)).order.visible (attester 0) m)) :
    (checks (Net := Net)).verify () ((checks (Net := Net)).order.visible verifier m) = true ↔
      inspected a t m := by
  obtain ⟨⟨⟨⟨i,r⟩,⟨j,u⟩⟩,space⟩,⟨s,root,q,v,reads⟩⟩ := m
  have first := sent.1.1.1.1 rfl
  have second := sent.1.1.2.1 rfl
  have seed := sent.2.1 rfl
  have sample := sent.2.2.2.1 rfl
  have mem := sent.1.2 rfl
  have pass := sent.2.2.2.2.2 rfl
  clear sent
  change i.get = a.query 0 at first
  change j.get = a.query 1 at second
  change s.get = a.seed at seed
  change q.get = a.position at sample
  change space.get = fun _ => checkRead a t.1.2 0 i.get r.get &&
    checkRead a t.1.2 1 j.get u.get at mem
  change reads.get = fun _ => checkPass a t.2.2.2.2.2 s.get root.get q.get v.get at pass
  change (space.get 0 && reads.get 0) = true ↔ _
  rw [mem,pass]
  simp only [inspected,checkRead,checkPass,Bool.and_eq_true,decide_eq_true_eq,same_iff,
    List.all_eq_true,List.mem_finRange,forall_const,and_assoc,first,second,seed,sample,true_and]
  exact ⟨fun ⟨a,b,c,_,d⟩ => ⟨a,b,c,d⟩,fun ⟨a,b,c,d⟩ => ⟨a,b,c,a,d⟩⟩

def inputs (resident registered : Data) : ∀ p, Input p
  | prover => resident
  | attester 0 => ⟨registered,354000,fun j i => (if j == 0 then 1 else 6 : Nat).testBit i.val,
      fun i => (37 : Nat).testBit i.val, fun _ => false⟩
  | verifier | attester (_+1) => ()

def observe (net : Net) (t : Clocks) : ∀ p, Obs Net p
  | attester 0 => t
  | attester 1 => net
  | attester (_+2) | prover | verifier => ()

def data : Data := fun j i => (7 + 31*j.val).testBit i.val
def onTime : Clocks := ⟨fun _ => 854000, 0, 20000000000, 21000000000⟩
def lateRead : Clocks := { onTime with elapsed := fun j => if j == 0 then 854000 else 854001 }
def lateRoot : Clocks := { onTime with rootReceived := 21000000001 }

theorem honestPass (a : Audit) :
    checkPass a onTime a.seed (receipts a.registered a.seed).get a.position
      (reveal a.registered (plan a.seed (position a.position))).get = true := by
  simp [checkPass,receipts,reveal,onTime,same_iff,List.all_eq_true,get_ofFn]

private def run (d : Data) (t : Clocks) : Bool :=
  let a := checks (Net := Unit)
  a.run (inputs d data) (a.order.assign (observe () t) (fun _ => false))

#guard run data onTime && !run data lateRead && !run data lateRoot

private def changed (j : Fin 8) : Data :=
  fun k i => if k == j && i == 7 then !(data k i) else data k i

-- Block 1 is read only by PoUS, 5 only by PoUB, and 2 by neither.
#guard !run (changed 1) onTime && !run (changed 5) onTime && run (changed 2) onTime

-- The opened bytes represent −125, −94, −63 and −32 as int8.
#guard
  let s := (inputs data data (attester 0)).seed
  let row := sketch s (reveal data 1).get
  same (row 0).get (fun i => (62 : Nat).testBit i.val) &&
    same (row 1).get (fun i => (2^32 - 126 : Nat).testBit i.val)

#guard
  let a := inputs data data (attester 0)
  let root := (receipts data a.seed).get
  let v := (reveal data (plan a.seed (position a.position))).get
  let altered := fun i => if i == 9 then !(root i) else root i
  !checkPass a onTime a.seed altered a.position v &&
  !checkPass a onTime a.seed root a.position (reveal data 0).get

end Verity.Store
