module

public import constructions.ForcedReads.Open
public import security.Proofs.Accounting.Tradeoff
public import security.Proofs.Examples.Transfer.Reads

@[expose] public section
set_option autoImplicit false
namespace Constructions.ForcedReads.Masked
open Verity Verity.Transfer Common

export Verity.Transfer.Reads (Draw draws inputs receipts population count passive necessary
  selected passiveAttainable passiveFrontier frontier encodingFrontier)

variable {n s : Nat} {Op : Nat → Type} {eval : ∀ {k}, Op k → Bits k → Bool}

/-! Specialize the construction's existing Region statement. Only the
    low n bits enter that statement. No pass, commitment or hash security
    is inferred from this single-read experiment. -/

def scheme (c : Codec Nat Nat Nat) (n : Nat) : Scheme :=
  ⟨late c,fun seed enc => seed ^^^ enc,Toy.commit,fun _ _ => [0],Widths.all n⟩

def pack (x : Bits n) := (BitVec.ofBoolListLE (List.ofFn x)).toNat

private theorem unpack (x : Bits n) (i : Fin n) : (pack x).testBit i = x i := by
  change (BitVec.ofBoolListLE (List.ofFn x)).getLsbD i = _
  rw [BitVec.getLsbD_ofBoolListLE,List.getD_eq_getElem?_getD,List.getElem?_ofFn,dite_eq_left i.isLt]
  rfl

def readRun (x : Draw n n) : ReadRun 1 := (fun _ => pack x.1,pack x.2,0)

/-- The first bound is the information limit at every work budget.
    Below n gates the distinct response bits also cap success at half. -/
def bound (n w s : Nat) : Nat × Nat :=
  let total := 2^n * 2^n
  (min (2^n * 2^s) (if w < n then total / 2 else total), total)

theorem region (eval : ∀ {k}, Op k → Bits k → Bool) (c : Codec Nat Nat Nat) (n : Nat) :
    Region eval (scheme c n).codec.encode (scheme c n).hash 1 n ((draws n n).map readRun) (bound n) := by
  intro work space data
  apply (Complexity.Prepared.agreement_iff _ _ _).mp
  rintro event ⟨held,fit⟩
  let d := bitsOf n (c.encode 0 (data 0))
  let hold (key : Bits n) := held (fun _ => pack key)
  let good (x : Draw n n) := event (readRun x)
  have run : inputs n hold ⟶[eval,good,work,0] receipts d id := by
    apply (Complexity.no_message eval _).mpr
    obtain ⟨C,cost,feed,read,correct⟩ := fit
    refine ⟨C,cost,feed,read,?_⟩
    intro x hx
    have seed : bitsOf n (pack x.2) = x.2 := funext (unpack _)
    have zero : bitsOf n 0 = fun _ => false := by funext i; simp [bitsOf]
    have eq := correct (readRun x) hx
    simp only [receiptBits,readRun,Complexity.joint,seed,Fin.val_zero,zero,scheme,late] at eq
    refine eq.trans (funext fun i => ?_)
    simp only [bitsOf,Nat.testBit_xor,unpack,receipts,xorReceipts,id_eq,d]
  rw [hits_map,List.length_map]
  change hits (draws n n) good * (2^n * 2^n) ≤ (bound n work space).1 * (draws n n).length
  unfold bound
  rw [← population]
  apply Nat.mul_le_mul_right
  refine Nat.le_min.mpr ⟨count d id hold (fun i => ⟨i,rfl⟩) run,?_⟩
  split
  · have small : 2 * hits (draws n n) good ≤ (draws n n).length := by
      apply Nat.le_of_not_gt
      intro many
      have := (necessary d id hold many (fun i => ⟨i,rfl⟩) run).2
      omega
    omega
  · exact List.countP_le_length

/-- A single checked opening for the fixed data B. The received digest
    has the target low bits. No assumption about its internal producers. -/
theorem checked (c : Codec Nat Nat Nat) (B : Nat) (x : Draw n n)
    (read : Read) (salt enc : Nat) (key : read.key = pack x.1)
    (seed : read.challenge = pack x.2)
    (ok : read.checks (scheme c n) B salt enc = true) :
    bitsOf n read.digest = receipts (bitsOf n (c.encode 0 B)) id x := by
  rw [((Read.checks_iff ..).mp ok).1.2,key,seed]
  funext i
  simp only [bitsOf,scheme,late,Nat.testBit_xor,unpack,receipts,xorReceipts,id_eq]

/-- Transfer directly from the observed digest wires. One circuit,
    placement, pebbling, and output wiring serve the whole success set.
    The window includes the read challenge and ends at the digest deadline.
    All resident and supplied wires must be accounted for in inputs.
    Deliveries include all incoming links, with multiplicity. -/
theorem physical {E : Draw n n → Prop} [NeZero n] {Device : Type} {C : CircuitDescription Op}
    {p : Placement C Device} (q : Pebbling p) (devices : Device → Prop)
    (ticks : Std.Rco Nat) (legal : q.Legal) (x : Draw n n → C.Trace)
    (c : Codec Nat Nat Nat) (B : Nat) (hold : Bits n → Bits s)
    (localWire : ∀ g, g ∈ q.resident devices ticks.lower ∨ p.supplied devices ticks g →
      ∃ i, ∀ u, E u → inputs n hold u i = C.evaluate eval (x u) g)
    (read : Draw n n → Read)
    (accepted : ∀ u, E u → (read u).key = pack u.1 ∧ (read u).challenge = pack u.2 ∧
      ∃ salt enc, (read u).checks (scheme c n) B salt enc = true)
    (seen : Matches E (fun u => C.evaluate eval (x u)) (fun u => bitsOf n (read u).digest)
      (fun g => p.block devices ticks g ∨ C.enters (p.block devices ticks) g) (fun _ => True))
    (many : (draws n n).length < 2 * hits (draws n n) E) :
    n ≤ s + q.delivered devices ticks ∧
    n ≤ C.work (p.block devices ticks) (fun g => if C.computed g then 1 else 0)
      + q.delivered devices ticks := by
  apply necessary (eval := @eval) (bitsOf n (c.encode 0 B)) id hold many (fun i => ⟨i,rfl⟩)
  refine ⟨_,q.receiver devices ticks legal x localWire ?_⟩
  intro j hj
  obtain ⟨g,inside,atGate⟩ := seen j hj
  refine ⟨g,inside,?_⟩
  intro u hu
  obtain ⟨key,seed,salt,enc,ok⟩ := accepted u hu
  exact (atGate u hu).trans (congrFun (checked c B u _ salt enc key seed ok) j)

end Constructions.ForcedReads.Masked
