module

public import constructions.ForcedReads.Open
public import security.Proofs.Accounting.Tradeoff
public import security.Proofs.Complexity.Layer
public import security.Proofs.Transfer.Finite

/-! A fixed list of reads over n distinct key bits and m fresh challenge bits.
    Each response bit is the requested encoding bit XOR a challenge bit.
    This tests the circuit model without a cryptographic hash or an
    assumption about hash queries. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.ForcedReads.Masked
open Verity Verity.Transfer Common

abbrev Draw (n m : Nat) := Bits n × Bits m
def draws (n m : Nat) := pairs (Learning.vectors n) (Learning.vectors m)

variable {n m s w r : Nat} {Op : Nat → Type} {eval : ∀ {k}, Op k → Bits k → Bool}
    {E : Draw n m → Prop}

/-- The fixed part of the encoding is d. The key enters before the
    challenge. Each address names a bit, possibly repeatedly.
    The fixed zero wires also serve as the single-block address in Region. -/
def response (d : Bits n) (addr : Fin m → Fin n) (x : Draw n m) : Bits m :=
  fun i => x.2 i ^^ (d (addr i) ^^ x.1 (addr i))

def inputs (m : Nat) (hold : Bits n → Bits s) (x : Draw n m) : Fin s ⊕ Fin m ⊕ Fin m → Bool :=
  Sum.elim (hold x.1) (Sum.elim x.2 (fun _ => false))

theorem population (n m : Nat) : (draws n m).length = 2^n * 2^m := by
  rw [draws,pairs_length,Learning.size,Learning.size]

private theorem full (n m : Nat) :
    (draws n m).length < 2 * hits (draws n m) (fun _ => True) := by
  rw [hits.all _ (fun _ _ => trivial),population]
  have := Nat.mul_pos (Nat.two_pow_pos n) (Nat.two_pow_pos m)
  omega

private theorem uniform (n m : Nat) : Uniform (draws n m) :=
  ⟨pairs_unique (Learning.distinct n) (Learning.distinct m),
    fun x => pairs_mem.mpr ⟨Learning.complete x.1,Learning.complete x.2⟩⟩

/-- Any set containing more than half the draws contains both ends of
    some pair for each involution, even if success depends on both coins. -/
private theorem overlap (many : (draws n m).length < 2 * hits (draws n m) E)
    (f : Draw n m → Draw n m) (inv : ∀ x, f (f x) = x) : ∃ x, E x ∧ E (f x) := by
  apply Classical.byContradiction
  intro no
  have eq := hits_disjoint (draws n m) E (fun x => E (f x)) (fun x _ h k => no ⟨x,h,k⟩)
  rw [permute ((uniform n m).perm f inv),← Nat.two_mul] at eq
  exact Nat.not_le_of_lt many (eq ▸ (show hits (draws n m) (fun x => E x ∨ E (f x)) ≤
    (draws n m).length from List.countP_le_length))

private theorem apart (d : Bits n) (addr : Fin m → Fin n) (many : (draws n m).length < 2 * hits (draws n m) E)
    (i : Fin m) (a : Draw n m → Bool) (f : Draw n m → Draw n m)
    (inv : ∀ x, f (f x) = x) (same : ∀ x, a (f x) = a x)
    (diff : ∀ x, response d addr (f x) i ≠ response d addr x i) :
    ¬∀ x, E x → a x = response d addr x i := by
  obtain ⟨x,h,k⟩ := overlap many f inv
  exact fun eq => diff x ((eq _ k).symm.trans ((same x).trans (eq x h)))

private theorem early (d : Bits n) (addr : Fin m → Fin n) (many : (draws n m).length < 2 * hits (draws n m) E)
    (j : Fin m) (a : Draw n m → Bool) (fixed : ∀ x y, x.1 = y.1 → a x = a y) :
    ¬∀ x, E x → a x = response d addr x j :=
  apart d addr many j a (fun x => (x.1,fun k => !x.2 k))
    (by intro x; simp) (fun _ => fixed _ _ rfl) (by intro x; simp [response])

private theorem fresh (d : Bits n) (addr : Fin m → Fin n) (hold : Bits n → Bits s)
    (many : (draws n m).length < 2 * hits (draws n m) E) :
    DistinctOn E (response d addr) (List.finRange m) ∧
      ∀ j ∈ List.finRange m, ¬∃ i, ∀ x, E x → inputs m hold x i = response d addr x j := by
  constructor
  · apply (List.nodup_finRange m).imp
    intro i j ne
    let f (x : Draw n m) : Draw n m := (x.1,fun k => if k = i then !x.2 k else x.2 k)
    have inv : ∀ x, f (f x) = x := by
      intro x
      refine Prod.ext rfl (funext fun k => ?_)
      by_cases h : k = i <;> simp [f,h]
    obtain ⟨x,h,k⟩ := overlap many f inv
    by_cases eq : response d addr x i = response d addr x j
    · refine ⟨_,k,?_⟩
      simp [response,f,Ne.symm ne] at eq ⊢
      exact eq
    exact ⟨_,h,eq⟩
  · rintro j _ ⟨i | i,eq⟩
    · exact early d addr many j (fun x => hold x.1 i) (by intro x y h; rw [h]) eq
    · exact apart d addr many j _ (fun x => ((fun k => !x.1 k),x.2))
        (by intro x; simp) (fun _ => rfl) (by intro x; simp [response]) eq

/-- A passive store supplies only challenge-independent data. Even an
    unlimited number of such bits cannot stand in for response gates. -/
theorem passive (d : Bits n) (addr : Fin m → Fin n) (hold : Bits n → Bits s) (msg : Draw n m → Bits r)
    (fixed : ∀ x y, x.1 = y.1 → msg x = msg y)
    (many : (draws n m).length < 2 * hits (draws n m) E)
    (run : Complexity.joint (inputs m hold) msg ⟶[eval,E,w] response d addr) :
    m ≤ w := by
  obtain ⟨diff,new⟩ := fresh d addr hold many
  rw [← (show (List.finRange m).length = m from List.length_finRange)]
  apply run.lower _ diff
  rintro j hj ⟨i | i,eq⟩
  · exact new j hj ⟨i,eq⟩
  · exact early d addr many j (fun x => msg x i) (fun x y h => congrFun (fixed x y h) i) eq

/-- The challenge and correct response determine the write key. Count
    retained state and all arrivals jointly, allowing arbitrary preprocessing. -/
theorem count (d : Bits n) (addr : Fin m → Fin n) (hold : Bits n → Bits s)
    (all : ∀ i, ∃ j, addr j = i)
    (run : inputs m hold ⟶[eval,E,w,r] response d addr) :
    hits (draws n m) E ≤ 2^m * 2^(s+r) := by
  obtain ⟨msg,C,_,feed,read,ok⟩ := run
  rw [Nat.pow_add]
  refine ((Accounting.bits E Prod.snd).pair
    ((Accounting.bits E (fun x => hold x.1)).pair (Accounting.bits E msg))).count
      _ (uniform n m).unique ?_
  intro x y hx hy same
  obtain ⟨challenge,rest⟩ := Prod.mk.inj same
  obtain ⟨held,arrivals⟩ := Prod.mk.inj rest
  have wire : Complexity.joint (inputs m hold) msg x = Complexity.joint (inputs m hold) msg y := by
    simp only [Complexity.joint,inputs,held,challenge,arrivals]
  have correct := ok x hx
  rw [wire,ok y hy] at correct
  refine Prod.ext (funext fun i => ?_) challenge
  obtain ⟨j,rfl⟩ := all i
  simpa [response,challenge] using congrFun correct.symm j

/-- Every fixed receiver answering strictly more than half the draws
    needs both inequalities. A late bit may pay toward both. -/
theorem necessary (d : Bits n) (addr : Fin m → Fin n) (hold : Bits n → Bits s)
    (many : (draws n m).length < 2 * hits (draws n m) E)
    (all : ∀ i, ∃ j, addr j = i)
    (run : inputs m hold ⟶[eval,E,w,r] response d addr) :
    n ≤ s + r ∧ m ≤ w + r := by
  obtain ⟨diff,new⟩ := fresh d addr hold many
  refine ⟨Nat.le_of_not_gt fun small => ?_,by
    simpa using Complexity.distinct _ diff new run⟩
  have le := Nat.mul_le_mul_left (2^m) (Nat.pow_le_pow_right (by decide : 0 < 2)
    (show s+r+1 ≤ n from small))
  rw [Nat.pow_succ,← Nat.mul_assoc] at le
  rw [population,Nat.mul_comm] at many
  have := count d addr hold all run
  omega

/-! Attainment in the receiver model. Late arrivals may depend on both
coins. This does not assert that passive memory can send computed answers. -/

private abbrev Ports (s n r : Nat) := (Fin s ⊕ Fin n ⊕ Fin n) ⊕ Fin r

private def ports (s n r : Nat) : List (Ports s n r) :=
  ((List.finRange s).map Sum.inl ++ ((List.finRange n).map Sum.inl ++
    (List.finRange n).map Sum.inr).map Sum.inr).map Sum.inl ++ (List.finRange r).map Sum.inr

private theorem cover (i : Ports s n r) : i ∈ ports s n r := by
  rcases i with (i | i | i) | i <;> simp [ports]

private def prefixBits (s : Nat) (d x : Bits n) (i : Fin s) :=
  if h : i.val < n then d ⟨i,h⟩ ^^ x ⟨i,h⟩ else false

/-- Cache a prefix and transfer the suffix once. Every use gets a
    separate XOR, even on a repeated address. Fan-out is free here. -/
theorem passiveAttainable (d : Bits n) (addr : Fin m → Fin n) (add : Op 2)
    (law : ∀ v, eval add v = (v 0 ^^ v 1))
    (space : n ≤ s + r) (work : m ≤ w) :
    ∃ (hold : Bits n → Bits s) (load : Bits n → Bits r),
      Complexity.joint (inputs m hold) (fun x => load x.1) ⟶[eval,fun _ => True,w] response d addr := by
  let hold := prefixBits s d
  let load (x : Bits n) (i : Fin r) :=
    if h : s+i.val < n then d ⟨s+i.val,h⟩ ^^ x ⟨s+i.val,h⟩ else false
  let a (i : Fin m) : Ports s m r := .inl (.inr (.inl i))
  let b (i : Fin m) : Ports s m r :=
    if h : (addr i).val < s then .inl (.inl ⟨_,h⟩) else .inr ⟨(addr i).val-s,by omega⟩
  let X := Complexity.joint (inputs m hold) (fun x => load x.1)
  obtain ⟨C,cost,feed,read,ok⟩ := Complexity.binaryLayer eval add a b X (ports s m r) cover
  refine ⟨hold,load,C,Nat.le_trans cost work,feed,read ∘ Sum.inl,?_⟩
  intro x hx
  change (C.evaluate eval (X x ∘ feed) ∘ read) ∘ Sum.inl = _
  rw [ok x hx]
  funext i
  by_cases h : (addr i).val < s
  · simp [law,a,b,X,Complexity.joint,inputs,hold,prefixBits,h,response,(addr i).isLt]
  · have ix := Nat.add_sub_of_le (Nat.le_of_not_gt h)
    simp [law,a,b,X,Complexity.joint,inputs,load,h,ix,response,(addr i).isLt]

/-- One window with a fixed sequence of requests. When the delivered
    vector is fixed by the key alone, n distinct addressed bits cost n
    bits of state plus traffic in total. All m uses cost work. The decoder
    gets the whole vector at once, with no intermediate deadlines. -/
theorem passiveFrontier (d : Bits n) (addr : Fin m → Fin n) (all : ∀ i, ∃ j, addr j = i)
    (s w r : Nat) (add : Op 2) (law : ∀ v, eval add v = (v 0 ^^ v 1)) :
    (∃ (hold : Bits n → Bits s) (load : Bits n → Bits r) (E : Draw n m → Prop),
      (draws n m).length < 2 * hits (draws n m) E ∧
      (Complexity.joint (inputs m hold) (fun x => load x.1) ⟶[eval,E,w] response d addr)) ↔
    n ≤ s + r ∧ m ≤ w := by
  constructor
  · rintro ⟨hold,load,E,many,run⟩
    exact ⟨(necessary (eval := @eval) (r := r) (w := w) d addr hold many all
      ⟨fun x => load x.1,run⟩).1,
      passive d addr hold _ (fun _ _ h => congrArg load h) many run⟩
  · rintro ⟨space,work⟩
    obtain ⟨hold,load,run⟩ := passiveAttainable d addr add law space work
    refine ⟨hold,load,fun _ => True,?_,run⟩
    exact full n m

/-- Compute the first n-r bits from the held encoding and route the rest
    from the message. There is no restriction on the fixed word d. -/
private theorem attainable (d : Bits n) (add : Op 2)
    (law : ∀ v, eval add v = (v 0 ^^ v 1))
    (space : n ≤ s + r) (work : n ≤ w + r) :
    inputs n (prefixBits s d) ⟶[eval,fun _ => True,w,r] response d id := by
  let k := n-r
  have ks : k ≤ s := by omega
  have kn : k ≤ n := by omega
  let hold := prefixBits s d
  let msg (x : Draw n n) (j : Fin r) :=
    if h : k+j.val < n then response d id x ⟨k+j.val,h⟩ else false
  let a (i : Fin k) : Ports s n r := .inl (.inr (.inl (i.castLE kn)))
  let b (i : Fin k) : Ports s n r := .inl (.inl (i.castLE ks))
  obtain ⟨C,cost,feed,read,ok⟩ := Complexity.binaryLayer eval add a b
    (Complexity.joint (inputs n hold) msg) (ports s n r) cover
  let pick (i : Fin n) : Fin k ⊕ Ports s n r :=
    if h : i.val < k then .inl ⟨i,h⟩ else .inr (.inr ⟨i.val-k,by omega⟩)
  refine ⟨msg,C,Nat.le_trans cost (by omega),feed,read ∘ pick,?_⟩
  intro x hx
  change (C.evaluate eval (Complexity.joint (inputs n hold) msg x ∘ feed) ∘ read) ∘ pick = _
  rw [ok x hx]
  funext i
  by_cases h : i.val < k
  · simp [pick,h,law,a,b,inputs,Complexity.joint,hold,prefixBits,response,i.isLt]
  · have ix := Nat.add_sub_of_le (Nat.le_of_not_gt h)
    simp [pick,h,Complexity.joint,msg,ix,i.isLt]

/-- Exact frontier for success above one half in a basis containing XOR.
    Every feasible budget actually admits perfect success. -/
theorem frontier (d : Bits n) (s w r : Nat) (add : Op 2)
    (law : ∀ v, eval add v = (v 0 ^^ v 1)) :
    (∃ (hold : Bits n → Bits s) (E : Draw n n → Prop),
      (draws n n).length < 2 * hits (draws n n) E ∧
      (inputs n hold ⟶[eval,E,w,r] response d id)) ↔ n ≤ s + r ∧ n ≤ w + r := by
  constructor
  · rintro ⟨hold,E,many,run⟩
    exact necessary d id hold many (fun i => ⟨i,rfl⟩) run
  · rintro ⟨space,work⟩
    refine ⟨_,fun _ => True,?_,attainable d add law space work⟩
    exact full n n

/-- Change the cut. Both halves of the draw (plaintext and write mask)
    are locally available. The target is the encoding itself, before any
    read challenge. The extra s bits can be any saved intermediate state.
    For this one-layer encoder each saved bit trades for one XOR gate. -/
theorem encodingFrontier (s w : Nat) (add : Op 2)
    (law : ∀ v, eval add v = (v 0 ^^ v 1)) :
    (∃ E : Draw n n → Prop, (draws n n).length < 2 * hits (draws n n) E ∧
      (inputs n id ⟶[eval,E,w,s] response (fun _ => false) id)) ↔ n ≤ w + s := by
  constructor
  · rintro ⟨E,many,run⟩
    exact (necessary _ id id many (fun i => ⟨i,rfl⟩) run).2
  · intro enough
    have supply : prefixBits n (n := n) (fun _ => false) = id := by
      funext x i
      simp [prefixBits,i.isLt]
    have run := attainable (n := n) (s := n) (fun _ => false) add law (by omega) enough
    rw [supply] at run
    refine ⟨fun _ => True,?_,run⟩
    exact full n n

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
def bound (n s w : Nat) : Nat × Nat :=
  let total := 2^n * 2^n
  (min (2^n * 2^s) (if w < n then total / 2 else total), total)

theorem region (eval : ∀ {k}, Op k → Bits k → Bool) (c : Codec Nat Nat Nat) (n : Nat) :
    Region eval (scheme c n) 1 n ((draws n n).map readRun) (bound n) := by
  intro space work data held event fit
  let d := bitsOf n (c.encode 0 (data 0))
  let hold (key : Bits n) := held (fun _ => pack key)
  let good (x : Draw n n) := event (readRun x)
  have run : inputs n hold ⟶[eval,good,work,0] response d id := by
    apply (Complexity.no_message eval _).mpr
    obtain ⟨C,cost,feed,read,correct⟩ := fit
    refine ⟨C,cost,feed,read,?_⟩
    intro x hx
    have seed : bitsOf n (pack x.2) = x.2 := funext (unpack _)
    have zero : bitsOf n 0 = fun _ => false := by funext i; simp [bitsOf]
    have eq := correct (readRun x) hx
    simp only [readRun,Complexity.joint,seed,Fin.val_zero,zero,scheme,late] at eq
    refine eq.trans (funext fun i => ?_)
    simp only [bitsOf,Nat.testBit_xor,unpack,response,id_eq,d]
  rw [hits_map,List.length_map]
  change hits (draws n n) good * (2^n * 2^n) ≤ (bound n space work).1 * (draws n n).length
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
    bitsOf n read.digest = response (bitsOf n (c.encode 0 B)) id x := by
  rw [((Read.checks_iff ..).mp ok).1.2,key,seed]
  funext i
  simp only [bitsOf,scheme,late,Nat.testBit_xor,unpack,response,id_eq]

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
