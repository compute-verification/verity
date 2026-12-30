module

public import security.Proofs.Complexity.Subtract
public import security.Proofs.Training.Labels
public import security.Proofs.Complexity.Layer
public import security.Proofs.Transfer.Finite

/-! A fixed list of reads over n distinct key bits and m fresh challenge bits.
    Each response bit is the requested encoding bit XOR a challenge bit.
    This tests the circuit model without a cryptographic hash or an
    assumption about hash queries. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Transfer.Reads

abbrev Draw (n m : Nat) := Bits n × Bits m
def draws (n m : Nat) := pairs (Learning.vectors n) (Learning.vectors m)

variable {n m s w r : Nat} {Op : Nat → Type} {eval : ∀ {k}, Op k → Bits k → Bool}
    {E : Draw n m → Prop}

/-- The fixed part of the encoding is d. The key enters before the
    challenge. Each address names a bit, possibly repeatedly. -/
def response (d : Bits n) (addr : Fin m → Fin n) (x : Draw n m) : Bits m :=
  fun i => x.2 i ^^ (d (addr i) ^^ x.1 (addr i))

abbrev Port (s m : Nat) := Fin s ⊕ Fin m ⊕ Fin m

def inputs (m : Nat) (hold : Bits n → Bits s) (x : Draw n m) : Port s m → Bool :=
  Sum.elim (hold x.1) (Sum.elim x.2 (fun _ => false))

theorem population (n m : Nat) : (draws n m).length = 2^n * 2^m := by
  rw [draws,pairs_length,Learning.size,Learning.size]

theorem full (n m : Nat) :
    (draws n m).length < 2 * hits (draws n m) (fun _ => True) := by
  unfold hits
  rw [List.countP_eq_length.mpr (fun _ _ => by simp),population]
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
  classical
  have bound : hits (draws n m) (fun x => E (f x)) ≤
      (draws n m).countP (fun x => ¬decide (E x)) := by
    apply List.countP_mono_left
    simpa using fun x (_ : x ∈ draws n m) (h : E (f x)) (hx : E x) => no ⟨x,hx,h⟩
  rw [permute ((uniform n m).perm f inv)] at bound
  have h := List.length_eq_countP_add_countP (fun x => decide (E x)) (l := draws n m)
  change (draws n m).length = hits (draws n m) E + _ at h
  omega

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

theorem fresh (d : Bits n) (addr : Fin m → Fin n) (hold : Bits n → Bits s)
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

def inputPorts (s m : Nat) : List (Port s m) :=
  (List.finRange s).map Sum.inl ++
    ((List.finRange m).map Sum.inl ++ (List.finRange m).map Sum.inr).map Sum.inr

theorem inputCover (i : Port s m) : i ∈ inputPorts s m := by
  rcases i with i | (i | i) <;> simp [inputPorts]

/-- Any split of the same bits between retention and passive delivery is
    equivalent when both are available for the entire computation. -/
theorem split {J : Type} (s r : Nat) (Y : Draw n m → J → Bool) :
    (∃ (hold : Bits n → Bits s) (load : Bits n → Bits r),
      Complexity.joint (inputs m hold) (fun x => load x.1) ⟶[eval,E,w] Y) ↔
    (∃ save : Bits n → Bits (s+r), inputs m save ⟶[eval,E,w] Y) := by
  constructor
  · rintro ⟨hold,load,run⟩
    let save (x : Bits n) : Bits (s+r) := Fin.addCases (hold x) (load x)
    let wire : Port s m ⊕ Fin r → Port (s+r) m :=
      Sum.elim (Sum.map (Fin.castAdd r) id) (Sum.inl ∘ Fin.natAdd s)
    refine ⟨save, Complexity.route eval E run wire ?_⟩
    intro x _
    funext i
    rcases i with (i | i) | i <;> simp [wire,inputs,Complexity.joint,save]
  · rintro ⟨save,run⟩
    let wire : Port (s+r) m → Port s m ⊕ Fin r :=
      Sum.elim (Fin.addCases (Sum.inl ∘ Sum.inl) Sum.inr) (Sum.inl ∘ Sum.inr)
    refine ⟨fun x => save x ∘ Fin.castAdd r, fun x => save x ∘ Fin.natAdd s,
      Complexity.route eval E run wire ?_⟩
    intro x _
    funext i
    cases i with
    | inr j => rfl
    | inl j => cases j using Fin.addCases <;> simp [wire,inputs,Complexity.joint]

private abbrev Ports (s n r : Nat) := Port s n ⊕ Fin r

private def ports (s n r : Nat) : List (Ports s n r) :=
  (inputPorts s n).map Sum.inl ++ (List.finRange r).map Sum.inr

private theorem cover (i : Ports s n r) : i ∈ ports s n r := by
  rcases i with i | i <;> simp [ports,inputCover]

private def prefixBits (s : Nat) (d x : Bits n) (i : Fin s) :=
  if h : i.val < n then d ⟨i,h⟩ ^^ x ⟨i,h⟩ else false

/-- Cache a prefix and transfer the suffix once. Every use gets a
    separate XOR, even on a repeated address. Fan-out is free here. -/
theorem passiveAttainable (d : Bits n) (addr : Fin m → Fin n) (add : Op 2)
    (law : ∀ v, eval add v = (v 0 ^^ v 1))
    (space : n ≤ s + r) (work : m ≤ w) :
    ∃ (hold : Bits n → Bits s) (load : Bits n → Bits r),
      Complexity.joint (inputs m hold) (fun x => load x.1) ⟶[eval,fun _ => True,w] response d addr := by
  apply (split s r _).mpr
  let save := prefixBits (s+r) d
  let a (i : Fin m) : Port (s+r) m := .inr (.inl i)
  let b (i : Fin m) : Port (s+r) m := .inl ((addr i).castLE space)
  obtain ⟨C,cost,feed,read,ok⟩ := Complexity.binaryLayer eval add a b
    (inputs m save) (inputPorts _ _) inputCover
  refine ⟨save,C,Nat.le_trans cost work,feed,read ∘ Sum.inl,?_⟩
  intro x hx
  change (C.evaluate _ _ ∘ read) ∘ Sum.inl = _
  rw [ok x hx]
  funext i
  simp [law,a,b,inputs,save,prefixBits,response]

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
    are locally available. The declared output is the encoding, before any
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

end Verity.Transfer.Reads
