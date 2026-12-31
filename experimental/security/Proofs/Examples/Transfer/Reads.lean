module

public import security.Proofs.Complexity.Cone
public import security.Proofs.Complexity.Subtract
public import security.Proofs.Complexity.Prepared
public import security.Proofs.Training.Labels
public import security.Proofs.Complexity.Layer
public import security.Proofs.Transfer.Finite

/-! A fixed list of reads over n distinct key bits and m fresh challenge bits.
    Each response bit is the requested encoding bit XOR a challenge bit.
    This tests the circuit model without a cryptographic hash or an
    assumption about hash queries. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Transfer

/-- The declared XOR receipts. Each experiment fixes how the encoding,
    addresses and challenges depend on its inputs. -/
def xorReceipts {n m : Nat} (encoded : Bits n) (addr : Fin m → Fin n)
    (challenge : Bits m) : Bits m :=
  fun j => challenge j ^^ encoded (addr j)

namespace Reads

abbrev Draw (n m : Nat) := Bits n × Bits m
def draws (n m : Nat) := pairs (Learning.vectors n) (Learning.vectors m)

variable {n m s w r : Nat} {Op : Nat → Type} {eval : ∀ {k}, Op k → Bits k → Bool}
    {E : Draw n m → Prop}

/-- Strict majority over all pairs of early inputs and read challenges.
    Each pair has equal weight, including refusals. -/
def Majority (E : Draw n m → Prop) := (draws n m).length < 2 * hits (draws n m) E

/-- The fixed part of the encoding is d. The key enters before the
    challenge. Each address names a bit, possibly repeatedly. -/
def receipts (d : Bits n) (addr : Fin m → Fin n) (x : Draw n m) : Bits m :=
  xorReceipts (fun i => d i ^^ x.1 i) addr x.2

abbrev Port (s m : Nat) := Fin s ⊕ Fin m ⊕ Fin m

def challenge (x : Draw n m) := Sum.elim x.2 (fun _ : Fin m => false)

def inputs (m : Nat) (hold : Bits n → Bits s) (x : Draw n m) : Port s m → Bool :=
  Sum.elim (hold x.1) (Sum.elim x.2 (fun _ => false))

theorem population (n m : Nat) : (draws n m).length = 2^n * 2^m := by
  rw [draws,pairs_length,Learning.size,Learning.size]

theorem full (n m : Nat) : Majority (n := n) (m := m) (fun _ => True) := by
  unfold Majority hits
  rw [List.countP_eq_length.mpr (fun _ _ => by simp),population]
  have := Nat.mul_pos (Nat.two_pow_pos n) (Nat.two_pow_pos m)
  omega

theorem uniform (n m : Nat) : Uniform (draws n m) :=
  ⟨pairs_unique (Learning.distinct n) (Learning.distinct m),
    fun x => pairs_mem.mpr ⟨Learning.complete x.1,Learning.complete x.2⟩⟩

/-- Any set containing more than half the draws contains both ends of
    some pair for each involution, even if success depends on the entire draw. -/
theorem overlap {A : Type} {xs : List A} {E : A → Prop} (u : Uniform xs)
    (many : xs.length < 2 * hits xs E)
    (f : A → A) (inv : ∀ x, f (f x) = x) : ∃ x, E x ∧ E (f x) := by
  apply Classical.byContradiction
  intro no
  classical
  have bound : hits xs (fun x => E (f x)) ≤
      xs.countP (fun x => ¬decide (E x)) := by
    apply List.countP_mono_left
    simpa using fun x (_ : x ∈ xs) (h : E (f x)) (hx : E x) => no ⟨x,hx,h⟩
  rw [permute (u.perm f inv)] at bound
  have h := List.length_eq_countP_add_countP (fun x => decide (E x)) (l := xs)
  change xs.length = hits xs E + _ at h
  omega

private theorem apart (d : Bits n) (addr : Fin m → Fin n) (many : Majority E)
    (i : Fin m) (a : Draw n m → Bool) (f : Draw n m → Draw n m)
    (inv : ∀ x, f (f x) = x) (same : ∀ x, a (f x) = a x)
    (diff : ∀ x, receipts d addr (f x) i ≠ receipts d addr x i) :
    ¬∀ x, E x → a x = receipts d addr x i := by
  obtain ⟨x,h,k⟩ := overlap (uniform n m) many f inv
  exact fun eq => diff x ((eq _ k).symm.trans ((same x).trans (eq x h)))

private theorem early (d : Bits n) (addr : Fin m → Fin n) (many : Majority E)
    (j : Fin m) (a : Draw n m → Bool) (fixed : ∀ x y, x.1 = y.1 → a x = a y) :
    ¬∀ x, E x → a x = receipts d addr x j :=
  apart d addr many j a (fun x => (x.1,fun k => !x.2 k))
    (by intro x; simp) (fun _ => fixed _ _ rfl) (by intro x; simp [receipts,xorReceipts])

private theorem freshOn {p : Nat} (pick : Fin p → Fin m) (inj : Function.Injective pick)
    (d : Bits n) (addr : Fin m → Fin n) (hold : Bits n → Bits s)
    (many : Majority E) :
    DistinctOn E (fun x => receipts d addr x ∘ pick) (List.finRange p) ∧
      ∀ j ∈ List.finRange p, ¬∃ i, ∀ x, E x → inputs m hold x i = receipts d addr x (pick j) := by
  constructor
  · apply (List.nodup_finRange p).imp
    intro i j ne
    have sep : pick i ≠ pick j := fun eq => ne (inj eq)
    let f (x : Draw n m) : Draw n m := (x.1,fun k => if k = pick i then !x.2 k else x.2 k)
    have inv : ∀ x, f (f x) = x := by
      intro x
      refine Prod.ext rfl (funext fun k => ?_)
      by_cases h : k = pick i <;> simp [f,h]
    obtain ⟨x,h,k⟩ := overlap (uniform n m) many f inv
    by_cases eq : receipts d addr x (pick i) = receipts d addr x (pick j)
    · refine ⟨_,k,?_⟩
      simp [receipts,xorReceipts,f,Ne.symm sep] at eq ⊢
      exact eq
    exact ⟨_,h,eq⟩
  · rintro j _ ⟨i | i,eq⟩
    · exact early d addr many (pick j) (fun x => hold x.1 i) (by intro x y h; rw [h]) eq
    · exact apart d addr many (pick j) _ (fun x => ((fun k => !x.1 k),x.2))
        (by intro x; simp) (fun _ => rfl) (by intro x; simp [receipts,xorReceipts]) eq

theorem fresh (d : Bits n) (addr : Fin m → Fin n) (hold : Bits n → Bits s)
    (many : Majority E) :
    DistinctOn E (receipts d addr) (List.finRange m) ∧
      ∀ j ∈ List.finRange m, ¬∃ i, ∀ x, E x → inputs m hold x i = receipts d addr x j :=
  freshOn id (fun _ _ h => h) d addr hold many

/-- A passive store supplies only challenge-independent data. Even an
    unlimited number of such bits cannot stand in for response gates. -/
theorem passive (d : Bits n) (addr : Fin m → Fin n) (hold : Bits n → Bits s) (msg : Draw n m → Bits r)
    (fixed : ∀ x y, x.1 = y.1 → msg x = msg y)
    (many : Majority E)
    (run : Complexity.joint (inputs m hold) msg ⟶[eval,E,w] receipts d addr) :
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
    (run : inputs m hold ⟶[eval,E,w,r] receipts d addr) :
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
  simpa [receipts,xorReceipts,challenge] using congrFun correct.symm j

/-- Every fixed receiver answering strictly more than half the inputs
    needs both inequalities. A late bit may pay toward both. -/
theorem necessary (d : Bits n) (addr : Fin m → Fin n) (hold : Bits n → Bits s)
    (many : Majority E)
    (all : ∀ i, ∃ j, addr j = i)
    (run : inputs m hold ⟶[eval,E,w,r] receipts d addr) :
    n ≤ s + r ∧ m ≤ w + r := by
  obtain ⟨diff,new⟩ := fresh d addr hold many
  refine ⟨Nat.le_of_not_gt fun small => ?_,by
    simpa using Complexity.distinct _ diff new run⟩
  have le := Nat.mul_le_mul_left (2^m) (Nat.pow_le_pow_right (by decide : 0 < 2)
    (show s+r+1 ≤ n from small))
  rw [Nat.pow_succ,← Nat.mul_assoc] at le
  rw [Majority,population,Nat.mul_comm] at many
  have := count d addr hold all run
  omega

/-! Attainment in the receiver model. Late arrivals may depend on both
coins. This does not assert that passive memory can send computed answers. -/

def inputPorts (s m : Nat) (t : Nat := m) : List (Fin s ⊕ Fin m ⊕ Fin t) :=
  (List.finRange s).map Sum.inl ++
    ((List.finRange m).map Sum.inl ++ (List.finRange t).map Sum.inr).map Sum.inr

theorem inputCover {t : Nat} (i : Fin s ⊕ Fin m ⊕ Fin t) : i ∈ inputPorts s m t := by
  rcases i with i | (i | i) <;> simp [inputPorts]

/-- Any split of the same bits between retention and passive delivery is
    equivalent when both are available for the entire computation. -/
theorem split {J : Type} (s r : Nat) (Y : Draw n m → J → Bool) :
    (∃ (hold : Bits n → Bits s) (load : Bits n → Bits r),
      Complexity.joint (inputs m hold) (fun x => load x.1) ⟶[eval,E,w] Y) ↔
    Complexity.Prepared eval E Prod.fst challenge Y w (s+r) := by
  constructor
  · rintro ⟨hold,load,run⟩
    let save (x : Bits n) : Bits (s+r) := Fin.addCases (hold x) (load x)
    let wire : Port s m ⊕ Fin r → Port (s+r) m :=
      Sum.elim (Sum.map (Fin.castAdd r) id) (Sum.inl ∘ Fin.natAdd s)
    refine ⟨save, Complexity.route eval E run wire ?_⟩
    intro x _
    funext i
    rcases i with (i | i) | i <;> simp [wire,inputs,Complexity.joint,save,challenge]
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

def touched (a : Fin m → Fin n) (i : Fin n) : Bool := (List.ofFn a).contains i

def distinct (a : Fin m → Fin n) : Nat := (List.finRange n).countP (touched a)

/-- Given the challenge and b bits, suppose we can identify the requested
    slots and their contents. The unrequested bits then suffice to recover
    the entire store. The slot choices can depend on the run. -/
theorem count_slots {p k b : Nat} (addr : Bits n × Bits m → Fin p → Fin n)
    (credit : ∀ x, E x → k ≤ distinct (addr x)) (save : Bits n → Bits b)
    (recover : ∀ x y, E x → E y → x.2 = y.2 → save x.1 = save y.1 →
      addr x = addr y ∧ ∀ j, x.1 (addr x j) = y.1 (addr x j)) :
    hits (draws n m) E ≤ 2^(b+m+(n-k)) := by
  let rest (a : Fin p → Fin n) := (List.finRange n).filter (fun i => !touched a i)
  let extra (x : Bits n × Bits m) : Bits (n-k) :=
    fun j => if h : j.val < (rest (addr x)).length then x.1 (rest (addr x))[j.val] else false
  rw [Nat.pow_add,Nat.pow_add]
  apply (((Accounting.bits E (save ∘ Prod.fst)).pair
    (Accounting.bits E Prod.snd)).pair (Accounting.bits E extra)).count _ (uniform n m).unique
  intro x y hx hy same
  obtain ⟨both,tail⟩ := Prod.mk.inj same
  obtain ⟨saved,hs⟩ := Prod.mk.inj both
  obtain ⟨names,values⟩ := recover x y hx hy hs saved
  refine Prod.ext (funext fun i => ?_) hs
  cases hit : touched (addr x) i with
  | true =>
    obtain ⟨j,rfl⟩ := List.mem_ofFn.mp (List.contains_iff_mem.mp hit)
    exact values j
  | false =>
    have len : (rest (addr x)).length ≤ n-k := by
      have h := List.length_eq_countP_add_countP (touched (addr x)) (l := List.finRange n)
      have bound := credit x hx
      simp at h
      simp only [rest,← List.countP_eq_length_filter]
      unfold distinct at bound
      omega
    obtain ⟨j,hj⟩ := List.get_of_mem (show i ∈ rest (addr x) by simp [rest,hit])
    have h := congrFun tail (j.castLE len)
    simpa [extra,← names,j.isLt,← List.get_eq_getElem,hj] using h

theorem saved_slots {k b : Nat} (slots : k ≤ n) (many : Majority E)
    (bound : hits (draws n m) E ≤ 2^(b+m+(n-k))) : k ≤ b := by
  rw [Majority,population,← Nat.pow_add] at many
  have le : 2^(n+m) < 2^(b+m+(n-k)+1) := by rw [Nat.pow_succ]; omega
  have := (Nat.pow_lt_pow_iff_right (by decide : 1 < 2)).mp le
  omega

/-- Any fixed subset of a schedule, including the empty subset. Every
    challenge remains visible. The circuit has to answer just the selected
    positions, using one string chosen before the challenges. -/
theorem selected {p b : Nat} (d : Bits n) (addr : Fin m → Fin n)
    (pick : Fin p → Fin m) (inj : Function.Injective pick) (many : Majority E)
    (add : Op 2) (xorGate : ∀ v, eval add v = (v 0 ^^ v 1)) :
    Complexity.Prepared eval E Prod.fst challenge (fun x => receipts d addr x ∘ pick) w b ↔
      distinct (addr ∘ pick) ≤ b ∧ p ≤ w := by
  let a := addr ∘ pick
  let slots := (List.finRange n).filter (touched a)
  have len : slots.length = distinct a := List.countP_eq_length_filter.symm
  constructor
  · rintro ⟨save,fit⟩
    obtain ⟨diff,new⟩ := freshOn pick inj d addr save many
    refine ⟨?_,by simpa using fit.lower _ diff new⟩
    have limit : distinct a ≤ n := by
      rw [← len]
      simpa using List.length_filter_le (touched a) (List.finRange n)
    apply saved_slots limit many
    apply count_slots (fun _ => a) (fun _ _ => Nat.le_refl _) save
    intro x y hx hy hs saved
    obtain ⟨C,_,feed,read,ok⟩ := fit
    have same : receipts d addr x ∘ pick = receipts d addr y ∘ pick := by
      refine (ok x hx).symm.trans (Eq.trans ?_ (ok y hy))
      simp only [Complexity.joint,challenge,Function.comp_apply,saved,hs]
    refine ⟨rfl,fun j => ?_⟩
    simpa [a,receipts,xorReceipts,hs] using congrFun same j
  · rintro ⟨space,work⟩
    have mem (j) : a j ∈ slots := by
      refine List.mem_filter.mpr ⟨List.mem_finRange _,List.contains_iff_mem.mpr ?_⟩
      exact List.mem_ofFn.mpr ⟨j,rfl⟩
    let loc (j) := (List.get_of_mem (mem j)).choose
    have atLoc (j) : slots.get (loc j) = a j := (List.get_of_mem (mem j)).choose_spec
    let save (u : Bits n) (j : Fin slots.length) := d (slots.get j) ^^ u (slots.get j)
    let left (j) : Port slots.length m := .inr (.inl (pick j))
    let right (j) : Port slots.length m := .inl (loc j)
    have layer := Complexity.binaryLayer eval add left right
      (inputs m save) (inputPorts _ _) inputCover
    refine Complexity.Prepared.relax (b := slots.length) ⟨save,?_⟩ work (len ▸ space)
    refine (layer.restrict (fun _ _ => trivial)).readout Sum.inl (Nat.le_refl _) ?_
    intro x _
    funext j
    simp [xorGate,left,right,inputs,save,-List.get_eq_getElem,atLoc,receipts,xorReceipts,a]

/-- Save the addressed bits once and split them between retained state and
    passive delivery. Each use gets its own XOR. -/
theorem passiveAttainable (d : Bits n) (addr : Fin m → Fin n) (add : Op 2)
    (law : ∀ v, eval add v = (v 0 ^^ v 1))
    (space : n ≤ s + r) (work : m ≤ w) :
    ∃ (hold : Bits n → Bits s) (load : Bits n → Bits r),
      Complexity.joint (inputs m hold) (fun x => load x.1) ⟶[eval,fun _ => True,w] receipts d addr := by
  apply (split s r _).mpr
  apply (selected (eval := @eval) d addr id (fun _ _ h => h) (full n m) add law).mpr
  exact ⟨Nat.le_trans (by simpa [distinct] using
      List.countP_le_length (p := touched (addr ∘ id)) (l := List.finRange n)) space,work⟩

/-- One window with a fixed sequence of requests. When the delivered
    vector is fixed by the key alone, n distinct addressed bits cost n
    bits of state plus traffic in total. All m uses cost work. The decoder
    gets the whole vector at once, with no intermediate deadlines. -/
theorem passiveFrontier (d : Bits n) (addr : Fin m → Fin n) (all : ∀ i, ∃ j, addr j = i)
    (s w r : Nat) (add : Op 2) (law : ∀ v, eval add v = (v 0 ^^ v 1)) :
    (∃ (hold : Bits n → Bits s) (load : Bits n → Bits r) (E : Draw n m → Prop),
      Majority E ∧
      (Complexity.joint (inputs m hold) (fun x => load x.1) ⟶[eval,E,w] receipts d addr)) ↔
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
    inputs n (prefixBits s d) ⟶[eval,fun _ => True,w,r] receipts d id := by
  let k := n-r
  have ks : k ≤ s := by omega
  have kn : k ≤ n := by omega
  let hold := prefixBits s d
  let msg (x : Draw n n) (j : Fin r) :=
    if h : k+j.val < n then receipts d id x ⟨k+j.val,h⟩ else false
  let a (i : Fin k) : Ports s n r := .inl (.inr (.inl (i.castLE kn)))
  let b (i : Fin k) : Ports s n r := .inl (.inl (i.castLE ks))
  have layer := Complexity.binaryLayer eval add a b
    (Complexity.joint (inputs n hold) msg) (ports s n r) cover
  let pick (i : Fin n) : Fin k ⊕ Ports s n r :=
    if h : i.val < k then .inl ⟨i,h⟩ else .inr (.inr ⟨i.val-k,by omega⟩)
  refine ⟨msg,layer.readout pick (by omega) ?_⟩
  intro x _
  funext i
  by_cases h : i.val < k
  · simp [pick,h,law,a,b,inputs,Complexity.joint,hold,prefixBits,receipts,xorReceipts,i.isLt]
  · have ix := Nat.add_sub_of_le (Nat.le_of_not_gt h)
    simp [pick,h,Complexity.joint,msg,ix,i.isLt]

/-- Exact frontier for success above one half in a basis containing XOR.
    Every feasible budget actually admits perfect success. -/
theorem frontier (d : Bits n) (s w r : Nat) (add : Op 2)
    (law : ∀ v, eval add v = (v 0 ^^ v 1)) :
    (∃ (hold : Bits n → Bits s) (E : Draw n n → Prop),
      Majority E ∧
      (inputs n hold ⟶[eval,E,w,r] receipts d id)) ↔ n ≤ s + r ∧ n ≤ w + r := by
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
    (∃ E : Draw n n → Prop, Majority E ∧
      (inputs n id ⟶[eval,E,w,s] receipts (fun _ => false) id)) ↔ n ≤ w + s := by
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

end Reads

/-! Two groups of early bits u and v, followed by m live challenges. The
    circuit gets v and the challenges, plus early wires determined by (u,v).
    These wires can include u, a compressed state, or both. -/
namespace Reads.Seeded

abbrev Data (n r : Nat) := Bits r × Bits n
abbrev Inputs (n r m : Nat) := Data n r × Bits m

variable {n r m w : Nat} {addr : Fin m → Fin n}

def visible (x : Inputs n r m) := Sum.elim x.1.2 x.2

def draws (n r m : Nat) := pairs (Reads.draws r n) (Learning.vectors m)

theorem uniform : Uniform (draws n r m) :=
  ⟨pairs_unique (pairs_unique (Learning.distinct r) (Learning.distinct n)) (Learning.distinct m),
    fun _ => pairs_mem.mpr ⟨pairs_mem.mpr ⟨Learning.complete _,Learning.complete _⟩,
      Learning.complete _⟩⟩

private theorem population : (draws n r m).length = 2^(r+n+m) := by
  simp [draws,Reads.population,Learning.size,Nat.pow_add]

theorem full : (draws n r m).length < 2 * hits (draws n r m) (fun _ => True) := by
  unfold hits
  rw [List.countP_eq_length.mpr (fun _ _ => by simp),population]
  have := Nat.two_pow_pos (r+n+m)
  omega

variable {E : Inputs n r m → Prop} (cover : ∀ i, ∃ j, addr j = i)
  (many : (draws n r m).length < 2 * hits (draws n r m) E)

include many in
theorem countBits {a : Nat} (bound : hits (draws n r m) E ≤ 2^a) : r+n+m ≤ a := by
  rw [population] at many
  apply Classical.byContradiction
  intro h
  have le := Nat.pow_le_pow_right (by decide : 0 < 2) (show a+1 ≤ r+n+m by omega)
  rw [Nat.pow_succ] at le
  omega

include cover in
theorem recover {enc : Data n r → Bits n} {x y : Inputs n r m} (hs : x.2 = y.2)
    (ok : xorReceipts (enc x.1) addr x.2 = xorReceipts (enc y.1) addr y.2) :
    enc x.1 = enc y.1 := by
  funext i
  obtain ⟨j,rfl⟩ := cover i
  simpa [xorReceipts,hs] using congrFun ok j

include many in
/-- A fixed list of public wires sufficient alongside the string has
    to include every challenge. A missing bit gives a successful pair
    differing only in that bit, with different receipts. -/
private theorem challenges {enc : Data n r → Bits n} {I : Type}
    {z : Data n r → I → Bool} {ports : List (Fin n ⊕ Fin m)}
    (agree : ∀ x y : Inputs n r m, E x → E y → z x.1 = z y.1 →
      (∀ i ∈ ports, visible x i = visible y i) →
      xorReceipts (enc x.1) addr x.2 = xorReceipts (enc y.1) addr y.2)
    (j : Fin m) : Sum.inr j ∈ ports := by
  apply Classical.byContradiction
  intro missing
  let toggle (x : Inputs n r m) := (x.1,fun i => if i = j then !x.2 i else x.2 i)
  obtain ⟨x,h,k⟩ := Reads.overlap uniform many toggle (by
    intro x
    refine Prod.ext rfl (funext fun i => ?_)
    by_cases h : i = j <;> simp [toggle,h])
  have eq := agree _ _ h k rfl (by
    rintro (i|i) hi
    · rfl
    · have ne : i ≠ j := by rintro rfl; contradiction
      simp [visible,toggle,ne])
  simpa [xorReceipts,toggle] using congrFun eq j

include cover many in
/-- Shared counting argument for stacked data and fixed snapshots. For
    fixed first input u the encoding determines v. Flipping u complements
    every encoding bit. Early wires may include u itself and arbitrary
    preprocessing, provided the joint range bound holds. -/
theorem work {Op : Nat → Type} {eval : ∀ {p}, Op p → Bits p → Bool}
    {I : Type} {k : Nat} (binary : ∀ {p}, Op p → p = 2) (enc : Data n r → Bits n)
    (invert : ∀ x y, x.1 = y.1 → enc x = enc y → x.2 = y.2)
    (complement : ∀ (d : Data n r) i, enc (fun j => !d.1 j,d.2) i = !enc d i)
    (z : Data n r → I → Bool)
    (run : Complexity.joint (z ∘ Prod.fst) visible ⟶[eval,E,w]
      (fun x => xorReceipts (enc x.1) addr x.2))
    (cap : Accounting.possibilities E (fun x => (x.1.1,z x.1)) (2^(r+k))) :
    m ≤ w ∧ n + m ≤ k + w := by
  have varies (i : Fin m) : ∃ x y, E x ∧ E y ∧ visible x = visible y ∧
      xorReceipts (enc x.1) addr x.2 i ≠ xorReceipts (enc y.1) addr y.2 i := by
    obtain ⟨x,h,k⟩ := Reads.overlap uniform many
      (fun x => ((fun j => !x.1.1 j,x.1.2),x.2)) (by intro x; simp)
    exact ⟨_,_,h,k,rfl,by simp [xorReceipts,complement]⟩
  obtain ⟨ports,len,agree⟩ := Complexity.publicInputs binary run varies
  have all := challenges (enc := enc) (z := z) many agree
  have sub : (List.finRange m).map (Sum.inr (α := Fin n)) ⊆ ports := by
    intro i hi
    obtain ⟨j,_,rfl⟩ := List.mem_map.mp hi
    exact all j
  have size := List.Nodup.length_le_of_subset
    ((List.nodup_finRange m).map _ (fun _ _ ne h => ne (Sum.inr.inj h))) sub
  simp only [List.length_map,List.length_finRange] at size
  refine ⟨Nat.le_trans size len,?_⟩
  let view (x : Inputs n r m) := visible x ∘ ports.get
  have bound := (cap.pair (Accounting.bits E view)).count _ uniform.unique (by
    intro x y hx hy h
    obtain ⟨saved,wires⟩ := Prod.mk.inj h
    obtain ⟨hb,hz⟩ := Prod.mk.inj saved
    have same (i) (hi : i ∈ ports) : visible x i = visible y i := by
      obtain ⟨j,rfl⟩ := List.mem_iff_get.mp hi
      exact congrFun wires j
    have hs : x.2 = y.2 := funext fun j => same _ (all j)
    have eq := recover (enc := enc) cover hs (agree x y hx hy hz same)
    exact Prod.ext (Prod.ext hb (invert _ _ hb eq)) hs)
  rw [← Nat.pow_add] at bound
  have := countBits many bound
  omega

end Reads.Seeded
end Verity.Transfer
