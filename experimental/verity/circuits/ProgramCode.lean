module

public import verity.circuits.Program

@[expose] public section
set_option backward.privateInPublic true
set_option backward.privateInPublic.warn false

set_option autoImplicit false
namespace Verity.Program
private abbrev Graph := Code BitOp

abbrev Word := List Bool

/-! A program is a finite sequence of definitions and a main expression.
Each definition can use only earlier ones. Definition 0 is the nearest.
Within a definition, number wires from zero starting with the parameters.
Main starts with the two constants. Input and output cross the external interface.
Each result list only specifies the internal output wires of a definition. -/
inductive Body where
  | result (wires : List Nat)
  | input (k : Body)
  | nand (i j : Nat) (k : Body)
  | cond (test yes no : Nat) (args : List Nat) (k : Body)
  | output (i : Nat) (k : Body)
  | annotate (tag body : Nat) (args : List Nat) (k : Body)
  | scan (count body : Nat) (init : List Nat) (base : Nat) (k : Body)
  deriving Repr, DecidableEq

structure Description where
  defs : List (Nat × Body)
  main : Body
  deriving Repr, DecidableEq

private abbrev Fragment (n : Nat) := Σ r, Graph (Fin n) (Fin r)
private abbrev Table := List (Σ n, Fragment n)

private def ref (n i : Nat) : Option (Fin n) :=
  if h : i < n then some ⟨i,h⟩ else none

private def refs (n : Nat) (xs : List Nat) : Option (Fin xs.length → Fin n) :=
  if h : ∀ i : Fin xs.length, xs.get i < n then some fun i => ⟨_,h i⟩ else none

private def getDef (d : Table) (index n : Nat) : Option (Fragment n) := do
  let ⟨a,p⟩ ← d[index]?
  if h : a = n then some (h ▸ p) else none

private def splitIndex {t b : Nat} (i : Fin (t*b)) : Fin t × Fin b :=
  have pos : 0 < b := by
    by_cases h : b = 0
    · subst b
      have h' := i.isLt
      simp at h'
    · omega
  (⟨_,(Nat.div_lt_iff_lt_mul pos).mpr i.isLt⟩,⟨_,Nat.mod_lt i.val pos⟩)

/-- The first s operands are the carry. The other a operands come
    from consecutive groups beginning at base. The first s results
    form the next carry. Collect all b remaining results per iteration. -/
private def uniform (tags : Bool) {n s a b : Nat} (t base : Nat) (init : Fin s → Fin n)
    (fits : base + t*a ≤ n) (body : Graph (Fin (s+a)) (Fin (s+b))) :
    Graph (Fin n) (Fin (s+t*b)) :=
  let step : Graph (Fin s ⊕ Fin a) (Fin s ⊕ Fin b) :=
    .let body (Fin.addCases Sum.inl Sum.inr) (.ret (Sum.inr ∘ Sum.elim (Fin.castAdd b) (Fin.natAdd s)))
  let item : Fin t × Fin a → Fin n := fun (i,j) =>
    ⟨base + (i.val*a + j.val), by
      have h := Nat.mul_le_mul_right a i.isLt
      rw [Nat.succ_mul] at h
      omega⟩
  .let (if tags then Program.scan t step else .scan t step) (Sum.elim init item) <|
  .ret (Sum.inr ∘ Fin.addCases Sum.inl (fun j => .inr (splitIndex j)))

private def loop (tags : Bool) (d : Table) (n t id : Nat) (args : List Nat) (base : Nat) :
    Option (Fragment n) := do
  let ⟨a,r,body⟩ ← d[id]?
  let some init := refs n args | none
  let s := args.length
  if fits : s ≤ a ∧ s ≤ r ∧ base + t*(a-s) ≤ n then
    have e : s + (a-s) = a := by omega
    have f : s + (r-s) = r := by omega
    let g : Graph (Fin (s+(a-s))) (Fin (s+(r-s))) :=
      .let body (Fin.cast e.symm) (.ret (Sum.inr ∘ Fin.cast f))
    return ⟨_, uniform tags t base init fits.2.2 g⟩
  else none

/-- A program without annotations needs no call stack, even in a loop. -/
private def Body.tagged : Body → Bool
  | .annotate .. => true
  | .result _ => false
  | .input k | .nand _ _ k | .cond _ _ _ _ k | .output _ k | .scan _ _ _ _ k => k.tagged

private def Body.link (tags : Bool) (d : Table) : Body → (n : Nat) → Option (Fragment n)
  | .result xs, n => do
    let some w := refs n xs | none
    return ⟨_, .ret w⟩
  | .input k, n => do
    let ⟨o,q⟩ ← k.link tags d (n+1)
    return ⟨o,Program.input .external q⟩
  | .nand i j k, n => do
    let ⟨o,q⟩ ← k.link tags d (n+1)
    let some i := ref n i | none
    let some j := ref n j | none
    return ⟨o,.step (.gate .nand) #v[i,j] q⟩
  | .output i k, n => do
    let ⟨o,q⟩ ← k.link tags d n
    let some a := ref n i | none
    return ⟨o,Program.output a q⟩
  | .cond i yes no args k, n => do
    let ⟨a,t⟩ ← getDef d yes args.length
    let ⟨b,f⟩ ← getDef d no args.length
    let some w := refs n args | none
    let some j := ref n i | none
    let ⟨o,q⟩ ← k.link tags d (n+a)
    if h : a = b then
      let other : Graph (Fin n) (Fin a) := .let f w (.ret (Sum.inr ∘ Fin.cast h))
      -- Both arms occupy one slot. A skipped call cannot renumber
      -- later siblings, and a shared definition keeps two call sites.
      let arm := fun i (p : Graph (Fin n) (Fin a)) =>
        if tags then region none [] [] p (some [i]) else p
      let choice := Dataflow.Program.branch j (arm 0 (t.rewire w)) (arm 1 other)
      return ⟨o,.let (if tags then region none [] [] choice else choice) id (q.rewire (Fin.addCases Sum.inl Sum.inr))⟩
    else none
  | .annotate tag body args k, n => do
    let ⟨a,p⟩ ← getDef d body args.length
    let some w := refs n args | none
    let ⟨o,q⟩ ← k.link tags d (n+a)
    let call := region (some tag) (List.finRange _) (List.finRange _) p
    return ⟨o,.let call w (q.rewire (Fin.addCases Sum.inl Sum.inr))⟩
  | .scan count body init base k, n => do
    let ⟨a,p⟩ ← loop tags d n count body init base
    let ⟨o,q⟩ ← k.link tags d (n+a)
    return ⟨o,.let p id (q.rewire (Fin.addCases Sum.inl Sum.inr))⟩

def Description.link (p : Description) : Option (Program BitOp 2) := do
  let tags := p.main.tagged || p.defs.any (fun d => d.2.tagged)
  let d ← p.defs.foldlM (init := ([] : Table)) fun table (n,code) => do
    return ⟨n,← code.link tags table n⟩ :: table
  let ⟨o,g⟩ ← p.main.link tags d 2
  if h : o = 0 then return .let g id (.ret (Sum.inr ∘ Fin.cast h.symm)) else none


def Description.run (p : Description) (x : List Bool) :=
  match p.link with
  | none => none
  | some g => closed g x

def Description.execute (p : Description) (x : List Bool) : Option (Computation BitOp) :=
  (p.run x).map fun h => h.2.assigned

namespace Unroll

abbrev Result := Word → Option (CircuitDescription BitOp × Word)
abbrev M := Fold BitOp Result

/-- The history supplies only wire positions. No gate is evaluated. -/
def step {a : Nat} (op : Node BitOp a) (w : Fin a → Nat) : M Nat :=
  fun k ⟨n,h⟩ =>
    match op with
    | .input .external => k n ⟨_,h.input .external false⟩
    | .input _ => fun _ => none
    | .gate g =>
      if ok : ∀ i, w i < n then k n ⟨_,h.apply g (fun i => ⟨_,ok i⟩) false⟩
      else fun _ => none
    | .output =>
      if ok : w 0 < n then k (w 0) ⟨_,h.emit ⟨_,ok⟩⟩
      else fun _ => none

def branch {O : Type} (i : Nat) (yes no : Unit → M (O → Nat)) : M (O → Nat) :=
  fun k ⟨n,h⟩ advice => do
    let b :: rest := advice | none
    if ok : i < n then
      (if b then yes () else no ()) k ⟨_,h.test ⟨_,ok⟩⟩ rest
    else none

def read (p : Program BitOp 2) : Result :=
  p.foldActions step record (fun _ => branch) Fin.val
    (fun _ h a => some (h.2.circuit,a))
    ⟨_,.start (fun i : Fin 2 => (.constant,i == 1))⟩

/-- Decode one bit per test into an assignment on the tested wires.
    A repeated test must have the same answer. -/
def assign {n : Nat} : List (Fin n) → Word → Option (Fin n → Option Bool)
  | [], [] => some fun _ => none
  | i :: is, b :: bs => (assign is bs).bind fun rest =>
    if rest i = some (!b) then none
    else some fun j => if j = i then some b else rest j
  | _, _ => none

/-- Traversal consumes exactly the supplied word. Consistency of repeated
    tests is checked on the resulting circuit by `assign`. -/
def path (p : Description) (advice : Word) : Option (CircuitDescription BitOp) :=
  match p.link with
  | none => none
  | some g => match read g advice with
    | some (c, []) => some c
    | _ => none

end Unroll

/-- Recover the circuit and exactly the tested part of its trace.
    The remaining gate equations are checked on a full trace. -/
def Description.unroll (p : Description) (advice : Word) :
    Option (Σ d : CircuitDescription BitOp, d.PartialTrace) :=
  (Unroll.path p advice).bind fun d =>
    (Unroll.assign d.tests advice).bind fun f => some ⟨d,f⟩

/-- Self-delimiting base two. Zero ends the word. For n+1, emit the
    low bit of n after a continuation bit and recurse on n / 2. -/
def number : Nat → List Bool
  | 0 => [false]
  | n+1 => true :: (n % 2 == 1) :: number (n / 2)

/-! A concrete prefix code. Each instruction uses three tag bits.
    Each integer uses the existing self-delimiting code for wire indices and trace positions.
    Each variable-length list has a continuation bit per entry and a stop bit. -/

private def numbers : List Nat → Word
  | [] => [false]
  | i :: is => true :: (number i ++ numbers is)

def Body.bits : Body → Word
  | .result xs => false :: false :: false :: numbers xs
  | .input k => false :: false :: true :: k.bits
  | .nand i j k => false :: true :: true :: (number i ++ number j ++ k.bits)
  | .cond i y z xs k => true :: false :: true ::
      (number i ++ number y ++ number z ++ numbers xs ++ k.bits)
  | .output i k => true :: true :: false :: (number i ++ k.bits)
  | .annotate t b args k => false :: true :: false ::
      (number t ++ number b ++ numbers args ++ k.bits)
  | .scan t b init base k => true :: true :: true ::
      (number t ++ number b ++ numbers init ++ number base ++ k.bits)

namespace Description

def encode (p : Description) : Word :=
  p.defs.foldr (fun (a,d) s => true :: (number a ++ d.bits ++ s)) (false :: p.main.bits)

def parseNumber : Word → Option (Nat × Word)
  | false :: s => some (0,s)
  | true :: bit :: s => do
    let (n,s) ← parseNumber s
    return (2*n + (if bit then 1 else 0) + 1,s)
  | _ => none

private def numsAux : Nat → Word → Option (List Nat × Word)
  | _+1, false :: s => some ([],s)
  | f+1, true :: s => do
    let (n,s) ← parseNumber s
    let (ns,s) ← numsAux f s
    return (n :: ns,s)
  | _, _ => none

private def nums (s : Word) := numsAux s.length s

private def parseAux : Nat → Word → Option (Body × Word)
  | 0, _ => none
  | f+1, s => do
    match s with
    | false :: false :: false :: s =>
      let (xs,s) ← nums s
      return (.result xs,s)
    | false :: false :: true :: s =>
      let (k,s) ← parseAux f s
      return (.input k,s)
    | false :: true :: false :: s =>
      let (t,s) ← parseNumber s
      let (b,s) ← parseNumber s
      let (args,s) ← nums s
      let (k,s) ← parseAux f s
      return (.annotate t b args k,s)
    | false :: true :: true :: s =>
      let (i,s) ← parseNumber s
      let (j,s) ← parseNumber s
      let (k,s) ← parseAux f s
      return (.nand i j k,s)
    | true :: false :: true :: s =>
      let (i,s) ← parseNumber s
      let (y,s) ← parseNumber s
      let (z,s) ← parseNumber s
      let (xs,s) ← nums s
      let (k,s) ← parseAux f s
      return (.cond i y z xs k,s)
    | true :: true :: false :: s =>
      let (i,s) ← parseNumber s
      let (k,s) ← parseAux f s
      return (.output i k,s)
    | true :: true :: true :: s =>
      let (t,s) ← parseNumber s
      let (b,s) ← parseNumber s
      let (init,s) ← nums s
      let (base,s) ← parseNumber s
      let (k,s) ← parseAux f s
      return (.scan t b init base k,s)
    | _ => none

private def parseCode (s : Word) := parseAux s.length s

private def parseDefs : Nat → Word → Option (Description × Word)
  | f+1, true :: s => do
    let (a,s) ← parseNumber s
    let (d,s) ← parseCode s
    let (p,s) ← parseDefs f s
    return (⟨(a,d) :: p.defs,p.main⟩,s)
  | _+1, false :: s => do
    let (k,s) ← parseCode s
    return (⟨[],k⟩,s)
  | _, _ => none

def parse (s : Word) := parseDefs s.length s

theorem parseNumber_number (i : Nat) (s : Word) : parseNumber (number i ++ s) = some (i,s) := by
  induction i using Nat.strongRecOn with
  | ind i ih =>
    cases i with
    | zero => simp [number,parseNumber]
    | succ n =>
      simp [number, parseNumber, ih (n/2) (by omega)]
      split <;> omega

theorem number_unique {a b : Nat} {x y : Word}
    (h : number a ++ x = number b ++ y) : a = b ∧ x = y := by
  have eq := parseNumber_number a x
  rw [h, parseNumber_number] at eq
  exact Prod.mk.inj (Option.some.inj eq.symm)

private theorem nums_ok (ns : List Nat) (s : Word) :
    nums (numbers ns ++ s) = some (ns,s) := by
  suffices ∀ f, (numbers ns).length ≤ f → numsAux f (numbers ns ++ s) = some (ns,s) from
    this _ (by simp)
  induction ns with
  | nil => intro f h; cases f <;> simp_all [numsAux, numbers]
  | cons i ns ih =>
    intro f h
    simp [numbers] at h
    cases f with
    | zero => omega
    | succ f => simp [numbers, numsAux, List.append_assoc, parseNumber_number, ih f (by omega)]

private theorem code_ok (p : Body) (s : Word) :
    parseCode (p.bits ++ s) = some (p,s) := by
  suffices ∀ f, p.bits.length ≤ f → parseAux f (p.bits ++ s) = some (p,s) from
    this _ (by simp)
  induction p with
  | result xs =>
    intro f h
    cases f <;> simp_all [Body.bits, parseAux, nums_ok]
  | _ =>
    rename_i ih
    intro f h
    simp [Body.bits] at h
    cases f with
    | zero => omega
    | succ f =>
      simp [Body.bits, parseAux, List.append_assoc, parseNumber_number, nums_ok, ih f (by omega)]

theorem parse_encode (p : Description) (s : Word) :
    parse (encode p ++ s) = some (p,s) := by
  suffices ∀ f, (encode p).length ≤ f → parseDefs f (encode p ++ s) = some (p,s) from
    this _ (by simp)
  rcases p with ⟨ds,k⟩
  induction ds with
  | nil =>
    intro f h
    cases f <;> simp_all [encode, parseDefs, code_ok]
  | cons d ds ih =>
    rcases d with ⟨a,body⟩
    intro f h
    simp [encode] at h
    cases f with
    | zero => omega
    | succ f =>
      have step := ih f (by simp [encode]; omega)
      simp [encode] at step
      simp [encode,parseDefs,List.append_assoc,parseNumber_number,code_ok,step]

theorem unique_split {p q : Description} {x y : Word}
    (h : encode p ++ x = encode q ++ y) : p = q ∧ x = y := by
  have eq := parse_encode p x
  rw [h,parse_encode] at eq
  exact Prod.mk.inj (Option.some.inj eq.symm)

end Description

/-- Execute a closed program given its exact binary description. -/
def U (p x : Word) : Option (Snapshot BitOp) := do
  let (src,[]) ← Description.parse p | none
  src.run x

theorem U_encode (p : Description) (x : Word) : U p.encode x = p.run x := by
  have h := Description.parse_encode p []
  simp only [List.append_nil] at h
  simp [U,h]

end Verity.Program
