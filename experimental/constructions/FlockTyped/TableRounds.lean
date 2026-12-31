module

public import constructions.FlockTyped.Values
/-! The rounds of a sumcheck on two tables, which Flock's lincheck and zerocheck instantiate, with the sums both take.
Round i has a public coordinate x i. With n rounds left after it, a round sends `message n` of the coordinates after its
own and the two tables, and its coin halves both tables by `half n`; the verifier's claim moves by `move` at the round's
coordinate. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped

section numbers
variable {E A : Type} [Add E] [Mul E] [Zero E] [Add A] [HMul A E A] [Zero A]

/-- The sum of f below h. -/
def sum (h : Nat) (f : Nat → E) : E := (List.range h).foldr (fun i s => f i + s) 0

/-- A row of 64 against the first 64 entries of a table. -/
def dot (u : Fin 64 → A) (v : Nat → E) : A := (List.finRange 64).foldr (fun s acc => u s * v s.val + acc) 0

/-- The claim after a round whose message q is the round polynomial at 1 and at infinity, at the coin r. In
characteristic 2, q(0) = claim + q(1). -/
def update (claim : A) (q : A × A) (r : E) : A :=
  let e₀ := claim + q.1
  let e₁ := e₀ + q.1 + q.2
  q.2 * (r * r) + e₁ * r + e₀

end numbers

variable {X E A : Type}

section prover
variable (half : Nat → E → (Nat → E) → Nat → E)

/-- A table halved at n coins. -/
def foldRounds : (n : Nat) → (Fin n → E) → (Nat → E) → Nat → E
  | 0, _, v => v
  | n + 1, r, v => foldRounds n (fun i => r i.succ) (half n (r 0) v)

variable (message : (n : Nat) → (Fin n → X) → (Nat → E) → (Nat → E) → E × E)

/-- The messages of n rounds at the coins r. -/
def sentRounds : (n : Nat) → (Fin n → X) → (Fin n → E) → (Nat → E) → (Nat → E) → Fin n → E × E
  | 0, _, _, _, _ => Fin.elim0
  | n + 1, x, r, a, b => prepend (message n (fun i => x i.succ) a b)
      (sentRounds n (fun i => x i.succ) (fun i => r i.succ) (half n (r 0) a) (half n (r 0) b))

/-- **The rounds, run once** on tables a and b, the halves of a round with n left after it tabulated at their `size n`
entries: the messages, `sentRounds`, and the two tables halved at every coin, `foldRounds` (`runRounds_eq`). -/
def runRounds (size : Nat → Nat) : (n : Nat) → (Fin n → X) → (Fin n → E) → Memo E → Memo E →
    Vector (E × E) n × Memo E × Memo E
  | 0, _, _, a, b => (#v[], a, b)
  | n + 1, x, r, a, b =>
    let sent := message n (fun i => x i.succ) a.fn b.fn
    let (rest, ends) := runRounds size n (fun i => x i.succ) (fun i => r i.succ) (memo (size n) (half n (r 0) a.fn))
      (memo (size n) (half n (r 0) b.fn))
    (rest.insertIdx 0 sent, ends)

theorem runRounds_eq (size : Nat → Nat) : ∀ (n : Nat) (x : Fin n → X) (r : Fin n → E) (a b : Memo E),
    let run := runRounds half message size n x r a b
    entry run.1 = sentRounds half message n x r a.fn b.fn ∧
      run.2.1.fn = foldRounds half n r a.fn ∧ run.2.2.fn = foldRounds half n r b.fn
  | 0, _, _, _, _ => ⟨funext fun i => i.elim0, rfl, rfl⟩
  | n + 1, x, r, a, b => by
    obtain ⟨sent, left, right⟩ := runRounds_eq size n (fun i => x i.succ) (fun i => r i.succ)
      (memo (size n) (half n (r 0) a.fn)) (memo (size n) (half n (r 0) b.fn))
    rw [memo_fn] at left right
    rw [memo_fn, memo_fn] at sent
    refine ⟨funext fun i => ?_, left, right⟩
    refine Fin.cases ?_ (fun i => ?_) i
    · change _ = message n (fun i => x i.succ) a.fn b.fn
      simp [entry, runRounds]
    · change _ = sentRounds half message n _ _ _ _ i
      simpa [entry, runRounds, Vector.getElem_insertIdx] using congrFun sent i

/-- **The honest reply** of the round after the coins `rs`, with n rounds in all: the message on the tables halved at
those coins. None once the rounds are over. -/
def replyRounds : (n : Nat) → (Fin n → X) → List E → (Nat → E) → (Nat → E) → Option (E × E)
  | 0, _, _, _, _ => none
  | n + 1, x, [], a, b => some (message n (fun i => x i.succ) a b)
  | n + 1, x, r :: rs, a, b => replyRounds n (fun i => x i.succ) rs (half n r a) (half n r b)

/-- The coins before round i. -/
def before {n : Nat} (r : Fin n → E) (i : Nat) : List E := (List.finRange n).take i |>.map r

theorem before_cons {n : Nat} (r : Fin (n + 1) → E) (i : Nat) :
    before r (i + 1) = r 0 :: before (fun j => r j.succ) i := by
  simp [before, List.finRange_succ, List.take_succ_cons, Function.comp_def]

theorem replyRounds_before : ∀ (n : Nat) (x : Fin n → X) (r : Fin n → E) (a b : Nat → E) (i : Fin n),
    replyRounds half message n x (before r i) a b = some (sentRounds half message n x r a b i)
  | n + 1, x, r, a, b, ⟨0, _⟩ => rfl
  | n + 1, x, r, a, b, ⟨i + 1, h⟩ => by
    rw [before_cons]
    exact replyRounds_before n _ _ _ _ ⟨i, by omega⟩

end prover

/-- The claim after n rounds with messages q at the coins r. -/
def moveRounds {n : Nat} (move : X → A → A × A → E → A) (x : Fin n → X) (claim : A) (q : Fin n → A × A)
    (r : Fin n → E) : A :=
  Fin.foldl n (fun claim i => move (x i) claim (q i) (r i)) claim

theorem moveRounds_succ {n : Nat} (move : X → A → A × A → E → A) (x : Fin (n + 1) → X) (claim : A)
    (q : Fin (n + 1) → A × A) (r : Fin (n + 1) → E) :
    moveRounds move x claim q r = moveRounds move (fun i => x i.succ) (move (x 0) claim (q 0) (r 0))
      (fun i => q i.succ) fun i => r i.succ :=
  Fin.foldl_succ ..

end Constructions.FlockTyped
