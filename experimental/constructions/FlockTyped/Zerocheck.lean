import constructions.FlockTyped.Lincheck

/-! Flock's zerocheck, over the coins E and the sent numbers A of `Lincheck.lean`. The honest prover's rounds run on
two tables a, b of 2^n entries, the top bit first, against the equality weights of the outer point x: the claim is
Σ_j eq(x, j)·a(j)·b(j), and after n rounds it is a·b at the coins. -/
set_option autoImplicit false
namespace Constructions.FlockTyped

variable {E A : Type} [Add A] [HMul A E A] {n m : Nat}

/-- The zerocheck's point on address bits 6 to m - 1: seven fixed coordinates, then coins. -/
def outerPoint (pinned : Fin 7 → E) (coins : Fin (m - 13) → E) : Fin (m - 6) → E :=
  fun i => if h : i.val < 7 then pinned ⟨i.val, h⟩ else coins ⟨i.val - 7, by omega⟩

/-- The skip round: a·b + c vanishes on the 64 skip nodes, so its values and c's at 64 other nodes give a·b at z. -/
def skipRound (dot : (Fin 64 → E) → (Fin 64 → A) → A) (vanishing other : Fin 64 → E) (ab c : Fin 64 → A) : A :=
  dot vanishing (fun i => ab i + c i) + dot other c

/-- One round at coordinate x: g holds the round polynomial, without its equality factor, at 1 and at infinity.
Its value at 0 follows from the claim, and the next claim is its value at r. -/
def zerocheckRound [Add E] [Mul E] [OfNat E 1] [Inv E] (x : E) (claim : A) (g : A × A) (r : E) : A :=
  let g₀ := (claim + g.1 * x) * (1 + x)⁻¹
  g₀ * (1 + r) + g.1 * r + g.2 * (r * (1 + r))

def zerocheckRounds [Add E] [Mul E] [OfNat E 1] [Inv E]
    (x : Fin n → E) (claim : A) (g : Fin n → A × A) (r : Fin n → E) : A :=
  Fin.foldl n (fun claim i => zerocheckRound (x i) claim (g i) (r i)) claim

section honest
variable [Add E] [Mul E] [Zero E] [OfNat E 1]

/-- eq(x, j) on the 2^n points j, the top bit of j for x 0. -/
def eqTable : (n : Nat) → (Fin n → E) → Nat → E
  | 0, _ => fun _ => 1
  | n + 1, x => fun j =>
    if j < 2 ^ n then (1 + x 0) * eqTable n (fun i => x i.succ) j
    else x 0 * eqTable n (fun i => x i.succ) (j - 2 ^ n)

/-- A round's message on tables of 2h entries, against the weights e of the coordinates after it: the round polynomial
without its equality factor, at 1 and at infinity. -/
def zerocheckMessage (h : Nat) (e a b : Nat → E) : E × E :=
  (sum h fun i => e i * (a (i + h) * b (i + h)), sum h fun i => e i * ((a i + a (i + h)) * (b i + b (i + h))))

def zerocheckMessages : (n : Nat) → (Fin n → E) → (Fin n → E) → (Nat → E) → (Nat → E) → Fin n → E × E
  | 0, _, _, _, _ => Fin.elim0
  | n + 1, x, r, a, b => Fin.cases (zerocheckMessage (2 ^ n) (eqTable n fun i => x i.succ) a b)
      (zerocheckMessages n (fun i => x i.succ) (fun i => r i.succ) (halve (2 ^ n) (r 0) a) (halve (2 ^ n) (r 0) b))

/-- **The honest reply** of the round after the coins `rs`, with n rounds in all at the outer point x: the message on
a and b folded at those coins. None once the rounds are over. -/
def zerocheckReply : (n : Nat) → (Fin n → E) → List E → (Nat → E) → (Nat → E) → Option (E × E)
  | 0, _, _, _, _ => none
  | n + 1, x, [], a, b => some (zerocheckMessage (2 ^ n) (eqTable n fun i => x i.succ) a b)
  | n + 1, x, r :: rs, a, b => zerocheckReply n (fun i => x i.succ) rs (halve (2 ^ n) r a) (halve (2 ^ n) r b)

theorem zerocheckReply_before : ∀ (n : Nat) (x r : Fin n → E) (a b : Nat → E) (i : Fin n),
    zerocheckReply n x (before r i) a b = some (zerocheckMessages n x r a b i)
  | n + 1, x, r, a, b, ⟨0, _⟩ => rfl
  | n + 1, x, r, a, b, ⟨i + 1, h⟩ => by
    have : before r (i + 1) = r 0 :: before (fun j => r j.succ) i := by
      simp [before, List.finRange_succ, List.take_succ_cons, Function.comp_def]
    rw [this]
    exact zerocheckReply_before n _ _ _ _ ⟨i, by omega⟩

/-- **The zerocheck.** The trace's tables az, bz, cz on the addresses s + 64·j, extended over the skip index at a point
y by the weights `weights y`. The rows are the skip round's two messages at the nodes; the rounds run on a and b, the
extensions at z, at the coins ρ. Its useful value is a and b at the coins; its response the rows, the round messages
and those two values. -/
def zerocheckTables (weights : E → Fin 64 → E) (nodes : Fin 64 → E) (x : Fin n → E) (z : E) (ρ : Fin n → E)
    (az bz cz : Nat → E) : (E × E) × (((Fin 64 → E) × (Fin 64 → E)) × (Fin n → E × E) × (E × E)) :=
  let hat (t : Nat → E) (y : E) (j : Nat) : E := dot (weights y) fun s => t (s + 64 * j)
  let weighted (f : Nat → E) := sum (2 ^ n) fun j => eqTable n x j * f j
  let a := hat az z
  let b := hat bz z
  let ends := (fold 1 n ρ a 0, fold 1 n ρ b 0)
  (ends, ((fun i => weighted fun j => hat az (nodes i) j * hat bz (nodes i) j, fun i => weighted (hat cz (nodes i))),
    zerocheckMessages n x ρ a b, ends))

end honest

/-- What the zerocheck leaves to check of the witness: a and b at the coins (z, ρ), c at (z, outer). -/
structure ZerocheckClaims (E A : Type) (k : Nat) where
  z : E
  ρ : Fin k → E
  outer : Fin k → E
  a : A
  b : A
  c : A

/-- The verifier: the zerocheck on its messages ab, c, g, a, b and its coins `coins`, z, ρ, with the skip round's
weights at z. It returns what it leaves to check of the witness, and the equation that must hold: the last claim is
a·b. -/
def zerocheckCheck [Add E] [Mul E] [OfNat E 1] [Inv E]
    (dot : (Fin 64 → E) → (Fin 64 → A) → A) (product : A → A → A) (pinned : Fin 7 → E)
    (vanishing other : Fin 64 → E) (coins : Fin (m - 13) → E) (ab c : Fin 64 → A) (z : E)
    (g : Fin (m - 6) → A × A) (ρ : Fin (m - 6) → E) (a b : A) : ZerocheckClaims E A (m - 6) × (A × A) :=
  let outer := outerPoint pinned coins
  let claim := zerocheckRounds outer (skipRound dot vanishing other ab c) g ρ
  (⟨z, ρ, outer, a, b, dot other c⟩, (claim, product a b))

theorem zerocheckRounds_succ [Add E] [Mul E] [OfNat E 1] [Inv E]
    (x : Fin (n + 1) → E) (claim : A) (g : Fin (n + 1) → A × A) (r : Fin (n + 1) → E) :
    zerocheckRounds x claim g r =
      zerocheckRounds (fun i => x i.succ) (zerocheckRound (x 0) claim (g 0) (r 0))
        (fun i => g i.succ) (fun i => r i.succ) :=
  Fin.foldl_succ ..

end Constructions.FlockTyped

/-! ## The zerocheck phase

The tables are A·z, B·z and z, as numbers, on the table's addresses s + 64·j, s the skip index. The outer point is the
seven fixed coordinates, then the drawn ones. Coordinate i of both points is address bit 6 + i, and the claims' points
are the outer point and the round coins in order. The check's last equation, claim = a·b, is a product of two sent
numbers. -/
namespace Constructions.FlockTyped

/-- The skip domain's data over E: the 64 nodes beside the 64 skip points, and the two rows the skip round reads at
the coin z, `vanishing z` on a·b + c and `other z` on c. Its facts are `SkipFacts`. -/
structure SkipDomain (E : Type) where
  (nodes : Fin 64 → E)
  (vanishing other : E → Fin 64 → E)

section phase
variable {E : Type} [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [Inv E]

/-- Bits as numbers. -/
def ones (x : Nat → Bool) : Nat → E := fun a => if x a then 1 else 0

/-- A row of 64 coins against 64 sent numbers. -/
def rowDot {A : Type} [Add A] [HMul A E A] [Zero A] (u : Fin 64 → E) (v : Fin 64 → A) : A :=
  dot v fun s => if h : s < 64 then u ⟨s, h⟩ else 0

/-- The low n bits of j, reversed. -/
def flipBits (n j : Nat) : Nat := Fin.foldr n (fun i v => 2 * v + (j.testBit i.rev).toNat) 0

/-- The table's address with bits 6 to n + 5 reversed. -/
def flipAddress (n a : Nat) : Nat := a % 64 + 64 * flipBits n (a / 64)

/-- **The zerocheck phase.** It binds address bit 6 first, as the deployed verifier does: the rounds, which bind the
top bit first, run on the tables with address bits 6 to m - 1 reversed. Its useful value is A·z and B·z at (z, ρ) and
z at (z, outer); its response is the skip round's two rows, the rounds' messages, and a and b. -/
def zerocheck (lagrange : E → Fin 64 → E) (skip : SkipDomain E) (pinned : Fin 7 → E) (S : Constraints) (z : Table S)
    (c : ZerocheckCoins E S) : Evaluations E E S × ZerocheckResponse E S :=
  let x := outerPoint pinned c.outer
  let low (y : Nat → Bool) : Nat → E := ones fun a => y (flipAddress (S.m - 6) a)
  let t := zerocheckTables lagrange skip.nodes x c.z c.ρ (low (bit (S := S) fun o => apply S.A (z o)))
    (low (bit (S := S) fun o => apply S.B (z o))) (low (bit z))
  (⟨c.z, c.ρ, x, t.1.1, t.1.2, rowDot (skip.other c.z) t.2.1.2⟩, ⟨t.2.1.1, t.2.1.2, t.2.2.1, t.1.1, t.1.2⟩)

/-- **The zerocheck's check**: the evaluations the response leaves, and the one equation, the last claim = a·b. The
same steps as `zerocheckCheck`, whose last equation needs a product of sent numbers. -/
def checkZerocheck (skip : SkipDomain E) (pinned : Fin 7 → E) {A : Type} [Sent E A] (S : Constraints)
    (m : ZerocheckResponse A S) (c : ZerocheckCoins E S) : Evaluations E A S × Product A :=
  letI : Zero A := ⟨Sent.zero E⟩
  let x := outerPoint pinned c.outer
  let claim := zerocheckRounds x (skipRound rowDot (skip.vanishing c.z) (skip.other c.z) m.rowAB m.rowC) m.rounds c.ρ
  (⟨c.z, c.ρ, x, m.a, m.b, rowDot (skip.other c.z) m.rowC⟩, ⟨claim, m.a, m.b⟩)

end phase

end Constructions.FlockTyped
