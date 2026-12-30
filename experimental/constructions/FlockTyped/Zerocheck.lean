import constructions.FlockTyped.Lincheck

/-! Flock's zerocheck, over the coins E and the sent numbers A of `Lincheck.lean`. The honest prover's rounds run on
two tables a, b of 2^n entries, the lowest bit first, against the equality weights of the outer point x: the claim is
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

/-- The claim after the rounds with messages g at the coins r. -/
def zerocheckRounds [Add E] [Mul E] [OfNat E 1] [Inv E]
    (x : Fin n → E) (claim : A) (g : Fin n → A × A) (r : Fin n → E) : A := moveRounds zerocheckRound x claim g r

section honest
variable [Add E] [Mul E] [Zero E] [OfNat E 1]

/-- Fold the lowest bit of a table at the coin r: entries 2i and 2i + 1 become entry i. -/
def halveLow (r : E) (v : Nat → E) : Nat → E := fun i => v (2 * i) + r * (v (2 * i + 1) + v (2 * i))

/-- A table folded at n coins, the lowest bit first. -/
def foldLow (n : Nat) (r : Fin n → E) (v : Nat → E) : Nat → E := foldRounds (fun _ => halveLow) n r v

/-- A round's message on tables of 2h entries, against the weights e of the coordinates after it: the round polynomial
without its equality factor, at 1 and at infinity. -/
def zerocheckMessage (h : Nat) (e a b : Nat → E) : E × E :=
  (sum h fun i => e i * (a (2 * i + 1) * b (2 * i + 1)),
    sum h fun i => e i * ((a (2 * i) + a (2 * i + 1)) * (b (2 * i) + b (2 * i + 1))))

/-- The zerocheck's message with n rounds left after it, at their coordinates x. -/
abbrev zerocheckMessageAt (n : Nat) (x : Fin n → E) : (Nat → E) → (Nat → E) → E × E := zerocheckMessage (2 ^ n) (eqAt x)

/-- The messages of n rounds at the outer point x and the coins r. -/
def zerocheckMessages (n : Nat) (x r : Fin n → E) (a b : Nat → E) : Fin n → E × E :=
  sentRounds (fun _ => halveLow) zerocheckMessageAt n x r a b

/-- **The zerocheck's honest reply** of the round after the coins `rs`, with n rounds in all at the outer point x. -/
def zerocheckReply (n : Nat) (x : Fin n → E) (rs : List E) (a b : Nat → E) : Option (E × E) :=
  replyRounds (fun _ => halveLow) zerocheckMessageAt n x rs a b

/-- **The zerocheck.** The trace's tables az, bz, cz on the addresses s + 64·j, extended over the skip index at a point
y by the weights `weights y`. The rows are the skip round's two messages at the nodes; the rounds run on a and b, the
extensions at z, at the coins ρ. Its useful value is a and b at the coins; its response the rows, the round messages
and those two values. -/
def zerocheckTables (weights : E → Fin 64 → E) (nodes : Fin 64 → E) (x : Fin n → E) (z : E) (ρ : Fin n → E)
    (az bz cz : Nat → E) : (E × E) × (((Fin 64 → E) × (Fin 64 → E)) × (Fin n → E × E) × (E × E)) :=
  let hat (t : Nat → E) (y : E) (j : Nat) : E := dot (weights y) fun s => t (s + 64 * j)
  let weighted (f : Nat → E) := sum (2 ^ n) fun j => eqAt x j * f j
  let a := hat az z
  let b := hat bz z
  let ends := (foldLow n ρ a 0, foldLow n ρ b 0)
  (ends, ((fun i => weighted fun j => hat az (nodes i) j * hat bz (nodes i) j, fun i => weighted (hat cz (nodes i))),
    zerocheckMessages n x ρ a b, ends))

end honest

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

/-- **The zerocheck phase.** It binds address bit 6 first, as the deployed verifier does. Its useful value is A·z and
B·z at (z, ρ) and z at (z, outer); its response is the skip round's two rows, the rounds' messages, and a and b. -/
def zerocheck (lagrange : E → Fin 64 → E) (skip : SkipDomain E) (pinned : Fin 7 → E) (S : Constraints) (z : Table S)
    (c : ZerocheckCoins E S) : Evaluations E E S × ZerocheckResponse E S :=
  let x := outerPoint pinned c.outer
  let t := zerocheckTables lagrange skip.nodes x c.z c.ρ (ones (bit (S := S) fun o => apply S.A (z o)))
    (ones (bit (S := S) fun o => apply S.B (z o))) (ones (bit z))
  (⟨c.z, c.ρ, x, t.1.1, t.1.2, rowDot (skip.other c.z) t.2.1.2⟩, ⟨t.2.1.1, t.2.1.2, t.2.2.1, t.1.1, t.1.2⟩)

/-- **The zerocheck's check**: the evaluations the response leaves, and the one equation, the last claim = a·b,
a product of two sent numbers. -/
def checkZerocheck (skip : SkipDomain E) (pinned : Fin 7 → E) {A : Type} [Sent E A] (S : Constraints)
    (m : ZerocheckResponse A S) (c : ZerocheckCoins E S) : Evaluations E A S × Product A :=
  letI : Zero A := ⟨Sent.zero E⟩
  let x := outerPoint pinned c.outer
  let claim := zerocheckRounds x (skipRound rowDot (skip.vanishing c.z) (skip.other c.z) m.rowAB m.rowC) m.rounds c.ρ
  (⟨c.z, c.ρ, x, m.a, m.b, rowDot (skip.other c.z) m.rowC⟩, ⟨claim, m.a, m.b⟩)

end phase

end Constructions.FlockTyped
