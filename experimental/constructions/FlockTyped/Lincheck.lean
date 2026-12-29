import constructions.FlockTyped.Values
/-! Flock's lincheck. A circuit table c and a witness table z, of 64·2^n entries each, have the claimed inner
product Σ c·z. Each round halves both tables at a coin, and the prover sends two numbers that move the claim
to the halves. After n rounds the claim is about 64 entries, and the prover sends the 64 entries of z.
Coins and the circuit are in E; the verifier holds what the prover sends in A, which is E in the clear and an affine
form in the pads when masked. No theorem here needs the field's laws. -/
set_option autoImplicit false
namespace Constructions.FlockTyped

variable {E A : Type} [Add E] [Mul E] [Zero E] [Add A] [HMul A E A] [Zero A] {n : Nat}

def sum (h : Nat) (f : Nat → E) : E := (List.range h).foldr (fun i s => f i + s) 0

/-- Fold the top bit of a table of 2h entries at the coin r. -/
def halve (h : Nat) (r : E) (v : Nat → E) : Nat → E := fun i => v i + r * (v (i + h) + v i)

/-- A table of b·2^n entries, folded at n coins, the top bit first. -/
def fold (b : Nat) : (n : Nat) → (Fin n → E) → (Nat → E) → Nat → E
  | 0, _, v => v
  | n + 1, r, v => fold b n (fun i => r i.succ) (halve (b * 2 ^ n) (r 0) v)

/-- A round's message on tables of 2h entries: the round polynomial at 1 and at infinity. -/
def message (h : Nat) (c z : Nat → E) : E × E :=
  (sum h fun i => c (i + h) * z (i + h), sum h fun i => (c i + c (i + h)) * (z i + z (i + h)))

/-- The messages of n rounds on tables of 64·2^n entries at the coins r. -/
def messages : (n : Nat) → (Fin n → E) → (Nat → E) → (Nat → E) → Fin n → E × E
  | 0, _, _, _ => Fin.elim0
  | n + 1, r, c, z => Fin.cases (message (64 * 2 ^ n) c z)
      (messages n (fun i => r i.succ) (halve (64 * 2 ^ n) (r 0) c) (halve (64 * 2 ^ n) (r 0) z))

/-- **The honest reply** of the round after the coins `rs`, with n rounds in all on tables of 64·2^n entries: the
message on the tables folded at those coins. None once the rounds are over. -/
def lincheckReply : (n : Nat) → List E → (Nat → E) → (Nat → E) → Option (E × E)
  | 0, _, _, _ => none
  | n + 1, [], c, z => some (message (64 * 2 ^ n) c z)
  | n + 1, r :: rs, c, z => lincheckReply n rs (halve (64 * 2 ^ n) r c) (halve (64 * 2 ^ n) r z)

/-- The coins before round i. -/
def before {n : Nat} (r : Fin n → E) (i : Nat) : List E := (List.finRange n).take i |>.map r

theorem lincheckReply_before : ∀ (n : Nat) (r : Fin n → E) (c z : Nat → E) (i : Fin n),
    lincheckReply n (before r i) c z = some (messages n r c z i)
  | n + 1, r, c, z, ⟨0, _⟩ => rfl
  | n + 1, r, c, z, ⟨i + 1, h⟩ => by
    have : before r (i + 1) = r 0 :: before (fun j => r j.succ) i := by
      simp [before, List.finRange_succ, List.take_succ_cons, Function.comp_def]
    rw [this]
    exact lincheckReply_before n _ _ _ ⟨i, by omega⟩

/-- A row of 64 against the first 64 entries of a table. -/
def dot (u : Fin 64 → A) (v : Nat → E) : A := (List.finRange 64).foldr (fun s acc => u s * v s.val + acc) 0

/-- **The lincheck.** Its useful value is the folded claim and the folded witness; its response is the round
messages and the folded witness's 64 entries. -/
def lincheckTables (r : Fin n → E) (c z : Nat → E) : (E × (Nat → E)) × ((Fin n → E × E) × (Fin 64 → E)) :=
  let z' := fold 64 n r z
  ((dot (fun s => z' s.val) (fold 64 n r c), z'), (messages n r c z, fun s => z' s.val))

/-- The claim after a round with message q at the coin r. In characteristic 2, q(0) = claim + q(1). -/
def update (claim : A) (q : A × A) (r : E) : A :=
  let e₀ := claim + q.1
  let e₁ := e₀ + q.1 + q.2
  q.2 * (r * r) + e₁ * r + e₀

/-- The verifier: the claim through the rounds, and the equation that must hold, that the circuit table folded at
the same coins gives it with the sent entries. Flock decides the equation; masked Flock hands it to the inner proof. -/
def check (r : Fin n → E) (c : Nat → E) (claim : A) (response : (Fin n → A × A) × (Fin 64 → A)) : A × (A × A) :=
  let final := Fin.foldl n (fun claim i => update claim (response.1 i) (r i)) claim
  (final, (dot response.2 (fold 64 n r c), final))

end Constructions.FlockTyped
