module
public import Proofs.Constructions.FlockTyped.CheckedFrames
public import Proofs.Constructions.FlockTyped.Completeness

public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Frame
open Verity Rounds
variable {E D : Type} [Field E] [CharP E 2] [Extension E] [DecidableEq D] [Inhabited D]
    (coin : Codec E) (bits : Nat) (width : ∀ x, (coin.encode x).length = bits)
    (digest : Codec D) (db : Nat) (dw : ∀ x, (digest.encode x).length = db)
    (lagrange : E → Fin 64 → E) (skip : SkipDomain E) (pinned : Fin 7 → E)
    (packing : Packing E) (ω : Nat → E) (node : D → D → D) (leaf : List Word → List Bool → D)
    (salt : Nat) (low : E → Nat)
    (inv : ∀ x, packing.pack (packing.bit x) = x)

include width dw inv

/-- The opening algorithm reads the basis but never the claimed total.
Correcting that total makes the opening law applicable to every input. -/
private theorem honest_repetition (S : Constraints) (lo : 22 ≤ S.m) (hi : S.m ≤ 35)
    (w : Witness S) (enough : w.Salted salt)
    (links : Fin (2*S.regions.length) → Claim E E S)
    (c : RepetitionCoins E S) (fit : c.opening.Fit S) :
    let out := repetition lagrange skip pinned packing ω node leaf salt low S w links c
    (commitment ω node leaf salt packing.pack packing.bit S w).length = 2^(levelAt S.m 0).cap ∧
    ((Format.repetition coin bits digest db S).write out.2).map List.length =
      (Network.frontLengths S).map (· * bits) ++ openingBits bits db S.m ∧
    ((Format.queries digest db).write out.1).length = answersBits db salt (schedule S.m) := by
  intro out
  let b := (honestFront lagrange skip pinned packing S w.table links c).1.1
  have trueTotal : ∃ t, ({b with total := t} : Batched E E S).Holds packing.pack w.table := by
    simp [Batched.Holds]
  obtain ⟨t,h⟩ := trueTotal
  have checked := opening_holds ω node leaf salt low packing.pack packing.bit S w {b with total := t}
    c.opening lo hi fit enough inv h
  exact checked_repetition low coin bits width digest db dw packing ω node leaf salt S
    (commitment ω node leaf salt packing.pack packing.bit S w) {b with total := t}
    out.2 c out.1 fit checked.2

open Verity.Security
variable {Op : Nat → Type} {Blind : Type} {n : Nat} (A : CircuitDescription Op) (commit : Commitment Blind n)
  (constraints : DecidedStatement A commit → Constraints)
  (encode : (s : DecidedStatement A commit) → Opening A (Blind := Blind) → Table (constraints s))

/-- All honest transmissions have the public lengths, even when the
witness is invalid or the verifier rejects the algebraic equations. -/
theorem honest_session (s : DecidedStatement A commit) (a : Opening A (Blind := Blind))
    (lo : 22 ≤ (constraints s).m) (hi : (constraints s).m ≤ 35)
    (t : List Bool) (long : tapeBits salt (constraints s) ≤ t.length)
    (c : SessionCoins E (constraints s)) (fit : c.Fit) :
    ((Format.session coin bits digest db (constraints s)).write
      (session A commit constraints encode lagrange skip pinned packing ω node leaf salt low s a t c)).map
        List.length = replyBits bits db salt (constraints s) := by
  let w : Witness (constraints s) := ⟨encode s a,t⟩
  have one (r : Nat) (hr : r < 2) :=
    honest_repetition coin bits width digest db dw lagrange skip pinned packing ω node leaf salt low inv
      (constraints s) lo hi (w.repetition salt r) (salted_of_length salt w long r hr)
      (link (constraints s) c.points)
  obtain ⟨cap,l,x⟩ := one 0 (by decide) c.first fit.1
  obtain ⟨_,r,y⟩ := one 1 (by decide) c.second fit.2
  rw [commitment,prepareOpening_repetition] at cap
  simp only [session_eq]
  refine session_bits coin bits digest db dw salt _ _ ?_ ?_ ?_ ?_ ?_
  all_goals dsimp only
  · exact cap
  · exact l
  · exact x
  · exact r
  · exact y

end Constructions.FlockTyped.Frame
