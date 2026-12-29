import constructions.PoUB.Headline

/-! The breaks a run returns, as data. `findStoreBreak` (`Sound.lean`) finds the one a run's opening gives
    against a store; `findContinuationBreak` the one two continuations of one prover's run give at one
    receipt, the closing coin of its window varied. Then a scheme whose
    store digest is 2 bits, so that collisions exist: an honest run returns no collision, and an
    accepted run that opens other data returns one. -/
set_option autoImplicit false
namespace Constructions.PoUB
open Verity Rounds Rounds.Execution Common

/-- Window t's receipts are the same whatever its closing coin is: they read only its challenge, the
    root before it and its roots. -/
theorem receiptAt_set (S : Scheme) (D : Params) (σ : Strategy) (v : List Nat) (c t u : Nat) :
    receiptAt S D t (windowOf S D σ (v.set (2*t+2) c) t) u = receiptAt S D t (windowOf S D σ v t) u := by
  have ch : (windowOf S D σ (v.set (2*t+2) c) t).challenge = (windowOf S D σ v t).challenge := by
    simp only [windowOf,window,challengeIx]
    rw [words_set S D σ v _ c (4 * t - 2) (by omega)]
  have pr : (windowOf S D σ (v.set (2*t+2) c) t).previous = (windowOf S D σ v t).previous := by
    simp only [windowOf,window,rootsIx]
    split
    · rfl
    · rw [words_set S D σ v _ c (4 * (t-1) + 1) (by omega)]
  have ro := roots_set S D σ v c (Nat.le_refl t)
  simp only [receiptAt,ch,pr,ro]

/-- **The finder over two continuations** of a prover's run at receipt u of window t, the run at closing
    coin c and the run at c', the other coins those of v: `findPassBreak` of their two openings. -/
def findContinuationBreak (S : Scheme) (D : Params) (σ : Strategy) (v : List Nat) (t u c c' : Nat) :
    Option (Opened S.inPass) := do
  let w := windowOf S D σ (v.set (2*t+2) c) t
  let w' := windowOf S D σ (v.set (2*t+2) c') t
  let r ← receiptAt S D t w u
  let (d,_,pp) ← openingOf (sampled S D t w) w.openings u
  let (d',_,pp') ← openingOf (sampled S D t w') w'.openings u
  findPassBreak S r d pp d' pp'

/-- **Two continuations open a receipt to one value, or return a collision.** The executions of ONE
    prover at two values c, c' of window t's closing coin, the other coins the same, any prover,
    no assumption. Where both windows pass and both samples hold u, the receipt is one, and the
    openings the two runs' messages give it have one receipt value, or the finder `findContinuationBreak`
    returns a collision of its pass's commitment. -/
theorem continuations_or_break (S : Scheme) (D : Params) (σ : Strategy) (v : List Nat) {t u c c' : Nat}
    (ok : windowOk S D t (windowOf S D σ (v.set (2*t+2) c) t) = true)
    (ok' : windowOk S D t (windowOf S D σ (v.set (2*t+2) c') t) = true)
    (mem : u ∈ sampled S D t (windowOf S D σ (v.set (2*t+2) c) t))
    (mem' : u ∈ sampled S D t (windowOf S D σ (v.set (2*t+2) c') t)) :
    ∃ r d pp d' pp', receiptAt S D t (windowOf S D σ v t) u = some r ∧
      findContinuationBreak S D σ v t u c c' = findPassBreak S r d pp d' pp' ∧
      (S.receipt r.seed r.unit (S.sketch r.seed d) = S.receipt r.seed r.unit (S.sketch r.seed d') ∨
        (findContinuationBreak S D σ v t u c c').isSome = true) := by
  simp only [windowOk,Bool.and_eq_true] at ok ok'
  obtain ⟨r,d,sp,pp,a,o,x⟩ := opened_openingOf S D _ _ _ ok.2 u mem
  obtain ⟨r',d',sp',pp',a',o',y⟩ := opened_openingOf S D _ _ _ ok'.2 u mem'
  rw [receiptAt_set] at a a'
  have e : r = r' := Option.some.inj (a.symm.trans a')
  subst e
  have pair : findContinuationBreak S D σ v t u c c' = findPassBreak S r d pp d' pp' := by
    simp only [findContinuationBreak,receiptAt_set,a,sampled]
    simp [o,o']
  exact ⟨r,d,pp,d',pp',a,pair,pair ▸ pass_or_break S D x y⟩

namespace Collide

/-- The toy primitives with a 2-bit store digest: data opens the store's root at a unit when it
    agrees with the unit's entry modulo 4, so 1003 and 1007 collide at every unit holding 1003. -/
def scheme : Scheme := {Toy.scheme with inStore := fun root g data _ => data % 4 == Toy.at_ root g % 4}

/-- The store's datum at a unit: the root's entry there. -/
def store (g : Nat) : Nat := Toy.at_ Toy.session.storeRoot g
def storePath (_ : Nat) : Nat := 0

theorem stored (g : Nat) : scheme.inStore Toy.session.storeRoot g (store g) (storePath g) = true := by
  simp [scheme,store]

/-- A prover that holds 1007 for unit 2, whose receipts it commits. -/
def cheat : Strategy := honest scheme Toy.session {Toy.holder with unit := fun g => if g = 2 then 1007 else Toy.holder.unit g}

/-- **An honest run returns no collision**: the finder returns nothing at every receipt the closing coins
    sample. By evaluation. -/
theorem honest_none : verdict scheme Toy.session (honest scheme Toy.session Toy.holder) Toy.coin = some [true] ∧
    ∀ t < 2, ∀ u ∈ sampled scheme Toy.session t
        (window Toy.session (words scheme Toy.session (honest scheme Toy.session Toy.holder) Toy.coin) t),
      (findStoreBreak scheme Toy.session store storePath (honest scheme Toy.session Toy.holder) Toy.coin t u).isNone = true := by
  decide +kernel

/-- **An accepted run that opens other data returns a collision**: the cheating prover's run is
    accepted, and the finder at window 0's receipt 2 returns 1007 and the store's 1003 at unit 2, which
    both open the store's root. By evaluation. -/
theorem cheat_collides : verdict scheme Toy.session cheat Toy.coin = some [true] ∧
    2 ∈ sampled scheme Toy.session 0 (window Toy.session (words scheme Toy.session cheat Toy.coin) 0) ∧
    (findStoreBreak scheme Toy.session store storePath cheat Toy.coin 0 2).map
      (fun b => (b.commitment,b.left,b.leftOpening,b.right,b.rightOpening)) =
        some (((),Toy.session.storeRoot,2),1007,0,1003,0) := by
  decide +kernel

end Collide
end Constructions.PoUB
