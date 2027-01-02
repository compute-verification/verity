module

public import Proofs.Constructions.FlockTyped.ProverPrefix
public import Proofs.Constructions.FlockTyped.FrontCommitments

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Verity.Security Common

variable (saltBits : ℕ) (S : Constraints)
local notation "first" => 2 ^ Level.d (hiddenLevel0 S.m) * saltBits
local notation "sch" => hiddenSchedule S.m

theorem levelZeroSalts_tail (t : Fin (2 * aboveTapeLength saltBits S.m) → Bool)
    (ys : Fin (2 ^ (hiddenLevel0 S.m).d) → SaltBits saltBits) :
    (List.ofFn (levelZeroSalts saltBits S (t, ys))).drop (first) = List.ofFn t := by
  rw [List.ofFn_congr (maskedTapeLength_eq saltBits S).symm]
  change (List.ofFn (Fin.append (flatEquiv _ _ fun j => bitsEquiv saltBits (ys j)) t)).drop _ = _
  rw [List.ofFn_fin_append, List.drop_left' (by simp)]

theorem repetition_tail {F : Type} (sl : MaskSlot) (r : Window F S sl saltBits)
    (s : SaltIndex S → SaltBits saltBits) (j : ℕ) :
    let tape := fun x : Window F S sl saltBits =>
      (repetitionTape saltBits (List.ofFn x.salts) j (schedule S.m)).drop (first)
    tape (replaceSalts S sl saltBits r s) = tape r := by
  have back (x : Fin (maskedTapeLength saltBits S.m) → Bool) :
      (List.ofFn x).drop (first) = List.ofFn (((levelZeroSalts saltBits S).symm x).1) := by
    obtain ⟨⟨t,y⟩, rfl⟩ := (levelZeroSalts saltBits S).surjective x
    rw [Equiv.symm_apply_apply]
    exact levelZeroSalts_tail saltBits S t y
  have trim (x : Fin (maskedTapeLength saltBits S.m) → Bool) (n : ℕ) :
      (((List.ofFn x).take (first)) ++ (List.ofFn x).drop ((first) + n)).drop (first) =
        (List.ofFn (((levelZeroSalts saltBits S).symm x).1)).drop n := by
    have le : (first) ≤ maskedTapeLength saltBits S.m := by
      rw [← maskedTapeLength_eq]
      exact Nat.le_add_right _ _
    rw [List.drop_left' (by simp [Nat.min_eq_left le]), ← List.drop_drop, back]
  simp only [repetitionTape, schedule_headD, trim, replaceSalts, Equiv.symm_apply_apply]

variable {F D : Type} [Field F] [Extension F] [Inhabited D]
  (ω : ℕ → F) (node : D → D → D) (leaf : List Word → List Bool → D)
  (low : F → ℕ) (pack : Word → F) (unpack : F → Word)

/-- Changing the bottom commitment changes its authentication paths.
Only the salts above it can affect the replies before those paths. -/
theorem hiddenOpening_salts (z : Table S) (t u : List Bool) (cm cm' : Committed D)
    (bl : Blinds F) (j : ℕ) (b : Batched F F S) (k : HiddenCoins F)
    (fit : k.opening.FitAt (sch) S) (tail : t.drop (first) = u.drop (first)) :
    (hiddenOpening ω node leaf low saltBits pack unpack S ⟨z,t⟩ cm bl j b k).2 =
    (hiddenOpening ω node leaf low saltBits pack unpack S ⟨z,u⟩ cm' bl j b k).2 := by
  obtain ⟨fc, fs, e⟩ := hiddenFit_cons fit
  have hn : (sch).length - 1 = (levelsAt S.m - 2) + 1 := by
    rw [hiddenSchedule_length]
    have := levelsAt_ge S.m
    omega
  have tapes := levelsFrom_tape ω node leaf low saltBits unpack (sch) t u
    (saltsAt_above saltBits (sch) t u (by rw [hiddenFirst, tail]))
  have same (f : Front F) :=
    levelsFrom_cm ω node leaf low saltBits unpack (sch) u f cm cm' {fc with rounds := []} fs _ hn
  simp only [hiddenOpening_eq, show packed pack (S := S) ⟨z,t⟩ = packed pack (S := S) ⟨z,u⟩ from rfl, e, List.modifyHead_cons, tapes, fun f => (same f).1,
    fun f => (same f).2.1, fun f => (same f).2.2.1]

variable [DecidableEq F] (lagrange : F → Fin 64 → F) (skip : SkipDomain F) (pinned : Fin 7 → F) (packing : Packing F)
  (tauLeaf : Word → List Bool → D) (point : ℕ → F)

local notation "runRep" => maskedRepetitionResponse lagrange skip pinned packing ω node leaf tauLeaf
  saltBits point low S

/-- The new salts affect the pad root and the commitment to τ. The
scalar itself comes from the original computation on the same challenges. -/
theorem repetition_salts (z : Table S) (t u : List Bool) (cm cm' : Committed D)
    (bl : Blinds F) (j : ℕ) (links : Fin (2 * S.regions.length) → Claim F F S)
    (p : Pads F (padCount S)) (salts : ℕ → List Bool) (tauSalt : List Bool)
    (k : MaskedCoins F S) (fit : k.Fit) (tail : t.drop (first) = u.drop (first)) :
    let q := {p with salts, tauSalt}
    let old := (runRep ⟨z,u⟩ cm' bl j links p k).1
    (runRep ⟨z,t⟩ cm bl j links q k).1.2 =
      old.2.withCommitments (padsRoot node leaf packing.bit point {q with h := closePads S p.h})
        (tauLeaf (packing.bit old.1.inner.τ) tauSalt) := by
  have same := fun b => hiddenOpening_salts saltBits S ω node leaf low packing.pack packing.bit
    z t u cm cm' bl j b k.opening fit.1 tail
  simp only [maskedRepetitionResponse, same]
  rfl


section session
variable {Op : ℕ → Type} {Blind : Type} {width : ℕ} (desc : CircuitDescription Op)
  (commit : Commitment Blind width) (constraints : DecidedStatement desc commit → Constraints)
  (encode : (s : DecidedStatement desc commit) → Opening desc (Blind := Blind) → Table (constraints s))
  (slot : DecidedStatement desc commit → MaskSlot) (padding : F)
  (s : DecidedStatement desc commit) (a : Opening desc (Blind := Blind))
  (c : MaskedSessionCoins F (constraints s))

local notation "shape" => constraints s
local notation "mask" => slot s
local notation "Tape" => Window F (shape) (mask) saltBits
local notation "answer" => maskedResponse desc commit constraints encode slot lagrange skip pinned packing ω
  padding node leaf tauLeaf saltBits point low s a

/-- The two words committed during the session, before either is opened. -/
def scalarWords {k : Constraints} (p : Packing F) (x : MaskedSessionResponse D F k) (j : Fin 2) : Word :=
  p.bit (if j = 0 then x.openings.1.inner.τ else x.openings.2.inner.τ)

theorem response_salts (hc : c.Fit) (r : Tape) (y : SaltIndex (shape) → SaltBits saltBits) :
    let t := replaceSalts (shape) (mask) saltBits r y
    let old := (answer (window r) c).1
    let fresh := (answer (window t) c).1
    let roots := frontRoots (shape) (mask) saltBits node leaf ω padding packing.pack packing.bit point (encode s a) t
    let seals := fun j => tauLeaf (scalarWords packing old j) ((window t).pads j).tauSalt
    let patched := old.withCommitments (roots, seals)
    fresh.root = patched.root ∧ fresh.first = patched.first ∧ fresh.second = patched.second := by
  intro t old fresh roots seals patched
  let w := fun x : Tape => maskedWitness desc commit constraints encode slot s a (window x)
  let cm := fun x : Tape => (hiddenCommit ω padding node leaf saltBits packing.pack packing.bit
    (shape) (w x) (window x).blinds).1
  have run := fun (j : Fin 2) (k : MaskedCoins F (shape)) (fit : k.Fit) =>
    repetition_salts saltBits (shape) ω node leaf low lagrange skip pinned packing tauLeaf point
      (w r).table ((w t).repetition saltBits j).tape ((w r).repetition saltBits j).tape
      (cm t) (cm r) (window r).blinds j (link (shape) c.points) ((window r).pads j)
      ((window t).pads j).salts ((window t).pads j).tauSalt k fit
      (repetition_tail saltBits (shape) (mask) r y j)
  have h0 := run 0 c.first hc.1
  have h1 := run 1 c.second hc.2
  simp only [fresh, patched, old, roots, seals, maskedResponse, MaskedSessionResponse.withCommitments, scalarWords, show (1 : Fin 2) ≠ 0 by decide, ↓reduceIte, frontRoots, hiddenCommitment, w, cm, t, window, replaceSalts, PadsWindow.pads, maskedWitness, Witness.repetition] at h0 h1 ⊢
  exact ⟨trivial, h0, h1⟩


open Rounds Rounds.Execution

omit [Inhabited D] [Extension F] in
private theorem take_session (coin : Codec F) (bits : ℕ) (digest : Codec D) (digestBits : ℕ)
    {x y : MaskedSessionResponse D F (shape)}
    (hx : x.first.covered.opening.Shaped (shape).m ∧ x.second.covered.opening.Shaped (shape).m)
    (eq : x.root = y.root ∧ x.first = y.first ∧ x.second = y.second)
    {n : ℕ} (live : n ≤ sentBefore (maskedSessionTurns (shape) bits) (c.stopsAt pinned packing (mask) bits))
    (early : n ≤ 1 + 2 * sendCount (maskedRepetitionTurns (shape) bits)) :
    (maskedSessionMessages coin bits digest digestBits (shape) x).take n =
    (maskedSessionMessages coin bits digest digestBits (shape) y).take n := by
  refine session_prefix (shape) bits coin digest digestBits pinned packing (mask) c (a := x) (b := y) hx ?_ eq.1 ?_ ?_ live early
  all_goals simp only [← eq.2.1, ← eq.2.2]
  · exact hx
  · constructor <;> intros <;> rfl
  · constructor <;> intros <;> rfl

/-- Before the final openings, replacing the salts changes only the commitments,
including for a session which stops at an earlier check. -/
theorem replies_salts (coin : Codec F) (bits : ℕ) (digest : Codec D) (digestBits : ℕ)
    (hc : c.Fit) (r : Tape) (y : SaltIndex (shape) → SaltBits saltBits)
    {n : ℕ} (live : n ≤ sentBefore (maskedSessionTurns (shape) bits) (c.stopsAt pinned packing (mask) bits))
    (early : n ≤ 1 + 2 * sendCount (maskedRepetitionTurns (shape) bits)) :
    let t := replaceSalts (shape) (mask) saltBits r y
    let old := (answer (window r) c).1
    let fresh := (answer (window t) c).1
    let roots := frontRoots (shape) (mask) saltBits node leaf ω padding packing.pack packing.bit point (encode s a) t
    let seals := fun j => tauLeaf (scalarWords packing old j) ((window t).pads j).tauSalt
    let patched := old.withCommitments (roots, seals)
    (maskedSessionMessages coin bits digest digestBits (shape) fresh).take n =
    (maskedSessionMessages coin bits digest digestBits (shape) patched).take n := by
  intro t old fresh roots seals patched
  exact take_session pinned packing desc commit constraints slot s c coin bits digest digestBits
    (x := fresh) (y := patched)
    (maskedResponse_shaped lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low
      desc commit constraints encode slot s a (window t) c hc)
    (response_salts saltBits ω node leaf low lagrange skip pinned packing tauLeaf point desc commit
      constraints encode slot padding s a c hc r y) live early

end session
end Constructions.FlockTyped
