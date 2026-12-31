module

public import Proofs.Constructions.FlockTyped.MaskedTable
public import Proofs.Constructions.FlockTyped.Reruns

/-! Recover an opening from the masked reruns alone. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open Verity Verity.Security Rounds Rounds.Execution
open _root_.Flock (F128)

variable {Digest : Type} [DecidableEq Digest] {S : Constraints}
  (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest) (saltBits : ℕ)

local notation "C" => MaskedSessionCoins F128 S
local notation "R" => MaskedSessionResponse Digest F128 S

/-- Take the first parsed root and pool the openings of both repetitions.
When every run stops, the pool is empty and every row is missing. -/
def maskedWord (logs : List (C × Option R)) : ℕ → List Word :=
  let cap := (logs.findSome? fun t => t.2.map (·.root)).getD []
  let lv := hiddenLevel0 S.m
  recoveredWord node leaf saltBits cap lv (2 ^ lv.lanes + extraLanes)
    (logs.flatMap fun t => maskedEntries low t.1 t.2)

/-- A common root suffices, even if the extractor never sees it. -/
theorem maskedWord_eq (seed : List C) (run : C → Option R) (cap : List Digest)
    (fixed : ∀ c ∈ seed, ∀ m, run c = some m → m.root = cap) :
    let lv := hiddenLevel0 S.m
    maskedWord node leaf saltBits (seed.map fun c => (c, run c)) =
      recoveredWord node leaf saltBits cap lv (2 ^ lv.lanes + extraLanes)
        (seed.flatMap fun c => maskedEntries low c (run c)) := by
  intro lv
  induction seed with
  | nil => rfl
  | cons c cs ih =>
    cases e : run c with
    | none =>
      simp only [List.map_cons, List.flatMap_cons, e, maskedEntries, List.nil_append]
      exact ih fun x hx => fixed x (List.mem_cons_of_mem _ hx)
    | some m =>
      simp only [maskedWord, List.map_cons, List.findSome?_cons, e, Option.map_some,
        fixed c (by simp) m e, Option.getD_some, List.flatMap_cons, List.flatMap_map]
      rfl

/-- The decoder can search the mathematical list. This makes no claim
about the work needed to compute that list. -/
noncomputable def maskedExtractor {W : Type} (padding : F128) (rep : ℕ)
    (decode : Table S → W) (seed : List C) : Extractor C (C × Option R) W :=
  rerunAll seed fun logs =>
    let tables := maskedTables S padding rep (maskedWord node leaf saltBits logs)
    (tables.find? fun z => decide (Satisfies S z)).map decode

theorem maskedExtractor_usesSeed {W : Type} (padding : F128) (rep : ℕ) (decode : Table S → W) :
    UsesSeed fun _ => maskedExtractor node leaf saltBits padding rep decode :=
  fun _ seed f g agree => rerunAll_congr seed _ f g agree

/-- The verifier's decoded table yields a circuit opening. The reference
session need not occur in the seed. Its only role is to name the root. -/
theorem masked_recovery {Op : Nat → Type} {Blind : Type} {w : Nat}
    (D : CircuitDescription Op) (eval : ∀ {n}, Op n → Bits n → Bool) (commit : Commitment Blind w)
    (constraints : DecidedStatement D commit → Constraints)
    (decode : (s : DecidedStatement D commit) → Table (constraints s) → Opening D (Blind := Blind))
    (decodes : DecodeCorrect D eval commit constraints decode)
    (s : DecidedStatement D commit) (padding : F128) (rep : ℕ)
    (coin : Codec F128) (bits : ℕ) (digest : Codec Digest) (width : ℕ)
    (σ : Strategy) (d : MaskedSessionResponse Digest F128 (constraints s))
    (shape : (maskedSessionPhase coin bits digest width (constraints s)).Shaped d)
    (seed : List (MaskedSessionCoins F128 (constraints s))) (fits : ∀ c ∈ seed, c.Fit)
    (c : MaskedSessionCoins F128 (constraints s)) (fit : c.Fit)
    (m : MaskedSessionResponse Digest F128 (constraints s)) :
    let run := maskedRunResponse coin bits digest width D commit constraints s σ
    let lv := hiddenLevel0 (constraints s).m
    let word := recoveredWord node leaf saltBits m.root lv (2 ^ lv.lanes + extraLanes)
      (seed.flatMap fun u => maskedEntries low u (run u))
    run c = some m →
    (∃ z ∈ maskedTables (constraints s) padding rep word, Satisfies (constraints s) z) →
    ∃ a, (maskedExtractor node leaf saltBits padding rep (decode s) seed).extract
      (fun u => (u, run u)) = some a ∧ Relation D eval commit s.toCircuitStatement a := by
  rintro run lv word parsed ⟨z, mem, valid⟩
  have fixed : ∀ u ∈ seed, ∀ r, run u = some r → r.root = m.root := by
    intro u hu r ok
    rw [← masked_sent_reads coin bits digest width D commit constraints s σ u d r shape ok,
      ← masked_sent_reads coin bits digest width D commit constraints s σ c d m shape parsed]
    exact masked_root_fixed coin bits digest width σ d u c (fits u hu) fit
  rw [maskedExtractor, extract_rerunAll, maskedWord_eq node leaf saltBits seed run m.root fixed]
  let tables := maskedTables (constraints s) padding rep word
  change ∃ a, ((tables.find? fun t => decide (Satisfies (constraints s) t)).map (decode s)) =
    some a ∧ _
  cases e : tables.find? (fun t => decide (Satisfies (constraints s) t)) with
  | none => exact absurd (decide_eq_true valid) (List.find?_eq_none.mp e z mem)
  | some t => exact ⟨decode s t, rfl, decodes s t (by simpa using List.find?_some e)⟩

end Constructions.FlockTyped.Deployed
