import constructions.ForcedReads.Honest

/-! Sealstacking and its mitigation by resealing: the two rules over a sequence of events with times,
    the theorem that under both a credited block's data is older than every key in use, a sequence
    violating it when either rule is dropped, and what "cannot carry another block's encoding" needs of
    the codec.

    A read in flight. A read is checked under the key its block had when its index was sent
    (`read_under_key_at_index`), so a re-key between a read's index and its digest would not change
    what the read must answer, and the prover, which starts both, keeps the old encoding until its read
    is done. The read is credited by the block's state at the moment its index was sent. In the graph a
    read's three messages are consecutive. -/
set_option autoImplicit false
namespace Verity.ForcedReads
open Rounds.Execution

/-- **A read answers under the commitment and key in use when its index was sent**, whatever its seed
    and digest. One execution; no assumption. -/
theorem read_under_key_at_index (v : View) (j s h c σ : Nat) (data : v.data.lookup j = some c)
    (key : v.keys.lookup j = some σ) :
    view [.read] [[j],[s],[h]] v = some ({v with reads := v.reads ++ [⟨j,c,σ,s,h⟩]},[]) := by
  simp [view,data,key]

/-- A sequence of events, each with its time. -/
abbrev Timed := List (Nat × Event)

/-- The latest time, at or before t, of an event the test picks. -/
def latest (es : Timed) (hit : Event → Bool) (t : Nat) : Option Nat :=
  ((es.filter fun e => hit e.2 && decide (e.1 ≤ t)).map (·.1)).max?

/-- When the data block j holds at time t was committed. -/
def dataTime (es : Timed) (j t : Nat) : Option Nat := latest es (· == .write j) t

/-- When the key block j has in use at time t was drawn: at its latest write or re-key. -/
def keyTime (es : Timed) (j t : Nat) : Option Nat := latest es (fun e => e == .write j || e == .rekey j) t

/-- The blocks the sequence writes. -/
def blocks (es : Timed) : List Nat := es.filterMap fun
  | (_,.write j) => some j
  | _ => none

/-- **R1, keys expire**: up to the horizon T, every key in use was drawn less than P ago. -/
def KeysExpire (es : Timed) (P T : Nat) : Prop :=
  ∀ t, t ≤ T → ∀ j ∈ blocks es, ∀ k ∈ keyTime es j t, t < k + P

/-- **R2, new data waits**: block j is credited at time t once its data has been committed for P. -/
def Credited (P : Nat) (es : Timed) (j t : Nat) : Prop := ∃ d, dataTime es j t = some d ∧ d + P ≤ t

/-- Crediting without R2: a block is credited as soon as it is written. -/
def Written (es : Timed) (j t : Nat) : Prop := ∃ d, dataTime es j t = some d

/-- The conclusion: at time t, every credited block's data was committed before every key in use was
    drawn. -/
def DataBeforeKeys (credited : Timed → Nat → Nat → Prop) (es : Timed) (t : Nat) : Prop :=
  ∀ x, credited es x t → ∀ y ∈ blocks es, ∀ d k, dataTime es x t = some d → keyTime es y t = some k → d < k

/-- **Under both rules, at every moment, every credited block's data is older than every key in use.**
    About one sequence of events; no assumption. -/
theorem data_before_keys {es : Timed} {P T : Nat} (r1 : KeysExpire es P T) {t : Nat} (le : t ≤ T) :
    DataBeforeKeys (Credited P) es t := by
  intro x ⟨d',at_,old⟩ y mem d k dx ky
  have := r1 t le y mem k ky
  rw [at_] at dx; cases dx
  omega

/-- Without R1: block 0's key is drawn at time 0 and never again; block 1 is written at time 1 and
    credited at 1 + P with block 0's first key still in use. R2 holds by the definition of credit. -/
theorem without_keys_expire :
    let es : Timed := [(0,.write 0),(1,.write 1)]
    ¬ DataBeforeKeys (Credited 4) es 5 := by
  intro es h
  exact absurd (h 1 ⟨1,by decide,by decide⟩ 0 (by decide) 1 0 (by decide) (by decide)) (by decide)

/-- Without R2: both keys are fresh at every time up to the horizon, and block 1, credited when
    written at time 1, is younger than block 0's key. -/
theorem without_new_data_waits :
    let es : Timed := [(0,.write 0),(1,.write 1),(2,.rekey 0),(3,.rekey 1)]
    KeysExpire es 4 3 ∧ ¬ DataBeforeKeys Written es 1 := by
  refine ⟨by unfold KeysExpire; decide,fun h => ?_⟩
  exact absurd (h 1 ⟨1,by decide⟩ 0 (by decide) 1 0 (by decide) (by decide)) (by decide)

/-! What the order buys. Data sent after a key can be that key's encoding of another block: the run
    below is accepted, and one held string answers for both blocks. -/

/-- Stacking: whatever block 1's key, its encoding decodes to block 0's encoding. One execution. -/
theorem stacked {Seed Block : Type} (inner : Codec Seed Block Block) (σ₀ σ₁ : Seed) (B₀ : Block) :
    inner.decode σ₁ (inner.encode σ₁ (inner.encode σ₀ B₀)) = inner.encode σ₀ B₀ :=
  inner.decode_encode ..

namespace Toy

/-- A prover whose second block's data is the first block's encoding under the key it has just seen. -/
def stacker : Strategy := fun d => d.getLast?.bind fun xs =>
  let ms := xs.tail.map dec
  let σ₀ := (ms[1]?.bind List.head?).getD 0
  let stack : Plan := {plan with data := fun k => if k = 1 then scheme.codec.encode σ₀ (plan.data 0) else plan.data k}
  (honest scheme stack [.write 0,.write 1,.read,.read] ms {}).map enc

#guard verdict scheme [.write 0,.write 1,.read,.read] stacker coin = some [true]

end Toy

/-- What a codec must give for the order to matter: under different keys, a block's encodings differ. -/
def KeySeparating {Seed Block Enc : Type} (c : Codec Seed Block Enc) (same : Seed → Seed → Prop) : Prop :=
  ∀ B σ τ, c.encode σ B = c.encode τ B → same σ τ

/-- **Data fixed before a key is that key's encoding of a fixed block for at most one key.** Over the
    keys of a set (a sequence without repeats): for data D and a block B that do not vary with the key,
    at most one key σ has Encode(σ, B) = D. A count over executions that differ in one key: the
    probability under a uniform key is at most one over the number of keys. It needs the codec to
    separate keys. -/
theorem carries_at_most_once {Block Enc : Type} [DecidableEq Enc] (c : Codec Nat Block Enc)
    (sep : KeySeparating c Eq) (keys : List Nat) (distinct : keys.Nodup) (D : Enc) (B : Block) :
    keys.countP (fun σ => c.encode σ B = D) ≤ 1 := by
  induction keys with
  | nil => simp
  | cons σ rest ih =>
    obtain ⟨fresh,distinct⟩ := List.nodup_cons.mp distinct
    rw [List.countP_cons]
    by_cases hit : c.encode σ B = D
    · have none : rest.countP (fun τ => c.encode τ B = D) = 0 := by
        rw [List.countP_eq_zero]
        intro τ mem eq
        simp only [decide_eq_true_eq] at eq
        exact fresh (sep B σ τ (hit.trans eq.symm) ▸ mem)
      simp [none,hit]
    · have := ih distinct
      simp [hit]; omega

/-- The toy Sloth separates keys that differ modulo p. -/
theorem Toy.sloth_separates (r : Nat) : KeySeparating (Toy.sloth r) (fun σ τ => σ % Toy.p = τ % Toy.p) := by
  intro B σ τ eq
  have lt : ∀ ρ, (B % Toy.p + ρ) % Toy.p < Toy.p := fun ρ => Nat.mod_lt _ (by decide)
  have a := Toy.undo_iter r _ (lt σ)
  have b := Toy.undo_iter r _ (lt τ)
  have la := Toy.iter_root_lt r _ (lt σ)
  have lb := Toy.iter_root_lt r _ (lt τ)
  change B / Toy.p * Toy.p + Toy.iter Toy.root r ((B % Toy.p + σ) % Toy.p) =
    B / Toy.p * Toy.p + Toy.iter Toy.root r ((B % Toy.p + τ) % Toy.p) at eq
  have same : Toy.iter Toy.root r ((B % Toy.p + σ) % Toy.p) = Toy.iter Toy.root r ((B % Toy.p + τ) % Toy.p) := by
    omega
  rw [same,b] at a
  unfold Toy.p at *; omega

end Verity.ForcedReads
