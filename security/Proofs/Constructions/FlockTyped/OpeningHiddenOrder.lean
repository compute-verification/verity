module

public import Mathlib.Logic.Function.Basic
public import Proofs.Constructions.FlockTyped.OpeningHiddenStep
public import Proofs.Constructions.FlockTyped.MaskedStrategy

/-! What is fixed before each sample of the masked first level. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity

open Verity.Security Rounds Rounds.Execution Common

/-- The opening of either repetition against any prover. The
second repetition can depend on the entire first one. The first
repetition is independent of how the second one is challenged. -/
theorem masked_opening_order {F Digest : Type} {S : Constraints}
    (coin : Codec F) (bits : ℕ) (digest : Codec Digest) (width : ℕ)
    (σ : Strategy) (d : MaskedSessionResponse Digest F S) (second : Bool)
    (a b : MaskedSessionCoins F S) (fa : a.Fit) (fb : b.Fit)
    (points : a.points = b.points) (prior : second = true → a.first = b.first) :
    let run := (maskedSessionPhase coin bits digest width S).sent d σ
    let c := if second then a.second else a.first
    let e := if second then b.second else b.first
    let u := if second then (run a).second else (run a).first
    let v := if second then (run b).second else (run b).first
    let draws := fun k : MaskedCoins F S => (k.plain.zerocheck, k.plain.lincheck, k.plain.ringSwitch)
    let sent := fun r : MaskedResponse Digest F S =>
      (r.covered.zerocheck, r.covered.lincheck, r.covered.ringSwitch)
    draws c = draws e →
      u.pads = v.pads ∧ sent u = sent v ∧
      (hiddenOpeningPhase coin bits digest width S.m).Follows
        c.opening e.opening u.covered.opening v.covered.opening := by
  intro run c e u v draws sent eq
  have h : (maskedRepetitionPhase coin bits digest width S).Follows c e u v := by
    have order := masked_sent_order coin bits digest width σ d a b fa fb points
    dsimp only [c, e, u, v]
    cases second
    · exact order.2.1
    · exact order.2.2 (prior rfl)
  simp only [maskedRepetitionPhase, Phase.Follows, true_implies] at h
  have front : (frontPhase coin bits S).Follows (draws c) (draws e) (sent u) (sent v) := h.2.1
  rw [← eq] at front
  exact ⟨h.1, (frontPhase coin bits S).follows_self (front_fits coin bits _)
    (front_shaped coin bits _) (front_shaped coin bits _) front, (h.2.2 eq).1⟩

/-- Neither the first cap nor the blinded sum can adapt to the sample
points. Each answer can depend on its point and all earlier batches. -/
theorem hidden_close_order {F Digest : Type} (coin : Codec F) (bits : ℕ)
    (digest : Codec Digest) (width m : ℕ) (a b : HiddenCoins F)
    (u v : HiddenResponse Digest F F) (f g : Fold Digest F)
    (c d : FoldCoins F) (cu : u.folds.head? = some f) (cv : v.folds.head? = some g)
    (ca : a.opening.folds.head? = some c) (cb : b.opening.folds.head? = some d)
    (point : a.opening.point = b.opening.point) (batch : a.opening.batch = b.opening.batch)
    (lanes : c.rounds = d.rounds) (pair : a.pair = b.pair)
    (order : (hiddenOpeningPhase coin bits digest width m).Follows a b u v) :
    let β := b.opening.batch
    let samples := fun k : FoldCoins F => fun i : Fin 2 => k.samples.getD i.val ([], β)
    u.handOver.blinded = v.handOver.blinded ∧ u.handOver.padding = v.handOver.padding ∧
    f.cap = g.cap ∧ ∀ i : Fin 2,
      before (samples c) i.val = before (samples d) i.val →
      (samples c i).1 = (samples d i).1 →
      (samples c i).1.length = (levelAt m 1).cols + 4 →
      f.samples.getD i.val (u.value, u.first) = g.samples.getD i.val (v.value, v.first) := by
  have head {T : Type} {l : List T} {x : T} (h : l.head? = some x) (y : T) : l.headD y = x := by
    cases l <;> simp_all only [List.head?_nil, List.head?_cons, Option.some.injEq, List.headD_cons, reduceCtorEq]
  simp only [hiddenOpeningPhase, Phase.Follows, closePhase, samplePhase, head cu, head cv, head ca, head cb,
    point, batch, lanes, pair, true_and, true_implies, and_true] at order
  obtain ⟨_, _, _, _, ⟨cap, sample, _⟩, _⟩ := order
  simp only [Prod.mk.injEq] at cap
  intro β samples
  refine ⟨cap.2.1, cap.2.2.1, cap.2.2.2.2, ?_⟩
  intro i prev p len
  apply sample i prev
  funext j
  change (samples c i).1.getD j.val _ = (samples d i).1.getD j.val _
  have hj : j.val < (samples d i).1.length := by rw [← p, len]; exact j.isLt
  simp [p, List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hj]

/-- Across any family of continuations at the same blinding pair, the
two sample values factor through exactly the arguments used in the
sampling bound. No canonical completion of a challenge prefix is needed. -/
theorem hidden_sample_answers {X F Digest : Type} [Zero F] (coin : Codec F) (bits : ℕ)
    (digest : Codec Digest) (width m n : ℕ) (dim : n = (levelAt m 1).cols + 4)
    (a : X → HiddenCoins F) (u : X → HiddenResponse Digest F F)
    (c : X → FoldCoins F) (f : X → Fold Digest F)
    (z w : X → Fin n → F) (β γ : X → F)
    (cu : ∀ x, (u x).folds.head? = some (f x)) (ca : ∀ x, (a x).opening.folds.head? = some (c x))
    (drawn : ∀ x, (c x).samples = [(List.ofFn (z x), β x), (List.ofFn (w x), γ x)])
    (point : ∀ x y, (a x).opening.point = (a y).opening.point)
    (batch : ∀ x y, (a x).opening.batch = (a y).opening.batch)
    (lanes : ∀ x y, (c x).rounds = (c y).rounds) (pair : ∀ x y, (a x).pair = (a y).pair)
    (order : ∀ x y, (hiddenOpeningPhase coin bits digest width m).Follows (a x) (a y) (u x) (u y)) :
    let value := fun x i => ((f x).samples.getD i ((u x).value, (u x).first)).1
    ∃ (Y₀ : (Fin n → F) → F) (Y₁ : (Fin n → F) → F → (Fin n → F) → F),
      ∀ x, value x 0 = Y₀ (z x) ∧ value x 1 = Y₁ (z x) (β x) (w x) := by
  intro value
  have agree := fun x y => (hidden_close_order coin bits digest width m (a x) (a y) (u x) (u y)
    (f x) (f y) (c x) (c y) (cu x) (cu y) (ca x) (ca y) (point x y) (batch x y)
    (lanes x y) (pair x y) (order x y)).2.2.2
  let prev := fun x => (z x, β x, w x)
  have first : Function.FactorsThrough (fun x => value x 0) z := by
    intro x y eq
    have h := agree x y 0
    simp only [drawn x, drawn y, eq] at h
    exact congrArg Prod.fst (h rfl rfl (List.length_ofFn.trans dim))
  have second : Function.FactorsThrough (fun x => value x 1) prev := by
    intro x y eq
    simp only [prev, Prod.mk.injEq] at eq
    have h := agree x y 1
    simp only [drawn x, drawn y, eq.1, eq.2.1, eq.2.2] at h
    exact congrArg Prod.fst (h rfl rfl (List.length_ofFn.trans dim))
  exact ⟨Function.extend z (fun x => value x 0) (fun _ => 0),
    fun p r q => Function.extend prev (fun x => value x 1) (fun _ => 0) (p, r, q),
    fun x => ⟨(first.extend_apply (fun _ => 0) x).symm, (second.extend_apply (fun _ => 0) x).symm⟩⟩

/-- Freeze the transcript through the blinding pair. The verifier's
next claim uses a single pair of answer functions across all later
challenges. The cap and the padding also agree across those runs. -/
theorem hidden_level_order {X F Digest : Type} [Field F] [CharP F 2] [Extension F] (ref : X)
    (ω : ℕ → F) (pack : Word → F) (low : F → ℕ) (padding : F) (rep : ℕ)
    (lv : Level) (o : X → Queried Digest) (coin : Codec F) (bits : ℕ)
    (digest : Codec Digest) (width m n : ℕ) (dim : n = (levelAt m 1).cols + 4)
    (a : X → HiddenCoins F) (u : X → HiddenResponse Digest F F)
    (c : X → FoldCoins F) (f : X → Fold Digest F)
    (z w : X → Fin n → F) (β γ : X → F)
    (cu : ∀ x, (u x).folds.head? = some (f x)) (ca : ∀ x, (a x).opening.folds.head? = some (c x))
    (two : ∀ x, (f x).samples.length = 2)
    (drawn : ∀ x, (c x).samples = [(List.ofFn (z x), β x), (List.ofFn (w x), γ x)])
    (point : ∀ x y, (a x).opening.point = (a y).opening.point)
    (batch : ∀ x y, (a x).opening.batch = (a y).opening.batch)
    (lanes : ∀ x y, (c x).rounds = (c y).rounds) (pair : ∀ x y, (a x).pair = (a y).pair)
    (order : ∀ x y, (hiddenOpeningPhase coin bits digest width m).Follows (a x) (a y) (u x) (u y)) :
    ∃ (Y₀ : (Fin n → F) → F) (Y₁ : (Fin n → F) → F → (Fin n → F) → F), ∀ x,
      let q := (c x).query
      let pos := positions low lv q.queries
      let blind := fun y => blindSum ω pack padding lv rep (a y).pair (u y).handOver.padding pos q.alpha (o x).rows
      let start : Carried F F := ⟨((u x).handOver.blinded + blind x * q.batch, (u x).after), [],
        [⟨(a x).opening.point, (a x).opening.batch, none⟩], []⟩
      let rows := (o x).rows.map (·.take (2 ^ lv.lanes))
      (f x).cap = (f ref).cap ∧
        (level pack low 0 lv { f x with rounds := [] } (c x) { o x with rows := rows } start).1.claim.1 =
          sampledClaim (u ref).handOver.blinded Y₀ Y₁ (c x).samples + blind ref * q.batch +
            Wide.lift (A := F) (enforced pack (c ref).rounds q.alpha rows) * q.batch := by
  obtain ⟨Y₀, Y₁, values⟩ := hidden_sample_answers coin bits digest width m n dim
    a u c f z w β γ cu ca drawn point batch lanes pair order
  refine ⟨Y₀, Y₁, ?_⟩
  intro x q pos blind start rows
  obtain ⟨same, pad, cap, _⟩ := hidden_close_order coin bits digest width m
    (a x) (a ref) (u x) (u ref) (f x) (f ref) (c x) (c ref) (cu x) (cu ref)
    (ca x) (ca ref) (point x ref) (batch x ref) (lanes x ref) (pair x ref) (order x ref)
  let base : Carried F F := { start with claim := ((u x).handOver.blinded, (u x).after) }
  have eq := sampledClaim_level pack low lv (f x) (c x) (o x) base (blind x) ((u x).value, (u x).first)
    Y₀ Y₁ (z x) (β x) (w x) (γ x) (two x) (drawn x) (values x).1 (values x).2
  have beq : blind x = blind ref := by simp only [blind, pair x ref, pad]
  refine ⟨cap, eq.trans ?_⟩
  change sampledClaim (u x).handOver.blinded Y₀ Y₁ (c x).samples + blind x * q.batch +
    Wide.lift (A := F) (enforced pack (c x).rounds q.alpha rows) * q.batch = _
  rw [same, beq, lanes x ref]

end Constructions.FlockTyped
