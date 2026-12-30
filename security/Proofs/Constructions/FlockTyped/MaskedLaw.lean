import Proofs.Constructions.FlockTyped.LoopLaw
import constructions.FlockTyped.Masked

/-! Behind the pads, at a field of characteristic 2: the updates are affine in the claim and the message, so the
masked loop's claim, evaluated at the true pads, is the loop's claim on the messages in the clear, and so is the
lincheck's check. -/
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Rounds Rounds.Execution

variable {F : Type} [Field F] [CharP F 2] {k n : ℕ}

omit [CharP F 2] in
theorem foldr_finRange (g : Fin k → F) : (List.finRange k).foldr (fun j s => g j + s) 0 = ∑ j, g j := by
  induction k with
  | zero => simp
  | succ k ih =>
    rw [List.finRange_succ, List.foldr_cons, List.foldr_map, Fin.sum_univ_succ]
    exact congrArg _ (ih fun j => g j.succ)

omit [CharP F 2] in
theorem eval_sum (a : Affine F k) (h : Fin k → F) : a.eval h = a.const + ∑ j, a.coeff j * h j := by
  rw [Affine.eval, foldr_finRange]

omit [CharP F 2] in
theorem eval_add (a b : Affine F k) (h : Fin k → F) : (a + b).eval h = a.eval h + b.eval h := by
  simp only [eval_sum]
  change a.const + b.const + ∑ j, (a.coeff j + b.coeff j) * h j = _
  simp only [add_mul, Finset.sum_add_distrib]
  ring

omit [CharP F 2] in
theorem eval_mul (a : Affine F k) (e : F) (h : Fin k → F) : (a * e).eval h = a.eval h * e := by
  simp only [eval_sum]
  change a.const * e + ∑ j, a.coeff j * e * h j = _
  rw [add_mul, Finset.sum_mul]
  congr 1
  exact Finset.sum_congr rfl fun j _ => by ring

omit [CharP F 2] in
theorem eval_received (y : F) (j : Fin k) (h : Fin k → F) : (Affine.received y j).eval h = y + h j := by
  simp [eval_sum, Affine.received]

/-- A number sent with its pad added, held at that pad, is the number at the true pads. -/
theorem eval_held (slot : Fin n → Fin 2 → Fin k) (h : Fin k → F) (i : Fin n) (m : F × F) :
    ((held slot i (padded slot h i m)).1.eval h, (held slot i (padded slot h i m)).2.eval h) = m := by
  have two : (2 : F) = 0 := CharP.cast_eq_zero F 2
  simp only [held, padded, eval_received]
  refine Prod.ext ?_ ?_ <;> linear_combination (h _) * two

omit [CharP F 2] in
theorem eval_update (c : Affine F k) (q : Affine F k × Affine F k) (r : F) (h : Fin k → F) :
    (update c q r).eval h = update (c.eval h) (q.1.eval h, q.2.eval h) r := by
  simp only [update, eval_add, eval_mul]

omit [CharP F 2] in
theorem eval_zerocheckRound (x : F) (c : Affine F k) (g : Affine F k × Affine F k) (r : F) (h : Fin k → F) :
    (zerocheckRound x c g r).eval h = zerocheckRound x (c.eval h) (g.1.eval h, g.2.eval h) r := by
  simp only [zerocheckRound, eval_add, eval_mul]

/-- **The masked lincheck's claim at the true pads** is the lincheck's claim on the numbers in the clear. -/
theorem masked_rounds (slot : Fin n → Fin 2 → Fin k) (h : Fin k → F) (m : Fin n → F × F) (r : Fin n → F)
    (c : Affine F k) :
    (Fin.foldl n (fun c i => update c (held slot i (padded slot h i (m i))) (r i)) c).eval h =
      Fin.foldl n (fun c i => update c (m i) (r i)) (c.eval h) := by
  induction n generalizing c with
  | zero => rfl
  | succ n ih =>
    rw [Fin.foldl_succ, Fin.foldl_succ]
    refine (ih (fun i j => slot i.succ j) (fun i => m i.succ) (fun i => r i.succ) _).trans ?_
    rw [eval_update, eval_held]

/-- **The masked zerocheck's claim at the true pads** is the zerocheck's claim on the numbers in the clear. -/
theorem masked_zerocheckRounds (x : Fin n → F) (slot : Fin n → Fin 2 → Fin k) (h : Fin k → F) (m : Fin n → F × F)
    (r : Fin n → F) (c : Affine F k) :
    (Fin.foldl n (fun c i => zerocheckRound (x i) c (held slot i (padded slot h i (m i))) (r i)) c).eval h =
      zerocheckRounds x (c.eval h) m r := by
  induction n generalizing c with
  | zero => rfl
  | succ n ih =>
    rw [Fin.foldl_succ, zerocheckRounds_succ]
    refine (ih (fun i => x i.succ) (fun i j => slot i.succ j) (fun i => m i.succ) (fun i => r i.succ) _).trans ?_
    rw [eval_zerocheckRound, eval_held]

variable {I : Inputs} {p v : Party}

/-- **The masked lincheck's graph, run honestly** on the tables c, z and the pads h, from a claim whose value at the
pads is Σ c·z: the prover sends each round's message plus its pads, and the verifier's last claim, at the true pads,
is the lincheck's claim Σ c'·z'. -/
theorem maskedLincheckLoop_honest (input : ℕ → Provider I Id) (hv : v ≠ p) (coin : Codec F) (width : ℕ)
    (pair : Codec (F × F)) (request : Fin n → I p (((ℕ → F) × (ℕ → F)) × (Fin k → F))) (coins : Fin n → I v Message)
    (slot : Fin n → Fin 2 → Fin k) (c z : ℕ → F) (h : Fin k → F) (r : Fin n → F) (a : Affine F k)
    (x : Dataflow.Batch State n Empty → Option Message)
    (long : ∀ e, (coin.encode e).length = width) (back : ∀ e, coin.decode (coin.encode e) = some e)
    (pairBack : ∀ e, pair.decode (pair.encode e) = some e)
    (drawn : ∀ k j, input k (coins j) = some (coin.encode (r j))) (start : x (.inl .question) = some [])
    (held₀ : x (.inl .claim) = some ((Codec.affine coin width).encode a))
    (value : a.eval h = sum (64 * 2 ^ n) fun i => c i * z i) :
    let run := (((honest (loopReply (n := n) coin width pair fun i t rs =>
        (lincheckReply n rs t.1.1 t.1.2).map (padded slot t.2 i)) ((c, z), h)).play p input
      (maskedLincheckLoop coin width pair (Codec.affine coin width) request coins slot) x).run []).1
    ∃ last : Affine F k, run (.inl .claim) = some ((Codec.affine coin width).encode last) ∧
      last.eval h = (lincheckTables r c z).1.1 ∧
      ∀ j, run (.inr (j, ())) = some (pair.encode (padded slot h j ((lincheckTables r c z).2.1 j))) := by
  have run := loop_honest input hv coin width pair (Codec.affine coin width) request coins
    (fun i t rs => (lincheckReply n rs t.1.1 t.1.2).map (padded slot t.2 i))
    (fun i c m r => update c (held slot i m) r) ((c, z), h) r (fun j => padded slot h j (messages n r c z j)) a x
    long back pairBack (Codec.affine_back coin width long back) drawn
    (fun j => by simp only [lincheckReply_before n r c z j, Option.map_some]) start held₀
  refine ⟨_, run.1, ?_, run.2⟩
  rw [masked_rounds, value, rounds_claim]
  simp only [lincheckTables, dot_eq]

/-! ## The lincheck's check behind the pads -/

omit [CharP F 2] in
theorem eval_zero (h : Fin k → F) : (0 : Affine F k).eval h = 0 := by
  rw [eval_sum]
  change (0 : F) + ∑ j : Fin k, (0 : F) * h j = 0
  simp

omit [CharP F 2] in
theorem eval_hadd (a : Affine F k) (e : F) (h : Fin k → F) : (a + e).eval h = a.eval h + e := by
  simp only [eval_sum]
  change a.const + e + ∑ j, a.coeff j * h j = _
  ring

omit [CharP F 2] in
theorem eval_dot (u : Fin 64 → Affine F k) (v : ℕ → F) (h : Fin k → F) :
    (dot u v).eval h = dot (fun s => (u s).eval h) v := by
  unfold dot
  induction List.finRange 64 with
  | nil => exact eval_zero h
  | cons s l ih => rw [List.foldr_cons, List.foldr_cons, eval_add, eval_mul, ih]

omit [CharP F 2] in
theorem eval_rounds (q : Fin n → Affine F k × Affine F k) (r : Fin n → F) (c : Affine F k) (h : Fin k → F) :
    (Fin.foldl n (fun c i => update c (q i) (r i)) c).eval h =
      Fin.foldl n (fun c i => update c ((q i).1.eval h, (q i).2.eval h) (r i)) (c.eval h) := by
  induction n generalizing c with
  | zero => rfl
  | succ n ih =>
    rw [Fin.foldl_succ, Fin.foldl_succ]
    exact (ih (fun i => q i.succ) (fun i => r i.succ) _).trans (by rw [eval_update])

omit [CharP F 2] in
/-- **The lincheck's check behind the pads.** Run on the forms in the pads, its claim and its equation, at the pads,
    are those of the same check run on the numbers they stand for. -/
theorem masked_checkLincheck (lagrange : F → Fin 64 → F) (S : Constraints) (ev : Evaluations F (Affine F k) S)
    (m : LincheckResponse (Affine F k) S) (c : LincheckCoins F S) (h : Fin k → F) :
    let r := checkLincheck lagrange S ev m c
    let r' := checkLincheck lagrange S ⟨ev.z, ev.ρ, ev.outer, ev.a.eval h, ev.b.eval h, ev.c.eval h⟩
      ⟨fun i => ((m.rounds i).1.eval h, (m.rounds i).2.eval h), fun s => (m.row s).eval h⟩ c
    r.1.value.eval h = r'.1.value ∧ r.1.skip = r'.1.skip ∧ r.1.point = r'.1.point ∧
      r.2.map (fun e => (e.1.eval h, e.2.eval h)) = r'.2 := by
  refine ⟨eval_dot _ _ h, rfl, rfl, ?_⟩
  simp only [checkLincheck, claimAfter, List.map_cons, List.map_nil, eval_dot, eval_rounds, eval_hadd, eval_add, eval_mul]

end Constructions.FlockTyped
