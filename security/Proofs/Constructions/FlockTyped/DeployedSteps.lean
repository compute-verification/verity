module

public import Proofs.Flock.VBridge.Algebra.ZerocheckConverse
public import Proofs.Flock.Soundness.Refine.LincheckConverse
public import Proofs.Flock.Soundness.Refine.Exec
public import Proofs.Flock.Soundness.Refine.Table

/-! One step of a deployed run, for any program after it, as an equivalence: a check, a squeeze, one coin, a loop of
checks and a loop that draws a round's coins each step go on exactly where their test holds or their round answers
(`check_iff`, `squeeze_iff`, `sample_iff`, `loop_iff`, `coinLoop_iff`), so a run peeled by them gives both directions at
once; and two of the deployed tests (`bytes_beq_iff`, `isZero_iff`). -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open FlockSoundness FlockSoundness.Refine _root_.Flock.Transcript
open _root_.Flock (F128 Round)
open _root_.Flock.RecAlgebra (AnswersL bind_of_ok squeeze_of_answers)

theorem bytes_beq_iff {a b : ByteArray} : (a == b) = true ↔ a = b :=
  ⟨bytes_eq_of_beq, fun h => by rw [h]; exact beq_self_eq_true b.data⟩

theorem isZero_iff {a : F128} : (!a.isZero) = true ↔ a ≠ 0 := by
  rw [Bool.not_eq_true', ← Bool.not_eq_true]
  exact not_congr ⟨FlockLevel3.F128.isZero_iff a, fun h => by rw [h]; rfl⟩

variable {β : Type} {t : _root_.Flock.Transcript} {r : β × _root_.Flock.Transcript}

theorem check_iff {c : Bool} {why : String} {f : Unit → TM β} :
    (_root_.Flock.check c why >>= f) t = .ok r ↔ c = true ∧ f () t = .ok r := by
  constructor
  · exact fun h => check_bind h
  · rintro ⟨rfl, h⟩
    exact h

/-- A squeeze of n ≠ 0 coins goes on exactly where its round issued n and answers the framed bytes. -/
theorem squeeze_iff {kind : UInt8} {n : ℕ} (hn : n ≠ 0) {f : Array F128 → TM β} :
    (squeeze kind n >>= f) t = .ok r ↔
      ((t.rounds[t.k]!).n = n ∧ AnswersL (t.rounds[t.k]!) (t.pending.data.toList ++ (Frame.sq kind n).enc)) ∧
        f (t.rounds[t.k]!).coins ⟨t.rounds, t.k + 1, ByteArray.empty⟩ = .ok r := by
  refine ⟨fun h => ?_, fun ⟨⟨hN, ha⟩, h⟩ => (bind_of_ok (squeeze_of_answers hn hN ha)).trans h⟩
  obtain ⟨cs, t₁, h₁, -⟩ := bind_ok h
  have answers : (t.rounds[t.k]!).n = n ∧
      AnswersL (t.rounds[t.k]!) (t.pending.data.toList ++ (Frame.sq kind n).enc) := by
    obtain ⟨hlt, hN, -⟩ := squeeze_ok hn h₁
    refine ⟨hN, fun c hc => ?_⟩
    have e : c = framed t kind n := ByteArray.ext (Array.ext' (hc.trans (framed_enc t kind n).symm))
    rw [getElem!_pos t.rounds t.k hlt] at hN ⊢
    unfold squeeze at h₁
    by_contra no
    simp only [Array.getElem?_eq_getElem hlt, hn, ↓reduceIte, hN, ne_eq, not_true_eq_false, ← e, no,
      not_false_eq_true] at h₁
    cases h₁
  exact ⟨answers, (bind_of_ok (squeeze_of_answers hn answers.1 answers.2)).symm.trans h⟩

theorem sample_iff {f : F128 → TM β} :
    (_root_.Flock.Transcript.sample >>= f) t = .ok r ↔
      OneCoin (t.rounds[t.k]!) (t.pending.data.toList ++ (Frame.sq 1 1).enc) ∧
        f ((t.rounds[t.k]!).coins.getD 0 0) ⟨t.rounds, t.k + 1, ByteArray.empty⟩ = .ok r := by
  have e : (_root_.Flock.Transcript.sample >>= f) = squeeze 1 1 >>= fun c => f (c.getD 0 0) := by
    unfold _root_.Flock.Transcript.sample
    simp only [bind_assoc, pure_bind]
  rw [e, squeeze_iff Nat.one_ne_zero]
  refine and_congr_left' (and_congr_right' ⟨fun h => h _ (by simp), fun h c hc => ?_⟩)
  rwa [show c = ⟨(t.pending.data.toList ++ (Frame.sq 1 1).enc).toArray⟩ from
    ByteArray.ext (Array.ext' (by simpa using hc))]

/-- A loop each of whose steps checks P i and keeps the replay returns exactly where every P i holds. -/
theorem loop_iff (body : ℕ → PUnit → TM (ForInStep PUnit)) (P : ℕ → Prop)
    (step : ∀ i s b, body i s t = .ok b ↔ P i ∧ b = (.yield ⟨⟩, t)) (n : ℕ) (b : PUnit × _root_.Flock.Transcript) :
    (forIn [:n] PUnit.unit body : TM PUnit) t = .ok b ↔ (∀ i < n, P i) ∧ b = (⟨⟩, t) := by
  rw [forIn_range_eq]
  have key : ∀ n a, (forIn (List.range' a n) PUnit.unit body : TM PUnit) t = .ok b ↔
      (∀ i, a ≤ i → i < a + n → P i) ∧ b = (⟨⟩, t) := by
    intro n
    induction n with
    | zero =>
      intro a
      refine ⟨fun h => ⟨fun i _ _ => by omega, ?_⟩, fun h => h.2 ▸ rfl⟩
      cases h; rfl
    | succ n ih =>
      intro a
      rw [forIn_range'_cons]
      constructor
      · intro h
        obtain ⟨x, t₁, h₁, h₂⟩ := bind_ok h
        obtain ⟨p, e⟩ := (step a _ _).mp h₁
        cases e
        obtain ⟨all, rfl⟩ := (ih (a + 1)).mp h₂
        refine ⟨fun i lo hi => ?_, rfl⟩
        rcases Nat.eq_or_lt_of_le lo with rfl | lo
        · exact p
        · exact all i lo (by omega)
      · rintro ⟨all, e⟩
        rw [bind_of_ok ((step a _ _).mpr ⟨all a le_rfl (by omega), rfl⟩)]
        exact (ih (a + 1)).mpr ⟨fun i lo hi => all i (by omega) (by omega), e⟩
  rw [key]
  simp
/-- A step that returns exactly the one result v where P holds goes on from v exactly there. -/
theorem bind_iff {α β : Type} {x : TM α} {f : α → TM β} {t : _root_.Flock.Transcript} {r : β × _root_.Flock.Transcript}
    {P : Prop} {v : α × _root_.Flock.Transcript} (one : ∀ b, x t = .ok b ↔ P ∧ b = v) :
    (x >>= f) t = .ok r ↔ P ∧ f v.1 v.2 = .ok r := by
  constructor
  · intro h
    obtain ⟨a, u, h₁, h₂⟩ := bind_ok h
    obtain ⟨p, rfl⟩ := (one _).mp h₁
    exact ⟨p, h₂⟩
  · rintro ⟨p, h⟩
    exact (bind_of_ok ((one v).mpr ⟨p, rfl⟩)).trans h

/-- A loop that draws a round's coins each step, nothing pending between, returns exactly where every round meets its
    test, with the fold of its steps over the rounds' coins. -/
theorem coinLoop_iff {σ : Type} (body : ℕ → σ → TM (ForInStep σ)) (step : ℕ → σ → Array F128 → σ)
    (Q : ℕ → Round → Prop)
    (one : ∀ i s (t : _root_.Flock.Transcript) b, t.pending = ByteArray.empty → (body i s t = .ok b ↔
      Q i (t.rounds[t.k]!) ∧ b = (.yield (step i s (t.rounds[t.k]!).coins), ⟨t.rounds, t.k + 1, ByteArray.empty⟩)))
    (n : ℕ) (s : σ) (rs : Array Round) (k : ℕ) (b : σ × _root_.Flock.Transcript) :
    (forIn [:n] s body : TM σ) ⟨rs, k, ByteArray.empty⟩ = .ok b ↔ (∀ i < n, Q i (rs[k + i]!)) ∧
      b = ((List.range' 0 n).foldl (fun s i => step i s (rs[k + i]!).coins) s, ⟨rs, k + n, ByteArray.empty⟩) := by
  rw [forIn_range_eq]
  have key : ∀ n a s, (forIn (List.range' a n) s body : TM σ) ⟨rs, k + a, ByteArray.empty⟩ = .ok b ↔
      (∀ i, a ≤ i → i < a + n → Q i (rs[k + i]!)) ∧
        b = ((List.range' a n).foldl (fun s i => step i s (rs[k + i]!).coins) s, ⟨rs, k + a + n, ByteArray.empty⟩) := by
    intro n
    induction n with
    | zero =>
      intro a s
      refine ⟨fun h => ⟨fun i _ _ => by omega, ?_⟩, fun h => h.2 ▸ rfl⟩
      cases h; rfl
    | succ n ih =>
      intro a s
      rw [forIn_range'_cons, List.range'_succ, List.foldl_cons]
      have next := ih (a + 1) (step a s (rs[k + a]!).coins)
      rw [show k + (a + 1) = k + a + 1 by omega, show k + a + 1 + n = k + a + (n + 1) by omega] at next
      constructor
      · intro h
        obtain ⟨x, t₁, h₁, h₂⟩ := bind_ok h
        obtain ⟨q, e⟩ := (one a s _ _ rfl).mp h₁
        cases e
        obtain ⟨all, e⟩ := next.mp h₂
        refine ⟨fun i lo hi => ?_, e⟩
        rcases Nat.eq_or_lt_of_le lo with rfl | lo
        · exact q
        · exact all i lo (by omega)
      · rintro ⟨all, e⟩
        rw [bind_of_ok ((one a s _ _ rfl).mpr ⟨all a le_rfl (by omega), rfl⟩)]
        exact next.mpr ⟨fun i lo hi => all i (by omega) (by omega), e⟩
  have h := key n 0 s
  simpa using h

end Constructions.FlockTyped.Deployed
