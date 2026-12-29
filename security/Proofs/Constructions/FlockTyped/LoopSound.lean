import Proofs.Constructions.FlockTyped.ZerocheckLaw
import constructions.FlockTyped.Loop
import security.Proofs.Counting
import security.Definitions.Goals
import Mathlib.Algebra.Polynomial.Roots

/-! Soundness of the sumcheck loop for any prover, by Core's method: a false claim in and a true claim out means some
round's event happened (coverage), each round's event is counted over the draws of the coins, and a union bound adds
them. The lincheck's and the zerocheck's loops are two instances of `loop_sound`. -/
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Rounds Rounds.Execution

/-- Core's pattern: if every accepted run on a false statement is in a listed event, and each event is counted, the
accepted runs on a false statement number at most the sum of the counts. -/
theorem sound_of_cover {R S W J : Type} (runs : List R) (checks : List J) (relation : S → W → Prop)
    (statement : R → S) (accepts : R → Prop) (bad : J → R → Prop) (budget : J → Nat)
    (cover : ∀ r, accepts r → (¬ ∃ w, relation (statement r) w) → ∃ i ∈ checks, bad i r)
    (small : ∀ i ∈ checks, hits runs (bad i) ≤ budget i) :
    Security.Sound accepts statement (fun x => ¬ ∃ w, relation x w)
      (fun event => hits runs event ≤ (checks.map budget).sum) :=
  Nat.le_trans (hits.mono runs (fun r h => cover r h.1 h.2)) (hits.union runs checks bad budget small)

/-! ## Counting the draws of one coin -/

section count
variable {E : Type}

/-- Every n coins with values from `elements`, the first coin outermost. -/
def draws (elements : List E) : (n : ℕ) → List (Fin n → E)
  | 0 => [Fin.elim0]
  | n + 1 => elements.flatMap fun e => (draws elements n).map fun t => Fin.cons e t

theorem length_draws (elements : List E) : ∀ n, (draws elements n).length = elements.length ^ n
  | 0 => rfl
  | n + 1 => by
    simp only [draws, List.length_flatMap, List.length_map, length_draws elements n, sum_const, pow_succ,
      Nat.mul_comm]

theorem hits_map' {X Y : Type} (f : X → Y) (l : List X) (P : Y → Prop) :
    hits (l.map f) P = hits l fun a => P (f a) := by
  unfold hits; rw [List.countP_map]; rfl

theorem sum_hits_const {X Y : Type} (L : List X) (D : List Y) (P : X → Prop) :
    (L.map fun e => hits D fun _ => P e).sum = hits L P * D.length := by
  induction L with
  | nil => simp [hits]
  | cons e L ih =>
    rw [List.map_cons, List.sum_cons, ih, hits.cons e L P]
    by_cases h : P e
    · rw [hits.all D fun _ _ => h]; simp [hits, h, Nat.add_mul]
    · rw [hits.zero D fun _ _ => h]; simp [hits, h]

/-- **Counting one coin.** If Q r reads only the coins before i and holds at no more than b values of a coin, the
draws whose coin i is such a value number at most b·|elements|^(n−1). -/
theorem hits_coin (elements : List E) (b : ℕ) : ∀ (n : ℕ) (i : Fin n) (Q : (Fin n → E) → E → Prop),
    (∀ r r', (∀ j : Fin n, j.val < i.val → r j = r' j) → Q r = Q r') → (∀ r, hits elements (Q r) ≤ b) →
    hits (draws elements n) (fun r => Q r (r i)) ≤ b * elements.length ^ (n - 1)
  | n + 1, ⟨0, _⟩, Q, dep, few => by
    rcases elements with _ | ⟨e₀, es⟩
    · simp [draws, hits]
    · have same : ∀ r, Q r = Q fun _ => e₀ := fun r => dep r _ fun j hj => absurd hj (Nat.not_lt_zero _)
      rw [draws, hits.flatMap, Nat.add_sub_cancel]
      have each : ∀ e, hits ((draws (e₀ :: es) n).map fun t => Fin.cons e t) (fun r => Q r (r ⟨0, by omega⟩)) =
          hits (draws (e₀ :: es) n) fun _ => Q (fun _ => e₀) e := by
        intro e; rw [hits_map']; congr 1; funext t; rw [same]; rfl
      simp only [each, sum_hits_const, length_draws]
      exact Nat.mul_le_mul_right _ (few _)
  | n + 1, ⟨i + 1, hi⟩, Q, dep, few => by
    rw [draws, hits.flatMap]
    have each : ∀ e, hits ((draws elements n).map fun t => Fin.cons e t) (fun r => Q r (r ⟨i + 1, hi⟩)) ≤
        b * elements.length ^ (n - 1) := by
      intro e
      rw [hits_map']
      exact hits_coin elements b n ⟨i, by omega⟩ (fun t => Q (Fin.cons e t))
        (fun t t' agree => dep _ _ fun j hj => by
          cases j using Fin.cases with
          | zero => rfl
          | succ j => exact agree j (by simp at hj; omega))
        (fun t => few _)
    refine Nat.le_trans (sum_le _ fun e _ => each e) ?_
    rw [sum_const]
    obtain ⟨m, rfl⟩ : ∃ m, n = m + 1 := ⟨n - 1, by omega⟩
    exact Nat.le_of_eq (by simp [pow_succ]; ring)

end count

/-! ## The verifier's claim on a run -/

section loop
variable {I : Inputs} {p v : Party} {T E A : Type} {n : ℕ}

/-- The verifier's claim after i rounds from the claim c, moved by `next` over the decoded replies m at the coins r;
none once a reply is missing or does not decode. -/
def claimAt (next : Fin n → A → E × E → E → A) (m : Fin n → Option (E × E)) (r : Fin n → E) (c : Option A) :
    ℕ → Option A
  | 0 => c
  | i + 1 => if h : i < n then
      (claimAt next m r c i).bind fun a => (m ⟨i, h⟩).map fun mm => next ⟨i, h⟩ a mm (r ⟨i, h⟩)
    else claimAt next m r c i

theorem claimAt_step (next : Fin n → A → E × E → E → A) (m : Fin n → Option (E × E)) (r : Fin n → E)
    (c : Option A) {i : ℕ} (h : i < n) : claimAt next m r c (i + 1) =
      (claimAt next m r c i).bind fun a => (m ⟨i, h⟩).map fun mm => next ⟨i, h⟩ a mm (r ⟨i, h⟩) := by
  rw [claimAt, dite_eq_left_of_eq_true (eq_true h)]

theorem claimAt_none (next : Fin n → A → E × E → E → A) (m : Fin n → Option (E × E)) (r : Fin n → E) :
    ∀ i, claimAt next m r none i = none
  | 0 => rfl
  | i + 1 => by rw [claimAt, claimAt_none next m r i]; split <;> rfl

theorem claimAt_succ (next : Fin (n + 1) → A → E × E → E → A) (m : Fin (n + 1) → Option (E × E))
    (r : Fin (n + 1) → E) (c : Option A) : ∀ i, claimAt next m r c (i + 1) =
      claimAt (fun j => next j.succ) (fun j => m j.succ) (fun j => r j.succ)
        (c.bind fun a => (m 0).map fun mm => next 0 a mm (r 0)) i
  | 0 => by rw [claimAt_step next m r c (Nat.succ_pos n)]; rfl
  | i + 1 => by
    by_cases h : i < n
    · rw [claimAt_step next m r c (by omega : i + 1 < n + 1), claimAt_succ next m r c i, claimAt_step _ _ _ _ h]
      rfl
    · rw [claimAt, dite_eq_right_of_eq_false (eq_false (by omega)), claimAt_succ next m r c i, claimAt,
        dite_eq_right_of_eq_false (eq_false h)]

theorem claimAt_congr (next : Fin n → A → E × E → E → A) {m m' : Fin n → Option (E × E)} {r r' : Fin n → E}
    (c : Option A) : ∀ i, (∀ j : Fin n, j.val < i → m j = m' j ∧ r j = r' j) →
      claimAt next m r c i = claimAt next m' r' c i
  | 0, _ => rfl
  | i + 1, agree => by
    rw [claimAt, claimAt, claimAt_congr next c i fun j hj => agree j (by omega)]
    split
    · next h => rw [(agree ⟨i, h⟩ (Nat.lt_succ_self i)).1, (agree ⟨i, h⟩ (Nat.lt_succ_self i)).2]
    · rfl

theorem before_congr {r r' : Fin n → E} {i : ℕ} (agree : ∀ j : Fin n, j.val < i → r j = r' j) :
    before r i = before r' i := by
  simp only [before]
  refine List.map_congr_left fun j hj => agree j ?_
  obtain ⟨k, hk, rfl⟩ := List.mem_take_iff_getElem.mp hj
  simp only [List.getElem_finRange]; simp at hk ⊢; omega

theorem before_cons (r : Fin (n + 1) → E) (i : ℕ) : before r (i + 1) = r 0 :: before (fun j => r j.succ) i := by
  simp [before, List.finRange_succ, List.take_succ_cons, Function.comp_def]

variable {σ : Strategy} {input : ℕ → Provider I Id} {width : ℕ}

theorem roundRun_reply {q y bits : Message} {c : Option Message} {coins : I v Message}
    {check : Message → Message → Message → Option Message} {h : Log} (hy : σ (delivered p h ++ [[q]]) = some y)
    (hcoin : ∀ k, input k coins = some bits) (hlen : bits.length = width) :
    (roundRun σ p v input coins width check (some q) c h).1 =
      (some (q ++ bits), c.bind fun c => check c y (q ++ bits), some y) := by
  rcases c with _ | c <;>
  simp [roundRun, hy, coinAction, Action.respond, Action.ofFn, PrivateInput.respond, hcoin, hlen, checkAction,
    Functor.map, List.mapM_cons]; rfl

theorem roundRun_silent {q : Message} {c : Option Message} {coins : I v Message}
    {check : Message → Message → Message → Option Message} {h : Log} (hy : σ (delivered p h ++ [[q]]) = none) :
    (roundRun σ p v input coins width check (some q) c h).1 = (none, none, none) := by
  rcases c with _ | c <;> simp [roundRun, hy, List.mapM_cons]

/-- **The claim of a run**, for any prover: with the coins drawn as r and a question of k coins in, the run's last
claim is the claim moved by `next` over each round's reply as the verifier decodes it, and none if one does not. -/
theorem claim_run (coin : Codec E) (pair : Codec (E × E)) (claim : Codec A)
    (long : ∀ e, (coin.encode e).length = width) (back : ∀ e, coin.decode (coin.encode e) = some e)
    (claimBack : ∀ a, claim.decode (claim.encode a) = some a) :
    ∀ (n : ℕ) (coins : Fin n → I v Message) (check : Fin n → Message → Message → Message → Option Message)
      (next : Fin n → A → E × E → E → A) (r : Fin n → E) (k : ℕ) (Q : Message) (c : Option A) (h : Log),
    Q.length = k * width →
    (∀ (j : Fin n) (cm m q : Message), check j cm m q = (do
      let c ← claim.decode cm
      let m ← pair.decode m
      let e ← coin.decode (q.drop ((k + j) * width))
      pure (claim.encode (next j c m e)))) →
    (∀ kk j, input kk (coins j) = some (coin.encode (r j))) →
    (loopRun σ p v input width n coins check (some Q) (c.map claim.encode) h).1.2.1 =
      (claimAt next (fun j => ((loopRun σ p v input width n coins check (some Q) (c.map claim.encode) h).1.2.2 j).bind
        pair.decode) r c n).map claim.encode
  | 0, _, _, _, _, _, _, _, _, _, _, _ => rfl
  | n + 1, coins, check, next, r, k, Q, c, h, hQ, hcheck, drawn => by
    rw [loopRun_succ]
    dsimp only
    rcases hy : σ (delivered p h ++ [[Q]]) with _ | y
    · rw [roundRun_silent hy]
      dsimp only
      rw [claim_missing, claimAt_succ]
      simp [claimAt_none]
    · rw [roundRun_reply hy (drawn · 0) (long (r 0))]
      dsimp only
      have step : (c.map claim.encode).bind (fun cm => check 0 cm y (Q ++ coin.encode (r 0))) =
          (c.bind fun a => (pair.decode y).map fun mm => next 0 a mm (r 0)).map claim.encode := by
        rcases c with _ | a
        · rfl
        · rw [Option.map_some, Option.bind_some, hcheck, Fin.val_zero, Nat.add_zero, ← hQ, List.drop_left, back,
            claimBack]
          cases pair.decode y <;> rfl
      rw [step, claim_run coin pair claim long back claimBack n (fun j => coins j.succ) (fun j => check j.succ)
        (fun j => next j.succ) (fun j => r j.succ) (k + 1) (Q ++ coin.encode (r 0)) _ _
        (by simp [hQ, long, Nat.succ_mul])
        (fun j cm m q => by rw [hcheck, show k + (j.succ : ℕ) = k + 1 + j by simp; omega])
        (fun kk j => drawn kk j.succ), claimAt_succ]
      rfl

/-- **Soundness of the loop, for any prover.** The draws are every n coins from `elements`, and the verifier's
inputs hand coin j of draw r as `coin.encode (r j)`. `truth l` is the true claim after the coins l, and `law` says one
round moves it by `next` with the honest message `honest l`; `apart` says that from two different claims `next` agrees
at no more than 2 coins, whatever the two messages. Then the draws on which the claim a in is false and the run ends
with the true claim after its coins number at most 2·|elements|^(n−1) for each round: a share 2n/|elements|. -/
theorem loop_sound (σ : Strategy) (input : (Fin n → E) → ℕ → Provider I Id) (hv : v ≠ p) (coin : Codec E)
    (width : ℕ) (pair : Codec (E × E)) (claim : Codec A) (request : Fin n → I p T) (coins : Fin n → I v Message)
    (answer : Fin n → T → List E → Option (E × E)) (next : Fin n → A → E × E → E → A)
    (x : Dataflow.Batch State n Empty → Option Message) (a : A) (elements : List E)
    (truth : List E → A) (honest : List E → E × E)
    (long : ∀ e, (coin.encode e).length = width) (back : ∀ e, coin.decode (coin.encode e) = some e)
    (claimBack : ∀ a, claim.decode (claim.encode a) = some a)
    (drawn : ∀ r k j, input r k (coins j) = some (coin.encode (r j)))
    (start : x (.inl .question) = some []) (held : x (.inl .claim) = some (claim.encode a))
    (law : ∀ (j : Fin n) (l : List E), l.length = j → ∀ e, truth (l ++ [e]) = next j (truth l) (honest l) e)
    (apart : ∀ (j : Fin n) (b b' : A) (m m' : E × E), b ≠ b' →
      hits elements (fun e => next j b m e = next j b' m' e) ≤ 2) :
    Security.Sound
      (fun r => ((σ.play p (input r) (loop coin width pair claim request coins answer next) x).run []).1 (.inl .claim) =
        some (claim.encode (truth (before r n))))
      (fun _ => a) (fun s => ¬ ∃ _ : Unit, s = truth [])
      (fun event => hits (draws elements n) event ≤
        ((List.finRange n).map fun _ => 2 * elements.length ^ (n - 1)).sum) := by
  let run := fun r => ((σ.play p (input r) (loop coin width pair claim request coins answer next) x).run []).1
  let M := fun r (j : Fin n) => (run r (.inr (j, ()))).bind pair.decode
  have outcome : ∀ r, run r (.inl .claim) = (claimAt next (M r) r (some a) n).map claim.encode := by
    intro r
    simp only [run, M, loop, play_sumcheck σ (input r) hv, start, held]
    exact claim_run coin pair claim long back claimBack n coins _ next r 0 [] (some a) [] (Nat.zero_mul _).symm
      (fun j cm m q => by rw [Nat.zero_add]; rfl) (drawn r)
  have fixed : ∀ (i : Fin n) r r', (∀ j : Fin n, j.val < i.val → r j = r' j) →
      ∀ j : Fin n, j.val ≤ i.val → M r j = M r' j := by
    intro i r r' agree j hj
    have := (sumcheck_fixed σ (input r) (input r') hv width request coins (loopReply coin width pair answer)
      (loopCheck coin width pair claim next) x i (fun k j hj => by rw [drawn, drawn, agree j hj])).1 j hj
    simp only [M, run, loop]; rw [this]
  refine sound_of_cover (draws elements n) (List.finRange n) (fun s (_ : Unit) => s = truth []) (fun _ => a) _
    (fun i r => ∃ b mm, claimAt next (M r) r (some a) i = some b ∧ M r i = some mm ∧ b ≠ truth (before r i) ∧
      next i b mm (r i) = next i (truth (before r i)) (honest (before r i)) (r i))
    (fun _ => 2 * elements.length ^ (n - 1)) ?cover ?small
  case cover =>
    intro r acc wrong
    have last : claimAt next (M r) r (some a) n = some (truth (before r n)) := by
      have e := (outcome r).symm.trans acc
      rcases hc : claimAt next (M r) r (some a) n with _ | b
      · rw [hc] at e; cases e
      · rw [hc] at e
        have := congrArg claim.decode (Option.some.inj e)
        rw [claimBack, claimBack] at this
        exact this
    apply Classical.byContradiction
    intro none
    have stays : ∀ i ≤ n, claimAt next (M r) r (some a) i ≠ some (truth (before r i)) := by
      intro i
      induction i with
      | zero => intro _ e; exact wrong ⟨(), by simpa [claimAt, before] using e⟩
      | succ i ih =>
        intro hi e
        have lt : i < n := hi
        rw [claimAt_step next _ r _ lt] at e
        obtain ⟨b, hb, e⟩ := Option.bind_eq_some_iff.mp e
        obtain ⟨mm, hm, e⟩ := Option.map_eq_some_iff.mp e
        refine none ⟨⟨i, lt⟩, List.mem_finRange _, b, mm, hb, hm,
          fun eq => ih (Nat.le_of_lt lt) (hb.trans (congrArg some eq)), ?_⟩
        rw [e]
        exact (congrArg truth (before_succ r ⟨i, lt⟩)).trans (law ⟨i, lt⟩ _ (length_before r (Nat.le_of_lt lt)) _)
    exact stays n le_rfl last
  case small =>
    intro i _
    refine hits_coin elements 2 n i (fun r e => ∃ b mm, claimAt next (M r) r (some a) i = some b ∧ M r i = some mm ∧
      b ≠ truth (before r i) ∧ next i b mm e = next i (truth (before r i)) (honest (before r i)) e) ?_ ?_
    · intro r r' agree
      have hc : claimAt next (M r) r (some a) i = claimAt next (M r') r' (some a) i :=
        claimAt_congr next (some a) i fun j hj => ⟨fixed i r r' agree j (Nat.le_of_lt hj), agree j hj⟩
      rw [hc, fixed i r r' agree i le_rfl, before_congr agree]
    · intro r
      by_cases ok : ∃ b mm, claimAt next (M r) r (some a) i = some b ∧ M r i = some mm ∧ b ≠ truth (before r i)
      · obtain ⟨b, mm, hb, hm, ne⟩ := ok
        refine Nat.le_trans (hits.mono elements fun e ⟨b', mm', hb', hm', _, eq⟩ => ?_)
          (apart i b _ mm (honest (before r i)) ne)
        rw [hb] at hb'; rw [hm] at hm'
        cases hb'; cases hm'; exact eq
      · rw [hits.zero elements fun e _ ⟨b, mm, hb, hm, ne, _⟩ => ok ⟨b, mm, hb, hm, ne⟩]
        exact Nat.zero_le _

end loop

/-! ## The two loops -/

section instances
variable {F : Type} [Field F] [CharP F 2] {I : Inputs} {p v : Party} {n : ℕ}

omit [CharP F 2] in
open Polynomial in
/-- A nonzero polynomial of degree at most 2 vanishes at no more than 2 distinct coins. -/
theorem hits_quadratic (elements : List F) (nodup : elements.Nodup) (α β γ : F) (nz : ¬ (α = 0 ∧ β = 0 ∧ γ = 0)) :
    hits elements (fun e => α * e ^ 2 + β * e + γ = 0) ≤ 2 := by
  classical
  have hP : C α * X ^ 2 + C β * X + C γ ≠ 0 := by
    intro h; apply nz
    have c0 := congrArg (coeff · 0) h; have c1 := congrArg (coeff · 1) h; have c2 := congrArg (coeff · 2) h
    simp [coeff_X_pow, coeff_X, coeff_C] at c0 c1 c2
    exact ⟨c2, c1, c0⟩
  have key : ∀ L : List F, L.Nodup → (∀ e ∈ L, α * e ^ 2 + β * e + γ = 0) → L.length ≤ 2 := by
    intro L nd roots
    rw [← List.toFinset_card_of_nodup nd]
    calc L.toFinset.card ≤ (C α * X ^ 2 + C β * X + C γ).roots.toFinset.card :=
          Finset.card_le_card fun e he => by
            rw [Multiset.mem_toFinset, mem_roots hP]
            simpa using roots e (List.mem_toFinset.mp he)
      _ ≤ (C α * X ^ 2 + C β * X + C γ).roots.card := Multiset.toFinset_card_le _
      _ ≤ (C α * X ^ 2 + C β * X + C γ).natDegree := card_roots' _
      _ ≤ 2 := natDegree_quadratic_le
  unfold hits
  rw [List.countP_eq_length_filter]
  exact key _ (nodup.filter _) fun e he => by simpa using (List.mem_filter.mp he).2

/-- From two different claims, the lincheck's next claims agree at no more than 2 coins. -/
theorem update_apart (elements : List F) (nodup : elements.Nodup) (b b' : F) (m m' : F × F) (ne : b ≠ b') :
    hits elements (fun e => update b m e = update b' m' e) ≤ 2 := by
  have two : (2 : F) = 0 := CharP.cast_eq_zero F 2
  refine Nat.le_trans (hits.mono elements fun e h => (show (m.2 - m'.2) * e ^ 2 +
      ((b - b') + 2 * (m.1 - m'.1) + (m.2 - m'.2)) * e + ((b - b') + (m.1 - m'.1)) = 0 by
    simp only [update] at h; linear_combination h)) (hits_quadratic elements nodup _ _ _ ?_)
  rintro ⟨h2, h1, -⟩
  exact ne (by linear_combination h1 - h2 - (m.1 - m'.1) * two)

/-- From two different claims, the zerocheck's next claims at a coordinate other than 1 agree at no more than 2
coins. -/
theorem zerocheckRound_apart (elements : List F) (nodup : elements.Nodup) (x : F) (one : x ≠ 1) (b b' : F)
    (g g' : F × F) (ne : b ≠ b') :
    hits elements (fun e => zerocheckRound x b g e = zerocheckRound x b' g' e) ≤ 2 := by
  have two : (2 : F) = 0 := CharP.cast_eq_zero F 2
  have unit : (1 + x) ≠ 0 := fun h => one (by linear_combination h - two)
  refine Nat.le_trans (hits.mono elements fun e h => (show (g.2 - g'.2) * e ^ 2 +
      (((b + g.1 * x) * (1 + x)⁻¹ - (b' + g'.1 * x) * (1 + x)⁻¹) + (g.1 - g'.1) + (g.2 - g'.2)) * e +
      ((b + g.1 * x) * (1 + x)⁻¹ - (b' + g'.1 * x) * (1 + x)⁻¹) = 0 by
    simp only [zerocheckRound] at h; linear_combination h)) (hits_quadratic elements nodup _ _ _ ?_)
  rintro ⟨h2, h1, h0⟩
  have hu := inv_mul_cancel_right₀ unit (b + g.1 * x)
  have hu' := inv_mul_cancel_right₀ unit (b' + g'.1 * x)
  exact ne (by linear_combination -hu + hu' + (1 + x) * h0 - x * (h1 - h0 - h2))

/-- The lincheck's true claim after the coins l, with n rounds in all, on the tables c and z. -/
def lincheckTruth : ℕ → List F → (ℕ → F) → (ℕ → F) → F
  | n, [], c, z => sum (64 * 2 ^ n) fun i => c i * z i
  | 0, _ :: _, c, z => sum 64 fun i => c i * z i
  | n + 1, e :: l, c, z => lincheckTruth n l (halve (64 * 2 ^ n) e c) (halve (64 * 2 ^ n) e z)

theorem lincheckTruth_law : ∀ (n : ℕ) (l : List F) (e : F) (c z : ℕ → F), l.length < n →
    lincheckTruth n (l ++ [e]) c z = update (lincheckTruth n l c z) ((lincheckReply n l c z).getD (0, 0)) e
  | 0, _, _, _, _, h => absurd h (Nat.not_lt_zero _)
  | n + 1, [], e, c, z, _ => by
    simp only [List.nil_append, lincheckTruth, lincheckReply, Option.getD_some]
    rw [show 64 * 2 ^ (n + 1) = 2 * (64 * 2 ^ n) by ring, update_round]
  | n + 1, _ :: l, e, c, z, h => lincheckTruth_law n l e _ _ (by simp at h; omega)

omit [CharP F 2] in
theorem lincheckTruth_fold : ∀ (n : ℕ) (r : Fin n → F) (c z : ℕ → F),
    lincheckTruth n (before r n) c z = sum 64 fun s => fold 64 n r c s * fold 64 n r z s
  | 0, r, c, z => by simp [before, lincheckTruth, fold]
  | n + 1, r, c, z => by rw [before_cons]; simp only [lincheckTruth]; rw [lincheckTruth_fold n]; rfl

/-- **The lincheck's loop is sound for any prover σ.** Over the draws of n coins from `elements`, distinct values of
F, the draws on which the claim a in is not Σ c·z and the run ends with the claim Σ c'·z' of the tables folded at the
draw's coins number at most 2·n·|elements|^(n−1): a share 2n/|elements| of the |elements|^n draws, 2n/|F| when
`elements` lists F. -/
theorem lincheckLoop_sound (σ : Strategy) (input : (Fin n → F) → ℕ → Provider I Id) (hv : v ≠ p) (coin : Codec F)
    (width : ℕ) (pair : Codec (F × F)) (claim : Codec F) (request : Fin n → I p ((ℕ → F) × (ℕ → F)))
    (coins : Fin n → I v Message) (c z : ℕ → F) (a : F) (x : Dataflow.Batch State n Empty → Option Message)
    (elements : List F) (nodup : elements.Nodup)
    (long : ∀ e, (coin.encode e).length = width) (back : ∀ e, coin.decode (coin.encode e) = some e)
    (claimBack : ∀ e, claim.decode (claim.encode e) = some e)
    (drawn : ∀ r k j, input r k (coins j) = some (coin.encode (r j)))
    (start : x (.inl .question) = some []) (held : x (.inl .claim) = some (claim.encode a))
    (wrong : a ≠ sum (64 * 2 ^ n) fun i => c i * z i) :
    hits (draws elements n) (fun r =>
      ((σ.play p (input r) (lincheckLoop coin width pair claim request coins fun _ m => m) x).run []).1 (.inl .claim) =
        some (claim.encode (sum 64 fun s => fold 64 n r c s * fold 64 n r z s))) ≤
      2 * n * elements.length ^ (n - 1) := by
  have S := loop_sound σ input hv coin width pair claim request coins (fun _ t rs => lincheckReply n rs t.1 t.2)
    (fun _ c m r => update c m r) x a elements (fun l => lincheckTruth n l c z)
    (fun l => (lincheckReply n l c z).getD (0, 0)) long back claimBack drawn start held
    (fun j l hl e => lincheckTruth_law n l e c z (hl ▸ j.isLt))
    (fun _ b b' m m' ne => update_apart elements nodup b b' m m' ne)
  refine Nat.le_trans (hits.mono _ fun r h => ⟨?acc, fun ⟨_, e⟩ => wrong (e.trans (by cases n <;> rfl))⟩)
    (S.trans ?total)
  case acc => show _ = _; rw [lincheckTruth_fold]; exact h
  case total => rw [sum_const, List.length_finRange]; exact Nat.le_of_eq (by ring)

/-- The zerocheck's true claim after the coins l, with n rounds in all at the outer point x, on the tables a and b. -/
def zerocheckTruth : (n : ℕ) → (Fin n → F) → List F → (ℕ → F) → (ℕ → F) → F
  | n, x, [], a, b => sum (2 ^ n) fun j => eqTable n x j * (a j * b j)
  | 0, _, _ :: _, a, b => a 0 * b 0
  | n + 1, x, e :: l, a, b => zerocheckTruth n (fun i => x i.succ) l (halve (2 ^ n) e a) (halve (2 ^ n) e b)

theorem zerocheckTruth_law : ∀ (n : ℕ) (x : Fin n → F), (∀ i, x i ≠ 1) → ∀ (l : List F) (e : F) (a b : ℕ → F)
    (h : l.length < n), zerocheckTruth n x (l ++ [e]) a b =
      zerocheckRound (x ⟨l.length, h⟩) (zerocheckTruth n x l a b) ((zerocheckReply n x l a b).getD (0, 0)) e
  | 0, _, _, _, _, _, _, h => absurd h (Nat.not_lt_zero _)
  | n + 1, x, one, [], e, a, b, _ => by
    simp only [List.nil_append, zerocheckTruth, zerocheckReply, Option.getD_some]
    exact (zerocheck_step n x (one 0) e a b).symm
  | n + 1, x, one, _ :: l, e, a, b, h =>
    zerocheckTruth_law n (fun i => x i.succ) (fun _ => one _) l e _ _ (by simp at h; omega)

omit [CharP F 2] in
theorem zerocheckTruth_fold : ∀ (n : ℕ) (x r : Fin n → F) (a b : ℕ → F),
    zerocheckTruth n x (before r n) a b = fold 1 n r a 0 * fold 1 n r b 0
  | 0, x, r, a, b => by simp [before, zerocheckTruth, eqTable, fold, sum]
  | n + 1, x, r, a, b => by
    rw [before_cons]; simp only [zerocheckTruth]; rw [zerocheckTruth_fold n]; simp only [fold, Nat.one_mul]

/-- **The zerocheck's loop is sound for any prover σ**, at an outer point x with no coordinate 1. Over the draws of
n coins from `elements`, distinct values of F, the draws on which the claim d in is not Σ eq(x, j)·a(j)·b(j) and the
run ends with a·b at the draw's coins number at most 2·n·|elements|^(n−1), a share 2n/|elements|. The outer point is
drawn before the loop: the caller pays for its coordinates that equal 1, where the round's inverse of 1 + x is 0 and
the claim does not fix the round polynomial. -/
theorem zerocheckLoop_sound (σ : Strategy) (input : (Fin n → F) → ℕ → Provider I Id) (hv : v ≠ p) (xs : Fin n → F)
    (one : ∀ i, xs i ≠ 1) (coin : Codec F) (width : ℕ) (pair : Codec (F × F)) (claim : Codec F)
    (request : Fin n → I p ((ℕ → F) × (ℕ → F))) (coins : Fin n → I v Message) (a b : ℕ → F) (d : F)
    (x : Dataflow.Batch State n Empty → Option Message) (elements : List F) (nodup : elements.Nodup)
    (long : ∀ e, (coin.encode e).length = width) (back : ∀ e, coin.decode (coin.encode e) = some e)
    (claimBack : ∀ e, claim.decode (claim.encode e) = some e)
    (drawn : ∀ r k j, input r k (coins j) = some (coin.encode (r j)))
    (start : x (.inl .question) = some []) (held : x (.inl .claim) = some (claim.encode d))
    (wrong : d ≠ sum (2 ^ n) fun j => eqTable n xs j * (a j * b j)) :
    hits (draws elements n) (fun r =>
      ((σ.play p (input r) (zerocheckLoop xs coin width pair claim request coins fun _ m => m) x).run []).1
        (.inl .claim) = some (claim.encode (fold 1 n r a 0 * fold 1 n r b 0))) ≤
      2 * n * elements.length ^ (n - 1) := by
  have S := loop_sound σ input hv coin width pair claim request coins (fun _ t rs => zerocheckReply n xs rs t.1 t.2)
    (fun i c m r => zerocheckRound (xs i) c m r) x d elements (fun l => zerocheckTruth n xs l a b)
    (fun l => (zerocheckReply n xs l a b).getD (0, 0)) long back claimBack drawn start held
    (fun ⟨j, hj⟩ l hl e => by simp only at hl; subst hl; exact zerocheckTruth_law n xs one l e a b hj)
    (fun j b b' m m' ne => zerocheckRound_apart elements nodup (xs j) (one j) b b' m m' ne)
  refine Nat.le_trans (hits.mono _ fun r h => ⟨?acc, fun ⟨_, e⟩ => wrong (e.trans (by cases n <;> rfl))⟩)
    (S.trans ?total)
  case acc => show _ = _; rw [zerocheckTruth_fold]; exact h
  case total => rw [sum_const, List.length_finRange]; exact Nat.le_of_eq (by ring)

end instances

end Constructions.FlockTyped
