import Proofs.Constructions.FlockTyped.Counts.Vanishing
import Proofs.Constructions.FlockTyped.ZerocheckLaw
import constructions.FlockTyped.LoopBehaviour

/-! Soundness of the sumcheck loop for any prover, by Core's method: a false claim in and a true claim out means some
round's event happened (coverage), each round's event is counted over the draws of the coins, and a union bound adds
them (`loop_sound`). The lincheck's and the zerocheck's loops are two instances of the loop on two tables
(`tableLoop_sound`). -/
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Rounds Rounds.Execution

/-! ## The verifier's claim on a run -/

section loop
variable {I : Inputs} {p v : Party} {T E A : Type} {n : ℕ}

/-- A round's step on the reply as the verifier decodes it: no claim once a reply is missing or does not decode. -/
def received (next : Fin n → A → E × E → E → A) : Fin n → Option A → Option (E × E) → E → Option A :=
  fun j a m e => a.bind fun a => m.map fun m => next j a m e

theorem claims_none (next : Fin n → A → E × E → E → A) (m : Fin n → Option (E × E)) (r : Fin n → E) (i : ℕ) :
    claims (received next) m r none i = none := by
  unfold claims
  induction (List.finRange n).take i with
  | nil => rfl
  | cons _ l ih => exact ih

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
      (claims (received next) (fun j => ((loopRun σ p v input width n coins check (some Q) (c.map claim.encode) h).1.2.2
        j).bind pair.decode) r c n).map claim.encode
  | 0, _, _, _, _, _, _, _, _, _, _, _ => rfl
  | n + 1, coins, check, next, r, k, Q, c, h, hQ, hcheck, drawn => by
    rw [loopRun_succ]
    dsimp only
    rcases hy : σ (delivered p h ++ [[Q]]) with _ | y
    · rw [roundRun_silent hy]
      dsimp only
      rw [claim_missing, claims_cons]
      simp only [received, Fin.cases_zero, Option.bind_none, Option.map_none, Option.bind_fun_none]
      exact (congrArg (Option.map claim.encode) (claims_none (fun j => next j.succ) _ _ n)).symm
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
        (fun kk j => drawn kk j.succ), claims_cons]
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
  have outcome : ∀ r, run r (.inl .claim) = (claims (received next) (M r) r (some a) n).map claim.encode := by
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
    (fun i r => ∃ b mm, claims (received next) (M r) r (some a) i = some b ∧ M r i = some mm ∧ b ≠ truth (before r i) ∧
      next i b mm (r i) = next i (truth (before r i)) (honest (before r i)) (r i))
    (fun _ => 2 * elements.length ^ (n - 1)) ?cover ?small
  case cover =>
    intro r acc wrong
    have last : claims (received next) (M r) r (some a) n = some (truth (before r n)) := by
      have e := (outcome r).symm.trans acc
      rcases hc : claims (received next) (M r) r (some a) n with _ | b
      · rw [hc] at e; cases e
      · rw [hc] at e
        have := congrArg claim.decode (Option.some.inj e)
        rw [claimBack, claimBack] at this
        exact this
    apply Classical.byContradiction
    intro none
    have stays : ∀ i ≤ n, claims (received next) (M r) r (some a) i ≠ some (truth (before r i)) := by
      intro i
      induction i with
      | zero => intro _ e; exact wrong ⟨(), by simpa [claims, before] using e⟩
      | succ i ih =>
        intro hi e
        have lt : i < n := hi
        rw [claims_succ (received next) _ r _ lt] at e
        obtain ⟨b, hb, e⟩ := Option.bind_eq_some_iff.mp e
        obtain ⟨mm, hm, e⟩ := Option.map_eq_some_iff.mp e
        refine none ⟨⟨i, lt⟩, List.mem_finRange _, b, mm, hb, hm,
          fun eq => ih (Nat.le_of_lt lt) (hb.trans (congrArg some eq)), ?_⟩
        rw [e]
        exact (congrArg truth (before_succ r ⟨i, lt⟩)).trans (law ⟨i, lt⟩ _ (length_before r (Nat.le_of_lt lt)) _)
    exact stays n le_rfl last
  case small =>
    intro i _
    refine hits_coin elements 2 n i (fun r e => ∃ b mm, claims (received next) (M r) r (some a) i = some b ∧ M r i = some mm ∧
      b ≠ truth (before r i) ∧ next i b mm e = next i (truth (before r i)) (honest (before r i)) e) ?_ ?_
    · intro r r' agree
      have hc : claims (received next) (M r) r (some a) i = claims (received next) (M r') r' (some a) i :=
        claims_congr (received next) (some a) i fun j hj => ⟨fixed i r r' agree j (Nat.le_of_lt hj), agree j hj⟩
      rw [hc, fixed i r r' agree i le_rfl, before_congr agree]
    · intro r
      by_cases ok : ∃ b mm, claims (received next) (M r) r (some a) i = some b ∧ M r i = some mm ∧ b ≠ truth (before r i)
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

/-- **The loop of a sumcheck on two tables is sound for any prover σ.** Over the draws of n coins from `elements`, the
draws on which the claim d in is not the claim about the tables a and b and the run ends with the claim about the tables
folded at the draw's coins number at most 2·n·|elements|^(n−1). -/
theorem tableLoop_sound {X E : Type} [Zero E] {half : ℕ → E → (ℕ → E) → ℕ → E}
    {message : (n : ℕ) → (Fin n → X) → (ℕ → E) → (ℕ → E) → E × E} {move : X → E → E × E → E → E}
    {about : (n : ℕ) → (Fin n → X) → (ℕ → E) → (ℕ → E) → E} {good : X → Prop} (moves : Moves half message move about good)
    {elements : List E} (apart : Apart move good elements 2) (x : Fin n → X) (ok : ∀ i, good (x i)) (σ : Strategy)
    (input : (Fin n → E) → ℕ → Provider I Id) (hv : v ≠ p) (coin : Codec E) (width : ℕ) (pair : Codec (E × E))
    (claim : Codec E) (request : Fin n → I p ((ℕ → E) × (ℕ → E))) (coins : Fin n → I v Message) (a b : ℕ → E) (d : E)
    (w : Dataflow.Batch State n Empty → Option Message)
    (long : ∀ e, (coin.encode e).length = width) (back : ∀ e, coin.decode (coin.encode e) = some e)
    (claimBack : ∀ e, claim.decode (claim.encode e) = some e)
    (drawn : ∀ r k j, input r k (coins j) = some (coin.encode (r j)))
    (start : w (.inl .question) = some []) (held : w (.inl .claim) = some (claim.encode d)) (wrong : d ≠ about n x a b) :
    hits (draws elements n) (fun r => ((σ.play p (input r)
        (tableLoop half message move x coin width pair claim request coins fun _ m => m) w).run []).1 (.inl .claim) =
          some (claim.encode (about 0 (fun i => i.elim0) (foldRounds half n r a) (foldRounds half n r b)))) ≤
      2 * n * elements.length ^ (n - 1) := by
  have S := loop_sound σ input hv coin width pair claim request coins
    (fun _ t rs => replyRounds half message n x rs t.1 t.2) (fun i c m r => move (x i) c m r) w d elements
    (fun l => trueClaim half about n x l a b) (fun l => (replyRounds half message n x l a b).getD (0, 0)) long back claimBack
    drawn start held (fun ⟨j, hj⟩ l hl e => by simp only at hl; subst hl; exact moves.trueClaim n x ok l e a b hj)
    (fun j b b' m m' ne => apart (x j) (ok j) b b' m m' ne)
  refine Nat.le_trans (hits.mono _ fun r h => ⟨?acc, fun ⟨_, e⟩ => wrong (e.trans (trueClaim_nil half about n x a b))⟩)
    (S.trans ?total)
  case acc => show _ = _; rw [trueClaim_before]; exact h
  case total => rw [sum_const, List.length_finRange]; exact Nat.le_of_eq (by ring)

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
  exact tableLoop_sound lincheck_moves (fun _ _ => update_apart elements nodup) (fun _ => ()) (fun _ => trivial) σ input
    hv coin width pair claim request coins c z a x long back claimBack drawn start held wrong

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
    (wrong : d ≠ sum (2 ^ n) fun j => eqAt xs j * (a j * b j)) :
    hits (draws elements n) (fun r =>
      ((σ.play p (input r) (zerocheckLoop xs coin width pair claim request coins fun _ m => m) x).run []).1
        (.inl .claim) = some (claim.encode (foldLow n r a 0 * foldLow n r b 0))) ≤
      2 * n * elements.length ^ (n - 1) := by
  simp only [← zerocheckClaim_zero (fun i => i.elim0)]
  exact tableLoop_sound zerocheck_moves (fun x one => zerocheckRound_apart elements nodup x one) xs one σ input hv coin width
    pair claim request coins a b d x long back claimBack drawn start held wrong

end instances

end Constructions.FlockTyped
