import Proofs.Constructions.Pouw.RefinesSound

/-!
# PoUW, the deployed graph and the library's wire

The deployed graph (`deployedGraph`) is Core's `Rounds.pouw` with the deployed check on the deployed boundary as its
test (`pearl Boundary.bytes`), the graph `refines_declared` reads runs of; `deployedVerdict` is its run against any
prover, a `Strategy` of Core's execution, as the library's `verdict` is. `deployedVerdict_eq`: the prover is delivered
the first challenge and replies with the ticket, then both challenges and replies with the openings; the declaration
reaches the verifier's turns only, in both graphs.

`wired width t saltBits sampleBits` is `deployed width t` reading the library's challenges as the deployed check reads
its own: a challenge's word is turned back into its bits at its width and read as bytes (`wireBytes`), so the library's
salt and sample at a challenge are the deployed ones at the same challenge (`checks_wired`, `wireBytes_unword`). Words
on the library's wire are read back where each fits its width (`dec_enc`).
-/

set_option autoImplicit false

namespace Verity.Constructions.Pouw.Refines

open Rounds Rounds.Execution
open PouwCommit PouwVerifier.PearlPlus Properties.Pouw.PearlPlus
open Verity.Constructions.Pouw
open _root_.Constructions.PearlPlus (Ask unword enc dec decN checks coins)

local notation "PPword" => _root_.Constructions.PearlPlus.word

/-! ## Words on the library's wire -/

theorem unword_cons (b : Bool) (bs : Message) : unword (b :: bs) = 2 * unword bs + b.toNat := rfl

theorem word_succ (w n : ℕ) : PPword (w + 1) n = n.testBit 0 :: PPword w (n / 2) := by
  simp only [_root_.Constructions.PearlPlus.word, List.range_succ_eq_map, List.map_cons, List.map_map]
  congr 1
  refine List.map_congr_left fun i _ => ?_
  simp [Nat.testBit_add_one]

theorem unword_word : ∀ (w n : ℕ), n < 2 ^ w → unword (PPword w n) = n
  | 0, n, h => by simp at h; subst h; rfl
  | w + 1, n, h => by
    rw [word_succ, unword_cons, unword_word w (n / 2) (by rw [Nat.pow_succ] at h; omega)]
    have := Nat.div_add_mod n 2
    rcases Nat.mod_two_eq_zero_or_one n with e | e <;> simp [Nat.testBit_zero, e] <;> omega

/-- A challenge is its word's bits at its own width. -/
theorem word_unword : ∀ m : Message, PPword m.length (unword m) = m
  | [] => rfl
  | b :: bs => by
    rw [List.length_cons, word_succ, unword_cons]
    have h0 : (2 * unword bs + b.toNat).testBit 0 = b := by
      cases b <;> simp [Nat.testBit_zero, Nat.mul_mod_right, Nat.add_mod]
    have h1 : (2 * unword bs + b.toNat) / 2 = unword bs := by cases b <;> (simp; try omega)
    rw [h0, h1, word_unword bs]

theorem word_length (w n : ℕ) : (PPword w n).length = w := by simp [_root_.Constructions.PearlPlus.word]

private theorem decN_enc (w : ℕ) (pos : 0 < w) : ∀ (ws : List ℕ) (fuel : ℕ), (∀ x ∈ ws, x < 2 ^ w) →
    (enc w ws).length ≤ fuel → decN w fuel (enc w ws) = ws
  | [], fuel, _, _ => by cases fuel <;> rfl
  | x :: xs, fuel, fit, len => by
    obtain ⟨w', rfl⟩ : ∃ w', w = w' + 1 := ⟨w - 1, by omega⟩
    have e : enc (w' + 1) (x :: xs) = x.testBit 0 :: (PPword w' (x / 2) ++ enc (w' + 1) xs) := by
      simp [enc, List.flatMap_cons, word_succ]
    have hl : (enc (w' + 1) (x :: xs)).length = w' + 1 + (enc (w' + 1) xs).length := by
      simp [enc, List.flatMap_cons, word_length]
    obtain ⟨f, rfl⟩ : ∃ f, fuel = f + 1 := ⟨fuel - 1, by omega⟩
    rw [e, decN, ← e]
    swap
    · intro h
      have := congrArg List.length h
      simp only [List.length_cons, List.length_append, List.length_nil] at this
      omega
    have ht : (enc (w' + 1) (x :: xs)).take (w' + 1) = PPword (w' + 1) x := by
      simp [enc, List.flatMap_cons, List.take_left' (word_length _ _)]
    have hd : (enc (w' + 1) (x :: xs)).drop (w' + 1) = enc (w' + 1) xs := by
      simp [enc, List.flatMap_cons, List.drop_left' (word_length _ _)]
    rw [ht, hd, unword_word _ _ (fit x List.mem_cons_self),
      decN_enc (w' + 1) pos xs f (fun y m => fit y (List.mem_cons_of_mem _ m)) (by omega)]

/-- **Words that fit their width are read back.** -/
theorem dec_enc {w : ℕ} (pos : 0 < w) {ws : List ℕ} (fit : ∀ x ∈ ws, x < 2 ^ w) : dec w (enc w ws) = ws :=
  decN_enc w pos ws _ fit (Nat.le_refl _)

/-! ## The deployed scheme on the library's challenges -/

/-- A challenge's word as the bytes of its bits at width `n` (`bytes?`, the deployed boundary's reading). -/
def wireBytes (n x : ℕ) : ByteArray := (bytes? (PPword n x)).getD .empty

theorem wireBytes_unword {m : Message} {b : ByteArray} (h : bytes? m = some b) : wireBytes m.length (unword m) = b := by
  simp [wireBytes, word_unword, h]

/-- A scheme with another salt and another sample. -/
def reseed (S : _root_.Constructions.PearlPlus.Scheme) (salt' : ℕ → List ℕ → ℕ)
    (sample' : ℕ → List ℕ → ℕ → List ℕ) : _root_.Constructions.PearlPlus.Scheme :=
  { S with salt := salt', sample := sample' }

/-- **The deployed scheme on the library's wire**: `deployed width t`, its salt and its sample reading each challenge's
word as the deployed boundary reads the challenge, its bits at their width as bytes. -/
noncomputable def wired (width t saltBits sampleBits : ℕ) : _root_.Constructions.PearlPlus.Scheme :=
  reseed (deployed width t) (fun coin roots => (deployed width t).salt (code (wireBytes saltBits coin)) roots)
    (fun source => (deployed width t).sample (code (wireBytes sampleBits source)))

/-- A reseeded scheme checks as the scheme at the coin and source it reads. -/
theorem checks_reseed (S : _root_.Constructions.PearlPlus.Scheme) (salt' : ℕ → List ℕ → ℕ)
    (sample' : ℕ → List ℕ → ℕ → List ℕ) {coin coin' source source' : ℕ}
    (hs : ∀ roots, salt' coin roots = S.salt coin' roots) (hm : ∀ ws W, sample' source ws W = S.sample source' ws W)
    (roots ticket openings : List ℕ) :
    checks (reseed S salt' sample') roots coin ticket source openings = checks S roots coin' ticket source' openings := by
  have t0 : ∀ d r is os, _root_.Constructions.PearlPlus.opensAll (reseed S salt' sample') d r is os =
      _root_.Constructions.PearlPlus.opensAll S d r is os := by
    intro d r is
    induction is with
    | nil => intro os; cases os <;> rfl
    | cons i is ih =>
      intro os
      cases os with
      | nil => rfl
      | cons o os =>
        obtain ⟨v, π⟩ := o
        simp only [_root_.Constructions.PearlPlus.opensAll, ih]
        rfl
  have t1 : ∀ roots salt T u ws, _root_.Constructions.PearlPlus.tileCheck (reseed S salt' sample') roots salt T u ws =
      _root_.Constructions.PearlPlus.tileCheck S roots salt T u ws := by
    intro roots salt T u ws
    simp only [_root_.Constructions.PearlPlus.tileCheck, _root_.Constructions.PearlPlus.tiles, t0]
    rfl
  have t2 : ∀ T, _root_.Constructions.PearlPlus.total (reseed S salt' sample') T =
      _root_.Constructions.PearlPlus.total S T := fun _ => rfl
  have t4 : ∀ T, _root_.Constructions.PearlPlus.picks (reseed S salt' sample') T source =
      _root_.Constructions.PearlPlus.picks S T source' := fun T => by
    show (sample' source T.words (_root_.Constructions.PearlPlus.total S T)).map
      (_root_.Constructions.PearlPlus.owner (_root_.Constructions.PearlPlus.weights S T)) = _
    rw [hm]; rfl
  have t5 : (reseed S salt' sample').salt coin roots = S.salt coin' roots := hs roots
  simp only [checks, t1, t2, t4, t5]

theorem checks_wired (width t saltBits sampleBits : ℕ) (roots : List ℕ) (coin : ℕ) (ticket : List ℕ) (source : ℕ)
    (openings : List ℕ) :
    checks (wired width t saltBits sampleBits) roots coin ticket source openings =
      checks (deployed width t) roots (code (wireBytes saltBits coin)) ticket (code (wireBytes sampleBits source))
        openings := by
  unfold wired
  exact checks_reseed (deployed width t)
    (fun coin roots => (deployed width t).salt (code (wireBytes saltBits coin)) roots)
    (fun source => (deployed width t).sample (code (wireBytes sampleBits source))) (coin := coin) (source := source)
    (coin' := code (wireBytes saltBits coin))
    (source' := code (wireBytes sampleBits source)) (fun _ => rfl) (fun _ _ => rfl) roots ticket openings

/-! ## The deployed graph against any prover -/

/-- **The deployed graph**: Core's `Rounds.pouw`, the challenges `saltBits` and `sampleBits` wide, its test the deployed
check on the deployed boundary (`pearl Boundary.bytes`). The prover's two messages are any strategy's. -/
def deployedGraph (P : Params) (select : Message → Option Declaration) (saltBits sampleBits : ℕ) : Graph Ask 1 :=
  pearl Boundary.bytes P select "prover" "verifier" (Ask.work "prover") (Ask.salt "verifier", saltBits)
    (Ask.sample "verifier", sampleBits) (fun _ _ => none) (fun _ _ _ => none)

/-- The verdict of a strategy's run of the deployed graph on a declaration under the two challenges. -/
def deployedVerdict (P : Params) (select : Message → Option Declaration) (saltBits sampleBits : ℕ) (τ : Rounds.Execution.Strategy)
    (d c1 c2 : Message) : Option Message :=
  ((τ.play "prover" (coins c1 c2) (deployedGraph P select saltBits sampleBits) (fun _ => some d)).run []).1 ()

/-- **The run of the deployed graph against any prover**, in closed form: delivered the first challenge, the prover
replies with the ticket; delivered both, with the openings; the verdict is the deployed test of the five messages. -/
theorem deployedVerdict_eq (P : Params) (select : Message → Option Declaration) (saltBits sampleBits : ℕ)
    (τ : Rounds.Execution.Strategy) (d c1 c2 : Message) :
    deployedVerdict P select saltBits sampleBits τ d c1 c2 =
      if c1.length = saltBits then (τ [[c1]]).bind fun ticket =>
        if c2.length = sampleBits then (τ [[c1], [c1, c2]]).bind fun openings =>
          some [Rounds.onStatement select (Boundary.bytes.accepts P) [d, c1, ticket, c2, openings]] else none
      else none := by
  simp only [deployedVerdict, deployedGraph, pearl, Rounds.pouw, Rounds.Execution.Strategy.play, interactFlow, Verity.Dataflow.step,
    Verity.Dataflow.foldM, Verity.Dataflow.rewire]
  simp +decide [List.ofFn_succ, Rounds.Execution.Strategy.record, StateT.run, bind, StateT.bind, pure, StateT.pure,
    Action.challenge, Action.reply, Action.reply₂, Action.test, Action.ofFn, Action.respond,
    PrivateInput.respond, coins, delivered, nextTurn, Vector.get]
  by_cases h1 : c1.length = saltBits
  · simp only [h1, ite_true, Option.bind_some]
    cases e1 : τ [[c1]] with
    | none => simp
    | some ticket =>
      by_cases h2 : c2.length = sampleBits
      · simp only [h2, ite_true, Option.bind_some]
        cases e2 : τ [[c1], [c1, c2]] with
        | none => simp [e2]
        | some openings => simp [e2]
      · simp [h2]
  · simp [h1]

end Verity.Constructions.Pouw.Refines
