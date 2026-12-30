module

public import Proofs.Core.Game.Runs
public import Proofs.Core.Game.Tape
public import Proofs.Core.Game.TwoRun
public import Proofs.Flock.Claims.Bridge.Coins
public import Proofs.Flock.Claims.KS.Fork

/-!
# A game's coins as one type, the same for every strategy

A `Game` draws its coins inside the tree, after the messages before them, so a strategy's tape (`CoinTape`) is
a type that depends on the strategy. An experiment that hands one party the coins of another's run (an
extractor that reruns a prover on coins it chooses) needs coins fixed before the strategy.

* `Coins g`: a value at every coin, and the coins after every value and after every message.
* `play g s c`: the output of the strategy `s` on the coins `c`, an output `g` reaches (`reaches_play`).
* `embed g s`: a tape of `s` as coins, on which the play is the tape's run (`play_embed`). `Coins g` is
  infinite where a message type is, so a probability over a strategy's coins is one over its uniform tapes,
  read through `embed`.
* `prPlay g s ev`: the probability of an event of the coins over one play of `s`, which for an event of the
  output is the game's (`prPlay_out`). `prRuns g s K ev`: the same over a fresh play and `K` more, all
  independent, which is `K` runs' expectation of the fresh play's (`prRuns_out`).
-/

@[expose] public section

set_option autoImplicit false

namespace Verity.Game

open Claims

variable {α : Type}

/-- **The coins of every play of `g`**: at each coin a value and the coins after every value, and at each
message the coins after every message. -/
def Coins : Game α → Type
  | .ret _ => Unit
  | .send M k => (m : M) → Coins (k m)
  | @Game.coin _ C _ _ k => C × ((c : C) → Coins (k c))

/-- **The output of a strategy on coins.** -/
def play : (g : Game α) → Strategy g → Coins g → α
  | .ret a, _, _ => a
  | .send _ k, s, c => play (k s.1) s.2 (c s.1)
  | @Game.coin _ C _ _ k, s, c =>
    let c' : C × ((x : C) → Coins (k x)) := c
    play (k c'.1) (s c'.1) (c'.2 c'.1)

instance Coins.instNonempty : (g : Game α) → Nonempty (Coins g)
  | .ret _ => inferInstanceAs (Nonempty Unit)
  | .send _ k => ⟨fun m => (Coins.instNonempty (k m)).some⟩
  | @Game.coin _ C _ _ k => ⟨((Classical.arbitrary C, fun c => (Coins.instNonempty (k c)).some) :
      C × ((c : C) → Coins (k c)))⟩

/-- The play on any coins is a run of the game. -/
theorem reaches_play : ∀ (g : Game α) (s : Strategy g) (c : Coins g), Reaches g (play g s c)
  | .ret _, _, _ => rfl
  | .send _ k, s, c => ⟨s.1, reaches_play (k s.1) s.2 (c s.1)⟩
  | @Game.coin _ C _ _ k, s, c =>
    let c' : C × ((x : C) → Coins (k x)) := c
    ⟨c'.1, reaches_play (k c'.1) (s c'.1) (c'.2 c'.1)⟩

open Classical in
/-- **A tape as coins**: the tape's values on the strategy's messages, any coins off them. -/
noncomputable def embed : (g : Game α) → (s : Strategy g) → CoinTape g s → Coins g
  | .ret _, _, _ => ()
  | .send _ k, s, t => fun m =>
      if h : m = s.1 then cast (congrArg (fun x => Coins (k x)) h.symm) (embed (k s.1) s.2 t)
      else Classical.arbitrary _
  | @Game.coin _ C _ _ k, s, t =>
    let t' : C × ((x : C) → CoinTape (k x) (s x)) := t
    (t'.1, fun c => embed (k c) (s c) (t'.2 c))

theorem play_embed : ∀ (g : Game α) (s : Strategy g) (t : CoinTape g s),
    play g s (embed g s t) = CoinTape.run g s t
  | .ret _, _, _ => rfl
  | .send _ k, s, t => by
      simp only [play, embed, ↓reduceDIte, cast_eq]
      exact play_embed (k s.1) s.2 t
  | @Game.coin _ C _ _ k, s, t => play_embed (k t.1) (s t.1) (t.2 t.1)

/-! ## Probability over a strategy's coins -/

/-- **The probability of an event of the coins over one play of `s`.** -/
noncomputable def prPlay (g : Game α) (s : Strategy g) (ev : Coins g → Prop) : ℝ :=
  Pr fun t : CoinTape g s => ev (embed g s t)

/-- **The probability of an event of a fresh play's coins and `K` more plays' coins**, all of `s` and
independent. -/
noncomputable def prRuns (g : Game α) (s : Strategy g) (K : ℕ) (ev : Coins g × (Fin K → Coins g) → Prop) :
    ℝ :=
  Pr fun r : CoinTape g s × (Fin K → CoinTape g s) => ev (embed g s r.1, fun i => embed g s (r.2 i))

theorem prPlay_mono {g : Game α} {s : Strategy g} {ev ev' : Coins g → Prop} (h : ∀ c, ev c → ev' c) :
    prPlay g s ev ≤ prPlay g s ev' :=
  Pr_mono fun _ => h _

theorem prRuns_mono {g : Game α} {s : Strategy g} {K : ℕ} {ev ev' : Coins g × (Fin K → Coins g) → Prop}
    (h : ∀ r, ev r → ev' r) : prRuns g s K ev ≤ prRuns g s K ev' :=
  Pr_mono fun _ => h _

/-- **An event of one play's output has the game's probability.** -/
theorem prPlay_out (g : Game α) (s : Strategy g) (p : α → Prop) :
    prPlay g s (fun c => p (play g s c)) = expect (ind p) g s := by
  simp only [prPlay, play_embed]
  exact pr_tape p g s

/-- **`K` independent runs are `K` independent uniform tapes**, read in order. -/
theorem expectN_tape (g : Game α) (s : Strategy g) : ∀ (K : ℕ) (F : List α → ℝ),
    expectN g s K F = Ex fun ts : Fin K → CoinTape g s => F (List.ofFn fun i => CoinTape.run g s (ts i))
  | 0, F => by simp [expectN, Ex]
  | K + 1, F => by
      simp only [List.ofFn_succ]
      rw [Ex_cons K fun t ts => F (CoinTape.run g s t :: List.ofFn fun i => CoinTape.run g s (ts i)), expectN,
        ← expect_tape]
      simp only [expectN_tape g s K]
      rfl

/-- Runs of a game that opens with a message are runs of the game after the strategy's message. -/
theorem expectN_send {M : Type} (k : M → Game α) (s : Strategy (.send M k)) : ∀ (K : ℕ) (F : List α → ℝ),
    expectN (.send M k) s K F = expectN (k s.1) s.2 K F
  | 0, _ => rfl
  | K + 1, F => by
      simp only [expectN, expectN_send k s K]
      rfl

open Classical in
/-- **An event of a fresh play's output and `K` more plays' outputs** has the probability `K` runs give the
fresh play's. -/
theorem prRuns_out (g : Game α) (s : Strategy g) (K : ℕ) (p : List α → α → Prop) :
    prRuns g s K (fun r => p (List.ofFn fun i => play g s (r.2 i)) (play g s r.1)) =
      expectN g s K fun bs => expect (ind (p bs)) g s := by
  simp only [prRuns, play_embed, expectN_tape, ← pr_tape]
  calc Pr (fun r : CoinTape g s × (Fin K → CoinTape g s) =>
        p (List.ofFn fun i => CoinTape.run g s (r.2 i)) (CoinTape.run g s r.1))
      = Ex fun t => Ex fun ts : Fin K → CoinTape g s =>
          if p (List.ofFn fun i => CoinTape.run g s (ts i)) (CoinTape.run g s t) then (1 : ℝ) else 0 := by
        simp only [Ex_ind, Ex_Pr]
    _ = _ := by rw [Bridge.Ex_comm]; simp only [Ex_ind]

end Verity.Game
