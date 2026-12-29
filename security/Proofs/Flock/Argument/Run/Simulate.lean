import Proofs.Flock.Argument.Run.Follow
import Proofs.Flock.Argument.Run.TableCoins
import Proofs.Flock.Argument.Run.Sound

/-!
# The code's runs are plays of the table game

`Reps` is a table game of two repetitions on the run's rounds, and `Reps.play` the play any prover gives it, following
the prover round by round on the live coins. `Reps.simulates`: this is a `Simulates`. `simulates` is its value at
Flock's table; the masked table is the other instance.
-/

universe u

namespace FlockArgument

open Verity Verity.Game Verity.Flock.Argument FlockSoundness FlockSoundness.Refine
open FlockSoundness.Game (Msg Step PlaysT AllInh)
open Rounds (Message)

local notation "𝔽" => FlockLevel3.GF128

section Script

variable (dg : ByteArray → ByteArray) {mPts : ℕ} (w : Wire mPts) (prover : Rounds.Reply Ask)
  (dec : ℕ → ByteArray → List Msg) (N : ℕ)

/-- The messages before the next coin: the prover's next reply, decoded, while the repetition has rounds left. -/
def roundSeg (st : RoundState) : List Msg :=
  if st.j < N then dec st.j (bytesOf (replyTo prover st.p st.earlier)) else []

/-- One repetition's script: after a round's coins, the next state, the prover's next reply decoded, and the coins read
through the wire. -/
def roundScript : Script RoundState where
  after st n bits := (roundNext prover st n bits, roundSeg prover dec N (roundNext prover st n bits),
    coinMsg true (roundOf dg (bytesOf (replyTo prover st.p st.earlier)) n (w.coins n bits)))

theorem roundScript_final : ∀ (L : List ℕ) (st : RoundState) (b : CoinBits L),
    (roundScript dg w prover dec N).final L st b = repEnd prover L st b
  | [], _, _ => rfl
  | n :: L, st, b => roundScript_final L (roundNext prover st n b.1) b.2

/-- The tape's coin is the game's coin wherever the game reads it the standard way through the wire. -/
theorem roundScript_coin (st : RoundState) (n : ℕ) (bits : Fin (128 * n) → Bool) (C : Type)
    (e : (Fin (128 * n) → Bool) ≃ C) (h : Coding.Std w.coins n C e) (y : C)
    (hy : ((roundScript dg w prover dec N).after st n bits).2.2 = ⟨C, y⟩) : y = e bits := by
  have hy' : coinMsg true (roundOf dg (bytesOf (replyTo prover st.p st.earlier)) n (w.coins n bits)) = ⟨C, y⟩ := hy
  rcases h with ⟨hn, hC, rfl⟩ | ⟨hC, rfl⟩
  · subst hn hC
    rw [coinMsg_one] at hy'
    obtain rfl := eq_of_heq (Sigma.mk.inj hy').2
    rfl
  · subst hC
    by_cases h1 : n = 1
    · subst h1
      rw [coinMsg_one] at hy'
      obtain ⟨hF, hheq⟩ := Sigma.mk.inj hy'
      show y = (Coding.at w.coins 1) bits
      unfold Coding.at
      rw [dite_eq_left ⟨rfl, hF⟩]
      exact eq_of_heq (hheq.symm.trans (cast_heq hF _).symm)
    · rw [coinMsg_vec dg _ n _ true (by simp [h1])] at hy'
      obtain rfl := eq_of_heq (Sigma.mk.inj hy').2
      show _ = (Coding.at w.coins n) bits
      unfold Coding.at
      rw [dite_eq_right fun h => h1 h.1]

/-- Each tape coin is read the standard way through the wire: a coin of one element as that element, any other as its
vector. -/
theorem roundScript_std (st : RoundState) (n : ℕ) (bits : Fin (128 * n) → Bool) :
    ∃ (C : Type) (e : (Fin (128 * n) → Bool) ≃ C), Coding.Std w.coins n C e ∧
      ∃ y : C, ((roundScript dg w prover dec N).after st n bits).2.2 = ⟨C, y⟩ := by
  by_cases h1 : n = 1
  · subst h1
    exact ⟨𝔽, Coding.one w.coins, Coding.std_one w.coins, _, coinMsg_one dg _ _⟩
  · exact ⟨Fin n → 𝔽, Coding.at w.coins n, Coding.std_at w.coins n, _, coinMsg_vec dg _ n _ true (by simp [h1])⟩

/-- The script's tape is the deployed tape of the rounds the prover plays, for a repetition with as many rounds left as
`L` has coins. -/
theorem roundScript_tape : ∀ (L : List ℕ) (st : RoundState) (b : CoinBits L), st.j + L.length = N →
    (roundScript dg w prover dec N).tape L st (roundSeg prover dec N st) b =
      tapeFrom dec (fun _ => true) st.j (repRds dg w prover L st b)
  | [], st, b, h => by
    have : ¬ st.j < N := by simp at h; omega
    simp [Script.tape, roundSeg, repRds, tapeFrom, this]
  | n :: L, st, b, h => by
    have hj : st.j < N := by simp at h; omega
    have ih := roundScript_tape L (roundNext prover st n b.1) b.2 (by simp [roundNext] at h ⊢; omega)
    show (roundSeg prover dec N st).map Sum.inl ++
      Sum.inr (coinMsg true (roundOf dg (bytesOf (replyTo prover st.p st.earlier)) n (w.coins n b.1))) ::
        (roundScript dg w prover dec N).tape L (roundNext prover st n b.1)
          (roundSeg prover dec N (roundNext prover st n b.1)) b.2 = _
    rw [ih]
    simp [roundSeg, hj, repRds, tapeFrom, roundOf, roundNext]

end Script

section Reps

open Rounds (History)

variable {s : Setting}

/-- A table game of two repetitions on the run's rounds: the prover's cap, the link points, the two repetitions
concurrently, each drawing the plan's coins, then the openings and the output. `none` opens nothing. -/
structure Reps (s : Setting) (w : Wire s.spec.mPts) where
  P : Type
  Cp : Type
  Op : Type
  Out : Type
  rep : (Fin 2 → Fin s.spec.mPts → 𝔽) → Fin 2 → Game P
  shape : ∀ pts r, Shape (Coding.Std w.coins) s.schedule.plan (rep pts r)
  inh : ∀ pts r, AllInh (rep pts r)
  ne_ret : ∀ pts b, rep pts 1 ≠ .ret b
  out : Cp → P × P → Op → Out
  capOf : ByteArray → Cp
  opens : Array ByteArray → Op
  none : Op

/-- Core's run ended and holds a message at every position. -/
def AllArrived (s : Setting) (T : Except String History) : Prop :=
  ∃ h, T = .ok h ∧ ∀ i, i < s.schedule.turns.length → ∃ x, h[i]?.join = some x

variable (o : Verity.Flock.Argument.Ops) (dg : ByteArray → ByteArray) (w : Wire s.spec.mPts)
  (dec : ℕ → ByteArray → List Msg) (prover : Rounds.Reply Ask) (first : Message)

/-- The repetitions' script: `roundScript` with the plan's number of rounds. -/
abbrev planScript : Script RoundState := roundScript dg w prover dec s.schedule.plan.length

namespace Reps

variable {w} (G : Reps s w)

/-- The end of the table game: the openings, then the output. -/
def tEnd (cap : G.Cp) (pend : G.P × G.P) : Game G.Out := .send G.Op fun os => .ret (G.out cap pend os)

/-- The table game: the cap, the link points, the two repetitions concurrently, the openings. -/
def game : Game G.Out :=
  .send G.Cp fun cap => .coin (Fin 2 → Fin s.spec.mPts → 𝔽) fun pts =>
    (Game.interleave (G.rep pts 0) (G.rep pts 1)).bind (G.tEnd cap)

open Classical in
/-- The openings the strategy sends: those the prover's proof files hold, if everything fitted and the run whose coins
it has seen is complete; else `none`. -/
noncomputable def lastOpens (st : RoundState) (ok : Bool) : G.Op :=
  if ok = true ∧ ∃ ω' : Live s, liveList ω' = st.seen ∧ AllArrived s (runAtWith o s first prover ω') then
    G.opens (lastProofs prover s st.p st.earlier)
  else G.none

/-- The table game's play the code's prover gives, on the live coins: the cap its root reads as, the link points, each
repetition following the prover round by round, the first to its end and then the second, and the openings. -/
noncomputable def play : Play G.game (Live s) :=
  .send (G.capOf (bytesOf (replyTo prover 2 (opening prover first)))) <|
  .coin (Equiv.prodCongr w.point (planCoins s)) fun pts =>
  .seqL (G.tEnd _) (G.rep pts 0) (G.rep pts 1) (G.ne_ret pts) <|
  follow (planScript dg w dec prover) (G.rep pts 0) (G.shape pts 0) (G.inh pts 0) (firstState w prover first pts)
    (roundSeg prover dec s.schedule.plan.length (firstState w prover first pts)) true fun pend₀ st ok =>
  .cast (map_bind (fun b => (pend₀, b)) (G.tEnd _) (G.rep pts 1)).symm <|
  follow (planScript dg w dec prover) (G.rep pts 1) (G.shape pts 1) (G.inh pts 1) st.restart
    (roundSeg prover dec s.schedule.plan.length st.restart) ok fun _ st ok =>
  .send (M := G.Op) (G.lastOpens o prover first st ok) (.ret _ Unit)

/-- Where the play leaves repetition `r`, begun at the state `st`: its output, the state, and whether everything fitted. -/
noncomputable def walkAt (pts : Fin 2 → Fin s.spec.mPts → 𝔽) (r : Fin 2) (st : RoundState) (ok : Bool)
    (c : CoinBits s.schedule.plan) : G.P × RoundState × Bool :=
  walk (planScript dg w dec prover) (G.rep pts r) (G.shape pts r) (G.inh pts r) st
    (roundSeg prover dec s.schedule.plan.length st) ok c

/-- Where the play leaves the two repetitions at the live coins: their outputs, the state, and whether everything
fitted. -/
noncomputable def ends (ω : Live s) : G.P × G.P × RoundState × Bool :=
  let x := G.walkAt dg dec prover (w.point ω.1) 0 (firstState w prover first (w.point ω.1)) true (planCoins s ω.2).1
  (x.1, G.walkAt dg dec prover (w.point ω.1) 1 x.2.1.restart x.2.2 (planCoins s ω.2).2.1)

/-- The play's output at the live coins: the cap, where the play leaves each repetition, and the openings. -/
theorem play_out (ω : Live s) :
    (G.play o dg dec prover first).out ω =
      G.out (G.capOf (bytesOf (replyTo prover 2 (opening prover first))))
        ((G.ends dg dec prover first ω).1, (G.ends dg dec prover first ω).2.1)
        (G.lastOpens o prover first (G.ends dg dec prover first ω).2.2.1 (G.ends dg dec prover first ω).2.2.2) := by
  refine (Play.out_seqL _ _ _ _ _ ((planCoins s ω.2).1, (planCoins s ω.2).2)).trans ?_
  refine (out_follow _ _ _ _ _ _ _ _ _ _).trans ((Play.out_cast _ _ _).trans ?_)
  exact out_follow _ _ _ _ _ _ _ _ (planCoins s ω.2).2.1 (planCoins s ω.2).2.2

/-- Both repetitions run on the rounds of a live outcome, to `pend`. -/
def Runs (out : LiveOut s.spec.mPts) (pend : G.P × G.P) : Prop :=
  PlaysT (G.rep out.pts 0) (tapeFrom dec (fun _ => true) 0 out.rep0) pend.1 ∧
    PlaysT (G.rep out.pts 1) (tapeFrom dec (fun _ => true) 0 out.rep1) pend.2

/-- A repetition begun at its first round that runs on the prover's rounds is left where that run ends, fitting
throughout. -/
theorem walkAt_of_playsT (pts : Fin 2 → Fin s.spec.mPts → 𝔽) (r : Fin 2) (st : RoundState) (hj : st.j = 0) (ok : Bool)
    (c : CoinBits s.schedule.plan) (a : G.P)
    (h : PlaysT (G.rep pts r) (tapeFrom dec (fun _ => true) 0 (repRds dg w prover s.schedule.plan st c)) a) :
    G.walkAt dg dec prover pts r st ok c = (a, repEnd prover s.schedule.plan st c, ok) := by
  rw [← hj, ← roundScript_tape dg w prover dec s.schedule.plan.length _ st c (by omega)] at h
  rw [← roundScript_final dg w prover dec s.schedule.plan.length]
  exact playsT_walk _ (roundScript_coin dg w prover dec _) (roundScript_std dg w prover dec _) _ _ _ _ _ _ _ _ h

/-- A repetition begun at its first round that fitted ran on the prover's rounds. -/
theorem playsT_of_walkAt (pts : Fin 2 → Fin s.spec.mPts → 𝔽) (r : Fin 2) (st : RoundState) (hj : st.j = 0) (ok : Bool)
    (c : CoinBits s.schedule.plan) (h : (G.walkAt dg dec prover pts r st ok c).2.2 = true) :
    ok = true ∧ PlaysT (G.rep pts r) (tapeFrom dec (fun _ => true) 0 (repRds dg w prover s.schedule.plan st c))
      (G.walkAt dg dec prover pts r st ok c).1 := by
  have := walk_playsT _ _ _ _ _ _ _ _ h
  rwa [roundScript_tape dg w prover dec _ _ st c (by omega), hj] at this

/-- Where both repetitions run on the prover's rounds, the play ends with their outputs, fitting throughout. -/
theorem ends_of_runs {ω : Live s} {pend : G.P × G.P}
    (h : G.Runs dec (Draws.out _ _ (draws dg prover s w first) ω) pend) :
    G.ends dg dec prover first ω = (pend.1, pend.2, endState w prover first ω, true) := by
  rw [liveOut_eq] at h
  unfold ends
  rw [G.walkAt_of_playsT dg dec prover _ 0 _ rfl _ _ _ h.1]
  exact congrArg (Prod.mk _) (G.walkAt_of_playsT dg dec prover _ 1 _ rfl _ _ _ h.2)

/-- A play that fitted throughout ran both repetitions on the prover's rounds. -/
theorem runs_of_ends {ω : Live s} (h : (G.ends dg dec prover first ω).2.2.2 = true) :
    ∃ pend, G.Runs dec (Draws.out _ _ (draws dg prover s w first) ω) pend := by
  obtain ⟨ok, h1⟩ := G.playsT_of_walkAt dg dec prover _ 1 _ rfl _ _ h
  have h0 := (G.playsT_of_walkAt dg dec prover _ 0 _ rfl _ _ ok).2
  rw [G.walkAt_of_playsT dg dec prover _ 0 _ rfl _ _ _ h0] at h1
  exact ⟨(_, _), by rw [liveOut_eq]; exact ⟨h0, h1⟩⟩

open Classical in
/-- Where both repetitions run on the prover's rounds, the play's output is theirs, with the openings the proof files hold
if the run is complete. -/
theorem play_out_of_runs {ω : Live s} {pend : G.P × G.P}
    (h : G.Runs dec (Draws.out _ _ (draws dg prover s w first) ω) pend) :
    (G.play o dg dec prover first).out ω =
      G.out (G.capOf (Draws.out _ _ (draws dg prover s w first) ω).rootB) pend
        (if AllArrived s (runAtWith o s first prover ω) then
          G.opens (Draws.out _ _ (draws dg prover s w first) ω).proofs else G.none) := by
  rw [play_out, G.ends_of_runs dg dec prover first h, liveOut_eq]
  simp only [lastOpens, seen_eq, liveList_injective.eq_iff, exists_eq_left, true_and]

variable {β : Type} (rd : G.Cp → G.Out → β) (nothing : β)

/-- The run is complete, the session its messages hold is `q.1`, and both repetitions run on its rounds, to `q.2`. -/
def Ran (T : Except String History) (q : LiveOut s.spec.mPts × (G.P × G.P)) : Prop :=
  ∃ h, T = .ok h ∧ (∀ i, i < s.schedule.turns.length → ∃ x, h[i]?.join = some x) ∧
    (q.1 = sessionOut dg s w fun i => h[i]?.join) ∧ G.Runs dec q.1 q.2

open Classical in
/-- What the extractor reads of a run: `nothing` unless the run is complete and both repetitions run on its rounds; then
`rd` of the output. It is one function of the run, whoever the prover. -/
noncomputable def view (T : Except String History) : β :=
  if h : ∃ q, G.Ran dg dec T q then
    rd (G.capOf h.choose.1.rootB) (G.out (G.capOf h.choose.1.rootB) h.choose.2 (G.opens h.choose.1.proofs))
  else nothing

variable (hp : s.schedule.points = 2) (hw : s.schedule.mPts = s.spec.mPts)
  (hnone : ∀ cap cap' pend, rd cap' (G.out cap pend G.none) = nothing)

include hp hw hnone in
open Classical in
/-- What the extractor reads of the play is what it reads of the run, at every prover and all coins. -/
theorem play_read (ω : Live s) :
    rd (G.capOf (bytesOf (replyTo prover 2 (opening prover first)))) ((G.play o dg dec prover first).out ω) =
      G.view dg dec rd nothing (runAtWith o s first prover ω) := by
  have ran {h : History} (run : runAtWith o s first prover ω = .ok h) := ran_out dg w hp hw run
  have root : bytesOf (replyTo prover 2 (opening prover first)) =
      (Draws.out _ _ (draws dg prover s w first) ω).rootB := by rw [liveOut_eq]
  unfold view
  by_cases hr : ∃ pend, G.Runs dec (Draws.out _ _ (draws dg prover s w first) ω) pend
  · obtain ⟨pend, hr⟩ := hr
    rw [G.play_out_of_runs o dg dec prover first hr]
    by_cases hc : AllArrived s (runAtWith o s first prover ω)
    · obtain ⟨h, run, all⟩ := id hc
      have q : ∃ q, G.Ran dg dec (runAtWith o s first prover ω) q := ⟨(_, pend), h, run, all, ran run all, hr⟩
      rw [ite_eq_left hc, dite_eq_left q]
      obtain ⟨h', run', -, e, hr'⟩ := q.choose_spec
      obtain rfl := Except.ok.inj (run.symm.trans run')
      rw [e, ← ran run all] at hr' ⊢
      rw [root, Prod.ext (PlaysT.unique hr.1 hr'.1) (PlaysT.unique hr.2 hr'.2)]
    · rw [ite_eq_right hc, hnone, dite_eq_right]
      rintro ⟨_, h, run, all, -⟩
      exact hc ⟨h, run, all⟩
  · rw [play_out, lastOpens, ite_eq_right fun h => hr (G.runs_of_ends dg dec prover first h.1), hnone, dite_eq_right]
    rintro ⟨q, h, run, all, e, hr'⟩
    exact hr ⟨q.2, by rw [ran run all, ← e]; exact hr'⟩

variable {V : LiveOut s.spec.mPts → Prop} {acc : G.Out → Prop}
  (hV : ∀ (P : Rounds.Reply Ask) (ω : Live s), Accepted s (runAtWith o s first P ω) →
    V (Draws.out _ _ (draws dg P s w first) ω))
  (hdec : Decodes G.out V acc G.opens dec (fun _ => true) (fun _ _ => []) G.capOf G.rep)

include hp hw hV hdec in
/-- An accepted run is an accepted play, where the decoder is right on the outcomes `V` holds of and an accepted run's
outcome is one. -/
theorem play_accepted (ω : Live s) (hacc : Accepted s (runAtWith o s first prover ω)) :
    acc ((G.play o dg dec prover first).out ω) := by
  obtain ⟨h, _, run, -, all, -⟩ := acceptsWith_out dg w o hp hw hacc
  obtain ⟨pend, hp0, hp1, hok⟩ := hdec _ (hV prover ω hacc)
  rw [G.play_out_of_runs o dg dec prover first (pend := pend) ⟨by simpa [repTape, pick] using hp0,
    by simpa [repTape, pick] using hp1⟩, ite_eq_left ⟨h, run, all⟩]
  exact hok

include hp hw hnone hV hdec in
/-- Core's runs of `o`'s protocol are the plays of the table game, as far as `rd` reads them. -/
noncomputable def simulates :
    Simulates (runAtWith o s first) (Accepted s) G.game acc (fun σ out => rd σ.1 out) where
  strategy P := (G.play o dg dec P first).strategy
  draws P := (G.play o dg dec P first).draws
  view := G.view dg dec rd nothing
  read_eq P ω := G.play_read o dg dec P first rd nothing hp hw hnone ω
  accepted_of P ω hacc := G.play_accepted o dg dec P first hp hw hV hdec ω hacc

end Reps

/-- A simulation into a game is one into a game equal to it after its first message. -/
noncomputable def Simulates.sendCongr {α Ω T β M : Type} {Prover : Type u} {run : Prover → Ω → T}
    {accepts : T → Prop} {k k' : M → Game α} (h : ∀ m, k m = k' m) {accepted : α → Prop} {rd : M → α → β}
    (sim : Simulates run accepts (.send M k) accepted fun σ a => rd σ.1 a) :
    Simulates run accepts (.send M k') accepted fun σ a => rd σ.1 a := by
  obtain rfl : k = k' := funext h
  exact sim

end Reps

section Table

open FlockSoundness.Model
open _root_.Flock (PT_LOCAL)
open FlockSoundness.Discharge.Exec (capOfRoot op₀L opOfL opens₀L slotOpensL VerifiedL)

variable {s : Setting} {t : _root_.Flock.Stmt} {sch : _root_.Flock.Schedule} {m k0 : ℕ} {l₀ l₁ : Accounting.Level}
  {rest : List Accounting.Level} {ext : ℕ}

/-- The openings' message: the opened rows with their paths, and the rows' salts. -/
abbrev Ops : Type := Opens 𝔽 Dig × Salts (List UInt8)

/-- Openings that open nothing: every row is empty. -/
def noOpens : Ops := (fun _ _ _ => ([], []), fun _ _ _ => [])

theorem rep_ne_ret (sc : Scope s t sch m k0 l₀ l₁ rest ext) (pts : Fin 2 → Fin s.spec.mPts → 𝔽) (r : Fin 2)
    (b : PendL 𝔽 Dig) : sc.rep pts r ≠ .ret b := by
  intro h
  unfold Scope.rep repC zerocheck at h
  cases h

variable (dg : ByteArray → ByteArray) (w : Wire s.spec.mPts) (sc : Scope s t sch m k0 l₀ l₁ rest ext)
  (dec : ℕ → ByteArray → List Msg) (prover : Rounds.Reply Ask) (first : Message)
  (hplan : repCoins sc.table.S.m sc.table.S.kLog sc.table.sch (2 * sc.table.S.regions.length + 2) = s.schedule.plan)

/-- Each repetition draws a prefix of the plan's coins, each read the standard way through the wire. -/
noncomputable def Scope.repShape (pts : Fin 2 → Fin s.spec.mPts → 𝔽) (r : Fin 2) :
    Shape (Coding.Std w.coins) s.schedule.plan (sc.rep pts r) :=
  Shape.cast (by rw [extraClaims_length]; exact hplan)
    (shapeRepC w.coins execArith r.val sc.table.S sc.table.sch sc.table.hm
      (extraClaims sc.table.S PT_LOCAL s.spec.mPts pts))

/-- Flock's repetitions take no skip. -/
theorem Scope.repShape_noSkip (pts : Fin 2 → Fin s.spec.mPts → 𝔽) (r : Fin 2) :
    Shape.NoSkip _ (sc.repShape w hplan pts r) :=
  Shape.cast_noSkip _ _ (shapeRepC_noSkip _ _ _ _ _ _ _)

/-- The setting's table as a table game of two repetitions on the run. -/
noncomputable def Scope.reps : Reps s w where
  P := PendL 𝔽 Dig
  Cp := Cap Dig
  Op := Ops
  Out := OutCL 𝔽 Dig (List UInt8)
  rep := sc.rep
  shape := sc.repShape w hplan
  inh _ _ := allInh_repC execArith _ sc.table.S _ sc.table.hm _
  ne_ret pts := rep_ne_ret sc pts 1
  out := tableOut H512 enc512 leaf512
  capOf := capOfRoot
  opens := sc.opens
  none := noOpens

/-- The table game's play the code's prover gives, on the live coins. -/
noncomputable def tablePlay : Play (sc.table.game H512 enc512 leaf512) (Live s) :=
  (sc.reps w hplan).play Verity.Flock.Plain.ops dg dec prover first

open Classical in
/-- Openings that open nothing verify nowhere. -/
theorem op₀L_noOpens (cap cap' : Cap Dig) (pend : PendL 𝔽 Dig × PendL 𝔽 Dig) :
    op₀L H512 enc512 leaf512 sc.table.sch cap' (tableOut H512 enc512 leaf512 cap pend noOpens) = fun _ => none := by
  funext p
  unfold op₀L opOfL
  have hnil : ∀ x ∈ opens₀L sc.table.sch (tableOut H512 enc512 leaf512 cap pend noOpens), x.2.1 = [] := by
    intro x hx
    unfold opens₀L at hx
    rcases List.mem_append.1 hx with hx | hx <;>
    · unfold slotOpensL at hx
      split at hx
      · simp at hx
      · obtain ⟨pj, -, rfl⟩ := List.mem_map.1 hx
        rfl
  rw [List.filter_eq_nil_iff.2 fun x hx => by
    have := hnil x hx
    intro hd
    have h' := (of_decide_eq_true hd).2
    unfold VerifiedL at h'
    have hlen := h'.1
    rw [this] at hlen
    exact absurd hlen (Nat.two_pow_pos _).ne]
  rfl

variable (hread : RecordReads dg s w) (hleaf : Hm96 t)
  (htape : TapesDecode sc dec (fun _ => true) (fun _ _ => []))

/-- Core's runs are the plays of the setting's table game, as far as the extractor reads them. -/
noncomputable def simulates :
    Simulates (runAt s first) (Accepted s) (sc.table.game H512 enc512 leaf512) (·.accepted = true)
      (sc.table.openings H512 enc512 leaf512) :=
  (sc.reps w hplan).simulates Verity.Flock.Plain.ops dg dec first (op₀L H512 enc512 leaf512 sc.table.sch)
    (fun _ => none) sc.points sc.width (fun cap cap' pend => op₀L_noOpens sc cap cap' pend)
    (fun _ _ hacc => accepts_verified dg w sc hread hacc) (decodes sc hleaf htape)

end Table

end FlockArgument
