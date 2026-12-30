module

public import Proofs.Constructions.Flock.Direct.RepetitionRun
public import Proofs.Constructions.Flock.Out64
public import Proofs.Flock.Claims.Complete.Replay.LigeritoMerkle
public import constructions.Flock.Prover.Sized
public import constructions.Flock.Verifier.Settle

/-!
# What the direct proof reads of the deployed session, for both verifiers

`settle_of_opening`: where the verifier's opening returns, its final check accepts at the state the opening reached.
`stateS`: a pure session that returned (`PS`) returned the same over `StateT`, the direct proof's channel (`asksT`),
with its walks shared by both provers. `opens_fitted`: every level above 0 opens under fitted salts.
-/

@[expose] public section

set_option autoImplicit false

namespace FlockArgument.Direct

open Flock Transcript
open FlockComplete
open Verity.Local (steps)
open FlockSoundness.Refine (bind_run)
open Verity.Flock.Argument
open Verity.Flock.Argument.Prover (Channel)
open Verity.Flock.Argument.Verifier (Variant sumcheckClaims ligeritoOf settle settleCheck levelZero demand Lanes lvl
  remaining)

section Common

theorem run_bind_ok {α β : Type} {x : TM α} {f : α → TM β} {u : Transcript} {r : β × Transcript}
    (h : (x >>= f) u = .ok r) : ∃ a u', x u = .ok (a, u') ∧ f a u' = .ok r := by
  cases e : x u with
  | error _ => rw [run_bind_error e] at h; cases h
  | ok p => exact ⟨p.1, p.2, rfl, by rwa [bind_run e] at h⟩

/-- **Where the verifier's opening returns, its final check accepts** at the state its run up to the check reached: the
check is pure. -/
theorem settle_of_opening {hide : Option Zk.Level0} {ms : MerkleScheme} {sch : _root_.Flock.Schedule} {T : F128}
    {cap : Array ByteArray} {P : LigeritoProof} {basisAt : Array F256 → Nat → Array F256} {t u : Transcript}
    {x : (Lanes × Array (Array F256)) × LState} {r : Zk.L0Rec × Transcript}
    (hto : openingTo hide ms sch T cap P t = .ok (x, u)) (h : Verifier.opening hide ms sch T cap P basisAt t = .ok r) :
    ∃ rec, (settle sch T P basisAt x.1.1 x.1.2).run x.2 = pure (rec, x.2) := by
  have e : Verifier.opening hide ms sch T cap P basisAt = openingTo hide ms sch T cap P >>= fun x =>
      (settle sch T P basisAt x.1.1 x.1.2).run x.2 >>= fun r => pure r.1 := by
    unfold Verifier.opening openingTo
    rw [body_eq]
    simp only [StateT.run_bind, map_eq_pure_bind, bind_assoc]
  rw [e, bind_run hto] at h
  obtain ⟨a, u', h, -⟩ := run_bind_ok h
  rw [Verifier.settle_eq] at h ⊢
  refine ⟨levelZero T P x.1.1 x.2, ?_⟩
  simp only [StateT.run_bind, StateT.run_get, pure_bind] at h ⊢
  cases hc : settleCheck sch P basisAt x.1.1.1 x.1.2 x.2 with
  | error _ => rw [hc] at h; cases h
  | ok _ => rfl

/-- **A pure session that returned, returned the same over `StateT`**, whose failure keeps no state. -/
def stateS : With.Sim PS (StateT (Array Hash.Msg) V) where
  R x y := ∀ l a l', x.go l = (.ok a, l') → y.run l = .ok (a, l')
  pure a l b l' h := by cases h; rfl
  bind {α β x y f g} hxy hfg l b l' h := by
    rw [FlockComplete.go_bind] at h
    rcases e : x.go l with ⟨_ | a, l₁⟩
    · rw [e] at h; cases h
    · rw [e] at h
      rw [StateT.run_bind, hxy l a l₁ e]
      exact hfg a l₁ b l' h
  throw e l b l' h := by cases h
  lift v l b l' h := by
    cases v with
    | error _ => cases h
    | ok a => cases h; rfl

/-- The pure session's sends (`asksS`) over `StateT`. -/
def asksT (resp : ℕ → Hash.Msg) : Channel (Array Hash.Msg) where
  link rootB publics := do
    let l ← get
    set (l.push (FlockDeploy.linkBody rootB.toList publics.toList))
    pure (coinOf (resp l.size))
  round c := do
    let l ← get
    set (l.push (Claims.toMsg c))
    pure (coinOf (resp l.size))

variable (resp : ℕ → Hash.Msg)

theorem stateS_round (c : ByteArray) : stateS.R ((asksS resp).round c) ((asksT resp).round c) := by
  intro l a l' h
  cases h
  rfl

theorem stateS_hashes (h : ByteArray → ByteArray) : stateS.Hashes (Hashes.ofSha512 h) (Hashes.ofSha512 h) where
  sha512 _ := stateS.pure _
  sha256 _ := stateS.pure _
  blake3 _ := stateS.pure _
  blake3Keyed _ _ := stateS.pure _

open With

theorem squeezeP_state (kind : UInt8) (n : ℕ) :
    (stateS.st Transcript).R (squeezeP (asksS resp) kind n) (squeezeP (asksT resp) kind n) := by
  intro t
  unfold squeezeP
  sim_walk [stateS_round resp]

theorem sampleP_state : (stateS.st Transcript).R (sampleP (asksS resp)) (sampleP (asksT resp)) := by
  unfold sampleP
  sim_walk [squeezeP_state resp]

theorem sampleKP_state : (stateS.st Transcript).R (sampleKP (asksS resp)) (sampleKP (asksT resp)) := by
  unfold sampleKP
  sim_walk [squeezeP_state resp]

theorem ringSwitchP_state (tr : Trace) (claims : Array Claim) :
    (stateS.st Transcript).R (ringSwitchP (asksS resp) tr claims) (ringSwitchP (asksT resp) tr claims) := by
  unfold ringSwitchP sampleVecP
  sim_walk [squeezeP_state resp]

theorem commitP_state (h : ByteArray → ByteArray) (ms : MerkleScheme) (lv : Level) (g : Array F128)
    (salt : ℕ → ByteArray) :
    stateS.R (commitP (Hashes.ofSha512 h) ms lv g salt) (commitP (Hashes.ofSha512 h) ms lv g salt) := by
  have ho := opsWith_sim stateS (stateS_hashes h) ms
  unfold commitP
  sim_walk [ho.leaf, ho.node]

theorem liftT_state {α : Type} {x : TMW PS α} {y : TMW (StateT (Array Hash.Msg) V) α}
    (h : (stateS.st Transcript).R x y) : ((stateS.st Transcript).st LigState).R (liftT x) (liftT y) :=
  Sim.lift_st _ h

theorem sendMsg_state (m : F256 × F256) :
    ((stateS.st Transcript).st LigState).R (sendMsg m : LP PS Unit) (sendMsg m) := by
  unfold sendMsg
  sim_walk [liftT_state]

theorem powP_state (nonce : ℕ → ℕ → UInt64) (kind : ℕ) :
    ((stateS.st Transcript).st LigState).R (powP nonce kind : LP PS Unit) (powP nonce kind) := by
  unfold powP
  sim_walk [liftT_state]

theorem challengeP_state (split : Bool) :
    ((stateS.st Transcript).st LigState).R (challengeP (asksS resp) split) (challengeP (asksT resp) split) := by
  unfold challengeP
  sim_walk [liftT_state, sampleKP_state resp, sendMsg_state]

theorem oodIntroP_state (nonce : ℕ → ℕ → UInt64) (g : Array F128) (dim : ℕ) :
    ((stateS.st Transcript).st LigState).R (oodIntroP (asksS resp) nonce g dim) (oodIntroP (asksT resp) nonce g dim) := by
  unfold oodIntroP sampleVecP
  sim_walk [liftT_state, squeezeP_state resp, sampleP_state resp, sendMsg_state, powP_state]

theorem queryP_state (nonce : ℕ → ℕ → UInt64) (ms : MerkleScheme) (lv : Level) (cm : Commit) :
    ((stateS.st Transcript).st LigState).R (queryP (asksS resp) nonce ms lv cm) (queryP (asksT resp) nonce ms lv cm) := by
  unfold queryP sampleVecP
  sim_walk [liftT_state, squeezeP_state resp, powP_state]

/-- The variables left before each level's lanes, where the levels fold no more than the word has. -/
theorem remaining_eq {sch : _root_.Flock.Schedule} (h : sch.k0 + 3 * (sch.levels.size - 1) ≤ sch.n) :
    ∀ i < sch.levels.size - 1, Verifier.remaining sch i = sch.n - sch.k0 - 3 * i + 1
  | 0, _ => rfl
  | i + 1, hi => by rw [Verifier.remaining, remaining_eq h i (by omega)]; omega

/-- No outer coordinate of the zerocheck is one where none of its coins is. -/
theorem outer_coins_ne_one {n : ℕ} {f : ℕ → F128} (h : ∀ k < n, f k ≠ 1) (k : ℕ) : (pinned ++ (Array.range n).map f)[k]! ≠ 1 :=
  FlockSoundness.Discharge.Composed.Zerocheck.pinned_append_ne_one _ (fun k hk => by
    rw [Array.size_map, Array.size_range] at hk
    rw [FlockSoundness.Discharge.Composed.Zerocheck.get_map_range _ hk]
    exact h k hk) k

/-- **A level's openings open under fitted salts**, at a scheme's sizes, where its cap and positions fit its codeword. -/
theorem levelOpens_committed {ms : MerkleScheme} (sized : Prover.Sized ms) {lv : Level} (fits : lv.cap ≤ lv.d)
    (inside : ∀ coins, ∀ q ∈ positions lv coins, q < 2 ^ lv.d) {rows : Array (Array F128)} {lanes : ℕ}
    (wide : ∀ q < 2 ^ lv.d, rows[q]!.size = lanes) (salt : ℕ → ByteArray) :
    let cm := Prover.committed ms lv.cap lv.d rows ((Array.range (2 ^ lv.d)).map fun q => fitBytes ms.saltBytes (salt q))
    LevelOpens ms cm.cap cm lv lanes := by
  intro cm coins
  refine Prover.check_accepts sized fits _ _ _ (Verifier.positions_size _ coins) (fun j hj => ?_) wide fun q hq => ?_
  · have hj' : j < (positions lv coins).size := by rw [Verifier.positions_size]; exact hj
    rw [getElem!_pos _ j hj']
    exact inside coins _ (Array.getElem_mem hj')
  · rw [getElem!_pos _ q (by simpa using hq)]
    simp only [Array.getElem_map, Array.getElem_range]
    exact Replay.Lg.fitBytes_size' _ _

/-- **Every level above 0 opens under fitted salts**, at a scheme's sizes, where each level's cap and positions fit its
codeword. A level past the schedule's has no query. -/
theorem opens_fitted (ms : MerkleScheme) (sch : _root_.Flock.Schedule) (sized : Prover.Sized ms)
    (fits : ∀ b < sch.levels.size, (lvl sch b).cap ≤ (lvl sch b).d)
    (inside : ∀ b < sch.levels.size, ∀ coins, ∀ q ∈ positions (lvl sch b) coins, q < 2 ^ (lvl sch b).d)
    (salt : ℕ → ℕ → ByteArray) : Opens ms sch (Prover.fitted ms sch salt) := by
  intro b _ g
  show LevelOpens ms (Prover.commitTo ms (lvl sch b) (Prover.fitted ms sch salt)[b]! g).cap _ _ _
  by_cases hb : b < sch.levels.size
  · have e : (Prover.fitted ms sch salt)[b]! =
        (Array.range (2 ^ (lvl sch b).d)).map fun q => fitBytes ms.saltBytes (salt b q) := by
      rw [getElem!_pos _ b (by simpa [Prover.fitted] using hb)]
      simp [Prover.fitted]
    rw [e]
    exact levelOpens_committed sized (fits b hb) (inside b hb) (Prover.codeword_wide (lvl sch b) g) (salt b)
  · have e : lvl sch b = default := by
      unfold lvl
      simp [Array.getD, hb]
    rw [e]
    intro coins
    have hp : positions (default : Level) coins = #[] := by
      apply Array.eq_empty_of_size_eq_zero
      rw [Verifier.positions_size]
      rfl
    rw [hp]
    set cap := (Prover.commitTo ms default (Prover.fitted ms sch salt)[b]! g).cap with hcap
    have hs : cap.size = 1 := by
      show (Prover.leafLayer ms 1 _ _).size = 1
      simp [Prover.leafLayer]
    have hw : cap.any (·.size != ms.digestLen) = false := Prover.none_wrong _ _ fun i hi =>
      Prover.layerAt_width sized 0 _ _ 0 (by rw [hs] at hi; simpa using hi)
    show merkleCheck ms cap 0 0 #[] #[] #[] #[] 1 = .ok ()
    unfold merkleCheck
    rw [hw]
    simp [hs, saltCount]
    rfl

/-- Rounds agree with themselves. -/
theorem agrees_self {R : Array Round} : Replay.Agrees R R 0 := fun j hj _ =>
  ⟨R[j], by simp [hj], rfl, rfl, rfl⟩

end Common

end FlockArgument.Direct
