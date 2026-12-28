import Proofs.Flock.Argument.Spot.BaseSound
import Proofs.Flock.Argument.Masked.Play

/-!
# Core's two-stage SPOT over Flock and masked Flock

Core's `Coverage.sound` with `moves` as the base argument of every request, and Flock's soundness headlines as the
COUNT a `Session` asks for. SPOT's sampling design, partition, coverage and composition are Core's, unchanged; nothing
in them reads Flock.
-/

set_option autoImplicit false

namespace FlockArgument.Spot

section Core

open Verity Verity.Flock.Argument Verity.Security Verity.Properties
open Rounds (Message spot spotRequests)
open Rounds.Normalize (Transcript replay)

variable {A R B Wit K : Type} {n : ℕ} {Op : ℕ → Type} {D : CircuitDescription Op}
  {part : SPOT.Partition D.Gate B} {s : SPOT.SamplingDesign A R part.children}
  {firsts : List A} {seconds : List R} {harmful : (B → Bool) → Prop} {ε : ErrorRate}
  {opens : K → Bool → Prop}

/-- **Core's two-stage SPOT over a profile of Flock: a COUNT over the two challenges and the fresh coins.**
`Coverage.sound` with `moves widths turns check` as the argument of every request. Core's hypothesis on the base
argument is replaced by: every false request the two challenges can ask is a `Session` of the profile whose count
`prefixes.length * κ` is at most `δ`. Everything else is Core's statement, unchanged. -/
theorem sound_moves (o : Verity.Flock.Argument.Ops)
    (coverage : Coverage s firsts seconds harmful ε)
    (eval : ∀ {k}, Op k → Bits k → Bool) (binding : Commitment.Binding opens)
    (initial : D.Gate → K) (later : A → B → D.Gate → K)
    (reuse : ∀ a ∈ firsts, ∀ b ∈ s.stageOne a, ∀ g,
      D.boundary (part.parent b) g → later a b g = initial g)
    (resolve : Message → Option (Statement D K))
    {witness : Ask "prover" Wit} {first second : Ask "verifier" Message × ℕ} {width : ℕ}
    {commit : Wit → A → List B → Option Message}
    {design : Message → Option ((m : B → ℕ) × SPOT.SamplingDesign A R m)}
    {decode₁ : Message → Option A} {decode₂ : Message → Option R}
    {encode : Message → Message → A → B → ℕ → Option Message}
    (widths : ℕ → ℕ) (turns : List Turn) (check : List Message → Bool) (pack : Option ℕ)
    (d : Message) (fixed : design d = some ⟨part.children, s⟩)
    (raw : List (Message × Message))
    (law : raw.map (fun x => do return (← decode₁ x.1, ← decode₂ x.2)) =
      (firsts.flatMap fun a => seconds.map (Prod.mk a)).map some)
    (reply : Message → Message)
    (names : ∀ x ∈ raw, ∀ a ∈ firsts, decode₁ x.1 = some a → ∀ b ∈ s.stageOne a,
      ∀ (k : Fin (part.children b)) m, encode d (reply x.1) a b k.val = some m →
      Names D resolve m (part.child b k) (later a b))
    {T : Type} (coins : List T) (tail : Message × Message → T → Transcript Ask "verifier") :
    let proof := spot witness first second width commit design decode₁ decode₂ encode n
      (fun _ => moves widths turns check) pack
    let accepts := fun z : (Message × Message) × T =>
      let x := z.1
      (replay proof (fun _ => d)).run
        ((some first, x.1) :: (none, reply x.1) :: (some second, x.2) :: tail x z.2) =
        some (fun _ => [true], [])
    let asked := fun x : Message × Message =>
      spotRequests design decode₁ decode₂ encode pack d x.1 (reply x.1) x.2
    ∃ read : K → Option Bool, (∀ key z, read key = some z ↔ opens key z) ∧
      ∀ M, (∀ b, M b = true ↔ incorrect D eval (read ∘ initial) part.parent b) →
        harmful M → ∀ δ, (∀ x ∈ raw, ∀ qs, asked x = some qs →
          ∀ (i : Fin n) (q : Message), qs[i.val]? = some q → ¬Claims pack (Local D eval opens resolve) q →
            ∃ κ, ∃ S : Session o widths turns check coins (tail x) i.val q κ, S.prefixes.length * κ ≤ δ) →
          hits (raw.flatMap fun x => coins.map (Prod.mk x)) accepts ≤
            raw.length * δ + ε.allowance raw.length * (coins.length - δ) := by
  intro proof accepts asked
  obtain ⟨read, bound, sound⟩ := Coverage.sound coverage eval binding initial later reuse resolve
    (witness := witness) (first := first) (second := second) (width := width) (commit := commit)
    (fun _ : Fin n => moves widths turns check) pack d fixed raw law reply names coins tail
  exact ⟨read, bound, fun M marked harm δ sessions => sound M marked harm δ fun x hx qs same =>
    baseSound_moves o widths turns check _ qs coins (tail x) δ (sessions x hx qs same)⟩

end Core

section Plain

open Verity Verity.Flock.Argument FlockSoundness FlockSoundness.Refine FlockSoundness.Model FlockSoundness.Discharge
open Rounds (Message)
open Rounds.Execution (Strategy)

/-- **Plain Flock's soundness as a COUNT over the live coins.** `sound_of_setting_play` on the same uniform
distribution: on a statement with no witness, for every prover `σ` and every first message, Core's run of the session's
graph returns the verdict one on at most `⌊|Live s| · soundError⌋` values of the live coins. The error is the table
game's for the prover `σ` and that first message. -/
theorem rare_plain {p : Verity.Flock.Plain.Profile} {sample : Lean.Json} {bound : ℕ} {s : Setting}
    (h : setting p sample bound = .ok s) (hT : PlainTags s.profile.files.tags)
    (hc : s.profile.files.count ≤ 1) (hgood : Claims.Json.Good s.sample) :
    ∃ t sch l₀ l₁ rest, Verity.Flock.Plain.setup s.profile s.sample = .ok (s.spec, t) ∧
      ∀ (tb : Table) (l : Security.Ports tb.circuit.Gate 1024), table t = .ok tb → tb.ports = .ok l →
        ∃ P : Premises s t tb l sch (schedOf sch).m (schedOf sch).k0 l₀ l₁ rest (schedOf sch).ext,
          ∀ (σ : Strategy) (first : Message),
            (¬∃ wit, (tb.statement l).Holds Op.eval wit) →
            hits (every (Live s))
                (fun ω => (playAtWith Verity.Flock.Plain.ops s first σ ω).1 () = some [true]) ≤
              ⌊(Fintype.card (Live s) : ℝ) * P.scope.table.soundError H512 enc512 leaf512
                (P.strategy (numbered (remembered s.schedule.turns σ)) first)⌋₊ := by
  obtain ⟨t, sch, l₀, l₁, rest, hs, hP⟩ := sound_of_setting_play h hT hc hgood
  refine ⟨t, sch, l₀, l₁, rest, hs, fun tb l htab hl => ?_⟩
  obtain ⟨P, sound⟩ := hP tb l htab hl
  exact ⟨P, fun σ first hno => hits_every_le _ (sound σ first hno)⟩

end Plain

end FlockArgument.Spot

namespace FlockArgument.Masked

open Verity Verity.Flock.Argument FlockSoundness FlockSoundness.Refine FlockSoundness.Model FlockSoundness.Discharge
open FlockSoundness.Discharge.ZkSession FlockSoundness.Discharge.ZkLink FlockSoundness.Discharge.ZkExec
open FlockSoundness.Discharge.ZkHidden FlockSoundness.Discharge.Composed Verity.Game
open _root_.Flock (SessionSpec Stmt V Setup)
open Rounds (Message History)

/-- **Masked Flock's soundness as a COUNT over the live coins.** `sound_of_masked_setting_play` on the same uniform
distribution: on a statement with no witness, for every prover `σ`, every first message and every number of reruns
`K ≥ 1`, Core's run of the masked session's graph returns the verdict one on at most `⌊|Live s| · knowledgeError⌋`
values of the live coins. -/
theorem rare_masked {n : ℕ} {p : Verity.Flock.Plain.Profile} {sample : Lean.Json} {bound : ℕ} {s : Setting}
    (h : Verity.Flock.Masked.setting p sample bound = .ok s)
    (hT : PlainTags s.profile.files.tags) (hc : s.profile.files.count ≤ 1) (hgood : Claims.Json.Good s.sample) :
    ∃ t, Verity.Flock.Masked.setup s.profile s.sample = .ok (s.spec, t) ∧
      ∃ y : SampleSetupZKH (Plan.zkIn s) s.spec.mPts (∅ : Finset (Fin n)) (_root_.Flock.norm s.sample), y.x.st = t ∧
        MaskSlot t ∧ y.table.M1 ∧
        ∃ strategy : Rounds.Reply Ask → Message → Strategy (maskedTable execArith hs512 y.table),
          ∀ (tb : Table) (l : Security.Ports tb.circuit.Gate 1024), table t = .ok tb → tb.ports = .ok l →
            ∀ (σ : Rounds.Execution.Strategy) (first : Message), (¬∃ wit, (tb.statement l).Holds Op.eval wit) →
              ∀ K : ℕ, 1 ≤ K →
                hits (FlockArgument.Spot.every (Live s))
                    (fun ω => (playAtWith Verity.Flock.Masked.ops s first σ ω).1 () = some [true]) ≤
                  ⌊(Fintype.card (Live s) : ℝ) * knowledgeError execArith hs512 y.table K
                    (strategy (numbered (remembered s.schedule.turns σ)) first)⌋₊ := by
  obtain ⟨t, hs, y, hy, hM, hM1, strategy, sound⟩ :=
    sound_of_masked_setting_play (n := n) h hT hc hgood
  exact ⟨t, hs, y, hy, hM, hM1, strategy, fun tb l htab hl σ first hno K hK =>
    FlockArgument.Spot.hits_every_le _ (sound tb l htab hl σ first hno K hK)⟩


end FlockArgument.Masked
