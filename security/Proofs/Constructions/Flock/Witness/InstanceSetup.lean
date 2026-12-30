module

public import Proofs.Constructions.Flock.Witness.SetupAccepts
public import Proofs.Constructions.Flock.Witness.FilesServed
public import Proofs.Constructions.Flock.Witness.BlockRegions

/-!
# Masked setup accepts the profile of the committed-output files

`prof` is the files as a profile. `setup_prof` is `Masked.setup` on it at the sample `sampleH`: it returns the statement
`stH`, of `2^25` variables. `frame_prof` bounds its proof frame, and `shape_stH` and `ports_stH` are what the trace's proof
reads of the statement. Each is at the opaque data `argsO`.
-/

@[expose] public section

set_option autoImplicit false
set_option maxHeartbeats 0 -- the closed checks below are left to the kernel
set_option maxRecDepth 200000

namespace FlockArgument.Witness.Copy16

open _root_.Flock
open Properties.Flock.Nets (sparseOf FixedNetsBuild)
open Lean (Json)

/-- The profile of the files at the nets `ls` and `lh`, the circuit's digest `H` and its class `K`. -/
def prof (ls lh : HmNets.Laid) (H K : ByteArray) : Verity.Flock.Plain.Profile where
  files := { tags := tS, circuitFile := bytesH ls lh, publicFile := pubH (hexOf H) (hexOf K), count := 1, tables := [],
             partition := none, program := some programH }
  population := 1
  dimensions := (27, 25, 22, 6)

theorem tags_prof (ls lh : HmNets.Laid) (H K : ByteArray) :
    Verity.Flock.Masked.tags (prof ls lh H K).files = tM := by
  show Zk.tags tS (Zk.maskLogOf (bytesH ls lh)) 1 = tM
  rw [maskLog_bytesH]
  rfl

theorem circuitOf_files (F : FilesAt argsO.1) :
    ProvedScope.circuitOf tM (bytesH lsO lhO) [] = .ok cirO := by
  rw [ProvedScope.circuitOf_hidden hidden_tM]
  exact commit_circ F

theorem loads_files (F : FilesAt argsO.1) :
    HmRow.loadPublic tM (circ0 lsO lhO HO KO AO BO AO' BO' s1O) pubO =
      .ok popO :=
  load_pop lsO lhO HO KO AO BO AO' BO' s1O s3O s4O F.hKe F.hu1 F.hu2 F.hd

theorem setup_files (F : FilesAt argsO.1) :
    Refusals.setup TemplateQuery.Desc.parse Program.decode true false (.ok cirO) tM
      (bytesH lsO lhO) pubO .empty coinsH [] 1 (some (_root_.Flock.norm sampleH)) none
      (some programH) none none none none none none #[] #[] #[] none (pure ()) (fun _ => pure ()) (fun _ => pure ()) =
        .ok ((stO).spec, #[stO]) :=
  setup_refusals
    (setup_stH lsO lhO HO KO AO BO AO' BO' s1O s3O s4O s5O s6O helloO
      (loads_both lsO lhO HO KO AO BO AO' BO' s1O s3O s4O (loads_files F)).1 (drawn_pop F.hKe F.hdD) checkPublic_pub F.hid
      F.hhello)

/-- One table's session, of the dimensions the profile states, is its spec and statement. -/
theorem shape_of {st : Stmt} (h : (st.spec.mPts, st.m, st.c.kLog, 2 + st.spec.points * st.regions.size) = (27, 25, 22, 6)) :
    ((Except.ok (st.spec, #[st]) : V (SessionSpec × Array Stmt)) >>= fun r =>
      match r with
      | (spec, ⟨[t]⟩) => (do
          unless (spec.mPts, t.m, t.c.kLog, 2 + spec.points * t.regions.size) == ((27, 25, 22, 6) : Nat × Nat × Nat × Nat) do
            throw "different proof dimensions"
          return (spec, t) : V (SessionSpec × Stmt))
      | _ => throw "expected one table") = .ok (st.spec, st) := by
  simp only [bind, Except.bind]
  rw [h]
  rfl

theorem dims_stH : ((stO).spec.mPts, (stO).m, (stO).c.kLog, 2 + (stO).spec.points * (stO).regions.size) =
    (27, 25, 22, 6) := by kernel_rfl'

/-- **Masked setup accepts the files** and returns `stH`. -/
theorem setup_prof (F : FilesAt argsO.1) :
    Verity.Flock.Masked.setup (prof lsO lhO HO KO) sampleH =
      .ok ((stO).spec, (stO)) := by
  unfold Verity.Flock.Masked.setup Verity.Flock.Plain.setupWith
  dsimp only
  rw [tags_prof]
  have h := setup_files F
  rw [← circuitOf_files F] at h
  refine Eq.trans (congrArg (· >>= _) h) ?_
  exact shape_of dims_stH

theorem frame_prof :
    Verity.Flock.Masked.frameBytes (prof lsO lhO HO KO) (stO).spec
      (stO) < 2 ^ 32 := by
  have h : Nat.blt (Verity.Flock.Masked.frameBytes (prof lsO lhO HO KO) (stO).spec
      (stO)) (2 ^ 32) = true := by kernel_rfl'
  exact Nat.blt_eq.mp h

/-- Each of the two rows, case by case. -/
theorem two_cases {P : ℕ → Prop} (h0 : P 0) (h1 : P 1) : ∀ p < 2, P p := fun p hp => by
  rcases (show p = 0 ∨ p = 1 by omega) with rfl | rfl
  exacts [h0, h1]

theorem three_cases {P : ℕ → Prop} (h0 : P 0) (h1 : P 1) (h2 : P 2) : ∀ i < 3, P i := fun i hi => by
  rcases (show i = 0 ∨ i = 1 ∨ i = 2 by omega) with rfl | rfl | rfl
  exacts [h0, h1, h2]

theorem four_cases {P : ℕ → Prop} (h0 : P 0) (h1 : P 1) (h2 : P 2) (h3 : P 3) : ∀ i < 4, P i := fun i hi => by
  rcases (show i = 0 ∨ i = 1 ∨ i = 2 ∨ i = 3 by omega) with rfl | rfl | rfl | rfl
  exacts [h0, h1, h2, h3]

theorem shape_stH : ShapeH (stO) := by
  have hc := c_stH
  refine ⟨?_, pin_stH, ?_, ?_, ?_, ⟨?_, ?_⟩, ⟨?_, ?_, ?_⟩, ⟨?_, ?_, ?_, ?_⟩,
    (delta_stH).1⟩ <;> rw [hc] <;> kernel_rfl'

theorem ports_stH : PortsH (stO).c
    (stO).pub := by
  rw [c_stH, pub_stH]
  refine ⟨?_, ?_, two_cases ?_ ?_, two_cases ?_ ?_, two_cases ?_ ?_, two_cases ?_ ?_, four_cases ?_ ?_ ?_ ?_,
    two_cases ?_ ?_, two_cases ?_ ?_, three_cases ?_ ?_ ?_, ?_, two_cases ?_ ?_, ⟨?_, ?_⟩, two_cases ?_ ?_, ?_,
    two_cases ?_ ?_⟩ <;> kernel_rfl'

end FlockArgument.Witness.Copy16
