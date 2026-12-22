import Proofs.Flock.Argument.Run.Sound
import Proofs.Flock.Soundness.Discharge.DecodeZL.Runs
import Proofs.Flock.Soundness.Discharge.DecodeZL.OP
import Proofs.Flock.Soundness.Discharge.DecodeZL.LIG
import Proofs.Flock.Soundness.Discharge.DecodeZL.Sizes
import Proofs.Flock.Soundness.Discharge.PlaysCoin.Coins
import Proofs.Flock.Soundness.Discharge.PlaysCoin.Decodes
import Proofs.Flock.Soundness.Discharge.Exec.FramesRep
import Proofs.Flock.Soundness.Discharge.Exec.Retained

/-!
# The tapes decode

`TapesDecode` (`Run/Sound.lean`) at the deployed decoder, for a setting whose record retains every round's bytes.

* **The decoder** (`Scope.roundMsgs`): round `j`'s messages are read off the frames its retained bytes hold, by the
  deployed wire layout of a repetition (`DecodeZL.decOf` at `wZL`, `wOP`, `wLIG`: the zerocheck and lincheck, one
  ring switch per claim, then Ligerito). Every round's coins are one message (`one = true`), and the proof files
  hold no message after the last round (`fin = []`).
* **`tapesDecode`**: for a `Scope` with `hm96-sha512/v1` leaves whose session spec retains rounds, `TapesDecode` holds
  at that decoder. `Flock.verify` checks that round `k`'s retained bytes are the encoding of chunk `k` of the frames
  the proof file's messages make (`Exec.rep_rounds`); the deployed `DecodeZL.repRun_at` reads the game's messages
  back from those chunks, and `PlaysCoin.playsT_of_repRun` turns the run on the proof's messages into the run on the
  tape. The leaf enters only through its 64-byte digests.

With it `session_sound` rests on `Scope`, `RecordReads` and that the spec retains rounds.
-/

set_option autoImplicit false

namespace FlockArgument

open Verity Verity.Flock.Argument FlockSoundness FlockSoundness.Refine FlockSoundness.Model
open FlockSoundness.Discharge FlockSoundness.Discharge.Exec FlockSoundness.Discharge.DecodeZL
open FlockSoundness.Discharge.PlaysCoin
open _root_.Flock (Setup Proof StreamRec decodeProof verifyRep PT_LOCAL)

local notation "𝔽" => FlockLevel3.GF128

variable {s : Setting} {t : _root_.Flock.Stmt} {sch : _root_.Flock.Schedule} {m k0 : ℕ}
  {l₀ l₁ : Accounting.Level} {rest : List Accounting.Level} {ext : ℕ}

/-- The setting's table as a table of the deployed session. -/
def Scope.tab (sc : Scope s t sch m k0 l₀ l₁ rest ext) : TabSpec s.spec.mPts where
  S := sc.statement
  m := m
  k0 := k0
  l₀ := l₀
  l₁ := l₁
  rest := rest
  ext := ext
  hsch := sc.fast100
  hm := sc.m_ge
  ptLocal := PT_LOCAL
  hlay := sc.layout

/-- **The messages a round's retained bytes hold**, by the wire layout of one repetition of the setting's table. -/
noncomputable def Scope.roundMsgs (sc : Scope s t sch m k0 l₀ l₁ rest ext) : ℕ → ByteArray → List Game.Msg :=
  decOf (wZL sc.tab.S.m sc.tab.S.kLog ++
    (wOP ((extraClaims sc.tab.S sc.tab.ptLocal s.spec.mPts (fun _ _ => (0 : 𝔽))).length + 2) ++ wLIG sc.tab.sch))

/-- **The tapes decode**, for `hm96-sha512/v1` leaves and a session spec that retains rounds: on a verified outcome,
a repetition's run on its proof file's messages and its stream's coins is its run on the tape `Scope.roundMsgs`
reads off the stream's retained rounds. -/
theorem tapesDecode (sc : Scope s t sch m k0 l₀ l₁ rest ext) (hleaf : Hm96 t)
    (hretain : s.spec.retainRounds = true) :
    TapesDecode sc sc.roundMsgs (fun _ => true) (fun _ _ => []) := by
  intro o r p st pend hv hp hrounds hplay
  obtain ⟨text, sess, hsess, ⟨-, hsize, hwidth, -, hstreams⟩, hver⟩ := id hv
  obtain ⟨sess', sch', c, hsess', hf, h0, h1⟩ := verify_one_ok hver
  obtain rfl := Except.ok.inj (hsess.symm.trans hsess')
  obtain rfl := Option.some.inj (sc.schedule.symm.trans hf)
  obtain ⟨hdim, -⟩ := fast100_dims _ _ hf
  have hlv : ∀ i < sch.levels.size, LevelSeam (sch.levels.getD i default) := fun i hi =>
    fast100_level _ sch hf _ (by unfold Array.getD; rw [dite_eq_left hi]; exact Array.getElem_mem hi)
  have hrep : verifyRep s.spec (Setup.ofCircuit t) sch sess 0 r.val o.proofs[r.val]! = .ok c := by
    rcases r with ⟨_ | _ | k, hk⟩
    · exact h0
    · exact h1
    · omega
  obtain ⟨stream, p', extras, Tv, hfind, hex, hp', hR⟩ := rep_rounds s.spec (Setup.ofCircuit t) sch sess 0 r.val _ c
    (by have := exec_fast100_ge hf; omega) hdim hlv hrep
  have hmem : stream ∈ sess.streams.toList := Array.mem_toList_iff.2 (Array.mem_of_find?_eq_some hfind)
  obtain ⟨hlen, hret⟩ := hR (decode_allRetained hretain hsess stream hmem)
  have hext := ofCircuit_extra t sc.wf sc.regions sess.points hsize (by rw [← sc.mPts]; exact hwidth)
  have hsz : extras.size = 2 * sc.statement.regions.length := by
    rw [(hext extras hex).1]
    exact FlockSoundness.extraClaims_length _ _ _ _
  rw [hsz] at hp' hlen hret
  obtain rfl : p' = p := Except.ok.inj (hp'.symm.trans hp)
  have hrs : stream.rounds.toList = pick (o.rep0, o.rep1) r := hstreams r stream hfind
  have hplay' : Game.Plays fOf (repC execArith r.val (stmtOf t sc.wf (regionsOf t)) (schedOf sch) sc.m_ge
        (extraClaims (stmtOf t sc.wf (regionsOf t)) PT_LOCAL s.spec.mPts o.pts))
      (repMsgs (Setup.ofCircuit t) sch (2 + 2 * sc.statement.regions.length) p' capDig)
      (stream.rounds.toList.map (·.coins)) pend := by
    rw [hrs, ← hrounds, sc.levels]
    exact hplay
  have hrun := repRun_at op_carries lig_carries decodeProof_sizes sc.tab t sc.wf sch sc.schedule
    (by rw [show t.merkle = _ from hleaf]; rfl) rfl sc.levels.symm rfl o.pts r sc.m_ge
    (FlockSoundness.extraClaims_length _ _ _ _) _ p' hp stream.rounds (roundsWF_mem (decode_roundsWF hsess stream hmem)) pend
    hplay' _ Tv hlen hret
  have htape := playsT_of_repRun (repsOf_spine Dig sc.tab o.pts r) hrun
  rw [hrs] at htape
  exact htape

end FlockArgument
