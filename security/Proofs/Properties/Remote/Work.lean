module

public import Properties.Remote.Work
public import Proofs.Properties.Spec.Held

/-!
# Pearl+'s run after serving is sound: the proofs

The verifier's walk of the run after serving accepts only where it read the kept salt commitment, the run's
commitment, the sample's commitment and opening and the prover's claim at their places, each decodes, the run of
`forEach(matmul)` inside ended with the verifier's accept, and the last round's check accepts (`walk_accept`). What the
verifier held then is what it holds of the run's log up to its bit but that bit, its times aside (`Core.Spec.Accepted`),
so it has the same messages at those places and holds that accept (`message_held`, `mem_held`). That is `holds`, by
`Core.Spec.soundOfAccepted`; `planned` adds what holds of every plan `plan` gives (`planned _ h` at `h : PlanMeans`).
The unit's walk accepts only where its check accepts the files it read (`unit_walk`, `unit_check_ok`), which is
`unitHolds`; each of its tiles is then in `TileAcceptMeans`'s hypothesis (`unit_tile`).
-/

@[expose] public section

namespace Properties.Remote.Work

open Core Core.Spec Properties.Spec.Loop PouwVerifier.PearlPlus
open Lean (Json)

/-- The last round's check accepts only where the run inside ended with accept, the plan numbers each tile it opens
and the statement is what the run publishes. -/
theorem check_ok {p : PouwVerifier.PearlPlus.Protocol.Params} {pl : Plan} {claims : List (Nat × Nat)} {x : Json}
    {held : Held} (h : RunSpec.check p pl claims x held = .ok ()) :
    held.bytes RunSpec.MATMULS = ACCEPT ∧ (∀ t ∈ RunSpec.placed pl, t.2.2.isSome = true) ∧
      ∃ s, Flock.canon (RunSpec.outputs p pl claims) = .ok s ∧ Flock.canon x = .ok s := by
  unfold RunSpec.check at h
  by_cases h1 : (held.bytes RunSpec.MATMULS == ACCEPT) = true
  swap
  · simp [h1, bind, Except.bind] at h
  refine ⟨ByteArray.ext (beq_iff_eq.1 h1), ?_⟩
  cases hf : (RunSpec.placed pl).find? (·.2.2.isNone) with
  | some t =>
    obtain ⟨i, tid, pos⟩ := t
    simp [h1, hf, bind, Except.bind] at h
  | none =>
  refine ⟨fun t ht => Option.isSome_iff_ne_none.2 (by simpa using List.find?_eq_none.mp hf t ht), ?_⟩
  cases ho : Flock.canon (RunSpec.outputs p pl claims) with
  | error e => simp [h1, hf, ho, bind, Except.bind] at h
  | ok s =>
  cases hx : Flock.canon x with
  | error e => simp [h1, hf, ho, hx, bind, Except.bind] at h
  | ok s' =>
  refine ⟨s, rfl, ?_⟩
  by_cases hs : s = s'
  · rw [hs]
  · simp [h1, hf, ho, hx, hs, bind, Except.bind] at h

/-- A plan `RunSpec.planOf` gives is `plan`'s on the check's input. -/
theorem planOf_plan {pp : RunSpec.After} {salt : Spot.Challenger.LiveCommitment} {run coins opening : ByteArray}
    {p : PouwVerifier.PearlPlus.Protocol.Params} {c : PouwVerifier.PearlPlus.Protocol.Commitment} {pl : Plan}
    (h : RunSpec.planOf pp salt run coins opening = .ok (p, c, pl)) :
    plan (PouwVerifier.PearlPlus.Protocol.inputOf p c) = .ok pl := by
  simp only [RunSpec.planOf, bind, Except.bind] at h
  repeat' (split at h)
  all_goals (try cases h)
  assumption

/-- **An accepting walk of the run after serving read its messages and they decode**, the run inside ended with the
verifier's accept, and the last round's check accepts. -/
theorem walk_accept {pp : RunSpec.After} {x : Json} {M : Log} {d : Capabilities} {q : Nat}
    (h : build spec pp .verifier x () M d = .output [] q (.ok ())) :
    ∃ kept sent coins opening claimed : Entry,
      M.message RunSpec.KEPT = some kept ∧ M.message RunSpec.RUN = some sent ∧
      M.message RunSpec.SAMPLE_COINS = some coins ∧ M.message RunSpec.SAMPLE_OPEN = some opening ∧
      M.message RunSpec.CLAIMS = some claimed ∧
      ∃ salt p c pl claims, RunSpec.commitmentOf kept.bytes = .ok salt ∧
        RunSpec.planOf pp salt sent.bytes coins.bytes opening.bytes = .ok (p, c, pl) ∧
        RunSpec.claimsOf pl claimed.bytes = .ok claims ∧
        (∃ e ∈ M, e.run = [RunSpec.MATMULS] ∧ e.sender = .verifier ∧ e.receivers = [] ∧ e.bytes = ACCEPT) ∧
        (∀ t ∈ RunSpec.placed pl, t.2.2.isSome = true) ∧
        ∃ s, Flock.canon (RunSpec.outputs p pl claims) = .ok s ∧ Flock.canon x = .ok s := by
  simp only [build, spec, RunSpec.afterServing, RunSpec.spec, RunSpec.order, RunSpec.afterOrder] at h
  obtain ⟨-, kept, hk, h⟩ := walk_read h rfl rfl
  simp only [Option.getD_some] at h
  cases hs : RunSpec.commitmentOf kept.bytes with
  | error why => rw [hs] at h; exact absurd h (last_throw (fun _ => rfl))
  | ok salt =>
  rw [hs] at h
  obtain ⟨-, sent, hsent, h⟩ := walk_read h rfl rfl
  obtain ⟨-, fresh, -, heq⟩ := walk_held h rfl
  rw [heq] at h
  obtain ⟨-, coins, hcoins, h⟩ := walk_read h rfl rfl
  obtain ⟨-, opening, hopen, h⟩ := walk_read h rfl rfl
  simp only [Option.getD_some] at h
  cases hpl : RunSpec.planOf pp salt sent.bytes coins.bytes opening.bytes with
  | error why => rw [hpl] at h; exact absurd h (last_throw (fun _ => rfl))
  | ok pcl =>
  obtain ⟨p, c, pl⟩ := pcl
  rw [hpl] at h
  obtain ⟨-, claimed, hclaimed, h⟩ := walk_read h rfl rfl
  simp only [Option.getD_some] at h
  cases hcl : RunSpec.claimsOf pl claimed.bytes with
  | error why => rw [hcl] at h; exact absurd h (last_throw (fun _ => rfl))
  | ok claims =>
  rw [hcl] at h
  dsimp only at h
  obtain ⟨bit, hb, hc⟩ := run_last_ok rfl h
  obtain ⟨hacc, hplaced, hcanon⟩ := check_ok hc
  simp only [Array.size_push, List.size_toArray, List.length_nil] at hsent hcoins hopen hclaimed hb
  simp (disch := decide) only [message_without_ne, Log.inside_without] at hsent hcoins hopen hclaimed hb
  obtain ⟨b, rfl, hbb⟩ : ∃ b, bit = some b ∧ b.bytes = ACCEPT := by
    cases bit with
    | none =>
      simp [Held.bytes, RunSpec.MATMULS, ACCEPT] at hacc
      exact absurd (congrArg ByteArray.size hacc) (by decide)
    | some b => exact ⟨b, rfl, by simpa [Held.bytes, RunSpec.MATMULS] using hacc⟩
  obtain ⟨e, he, ⟨hr, hsd, hrc⟩, heb⟩ := walk_done_bytes d _ _ _ _ _ _ _ hb
  refine ⟨kept, sent, coins, opening, claimed, hk, hsent, hcoins, hopen, hclaimed, salt, p, c, pl, claims, hs, hpl,
    hcl, ⟨_, mem_inside_run he, by simp [hr, RunSpec.MATMULS], hsd, hrc, heb.trans hbb⟩, hplaced, hcanon⟩

/-- An accepting last move of the run after serving, on a run's log up to its bit, gives `RunHeld` of the run. -/
theorem runHeld_of_accepted {pp : RunSpec.After} {x : Json} {log : Log} (hA : Accepted spec pp x (resultOf log).log) :
    RunHeld pp x (resultOf log) := by
  obtain ⟨held, d, place, τ, rfl, h⟩ := hA
  obtain ⟨kept, sent, coins, opening, claimed, hk, hs, hc, ho, hcl, salt, p, c, pl, claims, hsalt, hpl, hcls,
    ⟨e, he, her, hes, herc, heb⟩, hplaced, hcanon⟩ := walk_accept h
  obtain ⟨kept', hk', hkb⟩ := message_held hk
  obtain ⟨sent', hs', hsb⟩ := message_held hs
  obtain ⟨coins', hc', hcb⟩ := message_held hc
  obtain ⟨opening', ho', hob⟩ := message_held ho
  obtain ⟨claimed', hcl', hclb⟩ := message_held hcl
  obtain ⟨e', he', rfl⟩ := mem_held he
  rw [← hkb] at hsalt
  rw [← hsb, ← hcb, ← hob] at hpl
  rw [← hclb] at hcls
  exact ⟨p, c, pl, ⟨kept', sent', coins', opening', hk', hs', hc', ho', salt, hsalt, hpl⟩, planOf_plan hpl,
    claimed', claims, hcl', hcls, ⟨e', he', her, hes, herc, heb⟩, hplaced, hcanon⟩

theorem holds : Holds := fun pp x =>
  soundOfAccepted spec pp x (RunHeld pp x) fun _ => runHeld_of_accepted

theorem planned : Planned := fun Q hQ pp x =>
  soundOfAccepted spec pp x
    (fun run => RunHeld pp x run ∧ ∀ p c pl, PlanHeld pp run p c pl → Q (Protocol.inputOf p c) pl)
    fun _ hA => ⟨runHeld_of_accepted hA,
      fun _ _ _ ⟨_, _, _, _, _, _, _, _, _, _, hpl⟩ => hQ _ _ (planOf_plan hpl)⟩

/-! ## One matrix multiplication -/

/-- The unit's check accepts only where the files are one for each of the tiles' entries, the pass has the
statement's matrix multiplication, and each tile is of it, opens from the files and keeps what the statement says. -/
theorem unit_check_ok {x : MatmulSpec.Statement} {files : ByteArray} (h : MatmulSpec.check x files = .ok ()) :
    ∃ got, Core.Protocol.unframe files = .ok got ∧ got.size = (MatmulSpec.entries x).length ∧
      ∃ r, x.pass.records[x.position]? = some r ∧
      ∀ tid ∈ x.tiles, ∃ rows cols o, x.pass.tile? tid = some (x.position, rows, cols) ∧
        opening x.manifest x.pass (fileOf x got) tid = .ok o ∧
        MatmulSpec.reason x tid (checkTile x.pass (Words.fixedNoise x.pass.salt
          ((x.pass.weightRoots.lookup r.matmul.weight).getD .empty) r.matmul.k) tid o) = none := by
  unfold MatmulSpec.check at h
  cases hu : Core.Protocol.unframe files with
  | error e => simp [hu, bind, Except.bind] at h
  | ok got =>
  by_cases hs : (got.size == (MatmulSpec.entries x).length) = true
  swap
  · simp [hu, hs, bind, Except.bind] at h
  cases hr : x.pass.records[x.position]? with
  | none => simp [hu, hs, hr, bind, Except.bind] at h
  | some r =>
  refine ⟨got, rfl, by simpa using hs, r, rfl, ?_⟩
  simp [hu, hs, hr, bind, Except.bind] at h
  split at h
  swap
  · cases h
  rename_i hall
  intro tid htid
  have ht := hall tid htid
  split at ht
  · rename_i pos rows cols htile
    split at ht
    · rename_i hpos
      subst hpos
      split at ht
      · cases ht
      · rename_i o ho
        exact ⟨rows, cols, o, htile, ho, ht⟩
    · cases ht
  · cases ht

/-- A tile's outcome the unit's check takes passes where the statement says it is not over its bound, and is over it
where the statement says it is. -/
theorem reason_none {x : MatmulSpec.Statement} {tid : Nat} {out : TileOutcome}
    (h : MatmulSpec.reason x tid out = none) :
    tid ∉ x.over ∧ out = .pass ∨ tid ∈ x.over ∧ ∃ why, out = .overInertBound why := by
  cases out with
  | pass =>
    cases hc : x.over.contains tid
    · exact .inl ⟨by simpa using hc, rfl⟩
    · simp [MatmulSpec.reason] at h
      exact absurd (List.contains_iff_mem.mp hc) h
  | overInertBound why =>
    cases hc : x.over.contains tid
    · simp [MatmulSpec.reason] at h
      exact absurd hc (by simpa using h)
    · exact .inr ⟨by simpa using hc, why, rfl⟩
  | fail why => simp [MatmulSpec.reason] at h

/-- On a tile of the statement's matrix multiplication, the unit's check's noise is `noiseOf`'s. -/
theorem noiseOf_at {p : Pass} {tid pos : Nat} {rows cols : List Nat} {r : UnitRecord}
    (ht : p.tile? tid = some (pos, rows, cols)) (hr : p.records[pos]? = some r) :
    Properties.Pouw.PearlPlus.noiseOf p tid =
      Words.fixedNoise p.salt ((p.weightRoots.lookup r.matmul.weight).getD .empty) r.matmul.k := by
  unfold Properties.Pouw.PearlPlus.noiseOf
  simp [ht, getElem!_def, hr]

/-- An accepting walk of the unit read the prover's files at place 0, and its check accepts them. -/
theorem unit_walk {x : MatmulSpec.Statement} {M : Log} {d : Capabilities} {q : Nat}
    (h : build MatmulSpec.spec () .verifier x () M d = .output [] q (.ok ())) :
    ∃ e, M.message 0 = some e ∧ MatmulSpec.check x e.bytes = .ok () := by
  simp only [build, MatmulSpec.spec, MatmulSpec.order] at h
  obtain ⟨-, e, he, h⟩ := walk_read h rfl rfl
  obtain ⟨-, hc⟩ := last_ok h
  exact ⟨e, he, by simpa [Held.bytes] using hc⟩

/-- A run whose verifier holds files at place 0 that the unit's check accepts has `UnitHeld`. -/
theorem unitHeld_of_check {x : MatmulSpec.Statement} {run : Run} {e : Entry}
    (he : (run.log.of .verifier).message 0 = some e) (hc : MatmulSpec.check x e.bytes = .ok ()) : UnitHeld x run := by
  obtain ⟨got, hu, hs, r, hr, hall⟩ := unit_check_ok hc
  refine ⟨e, he, got, hu, hs, ⟨r, hr⟩, fun tid htid => ?_⟩
  obtain ⟨rows, cols, o, ht, ho, hre⟩ := hall tid htid
  rw [← noiseOf_at ht hr] at hre
  exact ⟨rows, cols, o, ht, ho, (reason_none hre).imp (fun ⟨a, b⟩ => ⟨a, b⟩) id⟩

/-- An accepting last move of the unit, on a run's log up to its bit, gives `UnitHeld` of the run. -/
theorem unitHeld_of_accepted {x : MatmulSpec.Statement} {log : Log}
    (hA : Accepted MatmulSpec.spec () x (resultOf log).log) : UnitHeld x (resultOf log) := by
  obtain ⟨held, d, place, τ, rfl, h⟩ := hA
  obtain ⟨e, he, hc⟩ := unit_walk h
  obtain ⟨e', he', heb⟩ := message_held he
  exact unitHeld_of_check he' (heb ▸ hc)

theorem unitHolds : UnitHolds := fun x =>
  soundOfAccepted MatmulSpec.spec () x (UnitHeld x) fun _ => unitHeld_of_accepted

/-- **Each tile of an accepted unit's run is in `TileAcceptMeans`'s hypothesis**: its outcome on `noiseOf` is `.pass`
at no bound and `.overInertBound why` at `some why`, and the bound is `none` just where the statement says the tile is
not over it. -/
theorem unit_tile {x : MatmulSpec.Statement} {run : Run} (h : UnitHeld x run) {tid : Nat} (htid : tid ∈ x.tiles) :
    ∃ got o, ∃ bound : Option String, opening x.manifest x.pass (fileOf x got) tid = .ok o ∧
      checkTile x.pass (Properties.Pouw.PearlPlus.noiseOf x.pass tid) tid o =
        (match bound with | none => .pass | some why => .overInertBound why) ∧ (bound = none ↔ tid ∉ x.over) := by
  obtain ⟨-, -, got, -, -, -, hall⟩ := h
  obtain ⟨-, -, o, -, ho, hc⟩ := hall tid htid
  rcases hc with ⟨hn, hp⟩ | ⟨hm, why, hw⟩
  · exact ⟨got, o, none, ho, hp, by simp [hn]⟩
  · exact ⟨got, o, some why, ho, hw, by simp [hm]⟩

end Properties.Remote.Work
