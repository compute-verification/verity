module

public import Proofs.Constructions.PearlPlus.Complete
public import Proofs.Constructions.PearlPlus.Tied
public import Proofs.Constructions.PearlPlus.Published
public import Proofs.Properties.Remote.WorkRemote
public import Proofs.Properties.Onsite.Shared

/-!
# PoUW, the run the lists hold: its accept is `check`'s

Remote's and on site's lists run Pearl+ as rounds (`RunSpec.afterServing`): `plan`, one `MatmulSpec` run for each matrix
multiplication the sample touches, at the prover's claim of which tiles are over their bound, and `RunSpec.check`. The deployed
`Work.RunHeld` and `Work.MembersHeld` say what the verifier then holds. From them, `check` accepts the input and the
openings those rounds carry (`runOpener`), and the statement is its own credit (`checked_of_held`). So each theorem of this
package that starts from `check`'s accept is about the lists' run.

* `remote_checked`, `onsite_checked`: a run either list's spec accepts holds a run `check` accepts, at error 0.
* `remote_good`, `onsite_good`: each requested tile of it that carries a ticket is good, or over its bound, or two of the
  prover's openings collide (`opened_good`), where its W states version 2, with no hypothesis on the operands.
* `remote_draws`, `onsite_draws`: such a run is drawn: its sample is the tickets its coin's streams number, and it publishes
  the check's number on them, unless its passes carry no ticket.
* `published_runs`: over a uniform sample, that number exceeds the good tiles' work with probability at most `DELTA`, or two of
  the prover's answers collide. It takes no `Committed`.
-/

@[expose] public section

namespace Verity.Constructions.PearlPlus

open Lean (Json)
open PouwVerifier.PearlPlus
open Properties.Pouw.PearlPlus hiding Run
open Properties.Remote.Work (PlanHeld RunHeld MembersHeld UnitHeld fileOf Decoded decoded_unique)
open _root_.Core (Run Party Capabilities)
open _root_.Core.Spec (SoundFor soundForAnd soundForMono)

/-! ## The openings the rounds carry -/

/-- The matrix multiplications the sample touches, each (pass, position), in `RunSpec.members`' order. -/
def matmulsOf (pl : Plan) : List (ℕ × ℕ) :=
  (((RunSpec.placed pl).filterMap fun (i, tid, pos) => pos.map fun pos => (i, pos, tid)).map
    fun (i, pos, _) => (i, pos)).eraseDups

/-- The member of `forEach(matmul)` for the matrix multiplication `q`. -/
def memberAt (c : Protocol.Commitment) (pl : Plan) (claims : List (ℕ × ℕ)) (q : ℕ × ℕ) : MatmulSpec.Statement :=
  let ts := (((RunSpec.placed pl).filterMap fun (i, tid, pos) => pos.map fun pos => (i, pos, tid)).filterMap
    fun (j, p, tid) => if j == q.1 && p == q.2 then some tid else none).eraseDups
  { manifest := c.manifests.getD q.1 .null, pass := pl.passes.getD q.1 default, position := q.2, tiles := ts,
    «over» := ts.filter fun tid => claims.contains (q.1, tid) }

theorem members_eq (c : Protocol.Commitment) (pl : Plan) (claims : List (ℕ × ℕ)) :
    RunSpec.members c pl claims = (matmulsOf pl).map (memberAt c pl claims) := rfl

/-- **The opener a run carries**: tile `tid` of pass `i`, opened as its matrix multiplication's own run opens it, from the
files the prover sent in that run. -/
def runOpener (c : Protocol.Commitment) (pl : Plan) (run : Run) (i tid : ℕ) : Except String TileOpening :=
  match (pl.passes.getD i default).tile? tid with
  | none => .error "no such tile"
  | some (pos, _, _) =>
    match (((run.log.inside RunSpec.MATMULS).inside ((matmulsOf pl).idxOf (i, pos))).of .verifier).message 0 with
    | none => .error "no files"
    | some files => match _root_.Core.Protocol.unframe files.bytes with
      | .error e => .error e
      | .ok got => let x := memberAt c pl [] (i, pos); opening x.manifest x.pass (fileOf x got) tid

/-- **What an accepted run after serving is**: at the check's params `p`, commitment `c` and plan `pl` its messages decode
to, `check` accepts on the openings it carries, and the statement `x` publishes `check`'s own credit. -/
def Checked (pp : RunSpec.After) (x : Json) (run : Run) : Prop :=
  ∃ p c pl w, PlanHeld pp run p c pl ∧ plan (Protocol.inputOf p c) = .ok pl ∧
    (check (Protocol.inputOf p c) (runOpener c pl run)).accept = true ∧
    (check (Protocol.inputOf p c) (runOpener c pl run)).work = some w ∧
    ∃ s, Flock.canon (Json.mkObj [("profile", Protocol.profileJson ⟨p.draws, pl.drawn, pl.passes.length⟩),
      ("public", Protocol.publicJson w)]) = .ok s ∧ Flock.canon x = .ok s

/-! ## The bridge -/

/-- The claim names tiles the plan opens. -/
theorem claims_sub {pl : Plan} {b : ByteArray} {claims : List (ℕ × ℕ)} (h : RunSpec.claimsOf pl b = .ok claims) :
    ∀ x ∈ claims, x ∈ pl.todo := by
  unfold RunSpec.claimsOf at h
  obtain ⟨j, -, h⟩ := bind_ok h
  extract_lets jp at h
  split at h
  swap
  · cases h
  dsimp only [jp] at h
  split at h
  swap
  · cases h
  obtain ⟨pairs, -, h⟩ := bind_ok h
  split at h
  · cases h
  rename_i hf
  cases h
  exact fun x hx => by simpa using List.find?_eq_none.1 hf x hx

/-- Each tile the plan opens, opened from its member's files, passes where the claim leaves it out and is over its bound
where the claim names it. -/
theorem tile_held {run : Run} {c : Protocol.Commitment} {pl : Plan} {claims : List (ℕ × ℕ)}
    (hplaced : ∀ t ∈ RunSpec.placed pl, t.2.2.isSome = true)
    (hm : ∀ j (hj : j < (RunSpec.members c pl claims).length),
      UnitHeld (RunSpec.members c pl claims)[j] { log := (run.log.inside RunSpec.MATMULS).inside j })
    {i tid : ℕ} (h : (i, tid) ∈ pl.todo) :
    ∃ p o, pl.passes[i]? = some p ∧ runOpener c pl run i tid = .ok o ∧
      ((i, tid) ∉ claims ∧ checkTile p (noiseOf p tid) tid o = .pass ∨
        (i, tid) ∈ claims ∧ ∃ why, checkTile p (noiseOf p tid) tid o = .overInertBound why) := by
  have hpl : (i, tid, ((pl.passes.getD i default).tile? tid).map (·.1)) ∈ RunSpec.placed pl :=
    List.mem_map.2 ⟨(i, tid), h, rfl⟩
  obtain ⟨⟨pos, rows, cols⟩, ht⟩ := Option.isSome_iff_exists.1 (Option.isSome_map.symm.trans (hplaced _ hpl))
  rw [ht] at hpl
  have hq : (i, pos, tid) ∈ (RunSpec.placed pl).filterMap fun (i, tid, pos) => pos.map fun pos => (i, pos, tid) :=
    List.mem_filterMap.2 ⟨_, hpl, rfl⟩
  have hq' : (i, pos) ∈ matmulsOf pl := List.mem_eraseDups.2 (List.mem_map.2 ⟨_, hq, rfl⟩)
  have hj := List.idxOf_lt_length_of_mem hq'
  have hu := hm ((matmulsOf pl).idxOf (i, pos)) (by rw [members_eq, List.length_map]; exact hj)
  simp only [members_eq, List.getElem_map, List.getElem_idxOf] at hu
  have hts : tid ∈ (memberAt c pl claims (i, pos)).tiles :=
    List.mem_eraseDups.2 (List.mem_filterMap.2 ⟨_, hq, by simp⟩)
  obtain ⟨files, hf, got, hg, -, -, hall⟩ := hu
  obtain ⟨-, -, o, -, ho, hc⟩ := hall tid hts
  have hov : tid ∈ (memberAt c pl claims (i, pos)).«over» ↔ (i, tid) ∈ claims :=
    List.mem_filter.trans ⟨fun h => by simpa using h.2, fun h => ⟨hts, by simpa using h⟩⟩
  have hp : pl.passes[i]? = some (pl.passes.getD i default) := by
    rw [List.getD_eq_getElem?_getD] at ht ⊢
    cases hi : pl.passes[i]? with
    | some p => rfl
    | none => rw [hi] at ht; cases (default_tile? tid).symm.trans ht
  refine ⟨_, o, hp, ?_, ?_⟩
  · unfold runOpener
    rw [ht]
    dsimp only at hf ⊢
    rw [hf]
    dsimp only
    rw [hg]
    exact ho
  · rw [hov] at hc
    exact hc

/-- **The rounds' accept is `check`'s**: where the verifier holds what an accepted run after serving gives it, `check` accepts
the input and openings of its messages, and the statement is `check`'s credit. -/
theorem checked_of_held {pp : RunSpec.After} {x : Json} {run : Run} (h : RunHeld pp x run) (hm : MembersHeld pp run) :
    Checked pp x run := by
  obtain ⟨p, c, pl, hP, hpl, claimed, claims, hcl, hcls, -, hplaced, s, hs, hx⟩ := h
  obtain ⟨p', c', pl', hP', claimed', claims', hcl', hcls', hall⟩ := hm
  obtain ⟨rfl, rfl, rfl⟩ := decoded_unique (L := run.log) ⟨hP, claimed, hcl, hcls⟩ ⟨hP', claimed', hcl', hcls'⟩
  have ht := fun {i tid} => tile_held (i := i) (tid := tid) hplaced hall
  have hacc : (check (Protocol.inputOf p c') (runOpener c' pl' run)).accept = true :=
    accept_of_tiles hpl fun i tid h => by
      obtain ⟨q, o, hq, ho, hc⟩ := ht h
      exact ⟨q, o, hq, ho, hc.imp And.right fun h => ⟨rfl, h.2⟩⟩
  obtain ⟨pl₂, hpl₂, hw⟩ := workIsTheCredit.1 _ _ hacc
  rw [hpl, Except.ok.injEq] at hpl₂
  subst hpl₂
  refine ⟨p, c', pl', _, hP, hpl, hacc, hw, s, ?_, hx⟩
  rw [check_verdicts hpl, overDraws_eq hpl]
  have hcount : pl'.picks.countP (fun x => pl'.todo.contains x && IsOver pl' (runOpener c' pl' run) x) =
      pl'.picks.countP claims'.contains := by
    refine List.countP_congr fun x _ => ?_
    by_cases hx : x ∈ pl'.todo
    · obtain ⟨q, o, hq, ho, hc⟩ := ht (i := x.1) (tid := x.2) hx
      have hv := verdictOf_at hq ho (hc.imp And.right And.right)
      rcases hc with ⟨hn, hc⟩ | ⟨hn, why, hc⟩ <;>
        simp [hx, IsOver, hv, hc, hn]
    · simp [hx, mt (claims_sub hcls' x) hx]
  rw [hcount]
  exact hs

/-! ## In the lists -/

/-- `G` holds of Pearl+'s run inside a list's run (at `list`, then `place`), at the parameters its entry takes from the statement the
verifier holds at place 0, and on that statement's outputs. -/
def InList (same : List String) (ties : List _root_.Core.Composition.Tie) (list place : ℕ)
    (G : RunSpec.After → Json → Run → Prop) (pp : Json) (run : Run) : Prop :=
  ∃ e, (run.log.of .verifier).message 0 = some e ∧ ∃ x, _root_.Core.Composition.ListStatement.read e.bytes = .ok x ∧
    ∃ q, (_root_.Core.Remote.V1.workOf same ties).paramsIn pp
        (x.stated (_root_.Core.Remote.V1.workOf same ties).hosted.spec.id) = .ok q ∧
      G q (x.stated (_root_.Core.Remote.V1.workOf same ties).hosted.spec.id).outputs
        { log := (run.log.inside list).inside place }

theorem InList.mono {same : List String} {ties : List _root_.Core.Composition.Tie} {list place : ℕ}
    {G G' : RunSpec.After → Json → Run → Prop} (hG : ∀ q x run, G q x run → G' q x run) {pp : Json} {run : Run} :
    InList same ties list place G pp run → InList same ties list place G' pp run := fun ⟨e, he, x, hx, q, hq, h⟩ =>
  ⟨e, he, x, hx, q, hq, hG _ _ _ h⟩

theorem InList.checked {same : List String} {ties : List _root_.Core.Composition.Tie} {list place : ℕ} {pp : Json}
    {run : Run} (h : InList same ties list place RunHeld pp run)
    (h' : InList same ties list place (fun q _ R => MembersHeld q R) pp run) : InList same ties list place Checked pp run := by
  obtain ⟨e, he, x, hx, q, hq, h⟩ := h
  obtain ⟨e', he', x', hx', q', hq', h'⟩ := h'
  cases he.symm.trans he'
  cases hx.symm.trans hx'
  cases hq.symm.trans hq'
  exact ⟨e, he, x, hx, q, hq, checked_of_held h h'⟩

/-- **A run remote's spec accepts holds a Pearl+ run `check` accepts**, at error 0, on every device and for every prover. -/
theorem remote_checked (pp : Properties.Remote.Policy.remote.Params) (x : Properties.Remote.Policy.remote.Statement)
    (device : Party → ℕ → Capabilities) (fuel : ℕ) :
    Properties.Remote.Policy.remote.SoundFor pp x device fuel
      (InList _root_.Core.Remote.V1.tied _root_.Core.Remote.V1.ties 1 1 Checked pp.2.1) 0 :=
  soundForMono _ pp x device fuel _ _ (0 + 0) 0 (fun _ h => InList.checked h.1 h.2) (by simp)
    (soundForAnd _ pp x device fuel _ _ 0 0 (Properties.Remote.Work.remoteHolds pp x device fuel)
      (Properties.Remote.Work.remoteMembersHold pp x device fuel))

/-- **A run on site's spec accepts holds a Pearl+ run `check` accepts**, as `remote_checked`. -/
theorem onsite_checked (pp : Properties.Onsite.Wipe.onsite.Params) (x : Properties.Onsite.Wipe.onsite.Statement)
    (device : Party → ℕ → Capabilities) (fuel : ℕ) :
    Properties.Onsite.Wipe.onsite.SoundFor pp x device fuel
      (InList _root_.Core.Onsite.tied _root_.Core.Onsite.ties 2 3 Checked pp.2.2.2.1) 0 :=
  soundForMono _ pp x device fuel _ _ (0 + 0) 0 (fun _ h => InList.checked h.1 h.2) (by simp)
    (soundForAnd _ pp x device fuel _ _ 0 0 (Properties.Onsite.Shared.Work.onsiteHolds pp x device fuel)
      (Properties.Onsite.Shared.Work.onsiteMembersHold pp x device fuel))

open _root_.Pouw.PearlPlus.Sample in
/-- Where the run's W states version 2, or its fixed operands are one each, every requested tile with a ticket is good at the values
the run's openings show, or over its bound, or two of those openings collide. -/
def TilesGood (pp : RunSpec.After) (_ : Json) (run : Run) : Prop :=
  ∃ p c pl, PlanHeld pp run p c pl ∧ (wVersion c.window = .ok W_VERSION ∨ OneOperand pl.passes →
    ∀ {Q R S : Type} (H : Q → R) (s : S), ∀ k ∈ cells pl.passes, k.weight.1 ∈ pl.todo → tileCells k ≠ 0 →
      GoodCell (fun _ : S => runSalt pl.passes) (runRoot pl.passes) H s pl.passes
          (workloadOf pl.passes (· ∈ pl.todo) (runOpener c pl run)) (traceOf pl.passes (· ∈ pl.todo) (runOpener c pl run)) k ∨
        (∃ o why, runOpener c pl run k.i k.weight.1.2 = .ok o ∧
          checkTile k.p (noiseOf k.p k.weight.1.2) k.weight.1.2 o = .overInertBound why) ∨
        SelfBreak pl (runOpener c pl run))

theorem Checked.good {pp : RunSpec.After} {x : Json} {run : Run} (h : Checked pp x run) : TilesGood pp x run := by
  obtain ⟨p, c, pl, -, hP, hpl, hacc, -⟩ := h
  exact ⟨p, c, pl, hP, fun hone _ _ _ H s _ hk hdo hw =>
    opened_good H s hacc hpl rfl (hone.elim (oneOperand_of_tie hpl rfl) id) hk hdo hw⟩

/-- **The requested tiles of a run remote's spec accepts are good** (`TilesGood`), at error 0. -/
theorem remote_good (pp : Properties.Remote.Policy.remote.Params) (x : Properties.Remote.Policy.remote.Statement)
    (device : Party → ℕ → Capabilities) (fuel : ℕ) :
    Properties.Remote.Policy.remote.SoundFor pp x device fuel
      (InList _root_.Core.Remote.V1.tied _root_.Core.Remote.V1.ties 1 1 TilesGood pp.2.1) 0 :=
  soundForMono _ pp x device fuel _ _ 0 0 (fun _ => InList.mono fun _ _ _ => Checked.good) le_rfl
    (remote_checked pp x device fuel)

/-- **The requested tiles of a run on site's spec accepts are good** (`TilesGood`), at error 0. -/
theorem onsite_good (pp : Properties.Onsite.Wipe.onsite.Params) (x : Properties.Onsite.Wipe.onsite.Statement)
    (device : Party → ℕ → Capabilities) (fuel : ℕ) :
    Properties.Onsite.Wipe.onsite.SoundFor pp x device fuel
      (InList _root_.Core.Onsite.tied _root_.Core.Onsite.ties 2 3 TilesGood pp.2.2.2.1) 0 :=
  soundForMono _ pp x device fuel _ _ 0 0 (fun _ => InList.mono fun _ _ _ => Checked.good) le_rfl
    (onsite_checked pp x device fuel)

/-! ## The published number -/

/-- The run is accepted on the passes `passes`, at the sample `c` its coin's SHA-512 streams number, and its statement `x`
publishes `n`. -/
def Draws (passes : List Pass) {t : ℕ} (c : Sample passes t) (n : ℕ) (pp : RunSpec.After) (x : Json) (run : Run) : Prop :=
  ∃ p cm pl, PlanHeld pp run p cm pl ∧ Drawn passes (Protocol.inputOf p cm) (runOpener cm pl run) c n ∧
    (∃ key, drawKey pl.source pl.root = .ok key ∧ ∀ j, FlockSoundness.Randomness.uniformOn (ticketTotal (tickets passes))
      (FlockSoundness.Randomness.stream key [.str "u", .int j.1] (sampleBytes (tickets passes))) =
        some (finSigmaFinEquiv (c j)).val) ∧
    ∃ w, w.credited = n ∧ ∃ s, Flock.canon (Json.mkObj [("profile", Protocol.profileJson ⟨p.draws, pl.drawn, pl.passes.length⟩),
      ("public", Protocol.publicJson w)]) = .ok s ∧ Flock.canon x = .ok s

/-- The run is drawn at some sample and publishes some number, or its passes carry no ticket. -/
def SomeDraws (pp : RunSpec.After) (x : Json) (run : Run) : Prop :=
  (∃ (passes : List Pass) (t : ℕ) (c : Sample passes t) (n : ℕ), Draws passes c n pp x run) ∨
    ∃ p cm pl, PlanHeld pp run p cm pl ∧ ticketTotal (tickets pl.passes) = 0

theorem Checked.draws {pp : RunSpec.After} {x : Json} {run : Run} (h : Checked pp x run) : SomeDraws pp x run := by
  obtain ⟨p, cm, pl, w, hP, hpl, hacc, hw, hs⟩ := h
  by_cases hW : ticketTotal (tickets pl.passes) = 0
  · exact .inr ⟨p, cm, pl, hP, hW⟩
  obtain ⟨key, c, n, hkey, hc, hd⟩ := drawn_of_accept hpl hacc hW
  obtain ⟨-, -, -, -, ⟨-, -, w', hw', hn⟩, -⟩ := id hd
  cases hw.symm.trans hw'
  exact .inl ⟨pl.passes, _, c, n, p, cm, pl, hP, hd, ⟨key, hkey, hc⟩, w, hn, hs⟩

/-- **A run remote's spec accepts is drawn** (`SomeDraws`), at error 0. -/
theorem remote_draws (pp : Properties.Remote.Policy.remote.Params) (x : Properties.Remote.Policy.remote.Statement)
    (device : Party → ℕ → Capabilities) (fuel : ℕ) :
    Properties.Remote.Policy.remote.SoundFor pp x device fuel
      (InList _root_.Core.Remote.V1.tied _root_.Core.Remote.V1.ties 1 1 SomeDraws pp.2.1) 0 :=
  soundForMono _ pp x device fuel _ _ 0 0 (fun _ => InList.mono fun _ _ _ => Checked.draws) le_rfl
    (remote_checked pp x device fuel)

/-- **A run on site's spec accepts is drawn** (`SomeDraws`), at error 0. -/
theorem onsite_draws (pp : Properties.Onsite.Wipe.onsite.Params) (x : Properties.Onsite.Wipe.onsite.Statement)
    (device : Party → ℕ → Capabilities) (fuel : ℕ) :
    Properties.Onsite.Wipe.onsite.SoundFor pp x device fuel
      (InList _root_.Core.Onsite.tied _root_.Core.Onsite.ties 2 3 SomeDraws pp.2.2.2.1) 0 :=
  soundForMono _ pp x device fuel _ _ 0 0 (fun _ => InList.mono fun _ _ _ => Checked.draws) le_rfl
    (onsite_checked pp x device fuel)

/-- The answers a family of runs carries, one run a sample: each run's input, and the openings its files give, at W version 2
or one fixed operand each. -/
def answersOf {passes : List Pass} {t : ℕ} (run : Sample passes t → Run) : Answers passes t := fun c i opener =>
  ∃ pp p cm pl, PlanHeld pp (run c) p cm pl ∧ (wVersion cm.window = .ok W_VERSION ∨ OneOperand passes) ∧
    i = Protocol.inputOf p cm ∧ opener = runOpener cm pl (run c)

/-- **What an accepted run of either list publishes stands for good work**: `run c`, a prover's run at the sample `c`, on the passes
it committed to first and at W version 2 or `OneOperand`, overstates it with probability at most `DELTA`, or two answers collide. -/
theorem published_runs {Q R S : Type} (H : Q → R) (s : S) {passes : List Pass} {t : ℕ} (run : Sample passes t → Run) :
    Claims.Pr (fun c => ∃ n pp x, Draws passes c n pp x (run c) ∧
        (∀ p cm pl, PlanHeld pp (run c) p cm pl → wVersion cm.window = .ok W_VERSION ∨ OneOperand passes) ∧
        ¬ CreditClaim (fun _ : S => runSalt passes) (runRoot passes) H s passes (answersOf run).workload
          (answersOf run).trace n) ≤ (DELTA : ℝ) ∨ Rewound (answersOf run) := by
  refine (published_answers (answersOf run) H s ?_).imp_left fun h => (_root_.Pouw.pr_mono ?_).trans h
  · rintro c i opener pl ⟨pp, p, cm, pl', -, hone, rfl, rfl⟩ hpl rfl
    exact hone.elim (oneOperand_of_tie hpl rfl) id
  · rintro c ⟨n, pp, x, ⟨p, cm, pl, hP, hd, -⟩, hv, hn⟩
    exact ⟨n, _, _, ⟨pp, p, cm, pl, hP, hv p cm pl hP, rfl, rfl⟩, hd, hn⟩

end Verity.Constructions.PearlPlus
