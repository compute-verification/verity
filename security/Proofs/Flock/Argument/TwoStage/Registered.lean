import evidence.Reference.Flock.Spot
import Proofs.Flock.Argument.Composed
import Proofs.Flock.Argument.Run.Interact
import Proofs.Flock.Argument.Statement.Shape

/-!
# The registered protocol's run and what is taken of the registration

Core's run of `Registered.protocol` against one reply function, on the run's own coins.

* `setting_schedule_eq`, `setting_sizes`, `setting_built`, `inputs_files`: what `Registered.setting` built.
* `Total`, `Unshared`, `Registers` and one decidable `PlanAgrees`, bundled in `Fits`: what is taken of the
  registration. None is about the prover. `tabled_of_registers` and `planned_of_registers` derive the table,
  the ports and the plan of every setting the registration returns, and `child_of_setting` its `Child`.
* `selected_inj`: a selected statement fixes its block, its child and its stage-two commitment.
* `liveRun`, `RunAccepted`, `inner`, `accepted_inner`: an accepted run of the registered protocol holds an
  accepted run of Flock's own protocol for the selected child, against the reply at Flock's positions shown
  the four parent messages.
-/

set_option autoImplicit false

namespace FlockArgument

open Verity Verity.Flock.Argument Verity.Security Verity.Security.Sampled FlockSoundness FlockSoundness.Refine
open Rounds (Message History Protocol)

/-- Two schedules the executable compares equal are equal. -/
theorem schedule_eq {a b : Schedule} (h : (a == b) = true) : a = b := by
  cases a; cases b
  simp only [BEq.beq] at h
  unfold instBEqSchedule.beq at h
  simp at h
  simp [h]

variable (r : Registered)

/-- **The setting the registration sets up runs the registered schedule.** -/
theorem setting_schedule_eq {stageOne stageTwo : ByteArray} {i : Fin r.shape.blocks} {k : Fin r.shape.children}
    {s : Setting} (h : r.setting stageOne stageTwo i k = .ok s) : s.schedule = r.schedule := by
  unfold Registered.setting at h
  dsimp only at h
  split at h
  case isFalse => cases h
  split at h
  case isFalse => cases h
  obtain ⟨pub, -, h⟩ := bind_ok h
  obtain ⟨files, -, h⟩ := bind_ok h
  obtain ⟨p, -, h⟩ := bind_ok h
  split at h
  case isFalse => cases h
  obtain ⟨s', -, h⟩ := bind_ok h
  split at h
  case isFalse => cases h
  rename_i same
  cases h
  exact schedule_eq (by simpa using same)

/-- **The registration sets up only commitments of the registered sizes.** -/
theorem setting_sizes {stageOne stageTwo : ByteArray} {i : Fin r.shape.blocks} {k : Fin r.shape.children}
    {s : Setting} (h : r.setting stageOne stageTwo i k = .ok s) :
    stageOne.size = 128 * (r.shape.ones * r.shape.blocks) ∧ stageTwo.size = 128 * r.shape.twos := by
  unfold Registered.setting at h
  dsimp only at h
  split at h
  case isFalse => cases h
  rename_i one
  split at h
  case isFalse => cases h
  rename_i two
  exact ⟨by simpa using one, by simpa using two⟩

/-- **What the registered verdict accepted**: the four parent messages, the block and child they select, the
setting set up for that child, and Flock's decision on Flock's messages. -/
theorem decision_split {ms : List Message} (h : (r.decision ms).isOk = true) :
    ∃ d c m e rest stageOne first stageTwo i k s, ms = d :: c :: m :: e :: rest ∧
      toBytes d = some stageOne ∧ toBytes c = some first ∧ toBytes m = some stageTwo ∧
      r.sample first e = .ok (i, k) ∧ r.setting stageOne stageTwo i k = .ok s ∧
      (Verity.Flock.Argument.decision s rest).isOk = true := by
  cases e : r.decision ms with
  | error => rw [e] at h; cases h
  | ok =>
    unfold Registered.decision at e
    match ms, e with
    | d :: c :: m :: second :: rest, e =>
      dsimp only at e
      split at e
      case h_2 => cases e
      rename_i stageOne one
      split at e
      case h_2 => cases e
      rename_i first two
      split at e
      case h_2 => cases e
      rename_i stageTwo three
      obtain ⟨⟨i, k⟩, sampled, e⟩ := bind_ok e
      obtain ⟨s, set, e⟩ := bind_ok e
      exact ⟨d, c, m, second, rest, stageOne, first, stageTwo, i, k, s, rfl, one, two, three, sampled, set,
        by rw [e]; rfl⟩

/-! ## The settings a registration sets up -/

/-- What `Plain.inputs` returns: the plain circuit profile's tags, the circuit file, one table and no table
file. -/
theorem inputs_files {circuit pub partition program : ByteArray} {files : _root_.Flock.Witness.Inputs}
    (h : Verity.Flock.Plain.inputs circuit pub partition program = .ok files) :
    PlainTags files.tags ∧ _root_.Flock.Tags.byName? "verity/flock-circuit" = some files.tags ∧
      files.circuitFile = circuit ∧ files.count = 1 ∧ files.tables = [] := by
  unfold Verity.Flock.Plain.inputs at h
  split at h
  case h_2 => cases h
  rename_i tags named
  split at h
  case h_2 =>
    split at h
    · obtain ⟨_, thrown, -⟩ := bind_ok h
      cases thrown
    · cases h
  dsimp only at h
  split at h
  · obtain ⟨_, thrown, -⟩ := bind_ok h
    cases thrown
  · obtain ⟨_, -, h⟩ := bind_ok h
    cases h
    have : tags = _ := Option.some.inj (named.symm.trans (rfl : _root_.Flock.Tags.byName? "verity/flock-circuit" = some _))
    subst this
    exact ⟨by constructor <;> rfl, rfl, rfl, rfl, rfl⟩

/-- **What `Registered.setting` built**: the files `Plain.inputs` returns for the registration's circuit, and
`Session.setting`'s accept on a profile of those files at the one-instance subset sample. -/
theorem setting_built {stageOne stageTwo : ByteArray} {i : Fin r.shape.blocks} {k : Fin r.shape.children}
    {s : Setting} (h : r.setting stageOne stageTwo i k = .ok s) :
    ∃ pub p, Verity.Flock.Plain.inputs r.circuit pub r.partition r.program = .ok s.profile.files ∧
      Verity.Flock.Argument.setting p (Verity.Flock.Plain.subset p.population #[2 * i.val + k.val])
        r.schedule.bound = .ok s := by
  unfold Registered.setting at h
  dsimp only at h
  split at h
  case isFalse => cases h
  split at h
  case isFalse => cases h
  obtain ⟨pub, -, h⟩ := bind_ok h
  obtain ⟨files, read, h⟩ := bind_ok h
  obtain ⟨p, prepared, h⟩ := bind_ok h
  split at h
  case isFalse => cases h
  obtain ⟨s', set, h⟩ := bind_ok h
  split at h
  case isFalse => cases h
  cases h
  refine ⟨pub, p, ?_, set⟩
  have profile : p.files = files := by
    unfold Verity.Flock.Plain.prepare at prepared
    obtain ⟨_, -, prepared⟩ := bind_ok prepared
    dsimp only at prepared
    split at prepared
    case isFalse => cases prepared
    obtain ⟨_, -, prepared⟩ := bind_ok prepared
    cases prepared
    rfl
  have built : s.profile = p := by
    unfold Verity.Flock.Argument.setting at set
    obtain ⟨_, -, set⟩ := bind_ok set
    obtain ⟨_, -, set⟩ := bind_ok set
    split at set
    case h_2 => cases set
    cases set
    rfl
  rw [built, profile]
  exact read

/-- **The registration never refuses a well-sized pair of commitments**: `Registered.setting` returns a
setting for every stage-one message of `128 · ones · blocks` bytes, every stage-two message of `128 · twos`
bytes and every child. About the registration only, not about the prover. Unproved. A proof needs that
`Stmt.setupTables` accepts the public file `Rows.change` writes for every body of the registered size: the
header's JSON must parse to the same object whatever hexadecimal roots `Rows.change` substitutes, and no lemma
about `Json.parse` at symbolic string content exists. -/
def Total : Prop :=
  ∀ stageOne stageTwo : ByteArray, stageOne.size = 128 * (r.shape.ones * r.shape.blocks) →
    stageTwo.size = 128 * r.shape.twos → ∀ i k, ∃ s, r.setting stageOne stageTwo i k = .ok s

/-- **Unproved.** Says: no setting the registration returns has a public file with shared rows (header
`shared_rows`). About the registration only, not about the prover. Why it is not derived: `Plain.setup` accepts
a shared-row public file (the plain tags have `sharedRows := true`); only `Plain.verify` refuses one, in
`Refusals.after` through `ProvedScope.circuitRules` (`unshared_of_verify`); deriving it from `r.header` needs the
same missing `Json.parse` lemma as `Total`. No registration where it fails has been constructed. -/
def Unshared : Prop :=
  ∀ (stageOne stageTwo : ByteArray) (i : Fin r.shape.blocks) (k : Fin r.shape.children) (s : Setting)
    (t : _root_.Flock.Stmt), r.setting stageOne stageTwo i k = .ok s →
    Verity.Flock.Plain.setup s.profile s.sample = .ok (s.spec, t) → t.pub.tables = none

/-- **`R` is what the executable accepted of the registration's own files**: its files are the ones
`Plain.inputs` returns for the registration's circuit, partition and program, on some public file. About the
registration and `R` only, not about the prover. A hypothesis on the caller's `R`, with nothing to prove. -/
def Registers (R : Child) : Prop :=
  ∃ pub, Verity.Flock.Plain.inputs r.circuit pub r.partition r.program = .ok R.setting.profile.files

/-- The block size (`k_log`) the profile registers, which `Plain.setup` holds its statement to (`plain_kLog`). -/
def Child.kLog (c : Child) : ℕ := c.setting.profile.dimensions.2.2.1

variable {r} {R : Child}

/-- The statement of a setting the registration returns is `Stmt.setupHidden`'s at a one-unit subset sample, and
its circuit is the registered table's. -/
theorem setup_of_registers (registers : Registers r R) {stageOne stageTwo : ByteArray} {i : Fin r.shape.blocks}
    {k : Fin r.shape.children} {s : Setting} (h : r.setting stageOne stageTwo i k = .ok s) {t t' : _root_.Flock.Stmt}
    (setup : Verity.Flock.Plain.setup s.profile s.sample = .ok (s.spec, t))
    (setup' : Verity.Flock.Plain.setup R.setting.profile R.setting.sample = .ok (R.setting.spec, t')) :
    t.c = t'.c ∧ _root_.Flock.Stmt.setupHidden s.profile.files.tags s.profile.files.circuitFile
      s.profile.files.publicFile (.tree (_root_.Flock.Zk.coinSpec #[s.profile.files.tags.table]))
      s.profile.files.tables
      (some (_root_.Flock.norm (Verity.Flock.Plain.subset (2 * r.blocks) #[2 * i.val + k.val])))
      s.profile.files.partition s.profile.files.program = .ok t := by
  obtain ⟨_, _, read, -⟩ := setting_built r h
  obtain ⟨tags, named, circuit, count, tables⟩ := inputs_files read
  obtain ⟨_, read'⟩ := registers
  obtain ⟨tags', named', circuit', count', tables'⟩ := inputs_files read'
  obtain ⟨_, _, _, _, sample⟩ := Registered.setting_eq r h
  have hs := (setupHidden_of_plain tags.hidden tags.hm96 (by rw [count]) setup).1
  have hs' := (setupHidden_of_plain tags'.hidden tags'.hm96 (by rw [count']) setup').1
  have parsed := Discharge.HiddenExec.setupHidden_parseC tags.flat hs
  have parsed' := Discharge.HiddenExec.setupHidden_parseC tags'.flat hs'
  rw [Option.some.inj (named.symm.trans named'), circuit, tables, ← circuit', ← tables'] at parsed
  rw [sample] at hs
  exact ⟨Except.ok.inj (parsed.symm.trans parsed'), hs⟩

/-- **Every setting the registration returns has a table and ports**, when its public file has no shared rows:
`Statement.table` and `Table.ports` accept the statement `Plain.setup` returns for it. What they ask of the
circuit they accepted at the registered table `R`, and what they ask of the public file `Registered.setting`'s
own sample gives (`table_of_circuit`). -/
theorem tabled_of_registers (registers : Registers r R) (unshared : Unshared r) {stageOne stageTwo : ByteArray}
    {i : Fin r.shape.blocks} {k : Fin r.shape.children} {s : Setting} {t : _root_.Flock.Stmt}
    (h : r.setting stageOne stageTwo i k = .ok s)
    (setup : Verity.Flock.Plain.setup s.profile s.sample = .ok (s.spec, t)) :
    ∃ (tb : Table) (l : Security.Ports tb.circuit.Gate 1024), table t = .ok tb ∧ tb.ports = .ok l := by
  obtain ⟨_, _, _, _, _, ⟨P⟩⟩ := R.premises
  obtain ⟨circuit, hs⟩ := setup_of_registers registers h setup P.setup
  exact table_of_circuit circuit P.table (parsed_of_setupHidden P.tags.untyped
    (setupHidden_of_plain P.tags.hidden P.tags.hm96 P.count P.setup).1 P.table).2 hs
    (unshared stageOne stageTwo i k s t h setup)

/-- **The game's coins are the executable's drawing rounds at every setting the registration returns**, when they
are at the one size the registered circuit gives: `m = k_log + 3` and two claims a row of the registered table,
with two more. The commitments do not move that size (`subset_shape`). -/
theorem planned_of_registers (registers : Registers r R)
    (agrees : PlanAgrees (R.kLog + 3) R.kLog (2 * R.table.rows.length + 2)) {stageOne stageTwo : ByteArray}
    {i : Fin r.shape.blocks} {k : Fin r.shape.children} {s : Setting} (h : r.setting stageOne stageTwo i k = .ok s)
    {t : _root_.Flock.Stmt} {tb : Table} {l : Security.Ports tb.circuit.Gate 1024} {sch : _root_.Flock.Schedule}
    {m k0 : ℕ} {l₀ l₁ : Accounting.Level} {rest : List Accounting.Level} {ext : ℕ}
    (P : Premises s t tb l sch m k0 l₀ l₁ rest ext) :
    PlanAgrees P.scope.table.S.m P.scope.table.S.kLog (2 * P.scope.table.S.regions.length + 2) := by
  obtain ⟨_, _, _, _, _, ⟨P'⟩⟩ := R.premises
  obtain ⟨circuit, hs⟩ := setup_of_registers registers h P.setup P'.setup
  have positive := (parsed_of_setupHidden P.tags.untyped
    (setupHidden_of_plain P.tags.hidden P.tags.hm96 P.count P.setup).1 P.table).1
  obtain ⟨hm, regions⟩ := subset_shape positive hs
  have hk : t.c.kLog = R.kLog := (congrArg (·.kLog) circuit).trans (plain_kLog P'.tags.hidden P'.tags.hm96 P'.count P'.setup)
  have ports : t.regions.size = R.table.rows.length := by rw [regions, circuit]; exact (table_ports P'.table).symm
  have e : P.scope.table.S.regions.length = t.regions.size := by
    simp [Scope.table, Scope.statement, stmtOf, regionsOf]
  rw [e, show P.scope.table.S.m = t.m from rfl, show P.scope.table.S.kLog = t.c.kLog from rfl, hm, hk, ports]
  exact agrees

/-- **A setting the registration returns is a `Child`**, with any first message: the plain tag class, one
table and the subset sample from `Registered.setting`'s own text, the table and ports from
`tabled_of_registers`, the plan from `planned_of_registers`. Its files are the registration's circuit under the
plain profile's tags, with no table file. -/
theorem child_of_setting (registers : Registers r R) (unshared : Unshared r)
    (agrees : PlanAgrees (R.kLog + 3) R.kLog (2 * R.table.rows.length + 2)) {stageOne stageTwo : ByteArray}
    {i : Fin r.shape.blocks} {k : Fin r.shape.children} {s : Setting}
    (h : r.setting stageOne stageTwo i k = .ok s) (φ : Message) :
    ∃ c : Child, c.setting = s ∧ c.first = φ := by
  obtain ⟨pub, p, read, set⟩ := setting_built r h
  obtain ⟨tags, -, -, count, -⟩ := inputs_files read
  obtain ⟨t, sch, setup, -⟩ := setting_schedule set
  obtain ⟨tb, l, tabled, stated⟩ := tabled_of_registers registers unshared h setup
  exact ⟨{ profile := p, sample := _, bound := _, setting := s, first := φ, built := set, tags := tags,
           count := by rw [count], good := good_of_registered h, table := tb, ports := l,
           read := fun t' setup' => by
             obtain rfl : t' = t := (Prod.mk.inj (Except.ok.inj (setup'.symm.trans setup))).2
             exact tabled,
           stated := stated, plan := fun P => planned_of_registers registers agrees h P }, rfl, rfl⟩

variable (r)

/-! ## A selected statement fixes its child and its stage-two commitment -/

theorem rowBits_inj {b b' : ByteArray} (h : b.size = 128) (h' : b'.size = 128)
    (e : rowBits 1024 b = rowBits 1024 b') : b = b' := by
  apply ByteArray.ext_getElem (by omega)
  intro i hi hi'
  apply UInt8.toBitVec_inj.mp
  apply BitVec.eq_of_getLsbD_eq
  intro j hj
  have := congrFun e ⟨8 * i + j, by omega⟩
  simpa [rowBits, bitAt, show (8 * i + j) / 8 = i by omega, show (8 * i + j) % 8 = j by omega, hi, hi'] using this

theorem entry_zero {b : ByteArray} (h : b.size = 128) : entry b 0 = b := by
  apply ByteArray.ext_getElem (by simp [entry, h])
  intro i hi hi'
  simp [entry]

/-- **The statement selected for a child names the child and the stage-two commitment**: two selections that
are one statement are of one block, one child and one stage-two message. -/
theorem selected_inj {c : Chain} {blocks : ℕ} {r₁ : List ℕ} (wf : c.wellFormed = true)
    (small : ∀ p ∈ r₁, p < c.wiring.stride) {one two two' : ByteArray} (s2 : two.size = 128)
    (s2' : two'.size = 128) {i i' : Fin blocks} {k k' : Fin 2}
    (h : selected (layout c blocks r₁) one two i k = selected (layout c blocks r₁) one two' i' k') :
    i = i' ∧ k = k' ∧ two = two' := by
  have stride := c.stride_pos
  -- the child's own constant gate
  have lt : (2 * i.val + k.val) * c.wiring.stride < (c.circuit (2 * blocks)).size := by
    show _ < 2 * blocks * c.wiring.stride
    exact Nat.mul_lt_mul_of_pos_right (by omega) stride
  have own : (layout c blocks r₁).child i k ⟨_, lt⟩ := by
    show c.owner blocks ((2 * i.val + k.val) * c.wiring.stride) = some ⟨i, k⟩
    unfold Chain.owner
    simp only [Nat.mul_div_cancel _ stride, Nat.mul_mod_left, Chain.borrowed, Nat.lt_irrefl, decide_false,
      Bool.and_false, Bool.false_and, Bool.false_eq_true, ↓reduceIte]
    rw [dite_eq_left (by omega)]
    exact congrArg some (Sigma.ext (Fin.ext (by simp; omega)) (heq_of_eq (Fin.ext (by simp; omega))))
  have own' : (layout c blocks r₁).child i' k' ⟨_, lt⟩ := by
    have := congrArg (fun st => st.inside) h
    exact (congrFun this ⟨_, lt⟩).mp own
  have at_ := (c.layout_child own').1
  simp only [Nat.mul_div_cancel _ stride] at at_
  obtain rfl : i = i' := Fin.ext (by omega)
  obtain rfl : k = k' := Fin.ext (by omega)
  refine ⟨rfl, rfl, ?_⟩
  have ports : (selected (layout c blocks r₁) one two i k).ports = (selected (layout c blocks r₁) one two' i k).ports :=
    congrArg (fun st => st.ports) h
  have e1 := c.layout_ports wf small i k (fun j q => rowBits 1024 (entry one (4 * j.val + q)))
    (fun q => rowBits 1024 (entry two q))
  have e2 := c.layout_ports wf small i k (fun j q => rowBits 1024 (entry one (4 * j.val + q)))
    (fun q => rowBits 1024 (entry two' q))
  have coms := congrArg (fun l => l.map (·.2))
    (e1.symm.trans ((congrArg (fun l => l.map fun e => (e.1.gates.map Fin.val, e.2)) ports).trans e2))
  simp only [List.map_map] at coms
  have two_eq : rowBits 1024 (entry two 0) = rowBits 1024 (entry two' 0) := by
    fin_cases k <;> simpa [Chain.table, Function.comp_def] using coms
  have := rowBits_inj (by rw [entry_zero s2]; exact s2) (by rw [entry_zero s2']; exact s2') two_eq
  rwa [entry_zero s2, entry_zero s2'] at this

/-! ## The run of the registered protocol -/

/-- Core's provider for the registered verifier on the coins `c`. -/
def provider (c : r.Coins) : Rounds.Provider Ask (Except String) := fun q => .ok (r.provide c q)

/-- **Any prover against the registered verifier**: the verifier follows the protocol on the coins `c`, and
every other round is `reply`'s. -/
def liveRun (reply : Rounds.Reply Ask) (c : r.Coins) : Rounds.Reply Ask :=
  fun i round xs => if round.party = "verifier" then round.respond (provider r c) xs else reply i round xs

theorem liveRun_follows (reply : Rounds.Reply Ask) (c : r.Coins) :
    Rounds.Follows "verifier" (liveRun r reply c) := fun _ _ hr =>
  ⟨provider r c, funext fun _ => ite_eq_left hr⟩

/-- **The registered protocol's run ends with the verdict one.** A run that throws, omits a message, sends a
malformed one or selects no block is not accepted. -/
def RunAccepted (reply : Rounds.Reply Ask) (c : r.Coins) : Prop :=
  ∃ h, Protocol.interact r.protocol (liveRun r reply c) = .ok h ∧ h[r.last]?.join = some [true]

/-- The round of the stage-one commitment. -/
def roundOne : Rounds.Round Ask := ⟨"prover", [], .ask (.reply 0), fun m _ => some m, false⟩

/-- The round of the stage-two commitment. -/
def roundTwo : Rounds.Round Ask :=
  Rounds.reply "prover" (.reply 2) 1 fun x _ => some x

/-- **The prover of Flock's rounds inside a run**: `reply` at Flock's positions, shown the four parent
messages and Flock's earlier ones, as `interactionFrom [0, 1, 2, 3] 4` shows them. -/
def inner (reply : Rounds.Reply Ask) (parent : List Message) : Rounds.Reply Ask :=
  fun i _ xs => reply (4 + i) (Turn.reply.round [0, 1, 2, 3] 4 i) (parent ++ xs)

theorem protocol_turn {k : ℕ} {t : Turn} (ht : r.schedule.turns[k]? = some t) :
    r.protocol[4 + k]? = some (t.round [0, 1, 2, 3] 4 k) := by
  have lt : k < r.schedule.turns.length := (List.getElem?_eq_some_iff.mp ht).1
  show (_ :: _ :: _ :: _ :: (interactionFrom [0, 1, 2, 3] 4 r.schedule.turns ++ [_]))[4 + k]? = _
  rw [Nat.add_comm 4 k]
  simp only [List.getElem?_cons_succ]
  rw [List.getElem?_append_left (by rw [interaction_length]; exact lt)]
  simp [interactionFrom, List.getElem?_map, List.getElem?_zipIdx, ht]


theorem dispatch_some {rd : Rounds.Round Ask} {f : List Message → Except String (Option Message)}
    {read : ℕ → Option Message} {xs : List Message} (e : rd.dependencies.mapM read = some xs) :
    rd.dispatch f read = f xs := by
  unfold Rounds.Round.dispatch
  rw [e]

/-- The registered verifier's coins at Flock's positions are Flock's coins. -/
theorem provide_flock (c : r.Coins) (k : ℕ) : r.provide c (Ask.coins (4 + k)) = c.2.2.at k := by
  rw [Nat.add_comm]
  show c.2.2.provide 4 (Ask.coins (k + 4)) = _
  simp [Coins.provide]

theorem map_shift (get : ℕ → Message) (k : ℕ) :
    (List.range' 4 k).map get = (List.range' 0 k).map fun j => get (4 + j) := by
  simp [List.range'_eq_map_range, Function.comp_def]

/-- **An accepted run of the registered protocol holds an accepted run of Flock's own protocol.** If the run
against `reply` on the coins `c` ends with the verdict one, then: `reply` sent a stage-one commitment `d` and,
shown the first challenge, a stage-two commitment `m`; the two challenges select a block and a child; the
registration sets up a setting `s` for that child on the two commitments; and Flock's protocol for `s`,
against `reply` at Flock's positions shown those four messages (`inner`), is accepted on any first message
and live coins that give the verifier the coins `c` gives it. -/
theorem accepted_inner {reply : Rounds.Reply Ask} {c : r.Coins} (acc : RunAccepted r reply c) :
    ∃ d m stageOne first stageTwo i k s,
      reply 0 roundOne [] = .ok (some d) ∧ reply 2 roundTwo [List.ofFn c.1] = .ok (some m) ∧
      toBytes d = some stageOne ∧ toBytes (List.ofFn c.1) = some first ∧ toBytes m = some stageTwo ∧
      r.sample first [c.2.1] = .ok (i, k) ∧ r.setting stageOne stageTwo i k = .ok s ∧
      ∀ (φ : Message) (ω : Live s),
        (∀ j bits, r.schedule.turns[j]? = some (.coins bits) → c.2.2.at j = coinAt s φ ω j) →
        Accepted s (runAt s φ (inner reply [d, List.ofFn c.1, m, [c.2.1]]) ω) := by
  obtain ⟨h, ran, one⟩ := acc
  have honest := liveRun_follows r reply c
  obtain ⟨g, length, shape⟩ := r.protocol_eq
  have ran' := ran
  rw [shape] at ran'
  obtain ⟨ms, read, ok⟩ := (Rounds.verdict_one_of honest ran').mp (length ▸ one)
  obtain ⟨d, cm, m, e, rest, stageOne, first, stageTwo, i, k, s, rfl, hd, hc, hm, sampled, set, decided⟩ :=
    decision_split r ok
  have sched := setting_schedule_eq r set
  -- every message the verdict reads arrived
  let get : ℕ → Message := fun j => (h[j]?.join).getD []
  have len : r.reads.length = 4 + r.schedule.turns.length := by simp [Registered.reads]; omega
  have index : ∀ j (lt : j < r.reads.length), r.reads[j] = j := by
    intro j lt
    have at_ : r.reads[j]? = some j := by
      unfold Registered.reads
      rw [List.getElem?_append]
      split
      · next small =>
        have : j < 4 := by simpa using small
        interval_cases j <;> rfl
      · next big =>
        have : 4 ≤ j := by simpa using big
        rw [List.getElem?_range' (by simp at big ⊢; omega)]
        simp; omega
    exact Option.some.inj ((List.getElem?_eq_getElem lt).symm.trans at_)
  have hget : ∀ j, j < 4 + r.schedule.turns.length → h[j]?.join = some (get j) := by
    intro j lt
    obtain ⟨x, hx, -⟩ := Rounds.mapM_get read j (by omega)
    rw [index j (by omega)] at hx
    simp [get, hx]
  have all : r.reads.mapM (fun i => h[i]?.join) = some (r.reads.map get) :=
    mapM_some get fun a ha => hget a (by
      obtain ⟨j, lt, rfl⟩ := List.getElem_of_mem ha
      rw [index j lt]; omega)
  have eq := Option.some.inj (read.symm.trans all)
  simp only [Registered.reads, List.map_cons, List.cons_append, List.nil_append,
    List.cons.injEq] at eq
  obtain ⟨rfl, rfl, rfl, rfl, rfl⟩ := eq
  -- the four parent messages
  obtain ⟨x0, sent0, at0⟩ := Rounds.interact_entry ran (k := 0) (r := roundOne) rfl
  obtain ⟨x1, sent1, at1⟩ := Rounds.interact_entry ran (k := 1)
    (r := Rounds.challenge "verifier" [0] (.coins 1, 8 * SPOT.challengeBytes r.blocks 1)) rfl
  obtain ⟨x2, sent2, at2⟩ := Rounds.interact_entry ran (k := 2) (r := roundTwo) rfl
  obtain ⟨x3, sent3, at3⟩ := Rounds.interact_entry ran (k := 3)
    (r := Rounds.challenge "verifier" [2] (.coins 3, 1)) rfl
  have g0 := hget 0 (by omega)
  have g1 := hget 1 (by omega)
  have g2 := hget 2 (by omega)
  have g3 := hget 3 (by omega)
  rw [at0, Option.join_some] at g0
  rw [at1, Option.join_some] at g1
  rw [at2, Option.join_some] at g2
  rw [at3, Option.join_some] at g3
  subst g0 g1 g2 g3
  have s0 : reply 0 roundOne [] = .ok (some (get 0)) := by
    simpa [Rounds.Round.dispatch, liveRun, roundOne] using sent0
  have s1 : get 1 = List.ofFn c.1 := by
    have := sent1
    simp [Rounds.Round.dispatch, liveRun, Rounds.challenge, Rounds.Round.respond, Rounds.PrivateInput.respond, provider,
      Registered.provide, at0, bind, Except.bind, pure, Except.pure] at this
    exact this.symm
  have s3 : get 3 = [c.2.1] := by
    have := sent3
    simp [Rounds.Round.dispatch, liveRun, Rounds.challenge, Rounds.Round.respond, Rounds.PrivateInput.respond, provider,
      Registered.provide, at2, bind, Except.bind, pure, Except.pure] at this
    exact this.symm
  have s2 : reply 2 roundTwo [get 1] = .ok (some (get 2)) := by
    have deps : roundTwo.dependencies = [1] := rfl
    have party : roundTwo.party = "prover" := rfl
    simpa [Rounds.Round.dispatch, liveRun, deps, party, at1] using sent2
  refine ⟨get 0, get 2, stageOne, first, stageTwo, i, k, s, s0, s1 ▸ s2, hd, s1 ▸ hc, hm, s3 ▸ sampled, set, ?_⟩
  intro φ ω agree
  rw [← s1, ← s3]
  have turns : s.schedule.turns = r.schedule.turns := by rw [sched]
  let m' : History := ((List.range r.schedule.turns.length).map fun j => some (get (4 + j))).toArray.push
    (some [true])
  have at' : ∀ j, j < r.schedule.turns.length → m'[j]? = some (some (get (4 + j))) := by
    intro j lt
    simp [m', List.getElem?_append_left, lt]
  have plen : (protocol s).length = r.schedule.turns.length + 1 := by
    simp [protocol, argument, interaction, interaction_length, turns]
  refine ⟨m', Rounds.interact_of_entries argument_valid (by simp [m', plen]) (fun k lt => ?_), by simp [m', turns]⟩
  by_cases hk : k < r.schedule.turns.length
  · obtain ⟨t, ht⟩ : ∃ t, r.schedule.turns[k]? = some t := ⟨_, List.getElem?_eq_getElem hk⟩
    obtain ⟨_, own⟩ := List.getElem?_eq_some_iff.mp (protocol_getElem? (s := s) (turns ▸ ht))
    obtain ⟨x, sent, at_⟩ := Rounds.interact_entry ran (protocol_turn r ht)
    have gx := hget (4 + k) (by omega)
    rw [at_, Option.join_some] at gx
    subst gx
    rw [own]
    refine ⟨some (get (4 + k)), ?_, at' k hk⟩
    have rd : (t.round [] 0 k).dependencies.mapM (fun i => if i < k then m'[i]?.join else none) =
        some ((t.round [] 0 k).dependencies.map fun j => get (4 + j)) :=
      mapM_some _ fun a ha => by
        have small : a < k := by
          cases t with
          | reply => simpa [Turn.round] using ha
          | coins bits => simpa using before_lt (by simpa [Turn.round] using ha)
        rw [ite_eq_left small, at' a (by omega)]; rfl
    have rd' : (t.round [0, 1, 2, 3] 4 k).dependencies.mapM (fun i => if i < 4 + k then h[i]?.join else none) =
        some ((t.round [0, 1, 2, 3] 4 k).dependencies.map get) :=
      mapM_some _ fun a ha => by
        have small : a < 4 + k := by
          cases t with
          | reply =>
            have := ha
            simp only [Turn.round, List.mem_append, List.mem_range'_1] at this
            rcases this with old | new
            · simp at old; omega
            · omega
          | coins bits => exact before_lt (by simpa [Turn.round] using ha)
        rw [ite_eq_left small, hget a (by omega)]
    rw [dispatch_some rd]
    rw [dispatch_some rd'] at sent
    cases t with
    | reply =>
      have same : [get 0, get 1, get 2, get 3] ++ ((Turn.reply.round [] 0 k).dependencies.map fun j => get (4 + j)) =
          (Turn.reply.round [0, 1, 2, 3] 4 k).dependencies.map get := by
        simp [Turn.round, map_shift]
      show (if "prover" = "verifier" then _ else inner reply _ k _ _) = _
      rw [ite_eq_right (by decide)]
      unfold inner
      rw [same]
      exact sent
    | coins bits =>
      have mine : (liveRun r reply c (4 + k) (Turn.round [0, 1, 2, 3] 4 k (.coins bits)))
          ((Turn.round [0, 1, 2, 3] 4 k (.coins bits)).dependencies.map get) =
          .ok ((r.provide c (Ask.coins (4 + k))).bind fun x => if x.length = bits then some x else none) := rfl
      rw [mine, provide_flock, agree k bits ht] at sent
      show (.ok ((coinAt s φ ω (0 + k)).bind fun x => if x.length = bits then some x else none) :
        Except String (Option Message)) = _
      rw [Nat.zero_add]
      exact sent
  · obtain rfl : k = r.schedule.turns.length := by omega
    have own : (protocol s)[r.schedule.turns.length]? =
        some (Rounds.verdict "verifier" (List.range s.schedule.turns.length) fun ms => (decision s ms).isOk) := by
      unfold protocol argument
      rw [List.getElem?_append_right (by simp [interaction, interaction_length, turns])]
      simp [interaction, interaction_length, turns]
    obtain ⟨_, own⟩ := List.getElem?_eq_some_iff.mp own
    rw [own]
    refine ⟨some [true], ?_, by simp [m']⟩
    have rd : (List.range s.schedule.turns.length).mapM
        (fun i => if i < r.schedule.turns.length then m'[i]?.join else none) =
        some ((List.range s.schedule.turns.length).map fun j => get (4 + j)) :=
      mapM_some _ fun a ha => by
        have small : a < r.schedule.turns.length := by simpa [turns] using ha
        rw [ite_eq_left small, at' a small]; rfl
    refine (dispatch_some (rd := Rounds.verdict "verifier" (List.range s.schedule.turns.length)
      fun ms => (decision s ms).isOk) rd).trans ?_
    have value : ((List.range s.schedule.turns.length).map fun j => get (4 + j)) =
        (List.range' 4 r.schedule.turns.length).map get := by
      rw [map_shift, turns, List.range_eq_range']
    show (.ok (some [(decision s _).isOk]) : Except String (Option Message)) = _
    rw [value, decided]

/-- **What the theorems here take of a registration `r` and what the executable accepted of its registered
table `R`**: the registration has the table's blocks (`size`), sixteen of them (`sixteen`); `Total` and
`Unshared`, both unproved; `Registers`; and `plan`, one decidable fact of two numbers of `R`, its `k_log` and
its rows (`planAgrees_25_22_8` is it at 22 and 3). None is about the prover. -/
structure Fits (R : Child) (r : Registered) : Prop where
  size : r.blocks = R.table.population / 2
  sixteen : R.table.population / 2 = 16
  total : Total r
  unshared : Unshared r
  registers : Registers r R
  plan : PlanAgrees (R.kLog + 3) R.kLog (2 * R.table.rows.length + 2)

end FlockArgument
