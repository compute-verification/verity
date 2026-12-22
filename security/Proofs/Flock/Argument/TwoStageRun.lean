import Proofs.Flock.Argument.Composed
import Proofs.Flock.Argument.Numbers
import Proofs.Flock.Argument.Run.Interact
import evidence.Constructions.Flock.Challenge

/-!
# Two-stage SPOT over Flock at the registered protocol's run

`two_stage_registered` (`Composed.lean`) is about the abstract two-stage interaction, whose prover fixes its
stage-two commitment for each block. This module is about Core's run of `Registered.protocol` against one reply
function, on the run's own coins: the first challenge, the second, and Flock's.

* `accepted_inner`: an accepted run of the registered protocol holds an accepted run of Flock's own protocol for
  the selected child, against the reply at Flock's positions shown the four parent messages (`inner`).
* `fibre`: the abstract prover a reply is once the first challenge's unread bits are fixed; `fibre_accepted`:
  on an accepted run its commitments are the bytes the reply sent.
* `Total`, `Tabled`, `Planned`, `Registers`, bundled in `Fits`: what is taken of the registration. Each
  quantifies over every setting the registration returns and none is about the prover. `child_of_setting`
  derives a `Child` from them for every such setting.
* `two_stage_fibre`: `BoundOn` of the run's verdict in one fibre, the unread bits and Flock's first message fixed.
* `glue_bijective`, `runCoins_bijective`: the run's coins are a block, the unread bits, a child, Flock's first
  message and the selected instance's live coins, each once.
* `two_stage_run`: the headline, over the uniform coins of the run.
-/

set_option autoImplicit false

namespace Verity.Security.Sampled.Extracted

variable {A R B Q : Type} {Op : Nat → Type} {Blind : Type} {width : Nat} {s : SPOT.SamplingDesign A R B}
  {D : CircuitDescription Op} {commit : Commitment Blind width} {eval : ∀ {n}, Op n → Bits n → Bool}
  {x : Extracted s Q D commit eval}

/-- **`Bounded` holds of every event inside the accepting one.** Both of its counts are of runs the event
holds on. Candidate for Core's `Extracted.lean`. -/
theorem Bounded.of_accepted {parent : B → D.Gate → Prop} {harmful : (B → Bool) → Prop} {ε : ErrorRate}
    {trials : List Q} {one : List (Entry D.Gate width)} {two : A → List (Entry D.Gate width)}
    {accepted accepted' : (A × R) × Q → Prop} {K : Nat}
    (h : x.Bounded parent harmful ε trials one two accepted K) (sub : ∀ u, accepted' u → accepted u) :
    x.Bounded parent harmful ε trials one two accepted' K := by
  obtain ⟨β, small, explained, survive⟩ := h
  exact ⟨β, small, Nat.le_trans (hits.mono _ fun u hu => ⟨sub u hu.1, hu.2⟩) explained,
    survive.imp id fun le => Nat.le_trans (hits.mono _ sub) le⟩

end Verity.Security.Sampled.Extracted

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
bytes and every child. About the registration only, not about the prover. Unproved; it holds on every run the
driver has executed. A proof needs the setup's independence of the commitments' content: it cuts them by length,
hashes them into roots and writes the roots into the header, so the long part is the JSON parse of a header
with symbolic hexadecimal roots. -/
def Total : Prop :=
  ∀ stageOne stageTwo : ByteArray, stageOne.size = 128 * (r.shape.ones * r.shape.blocks) →
    stageTwo.size = 128 * r.shape.twos → ∀ i k, ∃ s, r.setting stageOne stageTwo i k = .ok s

/-- **Every setting the registration returns has a table and ports**: on the statement `Plain.setup` returns
for it, `Statement.table` and `Table.ports` accept. About the registration and the evidence map only, not about
the prover. Unproved. A proof needs the forward direction of `Table.read`, of which `parsed_of_table`
(`Statement/Parse.lean`) is the backward one. -/
def Tabled : Prop :=
  ∀ (stageOne stageTwo : ByteArray) (i : Fin r.shape.blocks) (k : Fin r.shape.children) (s : Setting)
    (t : _root_.Flock.Stmt), r.setting stageOne stageTwo i k = .ok s →
    Verity.Flock.Plain.setup s.profile s.sample = .ok (s.spec, t) →
    ∃ (tb : Table) (l : Security.Ports tb.circuit.Gate 1024), table t = .ok tb ∧ tb.ports = .ok l

/-- **The game's coins are the executable's drawing rounds at every setting the registration returns**
(`PlanAgrees`). About the registration only, not about the prover. Unproved. A proof needs one `decide` at the
registered shape, once the shape is shown independent of the commitments. -/
def Planned : Prop :=
  ∀ (stageOne stageTwo : ByteArray) (i : Fin r.shape.blocks) (k : Fin r.shape.children) (s : Setting),
    r.setting stageOne stageTwo i k = .ok s →
    ∀ {t : _root_.Flock.Stmt} {tb : Table} {l : Security.Ports tb.circuit.Gate 1024}
      {sch : _root_.Flock.Schedule} {m k0 : ℕ} {l₀ l₁ : Accounting.Level} {rest : List Accounting.Level} {ext : ℕ}
      (P : Premises s t tb l sch m k0 l₀ l₁ rest ext),
      PlanAgrees P.scope.table.S.m P.scope.table.S.kLog (2 * P.scope.table.S.regions.length + 2)

/-- **`R` is what the executable accepted of the registration's own files**: its files are the ones
`Plain.inputs` returns for the registration's circuit, partition and program, on some public file. About the
registration and `R` only, not about the prover. A hypothesis on the caller's `R`, with nothing to prove. -/
def Registers (R : Child) : Prop :=
  ∃ pub, Verity.Flock.Plain.inputs r.circuit pub r.partition r.program = .ok R.setting.profile.files

/-- **A setting the registration returns is a `Child`**, with any first message: the plain tag class, one
table and the subset sample from `Registered.setting`'s own text, the table and ports from `Tabled`, the plan
from `Planned`. Its files are the registration's circuit under the plain profile's tags, with no table file. -/
theorem child_of_setting (tabled : Tabled r) (planned : Planned r) {stageOne stageTwo : ByteArray}
    {i : Fin r.shape.blocks} {k : Fin r.shape.children} {s : Setting}
    (h : r.setting stageOne stageTwo i k = .ok s) (φ : Message) :
    ∃ c : Child, c.setting = s ∧ c.first = φ := by
  obtain ⟨pub, p, read, set⟩ := setting_built r h
  obtain ⟨tags, -, -, count, -⟩ := inputs_files read
  obtain ⟨t, sch, setup, -⟩ := setting_schedule set
  obtain ⟨tb, l, tabled, stated⟩ := tabled stageOne stageTwo i k s t h setup
  exact ⟨{ profile := p, sample := _, bound := _, setting := s, first := φ, built := set, tags := tags,
           count := by rw [count], good := good_of_registered h, table := tb, ports := l,
           read := fun t' setup' => by
             obtain rfl : t' = t := (Prod.mk.inj (Except.ok.inj (setup'.symm.trans setup))).2
             exact tabled,
           stated := stated, plan := fun P => planned stageOne stageTwo i k s h P }, rfl, rfl⟩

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
    show c.owner blocks ((2 * i.val + k.val) * c.wiring.stride) = some (i, k)
    unfold Chain.owner
    simp only [Nat.mul_div_cancel _ stride, Nat.mul_mod_left, Chain.borrowed, Nat.lt_irrefl, decide_false,
      Bool.and_false, Bool.false_and, Bool.false_eq_true, ↓reduceIte]
    rw [dite_eq_left (by omega)]
    exact congrArg some (Prod.ext (Fin.ext (by simp; omega)) (Fin.ext (by simp; omega)))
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
  ⟨"prover", [1], .ask (.reply 2), fun x xs => xs.head?.bind ((fun x _ => some x) x), false⟩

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

theorem mapM_some {α β : Type} {f : α → Option β} (g : α → β) : ∀ {l : List α}, (∀ a ∈ l, f a = some (g a)) →
    l.mapM f = some (l.map g)
  | [], _ => rfl
  | a :: l, h => by
    rw [List.mapM_cons, h a (List.mem_cons_self ..), mapM_some g fun b hb => h b (List.mem_cons_of_mem _ hb)]
    rfl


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
    (r := Rounds.challenge "verifier" [0] (.coins 1)) rfl
  obtain ⟨x2, sent2, at2⟩ := Rounds.interact_entry ran (k := 2) (r := roundTwo) rfl
  obtain ⟨x3, sent3, at3⟩ := Rounds.interact_entry ran (k := 3)
    (r := Rounds.challenge "verifier" [2] (.coins 3)) rfl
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
    simp [Rounds.Round.dispatch, liveRun, Rounds.challenge, Rounds.Round.respond, provider, Registered.provide,
      at0] at this
    exact this.symm
  have s3 : get 3 = [c.2.1] := by
    have := sent3
    simp [Rounds.Round.dispatch, liveRun, Rounds.challenge, Rounds.Round.respond, provider, Registered.provide,
      at2] at this
    exact this.symm
  have s2 : reply 2 roundTwo [get 1] = .ok (some (get 2)) := by
    simpa [Rounds.Round.dispatch, liveRun, roundTwo, at1] using sent2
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

/-! ## Flock's coins inside the registered run -/

theorem ofFn_bitsOf {n : ℕ} {msg : Message} (h : msg.length = n) : List.ofFn (bitsOf (n := n) (some msg)) = msg := by
  apply List.ext_getElem (by simp [h])
  intro i h1 h2
  simp [bitsOf, List.getD_eq_getElem?_getD, List.getElem?_eq_getElem h2]

theorem mem_coinTurns {sch : Schedule} {i b : ℕ} :
    (i, b) ∈ sch.coinTurns ↔ sch.turns[i]? = some (.coins b) := by
  unfold Schedule.coinTurns
  rw [List.mem_filterMap]
  constructor
  · rintro ⟨⟨t, j⟩, mem, eq⟩
    rw [List.mk_mem_zipIdx_iff_getElem?] at mem
    cases t with
    | reply => cases eq
    | coins bits => cases eq; exact mem
  · intro h
    exact ⟨(.coins b, i), List.mk_mem_zipIdx_iff_getElem?.mpr h, rfl⟩

/-- **A first message and live coins of a setting as coins of a schedule**: at each coin turn, the bits the
setting's verifier is given at that position. -/
def glue (sch : Schedule) (s : Setting) (φ : Message) (ω : Live s) : Coins sch :=
  fun j => bitsOf (coinAt s φ ω (sch.coinTurns.get j).1)

theorem findSome?_const {α β : Type} {f : α → Option β} {y : β} : ∀ {l : List α}, (∃ x ∈ l, f x = some y) →
    (∀ x ∈ l, f x = none ∨ f x = some y) → l.findSome? f = some y
  | [], ⟨_, mem, _⟩, _ => by cases mem
  | a :: l, ex, all => by
    rw [List.findSome?_cons]
    rcases all a (List.mem_cons_self ..) with none | some
    · rw [none]
      obtain ⟨x, mem, fx⟩ := ex
      rcases List.mem_cons.mp mem with rfl | later
      · rw [none] at fx; cases fx
      · exact findSome?_const ⟨x, later, fx⟩ fun b hb => all b (List.mem_cons_of_mem _ hb)
    · rw [some]

/-- **The glued coins give the verifier what the setting's coins give it**, at every coin turn whose message
has the turn's width. -/
theorem glue_at {sch : Schedule} {s : Setting} {φ : Message} {ω : Live s} {i bits : ℕ} {msg : Message}
    (ht : sch.turns[i]? = some (.coins bits)) (at_ : coinAt s φ ω i = some msg) (len : msg.length = bits) :
    (glue sch s φ ω).at i = coinAt s φ ω i := by
  obtain ⟨k, hk⟩ := List.get_of_mem (mem_coinTurns.mpr ht)
  have read : ∀ pr : ℕ × ℕ, pr = (i, bits) → List.ofFn (bitsOf (n := pr.2) (coinAt s φ ω pr.1)) = msg := by
    rintro _ rfl
    rw [at_]
    exact ofFn_bitsOf len
  unfold Coins.at
  rw [at_]
  refine findSome?_const ⟨k, List.mem_finRange k, ?_⟩ fun k' _ => ?_
  · rw [ite_eq_left (by rw [hk])]
    exact congrArg some (read _ hk)
  · by_cases pos : (sch.coinTurns.get k').1 = i
    · right
      rw [ite_eq_left pos]
      have mem : ((sch.coinTurns.get k').1, (sch.coinTurns.get k').2) ∈ sch.coinTurns := List.get_mem ..
      rw [mem_coinTurns, pos, ht] at mem
      have w : (sch.coinTurns.get k').2 = bits := by
        have := Option.some.inj mem; cases this; rfl
      exact congrArg some (read _ (Prod.ext pos w))
    · left; rw [ite_eq_right pos]

theorem message_length : ∀ (L : List (Fin 2 × ℕ)) (ω : RoundCoins L) (j : ℕ) (hj : j < L.length),
    ∃ msg, RoundCoins.message L ω j = some msg ∧ msg.length = 128 * (L[j]).2
  | [], _, _, hj => absurd hj (by simp)
  | _ :: _, ω, 0, _ => ⟨_, rfl, by simp⟩
  | _ :: L, ω, j + 1, hj => by simpa [RoundCoins.message] using message_length L ω.2 j (by simpa using hj)

/-- **Every coin turn's message has the turn's width**, for a setting whose schedule has the session's two
points and width and a first message of `8 · 320 − 1` bits. -/
theorem coin_length {s : Setting} (hp : s.schedule.points = 2) (hw : s.schedule.mPts = s.spec.mPts) {φ : Message}
    (hφ : φ.length = 8 * 320 - 1) (ω : Live s) {i bits : ℕ} (ht : s.schedule.turns[i]? = some (.coins bits)) :
    ∃ msg, coinAt s φ ω i = some msg ∧ msg.length = bits := by
  have total := turns_length (s := s)
  have lt : i < s.schedule.turns.length := (List.getElem?_eq_some_iff.mp ht).1
  by_cases small : i < 5
  · rw [turns_eq hp hw] at ht
    interval_cases i <;> simp at ht
    · subst ht; exact ⟨φ, by simp [coinAt], hφ⟩
    · subst ht; exact ⟨List.ofFn ω.1, by simp [coinAt], by simp⟩
  · rcases Nat.even_or_odd' (i - 5) with ⟨j, even | odd⟩
    · obtain rfl : i = 5 + 2 * j := by omega
      by_cases hj : j < (rounds s).length
      · rw [(turns_round hp hw hj).1] at ht; cases ht
      · obtain rfl : j = (rounds s).length := by omega
        rw [(turns_frames hp hw).1] at ht; cases ht
    · obtain rfl : i = 6 + 2 * j := by omega
      by_cases hj : j < (rounds s).length
      · rw [(turns_round hp hw hj).2] at ht
        cases ht
        obtain ⟨msg, at_, len⟩ := message_length (rounds s) ω.2 j hj
        refine ⟨msg, ?_, len⟩
        unfold coinAt
        rw [ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_left (by omega), show (6 + 2 * j - 6) / 2 = j by omega]
        exact at_
      · obtain rfl : j = (rounds s).length := by omega
        rw [(turns_frames hp hw).2] at ht; cases ht


/-! ## The glued coins are all of the schedule's coins, each once -/

theorem message_inj : ∀ (L : List (Fin 2 × ℕ)) (ω ω' : RoundCoins L),
    (∀ j, j < L.length → RoundCoins.message L ω j = RoundCoins.message L ω' j) → ω = ω'
  | [], _, _, _ => rfl
  | _ :: L, ω, ω', h => by
    have head := Option.some.inj (h 0 (by simp))
    have tail := message_inj L ω.2 ω'.2 fun j hj => h (j + 1) (by simpa using hj)
    exact Prod.ext (List.ofFn_injective head) tail

/-- The widths of a schedule's coin turns, in order. -/
def widths (ts : List Turn) : List ℕ := ts.filterMap fun
  | .coins b => some b
  | .reply => none

theorem coinTurns_widths (sch : Schedule) : sch.coinTurns.map (·.2) = widths sch.turns := by
  have gen : ∀ (ts : List Turn) (k : ℕ), ((ts.zipIdx k).filterMap fun
      | (Turn.coins bits, i) => some (i, bits)
      | _ => none).map (·.2) = widths ts := by
    intro ts
    induction ts with
    | nil => intro k; rfl
    | cons t ts ih =>
      intro k
      cases t with
      | reply => simpa [widths, List.zipIdx_cons] using ih (k + 1)
      | coins b => simpa [widths, List.zipIdx_cons] using ih (k + 1)
  exact gen _ 0

theorem widths_rounds (L : List (Fin 2 × ℕ)) :
    widths (L.flatMap fun r => [Turn.reply, .coins (128 * r.2)]) = L.map fun r => 128 * r.2 := by
  induction L with
  | nil => rfl
  | cons r L ih => simpa [widths, List.flatMap_cons] using ih

theorem card_coinBits : ∀ L : List ℕ, Fintype.card (CoinBits L) = 2 ^ (L.map (128 * ·)).sum
  | [] => by show Fintype.card Unit = _; simp
  | n :: L => by
    show Fintype.card ((Fin (128 * n) → Bool) × CoinBits L) = _
    rw [Fintype.card_prod, card_coinBits L]
    simp [pow_add]

theorem card_coins (sch : Schedule) : Fintype.card (Coins sch) = 2 ^ (widths sch.turns).sum := by
  rw [← coinTurns_widths]
  show Fintype.card ((k : Fin sch.coinTurns.length) → Fin (sch.coinTurns.get k).2 → Bool) = _
  rw [Fintype.card_pi]
  simp only [Fintype.card_pi, Fintype.card_bool, Finset.prod_const, Finset.card_univ, Fintype.card_fin]
  have pows : ∀ l : List (ℕ × ℕ), ((l.map fun x => 2 ^ x.2).prod : ℕ) = 2 ^ (l.map (·.2)).sum := by
    intro l
    induction l with
    | nil => rfl
    | cons x l ih => simp [ih, pow_add]
  rw [← pows]
  exact Fin.prod_univ_fun_getElem sch.coinTurns fun x => 2 ^ x.2

/-- **A first message and the live coins are the schedule's coins, each once.** -/
theorem glue_bijective {s : Setting} (hp : s.schedule.points = 2) (hw : s.schedule.mPts = s.spec.mPts) :
    Function.Bijective fun x : Bits (8 * 320 - 1) × Live s => glue s.schedule s (List.ofFn x.1) x.2 := by
  refine (Fintype.bijective_iff_injective_and_card _).mpr ⟨?_, ?_⟩
  · rintro ⟨φ, w₁⟩ ⟨φ', w₂⟩ e
    have same : ∀ i bits, s.schedule.turns[i]? = some (.coins bits) →
        coinAt s (List.ofFn φ) w₁ i = coinAt s (List.ofFn φ') w₂ i := by
      intro i bits ht
      obtain ⟨m₁, a₁, l₁⟩ := coin_length hp hw (φ := List.ofFn φ) List.length_ofFn w₁ ht
      obtain ⟨m₂, a₂, l₂⟩ := coin_length hp hw (φ := List.ofFn φ') List.length_ofFn w₂ ht
      rw [← glue_at ht a₁ l₁, ← glue_at ht a₂ l₂]
      exact congrArg (fun c => Coins.at c i) e
    have turns := turns_eq hp hw
    have one := same 1 _ (by rw [turns]; rfl)
    have three := same 3 _ (by rw [turns]; rfl)
    have c1 : ∀ (f : Message) (w : Live s), coinAt s f w 1 = some f := fun _ _ => by simp [coinAt]
    have c3 : ∀ (f : Message) (w : Live s), coinAt s f w 3 = some (List.ofFn w.1) := fun _ _ => by simp [coinAt]
    rw [c1, c1] at one
    rw [c3, c3] at three
    obtain rfl : φ = φ' := List.ofFn_injective (Option.some.inj one)
    have link : w₁.1 = w₂.1 := List.ofFn_injective (Option.some.inj three)
    have rest : w₁.2 = w₂.2 := message_inj (rounds s) _ _ fun j hj => by
      have := same (6 + 2 * j) _ (turns_round hp hw hj).2
      unfold coinAt at this
      rw [ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_left (by omega),
        ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_left (by omega),
        show (6 + 2 * j - 6) / 2 = j by omega] at this
      exact this
    exact Prod.ext rfl (Prod.ext link rest)
  · rw [card_coins, turns_eq hp hw, Fintype.card_prod, Fintype.card_prod]
    have rounds_card : Fintype.card (RoundCoins (rounds s)) = 2 ^ ((rounds s).map fun r => 128 * r.2).sum := by
      show Fintype.card (CoinBits ((rounds s).map (·.2))) = _
      rw [card_coinBits, List.map_map]
      rfl
    rw [rounds_card]
    have := widths_rounds (rounds s)
    simp only [widths] at this
    simp only [widths, List.filterMap_append, this]
    simp only [Fintype.card_pi, Fintype.card_bool, Finset.prod_const, Finset.card_univ, Fintype.card_fin,
      List.filterMap_cons, List.filterMap_nil, List.cons_append, List.nil_append, List.sum_cons, List.sum_append,
      List.sum_nil, pow_add, Nat.add_zero]

/-! ## The fibre of one residue -/

/-- `m` zero bytes. -/
def zeros (m : ℕ) : ByteArray := ⟨Array.replicate m 0⟩

/-- The bytes given if they are `m` bytes, and `m` zero bytes otherwise. -/
def sized (m : ℕ) : Option ByteArray → ByteArray
  | some x => if x.size = m then x else zeros m
  | none => zeros m

theorem sized_size (m : ℕ) (b : Option ByteArray) : (sized m b).size = m := by
  cases b with
  | none => simp [sized, zeros, ByteArray.size]
  | some x =>
    simp only [sized]
    split
    · assumption
    · simp [zeros, ByteArray.size]

theorem sized_some {m : ℕ} {x : ByteArray} (h : x.size = m) : sized m (some x) = x := by simp [sized, h]

/-- The message a reply sent, absent when it threw or sent nothing. -/
def said : Except String (Option Message) → Option Message
  | .ok (some d) => some d
  | _ => none

theorem ofFn_cast {α : Type} {m n : ℕ} (e : m = n) (f : Fin n → α) :
    List.ofFn (fun i : Fin m => f (Fin.cast e i)) = List.ofFn f := by
  subst e
  rfl

variable {blocks : ℕ} (h16 : blocks = 16) (reply : Rounds.Reply Ask) (ρ : Bits (8 * 82 - 4))

/-- **The first challenge that selects block `a` with the other bits `ρ`**, as the verifier's message. -/
def challenge (a : Fin blocks) : Message := List.ofFn (Challenge.join (Fin.cast h16 a, ρ))

/-- The stage-one message `reply` sends. -/
def stageOne : Option Message := said (reply 0 roundOne [])

/-- The stage-two message `reply` sends after the first challenge of block `a` and `ρ`. -/
def stageTwo (a : Fin blocks) : Option Message := said (reply 2 roundTwo [challenge h16 ρ a])

/-- **The two-stage prover a reply is, once the first challenge's unread bits are `ρ`.** Its commitments are
the bytes `reply` sends at positions 0 and 2, the second after the challenge of the block and `ρ`; where
`reply` throws, sends nothing or sends bytes of another size, they are zero bytes of the registered size
(`fibre_accepted`: on no accepted run). Its base prover for a block and a child is `reply` at Flock's
positions, shown the four parent messages of that block and child. -/
def fibre (J : Type) : Prover ByteArray (Fin blocks) ByteArray (Fin 2) J (Rounds.Reply Ask) where
  first := sized (128 * (4 * blocks)) ((stageOne reply).bind toBytes)
  second a := sized 128 ((stageTwo h16 reply ρ a).bind toBytes)
  base a k _ := inner reply [(stageOne reply).getD [], challenge h16 ρ a, (stageTwo h16 reply ρ a).getD [],
    [decide (k.val = 1)]]

/-- **The registered run's coins** whose first challenge selects block `a` with the other bits `ρ`, whose
second selects child `k`, and whose coins for Flock's turns are `flock`. -/
def runCoins (size : r.blocks = blocks) (a : Fin blocks) (k : Fin 2) (flock : Coins r.schedule) : r.Coins :=
  (fun i => Challenge.join (Fin.cast h16 a, ρ)
    (Fin.cast (by rw [size, h16, SPOT.challengeBytes_sixteen]) i), decide (k.val = 1), flock)

/-- **An accepted run in the fibre is the fibre prover's own.** If the registered run on the coins of block
`a`, `ρ`, child `k` and `flock` is accepted, then the fibre's two commitments are the bytes `reply` sent (no
fallback was taken), the registration sets up a setting for that block and child on them, and Flock's own run
for it against the fibre's base prover is accepted, on any first message and live coins that give the verifier
what `flock` gives it. -/
theorem fibre_accepted (J : Type) (j : J) (size : r.blocks = blocks) {a : Fin blocks} {k : Fin 2}
    {flock : Coins r.schedule} (acc : RunAccepted r reply (runCoins r h16 ρ size a k flock)) :
    (stageOne reply).bind toBytes = some (fibre h16 reply ρ J).first ∧
    (stageTwo h16 reply ρ a).bind toBytes = some ((fibre h16 reply ρ J).second a) ∧
    ∃ s, r.setting (fibre h16 reply ρ J).first ((fibre h16 reply ρ J).second a) (Fin.cast size.symm a) k = .ok s ∧
      ∀ (φ : Message) (ω : Live s),
        (∀ i bits, r.schedule.turns[i]? = some (.coins bits) → flock.at i = coinAt s φ ω i) →
        Accepted s (runAt s φ ((fibre h16 reply ρ J).base a k j) ω) := by
  obtain ⟨d, m, one, first, two, i, k', s, e0, e2, hd, hc, hm, sampled, set, run⟩ := accepted_inner r acc
  have msg : List.ofFn (runCoins r h16 ρ size a k flock).1 = challenge h16 ρ a :=
    ofFn_cast (m := 8 * SPOT.challengeBytes r.blocks 1) (n := 8 * 82)
      (by rw [size, h16, SPOT.challengeBytes_sixteen]) (Challenge.join (Fin.cast h16 a, ρ))
  rw [msg] at e2 hc run
  have bit : (runCoins r h16 ρ size a k flock).2.1 = decide (k.val = 1) := rfl
  rw [bit] at sampled run
  obtain rfl : first = bytesOfBits (Challenge.join (Fin.cast h16 a, ρ)) :=
    Option.some.inj (hc.symm.trans (toBytes_ofFn _))
  rw [Registered.sample_sixteen r (size.trans h16)] at sampled
  obtain ⟨hi, hk⟩ := Prod.mk.inj (Except.ok.inj sampled)
  have block : Challenge.block (Challenge.join (Fin.cast h16 a, ρ)) = Fin.cast h16 a := by
    rw [Challenge.block_split, Challenge.split_join]
  obtain rfl : i = Fin.cast size.symm a := by
    rw [← hi]; apply Fin.ext; simp [block]
  obtain rfl : k' = k := by
    rw [← hk]; fin_cases k <;> rfl
  obtain ⟨size1, size2⟩ := setting_sizes r set
  have s1 : stageOne reply = some d := by unfold stageOne; rw [e0]; rfl
  have s2 : stageTwo h16 reply ρ a = some m := by unfold stageTwo; rw [e2]; rfl
  have f1 : (fibre h16 reply ρ J).first = one := by
    show sized _ _ = _
    rw [s1, Option.bind_some, hd, sized_some]
    rw [size1, ← size]; rfl
  have f2 : (fibre h16 reply ρ J).second a = two := by
    show sized _ _ = _
    rw [s2, Option.bind_some, hm, sized_some]
    rw [size2]; rfl
  refine ⟨by rw [s1, f1]; exact hd, by rw [s2, f2]; exact hm, s, by rw [f1, f2]; exact set, fun φ ω agree => ?_⟩
  show Accepted s (runAt s φ (inner reply [(stageOne reply).getD [], _, (stageTwo h16 reply ρ a).getD [], _]) ω)
  rw [s1, s2]
  exact run φ ω agree


/-! ## `BoundOn` of an event inside the abstract run's acceptance -/

section BoundOn

variable {c : Chain} {blocks : ℕ} {r₁ : List ℕ} {Q : Type} {F : Q → Instance}
  {key : CircuitStatement (c.circuit (2 * blocks)) rowCommitment → Q}

open Classical in
/-- `Bound` holds of every event inside the abstract run's acceptance of the selected child. -/
theorem Bound.on {p : Prover ByteArray (Fin blocks) ByteArray (Fin 2) (layout c blocks r₁).design.Child
      (Rounds.Reply Ask)}
    {read : Reading (layout c blocks r₁).design (c.circuit (2 * blocks)) rowCommitment Op.eval
      (fun st => Instance.Related F (key st))
      (fun w j => (design (layout c blocks r₁)).statement () p.first w.1 (p.second w.1) w.2 j)}
    [Fintype Q] {reruns : ℕ} (h : Bound p read reruns)
    {accepted : (Fin blocks × Fin 2) × (Instance.Coins F × Instance.Seed F reruns) → Prop}
    (sub : ∀ u, accepted u →
      Accepted (F (key (selected (layout c blocks r₁) p.first (p.second u.1.1) u.1.1 u.1.2))).setting
        (Instance.run F (p.base u.1.1 u.1.2 ⟨u.1.1, u.1.2⟩) u.2.1
          (key (selected (layout c blocks r₁) p.first (p.second u.1.1) u.1.1 u.1.2)))) :
    BoundOn p read reruns accepted := by
  obtain ⟨E, exact, bounded⟩ := h
  refine ⟨E, exact, Extracted.Bounded.of_accepted bounded fun u hu => ?_⟩
  refine (accepts_run _ _ _ _ _ _).mpr fun j hj => ?_
  have hj' : j ∈ [(⟨u.1.1, u.1.2⟩ : (layout c blocks r₁).design.Child)] := by
    simpa [design, PortLayout.design, SPOT.SamplingDesign.selected, verifier] using hj
  obtain rfl := List.mem_singleton.mp hj'
  exact sub u hu

end BoundOn

/-! ## The bound in one fibre -/

/-- **What the theorems here take of a registration `r` and what the executable accepted of its registered
table `R`**: the registration has the table's blocks (`size`), sixteen of them (`sixteen`), and the four
statements about the registration: `Total`, `Tabled`, `Planned` and `Registers`. None is about the prover. -/
structure Fits (R : Child) (r : Registered) : Prop where
  size : r.blocks = R.table.population / 2
  sixteen : R.table.population / 2 = 16
  total : Total r
  tabled : Tabled r
  planned : Planned r
  registers : Registers r R

variable {r} {R : Child} (H : Fits R r) (reply : Rounds.Reply Ask) (ρ : Bits (8 * 82 - 4))
  (φ : Bits (8 * 320 - 1))

/-- A block that selected the statement, a block and a child: what names an instance of a fibre. -/
abbrev Index (R : Child) : Type := Fin (R.table.population / 2) × Fin (R.table.population / 2) × Fin 2

/-- The registered table's layout. -/
abbrev layoutOf (R : Child) : PortLayout (R.table.chain.circuit (2 * (R.table.population / 2))) :=
  layout R.table.chain (R.table.population / 2) (middle R.table)

/-- The fibre's prover at the registered table's layout. -/
abbrev fibreOf : Prover ByteArray (Fin (R.table.population / 2)) ByteArray (Fin 2) (layoutOf R).design.Child
    (Rounds.Reply Ask) :=
  fibre H.sixteen reply ρ (layoutOf R).design.Child

include H in
theorem fibre_child (q : Index R) : ∃ c : Child,
    r.setting (fibreOf H reply ρ).first ((fibreOf H reply ρ).second q.1) (Fin.cast H.size.symm q.2.1) q.2.2 =
      .ok c.setting ∧ c.first = List.ofFn φ := by
  obtain ⟨s, hs⟩ := H.total (fibreOf H reply ρ).first ((fibreOf H reply ρ).second q.1)
    (by rw [show (fibreOf H reply ρ).first = sized _ _ from rfl, sized_size, ← H.size]; rfl)
    (by rw [show (fibreOf H reply ρ).second q.1 = sized _ _ from rfl, sized_size]; rfl)
    (Fin.cast H.size.symm q.2.1) q.2.2
  obtain ⟨c, rfl, hc⟩ := child_of_setting r H.tabled H.planned hs (List.ofFn φ)
  exact ⟨c, hs, hc⟩

/-- **The instance of a fibre for a block that selected, a block and a child**: what the registration sets up
for the fibre's commitments, with the first message `φ`. -/
noncomputable def fibreChild (q : Index R) : Child := Classical.choose (fibre_child H reply ρ φ q)

theorem fibreChild_setting (q : Index R) :
    r.setting (fibreOf H reply ρ).first ((fibreOf H reply ρ).second q.1) (Fin.cast H.size.symm q.2.1) q.2.2 =
      .ok (fibreChild H reply ρ φ q).setting :=
  (Classical.choose_spec (fibre_child H reply ρ φ q)).1

theorem fibreChild_first (q : Index R) : (fibreChild H reply ρ φ q).first = List.ofFn φ :=
  (Classical.choose_spec (fibre_child H reply ρ φ q)).2

open Classical in
/-- **The instance that proves a statement in a fibre**: an index whose selected statement it is. -/
noncomputable def fibreKey (st : CircuitStatement (R.table.chain.circuit (2 * (R.table.population / 2))) rowCommitment) :
    Index R :=
  if h : ∃ q : Index R, selected (layoutOf R) (fibreOf H reply ρ).first ((fibreOf H reply ρ).second q.1) q.2.1 q.2.2 = st
  then Classical.choose h
  else (Fin.cast H.sixteen.symm 0, Fin.cast H.sixteen.symm 0, 0)

variable {L : PortLayout (R.table.chain.circuit (2 * (R.table.population / 2)))}

/-- The key of a selected statement names an instance set up for the same block, child and commitments. -/
theorem fibreKey_setting (accepted : R.table.layout = .ok L) (a i : Fin (R.table.population / 2)) (k : Fin 2) :
    r.setting (fibreOf H reply ρ).first ((fibreOf H reply ρ).second a) (Fin.cast H.size.symm i) k =
      .ok (fibreChild H reply ρ φ (fibreKey H reply ρ
        (selected (layoutOf R) (fibreOf H reply ρ).first ((fibreOf H reply ρ).second a) i k))).setting := by
  have ex : ∃ q : Index R, selected (layoutOf R) (fibreOf H reply ρ).first ((fibreOf H reply ρ).second q.1) q.2.1
      q.2.2 = selected (layoutOf R) (fibreOf H reply ρ).first ((fibreOf H reply ρ).second a) i k := ⟨(a, i, k), rfl⟩
  have key : fibreKey H reply ρ (selected (layoutOf R) (fibreOf H reply ρ).first ((fibreOf H reply ρ).second a) i k) =
      Classical.choose ex := dite_eq_left ex
  obtain ⟨hi, hk, two⟩ := selected_inj (chain_of_table accepted).1 (chain_of_table accepted).2.1
    (sized_size _ _) (sized_size _ _) (Classical.choose_spec ex)
  have two' : (fibreOf H reply ρ).second (Classical.choose ex).1 = (fibreOf H reply ρ).second a := two
  rw [key]
  have := fibreChild_setting H reply ρ φ (Classical.choose ex)
  rw [hi, hk, two'] at this
  exact this

theorem fibre_registered (accepted : R.table.layout = .ok L) (a i : Fin (R.table.population / 2)) (k : Fin 2) :
    ∃ (i' : Fin r.shape.blocks) (k' : Fin r.shape.children), i'.val = i.val ∧ k'.val = k.val ∧
      r.setting (fibreOf H reply ρ).first ((fibreOf H reply ρ).second a) i' k' =
        .ok (fibreChild H reply ρ φ (fibreKey H reply ρ (selected (layout R.table.chain (R.table.population / 2)
          (middle R.table)) (fibreOf H reply ρ).first ((fibreOf H reply ρ).second a) i k))).setting :=
  ⟨Fin.cast H.size.symm i, k, rfl, rfl, fibreKey_setting H reply ρ φ accepted a i k⟩

theorem fibre_same (q : Index R) :
    (fibreChild H reply ρ φ q).setting.profile.files.tags = R.setting.profile.files.tags ∧
      (fibreChild H reply ρ φ q).setting.profile.files.circuitFile = R.setting.profile.files.circuitFile ∧
      (fibreChild H reply ρ φ q).setting.profile.files.tables = R.setting.profile.files.tables := by
  obtain ⟨_, _, read, -⟩ := setting_built r (fibreChild_setting H reply ρ φ q)
  obtain ⟨-, named, circuit, -, tables⟩ := inputs_files read
  obtain ⟨_, read'⟩ := H.registers
  obtain ⟨-, named', circuit', -, tables'⟩ := inputs_files read'
  exact ⟨Option.some.inj (named.symm.trans named'), circuit.trans circuit'.symm, tables.trans tables'.symm⟩

/-- How a statement of a Flock table of the fibre is a statement about one child of the registered circuit. -/
noncomputable abbrev fibreReading (accepted : R.table.layout = .ok L) :=
  reading (chain_of_table accepted).1 (chain_of_table accepted).2.1
    (selects_registered (fibreChild H reply ρ φ) R accepted r H.size (fibre_registered H reply ρ φ accepted)
      (fibre_same H reply ρ φ))

/-- **What two-stage SPOT over Flock concludes of the registered protocol's run in one fibre**: the unread
bits of the first challenge are `ρ` and Flock's first message is `φ`. It is `Bound` of the fibre's prover with
one change: the accepting event is the verdict one of the registered protocol's own run, on the coins of the
trial's block, child and the selected instance's live coins. The trials are those of `Bound`: both samples, and
every instance's live coins and extractor seed, each point once. -/
def RunBound (accepted : R.table.layout = .ok L) (reruns : ℕ) : Prop :=
  BoundOn (F := fun q => (fibreChild H reply ρ φ q).instance) (key := fibreKey H reply ρ) (fibreOf H reply ρ)
    (fibreReading H reply ρ φ accepted) reruns fun u =>
      RunAccepted r reply (runCoins r H.sixteen ρ H.size u.1.1 u.1.2
        (glue r.schedule (fibreChild H reply ρ φ (fibreKey H reply ρ (selected (layoutOf R) (fibreOf H reply ρ).first
            ((fibreOf H reply ρ).second u.1.1) u.1.1 u.1.2))).setting (List.ofFn φ)
          (u.2.1 (fibreKey H reply ρ (selected (layoutOf R) (fibreOf H reply ρ).first
            ((fibreOf H reply ρ).second u.1.1) u.1.1 u.1.2)))))

/-- **Two-stage SPOT over Flock at the registered protocol's run, in one fibre.** For a registration that
fits the registered table (`Fits`), whose layout the verifier accepts and checks, any reply function of the
registered protocol, any unread challenge bits `ρ` and any first message `φ` of Flock's verifier: `RunBound`.
No hypothesis is about `reply`. -/
theorem two_stage_fibre (accepted : R.table.layout = .ok L) (ok : L.check = true) (reruns : ℕ)
    (positive : 1 ≤ reruns) : RunBound H reply ρ φ accepted reruns := by
  refine Bound.on (two_stage_registered (fibreChild H reply ρ φ) R accepted ok H.sixteen reruns positive
    (fibreOf H reply ρ) r H.size (fibre_registered H reply ρ φ accepted) (fibre_same H reply ρ φ)) fun u hu => ?_
  obtain ⟨-, -, s, set, run⟩ := fibre_accepted r H.sixteen reply ρ _ (⟨u.1.1, u.1.2⟩ : (layoutOf R).design.Child)
    H.size hu
  have named := fibreKey_setting H reply ρ φ accepted u.1.1 u.1.1 u.1.2
  obtain rfl := Except.ok.inj (set.symm.trans named)
  obtain ⟨_, _, _, _, _, ⟨P⟩⟩ := (fibreChild H reply ρ φ (fibreKey H reply ρ (selected (layoutOf R)
    (fibreOf H reply ρ).first ((fibreOf H reply ρ).second u.1.1) u.1.1 u.1.2))).premises
  have sched := setting_schedule_eq r named
  have first := fibreChild_first H reply ρ φ (fibreKey H reply ρ (selected (layoutOf R)
    (fibreOf H reply ρ).first ((fibreOf H reply ρ).second u.1.1) u.1.1 u.1.2))
  have := run (List.ofFn φ) (u.2.1 _) fun i bits ht => by
    obtain ⟨msg, at_, len⟩ := coin_length P.points P.width (φ := List.ofFn φ) List.length_ofFn (u.2.1 _) (sched ▸ ht)
    exact glue_at ht at_ len
  rw [← first] at this
  exact this

/-! ## Probabilities over the run's coins -/

section Pr

open Classical

/-- A probability over a product is the average of the probabilities over the second part. -/
theorem pr_prod {α β : Type} [Fintype α] [Fintype β] (p : α × β → Prop) :
    Claims.Pr p = (∑ a, Claims.Pr fun b => p (a, b)) / Fintype.card α := by
  rw [Claims.Pr_eq_sum, Fintype.sum_prod_type, Fintype.card_prod]
  simp only [Claims.Pr_eq_sum, ← Finset.sum_div]
  rw [Nat.cast_mul, div_div, mul_comm]

theorem pr_const {β : Type} [Fintype β] [Nonempty β] (c : Prop) :
    Claims.Pr (fun _ : β => c) = if c then 1 else 0 := by
  have pos : (0 : ℝ) < Fintype.card β := by exact_mod_cast Fintype.card_pos
  by_cases h : c
  · simp [h, Claims.Pr, Claims.prUniform, pos.ne']
  · simp [h, Claims.Pr, Claims.prUniform]

/-- An event that reads one coordinate of a product has the probability it has over that coordinate. -/
theorem pr_coord {Q : Type} [Fintype Q] {Ω : Q → Type} [∀ q, Fintype (Ω q)] [∀ q, Nonempty (Ω q)]
    {S : Type} [Fintype S] [Nonempty S] (q : Q) (ev : Ω q → Prop) :
    Claims.Pr (fun t : ((q : Q) → Ω q) × S => ev (t.1 q)) = Claims.Pr ev := by
  let e : Ω q × (((j : {j // j ≠ q}) → Ω j) × S) ≃ ((q : Q) → Ω q) × S :=
    (Equiv.prodAssoc _ _ _).symm.trans ((Equiv.piSplitAt q Ω).symm.prodCongr (Equiv.refl S))
  rw [← FlockComplete.Pr_equiv e]
  have : (fun a : Ω q × (((j : {j // j ≠ q}) → Ω j) × S) => ev ((e a).1 q)) = fun a => ev a.1 := by
    funext a
    simp [e, Equiv.piSplitAt]
  rw [this, pr_prod]
  simp only [pr_const]
  rw [Claims.Pr_eq_sum]

theorem pr_and_const {α : Type} [Fintype α] (p : α → Prop) (c : Prop) :
    Claims.Pr (fun a => p a ∧ c) = if c then Claims.Pr p else 0 := by
  by_cases h : c
  · simp [h]
  · simp [h, Claims.Pr, Claims.prUniform]

end Pr

section Coins

variable {blocks : ℕ} (h16 : blocks = 16) (size : r.blocks = blocks)

/-- The unread bits of a run's first challenge. -/
def residueOf (c : r.Coins) : Bits (8 * 82 - 4) :=
  (Challenge.split fun i => c.1 (Fin.cast (by rw [size, h16, SPOT.challengeBytes_sixteen]) i)).2

/-- Flock's first message in a run: the verifier's coins at Flock's turn 1. -/
def firstOf (c : r.Coins) : Bits (8 * 320 - 1) := bitsOf (c.2.2.at 1)

theorem residueOf_runCoins (ρ : Bits (8 * 82 - 4)) (a : Fin blocks) (k : Fin 2) (flock : Coins r.schedule) :
    residueOf h16 size (runCoins r h16 ρ size a k flock) = ρ := by
  show (Challenge.split fun i => Challenge.join (Fin.cast h16 a, ρ) (Fin.cast _ (Fin.cast _ i))).2 = ρ
  simp only [Fin.cast_cast, Fin.cast_eq_self]
  exact congrArg Prod.snd (Challenge.split_join (Fin.cast h16 a, ρ))

/-- The block a run's first challenge selects. -/
def blockOf (c : r.Coins) : Fin blocks :=
  Fin.cast h16.symm (Challenge.split fun i => c.1 (Fin.cast (by rw [size, h16, SPOT.challengeBytes_sixteen]) i)).1

/-- The child a run's second challenge selects. -/
def childOf (c : r.Coins) : Fin 2 := if c.2.1 then 1 else 0

theorem blockOf_runCoins (ρ : Bits (8 * 82 - 4)) (a : Fin blocks) (k : Fin 2) (flock : Coins r.schedule) :
    blockOf h16 size (runCoins r h16 ρ size a k flock) = a := by
  show Fin.cast h16.symm (Challenge.split fun i =>
    Challenge.join (Fin.cast h16 a, ρ) (Fin.cast _ (Fin.cast _ i))).1 = a
  simp only [Fin.cast_cast, Fin.cast_eq_self]
  rw [show (Challenge.split (Challenge.join (Fin.cast h16 a, ρ))).1 = Fin.cast h16 a from
    congrArg Prod.fst (Challenge.split_join (Fin.cast h16 a, ρ))]
  simp

theorem childOf_runCoins (ρ : Bits (8 * 82 - 4)) (a : Fin blocks) (k : Fin 2) (flock : Coins r.schedule) :
    childOf (runCoins r h16 ρ size a k flock) = k := by
  show (if decide (k.val = 1) = true then (1 : Fin 2) else 0) = k
  fin_cases k <;> rfl

/-- **The run's coins are a block, the unread bits, a child and Flock's coins, each once.** -/
theorem runCoins_bijective : Function.Bijective fun x : (Fin blocks × Bits (8 * 82 - 4)) × Fin 2 × Coins r.schedule =>
    runCoins r h16 x.1.2 size x.1.1 x.2.1 x.2.2 := by
  have e : 8 * 82 = 8 * SPOT.challengeBytes r.blocks 1 := by rw [size, h16, SPOT.challengeBytes_sixteen]
  refine Function.bijective_iff_has_inverse.mpr ⟨fun c =>
    ((Fin.cast h16.symm (Challenge.split fun i => c.1 (Fin.cast e i)).1,
      (Challenge.split fun i => c.1 (Fin.cast e i)).2), if c.2.1 then 1 else 0, c.2.2), ?_, ?_⟩
  · rintro ⟨⟨a, ρ⟩, k, flock⟩
    have back : (fun i => (runCoins r h16 ρ size a k flock).1 (Fin.cast e i)) = Challenge.join (Fin.cast h16 a, ρ) := by
      funext i
      show Challenge.join (Fin.cast h16 a, ρ) (Fin.cast _ (Fin.cast e i)) = _
      simp only [Fin.cast_cast, Fin.cast_eq_self]
    simp only [back, Challenge.split_join]
    refine Prod.ext (Prod.ext (by simp) rfl) (Prod.ext ?_ rfl)
    show (if decide (k.val = 1) = true then (1 : Fin 2) else 0) = k
    fin_cases k <;> rfl
  · rintro ⟨bits, b, flock⟩
    refine Prod.ext ?_ (Prod.ext ?_ rfl)
    · funext i
      show Challenge.join (Fin.cast h16 (Fin.cast h16.symm _), _) (Fin.cast _ i) = bits i
      have := congrFun (Challenge.join_split fun i => bits (Fin.cast e i)) (Fin.cast e.symm i)
      simpa using this
    · show decide ((if b = true then (1 : Fin 2) else 0).val = 1) = b
      cases b <;> rfl

open Classical in
/-- **A probability over a schedule's coins is the average over the first message of the probability over a
setting's live coins**, for a setting of that schedule with the session's two points and width. -/
theorem pr_glue {s : Setting} {sch : Schedule} (hs : s.schedule = sch) (hp : s.schedule.points = 2)
    (hw : s.schedule.mPts = s.spec.mPts) (ev : Coins sch → Prop) :
    Claims.Pr ev = (∑ φ : Bits (8 * 320 - 1), Claims.Pr fun w : Live s => ev (glue sch s (List.ofFn φ) w)) /
      Fintype.card (Bits (8 * 320 - 1)) := by
  subst hs
  rw [← FlockComplete.Pr_equiv (Equiv.ofBijective _ (glue_bijective hp hw)) ev, pr_prod]
  rfl

/-- The glued coins hold the first message they were glued from. -/
theorem firstOf_glue {s : Setting} {sch : Schedule} (hs : s.schedule = sch) (hp : s.schedule.points = 2)
    (hw : s.schedule.mPts = s.spec.mPts) (φ : Bits (8 * 320 - 1)) (w : Live s) :
    bitsOf ((glue sch s (List.ofFn φ) w).at 1) = φ := by
  subst hs
  have turn : s.schedule.turns[1]? = some (.coins (8 * 320 - 1)) := by rw [turns_eq hp hw]; rfl
  have at_ : ∀ f : Message, coinAt s f w 1 = some f := fun _ => by simp [coinAt]
  rw [glue_at turn (at_ _) List.length_ofFn, at_]
  exact bitsOf_ofFn φ

end Coins

/-! ## A fibre's count as a rate -/

section Rate

open Classical

/-- **The count of an event over a layout's joint experiment is the sum over blocks and children of its
probability over the trials**, as a rate. -/
theorem hits_joint {Op' : ℕ → Type} {D : CircuitDescription Op'} (Lr : PortLayout D) {T : Type} [Fintype T]
    [Nonempty T] (pos : 0 < Lr.blocks * Lr.children) (acc : (Fin Lr.blocks × Fin Lr.children) × T → Prop) :
    (hits (Lr.design.joint (trials (id : T → T))) acc : ℝ) / (Lr.design.joint (trials (id : T → T))).length =
      (∑ a, ∑ k, Claims.Pr fun t : T => acc ((a, k), t)) / (Lr.blocks * Lr.children : ℕ) := by
  have card : (0 : ℝ) < Fintype.card T := by exact_mod_cast Fintype.card_pos
  have each : ∀ w : Fin Lr.blocks × Fin Lr.children,
      (hits (trials (id : T → T)) (fun t => acc (w, t)) : ℝ) = Fintype.card T * Claims.Pr fun t : T => acc (w, t) := by
    intro w
    rw [hits_trials, Claims.Pr_eq_sum]
    field_simp
    rfl
  have len : (Lr.design.joint (trials (id : T → T))).length = Lr.blocks * Lr.children * Fintype.card T := by
    rw [SPOT.SamplingDesign.joint_length, trials_length]
    simp [SPOT.SamplingDesign.pairs, PortLayout.design, List.length_flatMap]
  have count : (hits (Lr.design.joint (trials (id : T → T))) acc : ℝ) =
      Fintype.card T * ∑ a, ∑ k, Claims.Pr fun t : T => acc ((a, k), t) := by
    unfold SPOT.SamplingDesign.joint
    rw [hits.rows]
    have flat : ∀ (l : List (Fin Lr.blocks)) (m : Fin Lr.blocks → List ℝ),
        (l.flatMap m).sum = (l.map fun a => (m a).sum).sum := by
      intro l m
      induction l with
      | nil => rfl
      | cons a l ih => simp [List.flatMap_cons, ih]
    simp only [SPOT.SamplingDesign.pairs, PortLayout.design, List.map_flatMap, List.map_map,
      Function.comp_def, Nat.cast_list_sum, each, Fin.sum_univ_def]
    rw [flat]
    simp only [List.sum_map_mul_left]
  have posr : (0 : ℝ) < (Lr.blocks * Lr.children : ℕ) := by exact_mod_cast pos
  rw [count, len]
  push_cast
  field_simp

variable {c : Chain} {blocks : ℕ} {r₁ : List ℕ} {Q : Type} {F : Q → Instance}
  {key : CircuitStatement (c.circuit (2 * blocks)) rowCommitment → Q}
  {p : Prover ByteArray (Fin blocks) ByteArray (Fin 2) (layout c blocks r₁).design.Child (Rounds.Reply Ask)}
  {read : Reading (layout c blocks r₁).design (c.circuit (2 * blocks)) rowCommitment Op.eval
      (fun st => Instance.Related F (key st))
      (fun w j => (design (layout c blocks r₁)).statement () p.first w.1 (p.second w.1) w.2 j)}
  [Fintype Q] {reruns : ℕ}
  {acc : (Fin blocks × Fin 2) × (Instance.Coins F × Instance.Seed F reruns) → Prop}

/-- **The rate, where the event reads one instance's coins.** If the event at a block and a child is an event
of the live coins of one instance, the instance `sel` names, then where the harm holds the average over blocks
and children of that event's probability over those coins is at most `31/32` and the slack. -/
theorem BoundOn.rate_coord (h : BoundOn p read reruns acc) (harm : h.harm) (sixteen : blocks = 16)
    (sel : Fin blocks → Fin 2 → Q) (ev : ∀ a k, Live (F (sel a k)).setting → Prop)
    (reads : ∀ a k (t : Instance.Coins F × Instance.Seed F reruns), acc ((a, k), t) ↔ ev a k (t.1 (sel a k))) :
    (∑ a, ∑ k, Claims.Pr (ev a k)) / (blocks * 2 : ℕ) ≤ 31 / 32 + h.slack := by
  have rate := h.rate sixteen harm
  have joint := hits_joint (layout c blocks r₁) (T := Instance.Coins F × Instance.Seed F reruns)
    (show 0 < blocks * 2 from by omega) acc
  have len : (((layout c blocks r₁).design.joint
      (trials (id : Instance.Coins F × Instance.Seed F reruns → _))).length : ℝ) =
      32 * Fintype.card (Instance.Coins F × Instance.Seed F reruns) := by
    rw [SPOT.SamplingDesign.joint_length, trials_length]
    have pairs : (layout c blocks r₁).design.pairs.length = blocks * 2 := by
      simp [SPOT.SamplingDesign.pairs, PortLayout.design, List.length_flatMap]
      rfl
    rw [pairs, sixteen]
    push_cast
    norm_num
  rw [len] at joint
  rw [joint] at rate
  have same : (∑ a : Fin blocks, ∑ k : Fin 2, Claims.Pr fun t : Instance.Coins F × Instance.Seed F reruns =>
      acc ((a, k), t)) = ∑ a, ∑ k, Claims.Pr (ev a k) :=
    Finset.sum_congr rfl fun a _ => Finset.sum_congr rfl fun k _ => by
      rw [← pr_coord (Ω := fun q => Live (F q).setting) (S := Instance.Seed F reruns) (sel a k) (ev a k)]
      exact congrArg Claims.Pr (funext fun t => propext (reads a k t))
  rw [← same]
  exact rate

/-- **The rate of failed extraction, where the event reads one instance's coins**: the average over blocks
and children of the event's probability over the selected instance's coins, counted where a needed block is
unexplained, is at most the slack. -/
theorem BoundOn.unexplained_coord (h : BoundOn p read reruns acc) (sixteen : blocks = 16)
    (sel : Fin blocks → Fin 2 → Q) (ev : ∀ a k, Live (F (sel a k)).setting → Prop)
    (reads : ∀ a k (t : Instance.Coins F × Instance.Seed F reruns), acc ((a, k), t) ↔ ev a k (t.1 (sel a k))) :
    (∑ a, ∑ k, if h.unexplainedAt (a, k) then Claims.Pr (ev a k) else 0) / (blocks * 2 : ℕ) ≤ h.slack := by
  have rate := h.unexplained_rate sixteen
  have joint := hits_joint (layout c blocks r₁) (T := Instance.Coins F × Instance.Seed F reruns)
    (show 0 < blocks * 2 from by omega) (fun u => acc u ∧ h.unexplainedAt u.1)
  have len : (((layout c blocks r₁).design.joint
      (trials (id : Instance.Coins F × Instance.Seed F reruns → _))).length : ℝ) =
      32 * Fintype.card (Instance.Coins F × Instance.Seed F reruns) := by
    rw [SPOT.SamplingDesign.joint_length, trials_length]
    have pairs : (layout c blocks r₁).design.pairs.length = blocks * 2 := by
      simp [SPOT.SamplingDesign.pairs, PortLayout.design, List.length_flatMap]
      rfl
    rw [pairs, sixteen]
    push_cast
    norm_num
  rw [len] at joint
  rw [joint] at rate
  have same : (∑ a : Fin blocks, ∑ k : Fin 2, Claims.Pr fun t : Instance.Coins F × Instance.Seed F reruns =>
      acc ((a, k), t) ∧ h.unexplainedAt (a, k)) =
      ∑ a, ∑ k, if h.unexplainedAt (a, k) then Claims.Pr (ev a k) else 0 :=
    Finset.sum_congr rfl fun a _ => Finset.sum_congr rfl fun k _ => by
      rw [pr_and_const, ← pr_coord (Ω := fun q => Live (F q).setting) (S := Instance.Seed F reruns) (sel a k) (ev a k)]
      congr 1
      exact congrArg Claims.Pr (funext fun t => propext (reads a k t))
  rw [← same]
  exact rate

end Rate

/-! ## The registered protocol's run -/

section Headline

variable (accepted : R.table.layout = .ok L) (ok : L.check = true) (reruns : ℕ) (positive : 1 ≤ reruns)

/-- The setting of the instance a block and its child select in a fibre. -/
noncomputable abbrev fibreSetting (a : Fin (R.table.population / 2)) (k : Fin 2) : Setting :=
  (fibreChild H reply ρ φ (fibreKey H reply ρ (selected (layoutOf R) (fibreOf H reply ρ).first
    ((fibreOf H reply ρ).second a) a k))).setting

/-- **The probability, over the selected instance's live coins, that the registered run is accepted** at a
block, a child, the unread bits `ρ` and Flock's first message `φ`. -/
noncomputable def fibreProb (a : Fin (R.table.population / 2)) (k : Fin 2) : ℝ :=
  Claims.Pr fun w : Live (fibreSetting H reply ρ φ a k) =>
    RunAccepted r reply (runCoins r H.sixteen ρ H.size a k
      (glue r.schedule (fibreSetting H reply ρ φ a k) (List.ofFn φ) w))

/-- **In a fibre where the harm holds, the run is accepted with probability at most `31/32` and the slack**,
over a uniform block, child and live coins. -/
theorem fibre_rate (harm : BoundOn.harm (two_stage_fibre H reply ρ φ accepted ok reruns positive)) :
    (∑ a, ∑ k, fibreProb H reply ρ φ a k) / (R.table.population / 2 * 2 : ℕ) ≤
      31 / 32 + BoundOn.slack (two_stage_fibre H reply ρ φ accepted ok reruns positive) :=
  BoundOn.rate_coord (two_stage_fibre H reply ρ φ accepted ok reruns positive) harm H.sixteen
    (fun a k => fibreKey H reply ρ (selected (layoutOf R) (fibreOf H reply ρ).first
      ((fibreOf H reply ρ).second a) a k))
    (fun a k w => RunAccepted r reply (runCoins r H.sixteen ρ H.size a k
      (glue r.schedule (fibreSetting H reply ρ φ a k) (List.ofFn φ) w)))
    fun _ _ _ => Iff.rfl

theorem pr_setting {s s' : Setting} (e : s = s') (G : (s : Setting) → Live s → Prop) :
    Claims.Pr (G s) = Claims.Pr (G s') := by
  subst e
  rfl

include accepted in
open Classical in
/-- **Over Flock's coins, at a block, a child and the unread bits**: the run is accepted and an event of
Flock's first message holds with the average over the first message of the fibre's probability, where the event
holds. -/
theorem flock_pr (a : Fin (R.table.population / 2)) (k : Fin 2) (W : Bits (8 * 320 - 1) → Prop) :
    Claims.Pr (fun flock : Coins r.schedule => RunAccepted r reply (runCoins r H.sixteen ρ H.size a k flock) ∧
        W (bitsOf (flock.at 1))) =
      (∑ φ : Bits (8 * 320 - 1), if W φ then fibreProb H reply ρ φ a k else 0) /
        Fintype.card (Bits (8 * 320 - 1)) := by
  have set0 := fibreKey_setting H reply ρ (fun _ => false) accepted a a k
  obtain ⟨_, _, _, _, _, ⟨P⟩⟩ := (fibreChild H reply ρ (fun _ => false) (fibreKey H reply ρ (selected (layoutOf R)
    (fibreOf H reply ρ).first ((fibreOf H reply ρ).second a) a k))).premises
  have hs := setting_schedule_eq r set0
  rw [pr_glue hs P.points P.width]
  refine congrArg (fun x : ℝ => x / (Fintype.card (Bits (8 * 320 - 1)) : ℝ)) ?_
  refine Finset.sum_congr rfl fun φ _ => ?_
  have ev : ∀ w : Live (fibreSetting H reply ρ (fun _ => false) a k),
      W (bitsOf ((glue r.schedule (fibreSetting H reply ρ (fun _ => false) a k) (List.ofFn φ) w).at 1)) = W φ :=
    fun w => congrArg W (firstOf_glue hs P.points P.width φ w)
  simp only [ev]
  rw [pr_and_const]
  have same : fibreSetting H reply ρ φ a k = fibreSetting H reply ρ (fun _ => false) a k :=
    Except.ok.inj ((fibreKey_setting H reply ρ φ accepted a a k).symm.trans set0)
  unfold fibreProb
  rw [pr_setting same fun s w => RunAccepted r reply (runCoins r H.sixteen ρ H.size a k
    (glue r.schedule s (List.ofFn φ) w))]

/-- The average of a constant and a function is the constant and the function's average. -/
theorem avg_const_add {α β : Type} [Fintype α] [Fintype β] [Nonempty α] [Nonempty β] (C : ℝ) (f : α → β → ℝ) :
    (∑ a, ∑ b, (C + f a b)) / ((Fintype.card α : ℝ) * Fintype.card β) =
      C + (∑ a, ∑ b, f a b) / ((Fintype.card α : ℝ) * Fintype.card β) := by
  have pa : (0 : ℝ) < Fintype.card α := by exact_mod_cast Fintype.card_pos
  have pb : (0 : ℝ) < Fintype.card β := by exact_mod_cast Fintype.card_pos
  simp only [Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
  generalize (∑ a, ∑ b, f a b) = S
  generalize (Fintype.card α : ℝ) = x at pa ⊢
  generalize (Fintype.card β : ℝ) = y at pb ⊢
  field_simp

include accepted in
open Classical in
/-- **The run's coins are the fibres' trials, each once.** For an event `W` of the unread bits, Flock's first
message, the block and the child: if in every fibre the average over blocks and children of the fibre's
probability, counted where `W` holds, is at most `e`, then over the uniform coins of the run the registered
protocol is accepted while `W` holds with probability at most the average of `e` over the fibres. Nothing is
lost: the run's coins are a block, the unread bits, a child, Flock's first message and the selected instance's
live coins, each once (`runCoins_bijective`, `glue_bijective`). -/
theorem run_average (W : Bits (8 * 82 - 4) → Bits (8 * 320 - 1) → Fin (R.table.population / 2) → Fin 2 → Prop)
    (e : Bits (8 * 82 - 4) → Bits (8 * 320 - 1) → ℝ)
    (he : ∀ ρ φ, (∑ a, ∑ k, if W ρ φ a k then fibreProb H reply ρ φ a k else 0) /
      (R.table.population / 2 * 2 : ℕ) ≤ e ρ φ) :
    Claims.Pr (fun c : r.Coins => RunAccepted r reply c ∧
        W (residueOf H.sixteen H.size c) (firstOf c) (blockOf H.sixteen H.size c) (childOf c)) ≤
      (∑ ρ, ∑ φ, e ρ φ) / ((Fintype.card (Bits (8 * 82 - 4)) : ℝ) * Fintype.card (Bits (8 * 320 - 1))) := by
  rw [← FlockComplete.Pr_equiv (Equiv.ofBijective _ (runCoins_bijective H.sixteen H.size))]
  have event : (fun x : (Fin (R.table.population / 2) × Bits (8 * 82 - 4)) × Fin 2 × Coins r.schedule =>
      RunAccepted r reply ((Equiv.ofBijective _ (runCoins_bijective H.sixteen H.size)) x) ∧
        W (residueOf H.sixteen H.size ((Equiv.ofBijective _ (runCoins_bijective H.sixteen H.size)) x))
          (firstOf ((Equiv.ofBijective _ (runCoins_bijective H.sixteen H.size)) x))
          (blockOf H.sixteen H.size ((Equiv.ofBijective _ (runCoins_bijective H.sixteen H.size)) x))
          (childOf ((Equiv.ofBijective _ (runCoins_bijective H.sixteen H.size)) x))) =
      fun x => RunAccepted r reply (runCoins r H.sixteen x.1.2 H.size x.1.1 x.2.1 x.2.2) ∧
        W x.1.2 (bitsOf (x.2.2.at 1)) x.1.1 x.2.1 := by
    funext x
    show (RunAccepted r reply (runCoins r H.sixteen x.1.2 H.size x.1.1 x.2.1 x.2.2) ∧
      W (residueOf H.sixteen H.size (runCoins r H.sixteen x.1.2 H.size x.1.1 x.2.1 x.2.2))
        (bitsOf (x.2.2.at 1))
        (blockOf H.sixteen H.size (runCoins r H.sixteen x.1.2 H.size x.1.1 x.2.1 x.2.2))
        (childOf (runCoins r H.sixteen x.1.2 H.size x.1.1 x.2.1 x.2.2))) = _
    rw [residueOf_runCoins, blockOf_runCoins, childOf_runCoins]
  have inner : ∀ (x : Fin (R.table.population / 2) × Bits (8 * 82 - 4)) (k : Fin 2),
      Claims.Pr (fun flock : Coins r.schedule =>
        RunAccepted r reply (runCoins r H.sixteen x.2 H.size x.1 k flock) ∧ W x.2 (bitsOf (flock.at 1)) x.1 k) =
      (∑ φ : Bits (8 * 320 - 1), if W x.2 φ x.1 k then fibreProb H reply x.2 φ x.1 k else 0) /
        Fintype.card (Bits (8 * 320 - 1)) :=
    fun x k => flock_pr H reply x.2 accepted x.1 k fun φ => W x.2 φ x.1 k
  rw [event, pr_prod]
  simp only [pr_prod (α := Fin 2), inner]
  have n16 : R.table.population / 2 = 16 := H.sixteen
  let g : Fin (R.table.population / 2) → Bits (8 * 82 - 4) → Fin 2 → Bits (8 * 320 - 1) → ℝ := fun a ρ k φ =>
    if W ρ φ a k then fibreProb H reply ρ φ a k else 0
  have key : ∀ ρ φ, ∑ a, ∑ k, g a ρ k φ ≤ 32 * e ρ φ := by
    intro ρ φ
    have pos : (0 : ℝ) < ((R.table.population / 2 * 2 : ℕ) : ℝ) := by rw [n16]; norm_num
    have := (div_le_iff₀ pos).mp (he ρ φ)
    have N : ((R.table.population / 2 * 2 : ℕ) : ℝ) = 32 := by rw [n16]; norm_num
    rw [N] at this
    rw [mul_comm]
    exact this
  have regroup : ∑ x : Fin (R.table.population / 2) × Bits (8 * 82 - 4), ∑ k, ∑ φ, g x.1 x.2 k φ =
      ∑ ρ, ∑ φ, ∑ a, ∑ k, g a ρ k φ := by
    rw [Fintype.sum_prod_type, Finset.sum_comm]
    refine Finset.sum_congr rfl fun ρ _ => ?_
    calc ∑ a, ∑ k, ∑ φ, g a ρ k φ = ∑ a, ∑ φ, ∑ k, g a ρ k φ :=
          Finset.sum_congr rfl fun a _ => Finset.sum_comm
      _ = ∑ φ, ∑ a, ∑ k, g a ρ k φ := Finset.sum_comm
  have le : ∑ ρ, ∑ φ, ∑ a, ∑ k, g a ρ k φ ≤ 32 * ∑ ρ, ∑ φ, e ρ φ := by
    simp only [Finset.mul_sum]
    exact Finset.sum_le_sum fun ρ _ => Finset.sum_le_sum fun φ _ => key ρ φ
  show (∑ x : Fin (R.table.population / 2) × Bits (8 * 82 - 4),
      (∑ k, (∑ φ, g x.1 x.2 k φ) / (Fintype.card (Bits (8 * 320 - 1)) : ℝ)) / (Fintype.card (Fin 2) : ℝ)) /
        (Fintype.card (Fin (R.table.population / 2) × Bits (8 * 82 - 4)) : ℝ) ≤ _
  simp only [← Finset.sum_div, div_div]
  rw [regroup]
  have pR : (0 : ℝ) < Fintype.card (Bits (8 * 82 - 4)) := by exact_mod_cast Fintype.card_pos
  have pΦ : (0 : ℝ) < Fintype.card (Bits (8 * 320 - 1)) := by exact_mod_cast Fintype.card_pos
  have cX : (Fintype.card (Fin (R.table.population / 2) × Bits (8 * 82 - 4)) : ℝ) =
      16 * Fintype.card (Bits (8 * 82 - 4)) := by
    rw [Fintype.card_prod, Fintype.card_fin, Nat.cast_mul, n16, Nat.cast_ofNat]
  have c2 : (Fintype.card (Fin 2) : ℝ) = 2 := by rw [Fintype.card_fin]; norm_num
  rw [cX, c2]
  refine (div_le_div_of_nonneg_right le (by positivity)).trans_eq ?_
  generalize (∑ ρ, ∑ φ, e ρ φ) = S
  generalize (Fintype.card (Bits (8 * 82 - 4)) : ℝ) = cR at pR ⊢
  generalize (Fintype.card (Bits (8 * 320 - 1)) : ℝ) = cΦ at pΦ ⊢
  field_simp
  ring

open Classical in
/-- **Two-stage SPOT over Flock at the registered protocol's run.** For a registration that fits the registered
table (`Fits`), whose layout the verifier accepts and checks, and ANY reply function of the registered protocol:
over the uniform coins of the run (`Registered.Coins`: the first challenge, the second, Flock's coins), the run
of `Registered.protocol` ends with the verdict one while the harm holds of what the extractor returns with
probability at most `31/32` plus the average, over the first challenge's unread bits `ρ` and Flock's first
message `φ`, of the fibre's slack (`BoundOn.slack`: its knowledge errors and its pair term).

The unread challenge bits and Flock's first message are the abstract prover's randomness: at each `(ρ, φ)` the
reply is one two-stage prover (`fibre`), `two_stage_fibre` bounds it, and the bound is the average of the
fibres' bounds (`run_average`), nothing lost. The extractor is one function of `ρ`, `φ`, the statement and the
seed: `BoundOn.extractor (two_stage_fibre H reply ρ φ accepted ok reruns positive)`; the harm is one incorrect
block or more at the stage-one trace it extracts in the run's fibre. A run that throws, omits a message, sends
a malformed one or selects no block is in the same space and is not accepted.

Hypotheses about the prover: none. About sampling: none. About the registration: `Fits` (`size`, `sixteen`,
and `Total`, `Tabled`, `Planned`, `Registers`), `accepted` and `ok`. -/
theorem two_stage_run :
    Claims.Pr (fun c : r.Coins => RunAccepted r reply c ∧
        BoundOn.harm (two_stage_fibre H reply (residueOf H.sixteen H.size c) (firstOf c) accepted ok reruns
          positive)) ≤
      31 / 32 + (∑ ρ : Bits (8 * 82 - 4), ∑ φ : Bits (8 * 320 - 1),
          BoundOn.slack (two_stage_fibre H reply ρ φ accepted ok reruns positive)) /
        ((Fintype.card (Bits (8 * 82 - 4)) : ℝ) * Fintype.card (Bits (8 * 320 - 1))) := by
  refine (run_average H reply accepted
    (fun ρ φ _ _ => BoundOn.harm (two_stage_fibre H reply ρ φ accepted ok reruns positive))
    (fun ρ φ => 31 / 32 + BoundOn.slack (two_stage_fibre H reply ρ φ accepted ok reruns positive))
    fun ρ φ => ?_).trans_eq (avg_const_add _ _)
  by_cases hh : BoundOn.harm (two_stage_fibre H reply ρ φ accepted ok reruns positive)
  · simp only [hh, ite_true]
    exact fibre_rate H reply ρ φ accepted ok reruns positive hh
  · simp only [hh, ite_false, Finset.sum_const_zero, zero_div]
    exact add_nonneg (by norm_num) (BoundOn.slack_nonneg _)

open Classical in
/-- **Two-stage SPOT over Flock at the registered protocol's run, at `m = 25`.** `two_stage_run` with the
knowledge errors as numbers. The instances are, for each fibre `(ρ, φ)`, `fibreChild H reply ρ φ q` for `q` a
block that selected, a block and a child (`Index R`): what the registration sets up for the fibre's commitments,
with Flock's first message `φ`. If every instance's statement is `At25`, its finders are below `κ` at every
prover, and `reruns = 2^(13+b)`, the probability of the verdict one with the harm is at most
`31/32 + (2^-205 + κ + 1478·√κ + 2^(13+b)·κ + 2^-b)` plus the average over the fibres of the pair term
`√(80·pairs)/(32·|Ω|)`. No finder reduction bounds the pair term yet. -/
theorem two_stage_run_25 {b : ℕ} (hre : reruns = 2 ^ (13 + b))
    (h25 : ∀ ρ φ q, At25 ((fibreChild H reply ρ φ q).instance).stmt) {κ : ℝ}
    (hκ : ∀ ρ φ q prover, ((fibreChild H reply ρ φ q).instance).scope.table.FindersBelow H512 enc512 leaf512
      (((fibreChild H reply ρ φ q).instance).simulates.strategy prover) κ) :
    Claims.Pr (fun c : r.Coins => RunAccepted r reply c ∧
        BoundOn.harm (two_stage_fibre H reply (residueOf H.sixteen H.size c) (firstOf c) accepted ok reruns
          positive)) ≤
      31 / 32 + ((2 : ℝ) ^ (-(205 : ℝ)) + κ + 1478 * Real.sqrt κ + (2 ^ (13 + b) * κ + (1 / 2) ^ b)) +
        (∑ ρ : Bits (8 * 82 - 4), ∑ φ : Bits (8 * 320 - 1),
          BoundOn.pairTerm (two_stage_fibre H reply ρ φ accepted ok reruns positive)) /
        ((Fintype.card (Bits (8 * 82 - 4)) : ℝ) * Fintype.card (Bits (8 * 320 - 1))) := by
  refine (run_average H reply accepted
    (fun ρ φ _ _ => BoundOn.harm (two_stage_fibre H reply ρ φ accepted ok reruns positive))
    (fun ρ φ => 31 / 32 + ((2 : ℝ) ^ (-(205 : ℝ)) + κ + 1478 * Real.sqrt κ + (2 ^ (13 + b) * κ + (1 / 2) ^ b)) +
      BoundOn.pairTerm (two_stage_fibre H reply ρ φ accepted ok reruns positive))
    fun ρ φ => ?_).trans_eq (avg_const_add _ _)
  have know := BoundOn.knowledge_25 hre H.sixteen (two_stage_fibre H reply ρ φ accepted ok reruns positive)
    (h25 ρ φ) (hκ ρ φ)
  by_cases hh : BoundOn.harm (two_stage_fibre H reply ρ φ accepted ok reruns positive)
  · simp only [hh, ite_true]
    have := fibre_rate H reply ρ φ accepted ok reruns positive hh
    unfold BoundOn.slack at this
    linarith
  · simp only [hh, ite_false, Finset.sum_const_zero, zero_div]
    have := BoundOn.knowledge_nonneg (two_stage_fibre H reply ρ φ accepted ok reruns positive)
    have := BoundOn.pairTerm_nonneg (two_stage_fibre H reply ρ φ accepted ok reruns positive)
    linarith

open Classical in
/-- **Failed extraction at the registered protocol's run.** Under `two_stage_run`'s hypotheses, over the
uniform coins of the run: the registered protocol ends with the verdict one while the block and child the run's
challenges select have a needed block that what the extractor returns does not explain
(`BoundOn.unexplainedAt`, in the run's fibre) with probability at most the average over the fibres of the
slack. There is no `31/32` here: this half is charged to the argument alone. -/
theorem two_stage_run_unexplained :
    Claims.Pr (fun c : r.Coins => RunAccepted r reply c ∧
        BoundOn.unexplainedAt (two_stage_fibre H reply (residueOf H.sixteen H.size c) (firstOf c) accepted ok
          reruns positive) (blockOf H.sixteen H.size c, childOf c)) ≤
      (∑ ρ : Bits (8 * 82 - 4), ∑ φ : Bits (8 * 320 - 1),
          BoundOn.slack (two_stage_fibre H reply ρ φ accepted ok reruns positive)) /
        ((Fintype.card (Bits (8 * 82 - 4)) : ℝ) * Fintype.card (Bits (8 * 320 - 1))) :=
  run_average H reply accepted
    (fun ρ φ a k => BoundOn.unexplainedAt (two_stage_fibre H reply ρ φ accepted ok reruns positive) (a, k))
    (fun ρ φ => BoundOn.slack (two_stage_fibre H reply ρ φ accepted ok reruns positive))
    fun ρ φ => BoundOn.unexplained_coord (two_stage_fibre H reply ρ φ accepted ok reruns positive) H.sixteen
      (fun a k => fibreKey H reply ρ (selected (layoutOf R) (fibreOf H reply ρ).first
        ((fibreOf H reply ρ).second a) a k))
      (fun a k w => RunAccepted r reply (runCoins r H.sixteen ρ H.size a k
        (glue r.schedule (fibreSetting H reply ρ φ a k) (List.ofFn φ) w)))
      fun _ _ _ => Iff.rfl

end Headline

end FlockArgument
