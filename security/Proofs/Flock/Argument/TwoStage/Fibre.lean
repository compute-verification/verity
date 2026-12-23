import Proofs.Flock.Argument.TwoStage.Registered
import evidence.Constructions.Flock.Challenge

/-!
# The fibre of a reply: one two-stage prover for each value of the unread challenge bits

* `glue`, `glue_at`, `coin_length`: a setting's first message and live coins as the registered schedule's coins.
* `fibre`: the abstract prover a reply is once the first challenge's unread bits are fixed; `runCoins`: the
  run's coins of a block, those bits, a child and Flock's coins; `fibre_accepted`: on an accepted run the
  fibre's commitments are the bytes the reply sent, and Flock's own run against its base prover is accepted.
* `Extracted.Bounded.of_accepted`, `Bound.on`: `BoundOn` of an event inside the abstract run's acceptance.
* `two_stage_fibre`: `BoundOn` of the registered run's verdict in one fibre (`RunBound`).
-/

set_option autoImplicit false

namespace Verity.Security.Sampled.Extracted

variable {A R B Q : Type} {Op : Nat → Type} {Blind : Type} {width : Nat} {s : SPOT.Table A R B}
  {D : CircuitDescription Op} {assign : D.Gate → Option s.Child} {commit : Commitment Blind width} {eval : ∀ {n}, Op n → Bits n → Bool}
  {x : Extracted s Q D assign commit eval}

/-- **`Bounded` holds of every event inside the accepting one.** Both of its counts are of runs the event
holds on. Candidate for Core's `Extracted.lean`. -/
theorem Bounded.of_accepted {harmful : (B → Bool) → Prop} {ε : ErrorRate}
    {trials : List Q} {one : List (Entry D.Gate width)} {two : A → List (Entry D.Gate width)}
    {accepted accepted' : (A × R) × Q → Prop} {K : Nat}
    (h : x.Bounded harmful ε trials one two accepted K) (sub : ∀ u, accepted' u → accepted u) :
    x.Bounded harmful ε trials one two accepted' K := by
  obtain ⟨β, small, explained, survive⟩ := h
  exact ⟨β, small, Nat.le_trans (hits.mono _ fun u hu => ⟨sub u hu.1, hu.2⟩) explained,
    survive.imp id fun le => Nat.le_trans (hits.mono _ sub) le⟩

end Verity.Security.Sampled.Extracted

namespace FlockArgument

open Verity Verity.Flock.Argument Verity.Security Verity.Security.Sampled FlockSoundness FlockSoundness.Refine
open Rounds (Message History Protocol)

variable (r : Registered)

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
    Option.some.inj (hc.symm.trans (Verity.Flock.Argument.toBytes_ofFn _))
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

variable {c : Chain} {blocks : ℕ} {r₁ : List ℕ} {Q : Type} {F : Q → Argued}
  {key : CircuitStatement (c.circuit (2 * blocks)) rowCommitment → Q}

open Classical in
/-- `Bound` holds of every event inside the abstract run's acceptance of the selected child. -/
theorem Bound.on {p : Prover ByteArray (Fin blocks) ByteArray (Fin 2) (layout c blocks r₁).design.Child
      (Rounds.Reply Ask)}
    {read : Reading (layout c blocks r₁).design (c.circuit (2 * blocks)) (layout c blocks r₁).owner
      rowCommitment Op.eval
      (fun st => Argued.Related F (key st))
      (fun w j => (design (layout c blocks r₁)).statement () p.first w.1 (p.second w.1) w.2 j)}
    [Fintype Q] {reruns : ℕ} (h : Bound p read reruns)
    {accepted : (Fin blocks × Fin 2) × (Argued.Coins F × Argued.Seed F reruns) → Prop}
    (sub : ∀ u, accepted u →
      Accepted (F (key (selected (layout c blocks r₁) p.first (p.second u.1.1) u.1.1 u.1.2))).setting
        (Argued.run F (p.base u.1.1 u.1.2 ⟨u.1.1, u.1.2⟩) u.2.1
          (key (selected (layout c blocks r₁) p.first (p.second u.1.1) u.1.1 u.1.2)))) :
    BoundOn p read reruns accepted := by
  obtain ⟨E, exact, bounded⟩ := h
  refine ⟨E, exact, Extracted.Bounded.of_accepted bounded fun u hu => ?_⟩
  refine (accepts_run _ _ _ _ _ _).mpr fun j hj => ?_
  have hj' : j ∈ [(⟨u.1.1, u.1.2⟩ : (layout c blocks r₁).design.Child)] := by
    simpa [design, PortLayout.design, SPOT.Table.selected, verifier] using hj
  obtain rfl := List.mem_singleton.mp hj'
  exact sub u hu

end BoundOn

/-! ## The bound in one fibre -/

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
  obtain ⟨c, rfl, hc⟩ := child_of_setting H.registers H.unshared H.plan hs (List.ofFn φ)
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
  BoundOn (F := fun q => (fibreChild H reply ρ φ q).instance.argued) (key := fibreKey H reply ρ) (fibreOf H reply ρ)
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

end FlockArgument
