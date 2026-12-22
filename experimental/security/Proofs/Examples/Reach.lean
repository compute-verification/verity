import security.Proofs.Accounting.Reach

/-! Each field of `Read.Hardware` and the port are needed. A helper out of
    reach holds a two-bit store and selects the bit the address names.
    The device at the port holds nothing and receives nothing, so the
    count of `Read.replies` would allow two reply tables. There are four.
    In each example exactly one premise fails. -/
set_option autoImplicit false
namespace Verity.Example.Reach
open PoUS Accounting

inductive Op : Nat → Type where
  | select : Op 3

def eval : ∀ {n}, Op n → Bits n → Bool
  | _, .select, x => if x 0 then x 2 else x 1

/-- Gate 0 is the address bit, gates 1 and 2 the store, gate 3 the reply. -/
def circuit : CircuitDescription Op where
  size := 4
  gate
    | ⟨0,_⟩ | ⟨1,_⟩ | ⟨2,_⟩ => .input
    | ⟨3,_⟩ => .apply .select id
  outputCount := 0
  output := Fin.elim0

abbrev wire (i : Fin 4) : circuit.Gate := i

/-- Store w, address i. -/
def inputs (w : Fin 4) (i : Fin 2) : circuit.Trace := fun g =>
  match g with
  | ⟨0,_⟩ => i.val == 1
  | ⟨1,_⟩ => w.val.testBit 0
  | ⟨2,_⟩ => w.val.testBit 1
  | ⟨3,_⟩ => false

theorem reply (w : Fin 4) (i : Fin 2) :
    circuit.evaluate eval (inputs w i) (wire 3) = w.val.testBit i.val := by
  have h := circuit.evaluate_correct eval (inputs w i) (wire 3)
  change circuit.evaluate eval (inputs w i) (wire 3) = eval Op.select _ at h
  rw [h]
  clear h
  simp only [eval]
  rw [circuit.evaluate_input eval _ _ (by rfl),circuit.evaluate_input eval _ _ (by rfl),
    circuit.evaluate_input eval _ _ (by rfl)]
  revert w i
  decide

/-- Four stores give four reply tables. -/
theorem crowded {table : Fin 4 → Fin 2 → Fin 1 → Bool}
    (reads : ∀ w i j, table w i j = w.val.testBit i.val) :
    ¬possibilities (fun _ => True) table 2 := by
  intro cap
  have four := cap.count (List.finRange 4) (List.nodup_finRange 4) (by
    intro u v _ _ same
    have at_ (i : Fin 2) := congrFun (congrFun same i) 0
    simp only [reads] at at_
    have zero := at_ 0
    have one := at_ 1
    clear at_ same
    revert u v
    decide)
  simp [hits] at four

inductive Device where
  | port | helper
  deriving DecidableEq

def device : circuit.Gate → Device
  | ⟨0,_⟩ => .port
  | _ => .helper

/-- The helper hears the address in the tick of its release. -/
def instant : Placement circuit Device := ⟨device,fun _ => 0,fun _ => Nat.le_refl _⟩

/-- The helper answers one tick after the release. -/
def late : Placement circuit Device where
  device := device
  tick g := if g.val = 3 then 1 else 0
  forward := by decide

def tell : Delivery Device circuit.Gate := ⟨.port,.helper,wire 0⟩

def hears : Pebbling instant := ⟨fun _ => [],fun t => if t = 0 then [tell] else []⟩

def keeps : Pebbling late where
  held t := if t = 1 then [(.helper,wire 0),(.helper,wire 1),(.helper,wire 2)] else []
  moves t := if t = 0 then [tell] else []

theorem hears_legal : hears.Legal where
  initial := rfl
  send := by
    intro t d m
    cases t with
    | zero => cases List.mem_singleton.mp m; exact ⟨by decide,.inr ⟨rfl,rfl⟩⟩
    | succ t => simp [hears] at m
  keep := by intro t x g m; simp [hears] at m
  read := by
    unfold Pebbling.available Pebbling.localAt
    decide

theorem keeps_legal : keeps.Legal where
  initial := rfl
  send := by
    intro t d m
    cases t with
    | zero => cases List.mem_singleton.mp m; exact ⟨by decide,.inr ⟨rfl,rfl⟩⟩
    | succ t => simp [keeps] at m
  keep := by
    intro t x g m
    match t with
    | 0 =>
      revert g m
      unfold Pebbling.available Pebbling.localAt
      cases x <;> decide
    | t+1 => simp [keeps] at m
  read := by
    unfold Pebbling.available Pebbling.localAt
    decide

def apart (x y : Device) : Nat := if x = y then 0 else 1

/-- The attester's port: one address bit in, one reply wire out. -/
def read {p : Placement circuit Device} (release deadline : Nat) : Read p 1 :=
  ⟨.port,release,deadline,0,(· = wire 0),fun _ => wire 3⟩

theorem released {p : Placement circuit Device} (release deadline : Nat)
    (enters : release ≤ p.tick (wire 0)) (at_ : p.device (wire 0) = .port) :
    (read (p := p) release deadline).Released inputs where
  enters := by rintro g rfl; exact ⟨rfl,at_,enters⟩
  common := by rintro u v i g rfl; rfl
  fixed := by
    intro w i g _ no
    match g with
    | ⟨0,_⟩ => exact (no rfl).elim
    | ⟨1,_⟩ | ⟨2,_⟩ | ⟨3,_⟩ => rfl

theorem nothing {p : Placement circuit Device} (q : Pebbling p) (window : Std.Rco Nat)
    (away : ∀ z ∈ q.held window.lower, z.1 = .helper)
    (out : ∀ t, ∀ d ∈ q.moves t, d.dst = .helper) :
    (q.resident (· = .port) window.lower).length + q.delivered (· = .port) window = 0 := by
  have none (t : Nat) : q.incoming (· = .port) t = [] := by
    simp only [Pebbling.incoming,List.map_eq_nil_iff,List.filter_eq_nil_iff,decide_eq_true_eq]
    intro d m ⟨_,to⟩
    rw [out t d m] at to
    contradiction
  have empty : q.resident (· = .port) window.lower = [] := by
    simp only [Pebbling.resident,List.map_eq_nil_iff,List.filter_eq_nil_iff,decide_eq_true_eq]
    intro z m at_
    rw [away z m] at at_
    contradiction
  have still := q.delivered_le (· = .port) window 0 (fun t _ _ => by rw [none t]; exact Nat.le_refl _)
  rw [empty]
  simp only [List.length_nil]
  omega

/-- The count that `Read.replies` would give for the port alone. -/
def Counted {p : Placement circuit Device} (x : Fin 4 → Fin 2 → circuit.Trace) (R : Read p 1)
    (q : Pebbling p) : Prop :=
  possibilities (fun _ => True) (fun w i j => circuit.evaluate eval (x w i) (R.wires j))
    (2^((q.resident (· = .port) R.window.lower).length + q.delivered (· = .port) R.window + 0 + 1))

theorem uncounted {p : Placement circuit Device} (q : Pebbling p) (release deadline : Nat)
    (away : ∀ z ∈ q.held release, z.1 = .helper)
    (out : ∀ t, ∀ d ∈ q.moves t, d.dst = .helper) : ¬Counted inputs (read release deadline) q := by
  intro cap
  change possibilities _ _ (2^((q.resident (· = .port) release).length +
    q.delivered (· = .port) ⟨release,deadline+1⟩ + 0 + 1)) at cap
  rw [nothing q ⟨release,deadline+1⟩ away out] at cap
  exact crowded (fun w i _ => reply w i) cap

theorem hears_out (t : Nat) : ∀ d ∈ hears.moves t, d.dst = .helper := by
  cases t <;> simp [hears,tell]

theorem keeps_out (t : Nat) : ∀ d ∈ keeps.moves t, d.dst = .helper := by
  cases t <;> simp [keeps,tell]

theorem keeps_away (t : Nat) : ∀ z ∈ keeps.held t, z.1 = .helper := by
  by_cases h : t = 1 <;> simp [keeps,h]

theorem apart_metric : (∀ x, apart x x = 0) ∧ ∀ x y z, apart x z ≤ apart x y + apart y z :=
  ⟨by intro x; cases x <;> decide,by intro x y z; cases x <;> cases y <;> cases z <;> decide⟩

theorem late_delayed : late.Delayed apart :=
  ⟨by decide,apart_metric.1,apart_metric.2⟩

theorem far {p : Placement circuit Device} (R : Read p 1) (at_ : R.port = .port)
    (short : R.window.upper ≤ R.window.lower + 2) (y : Device) (close : R.near apart y) :
    y = .port := by
  cases y with
  | port => rfl
  | helper =>
    unfold Read.near at close
    rw [at_] at close
    have : R.window.lower + 1 + 1 < R.window.upper := close
    omega

/-- **`speed.reach`.** Without delay the helper is in reach. Charging the port
    alone fails, with every wire at one tick. -/
theorem reach_needed :
    let R : Read instant 1 := read 0 0
    instant.Delayed (fun _ _ => 0) ∧ R.Due (fun _ _ => 0) ∧ R.Released inputs ∧ hears.Legal ∧
    R.near (fun _ _ => 0) .helper ∧ ¬Counted inputs R hears :=
  ⟨⟨fun wire => instant.forward wire,fun _ => rfl,fun _ _ _ => Nat.zero_le _⟩,
    fun _ => Nat.zero_lt_one,released _ _ (Nat.le_refl _) rfl,hears_legal,Nat.zero_lt_one,
    uncounted hears _ _ (fun _ m => nomatch m) hears_out⟩

/-- **`speed.signal`.** Call the helper one tick away and it leaves reach, but
    the placement lets it hear the address at once. -/
theorem signal_needed :
    let R : Read instant 1 := read 0 1
    R.Due apart ∧ R.Released inputs ∧ hears.Legal ∧ (∀ y, R.near apart y → y = .port) ∧
    ¬Counted inputs R hears ∧ ¬instant.Delayed apart :=
  ⟨fun _ => (by decide : instant.tick (wire 3) + apart .helper .port < 2),
    released _ _ (Nat.le_refl _) rfl,hears_legal,far _ rfl (Nat.le_refl _),
    uncounted hears _ _ (fun _ m => nomatch m) hears_out,
    fun signal => absurd (signal.wire (g := wire 0) (h := wire 3) (by decide)) (by decide)⟩

/-- **`speed.due`.** The placement obeys the delay, the helper is out of reach,
    but its reply is at the port one tick after the window closes. -/
theorem due_needed :
    let R : Read late 1 := read 0 1
    late.Delayed apart ∧ R.Released inputs ∧ keeps.Legal ∧ (∀ y, R.near apart y → y = .port) ∧
    ¬Counted inputs R keeps ∧ ¬R.Due apart :=
  ⟨late_delayed,released _ _ (Nat.le_refl _) rfl,keeps_legal,far _ rfl (Nat.le_refl _),
    uncounted keeps _ _ (keeps_away _) keeps_out,fun due => absurd (due 0) (by decide)⟩

/-- **`fresh.enters`.** Open the window one tick after the address is out
    and the helper's reply is due, though the helper is out of reach. -/
theorem release_needed :
    let R : Read late 1 := read 1 2
    late.Delayed apart ∧ R.Due apart ∧ keeps.Legal ∧ (∀ y, R.near apart y → y = .port) ∧
    ¬Counted inputs R keeps ∧ ¬R.Released inputs :=
  ⟨late_delayed,fun _ => (by decide : late.tick (wire 3) + apart .helper .port < 3),keeps_legal,
    far _ rfl (Nat.le_refl _),uncounted keeps _ _ (keeps_away _) keeps_out,
    fun fresh => absurd (fresh.enters (wire 0) rfl).2.2 (by decide)⟩

/-- The helper's own input already names the bit the address will ask for. -/
def leaked (w : Fin 4) (i : Fin 2) : circuit.Trace := fun g =>
  match g with
  | ⟨1,_⟩ => w.val.testBit i.val
  | _ => false

/-- **`fresh.fixed`.** The helper is out of reach and its wire is due, but
    an input of the run other than the address varies with the address. -/
theorem fresh_needed :
    let R : Read late 1 := ⟨.port,0,1,0,(· = wire 0),fun _ => wire 1⟩
    late.Delayed apart ∧ R.Due apart ∧ keeps.Legal ∧ (∀ y, R.near apart y → y = .port) ∧
    ¬Counted leaked R keeps ∧ ¬R.Released leaked := by
  refine ⟨late_delayed,fun _ => (by decide : late.tick (wire 1) + apart .helper .port < 2),
    keeps_legal,far _ rfl (Nat.le_refl _),fun cap => ?_,
    fun fresh => absurd (fresh.fixed 1 1 (wire 1) rfl (by decide)) (by decide)⟩
  change possibilities _ _ (2^((keeps.resident (· = .port) 0).length +
    keeps.delivered (· = .port) ⟨0,2⟩ + 0 + 1)) at cap
  rw [nothing keeps ⟨0,2⟩ (keeps_away _) keeps_out] at cap
  exact crowded (fun w i _ => circuit.evaluate_input eval _ _ (by rfl)) cap

/-! The port. Without it a verdict says nothing about any device: the
    candidate replies may come from anywhere. -/

inductive Ask : Rounds.Inputs where
  | store : Ask "A" (Fin 4)
  | address : Ask "A" Rounds.Message
  | elapsed : Ask "A" Nat
  | witness : Ask "P" Unit

/-- The reply is the addressed bit of the published store, by tick 5. -/
def check (elapsed : Nat) : List Rounds.Message → Bool
  | [[low,high],[q],[b]] => decide (elapsed ≤ 5) && b == (if q then high else low)
  | _ => false

/-- Replies that know the store, with nothing computed anywhere. -/
def carry (w : Fin 4) (i : Fin 2) : Properties.RunInputs Ask 0 where
  initial := Fin.elim0
  fresh _ := []
  input _ := fun {_ _} request => match request with
    | .store => some w
    | .address => some [i.val == 1]
    | .elapsed => some 0
    | .witness => some ()
  reply _ := some [w.val.testBit i.val]

def pass : Properties.Pass Ask Unit Nat (Fin 4) where
  prover := "P"
  attester := "A"
  verifier := "V"
  count := 1
  stored := .store
  encode s := [s.val.testBit 0,s.val.testBit 1]
  witness := .witness
  address _ := .address
  measurement _ := .elapsed
  read _ _ := none
  timely _ := check
  attests := by decide
  verifies := by decide

/-- **`port`.** Every store passes at every address. With an empty
    device `timed_storage` would allow five of these eight pairs. -/
theorem port_needed (w : Fin 4) (i : Fin 2) : pass.passed (carry w i) := by
  rw [pass.passed_iff]
  refine ⟨Nat.zero_lt_one,w,rfl,fun _ => ⟨_,_,_,rfl,rfl,rfl,?_⟩⟩
  change check 0 [[w.val.testBit 0,w.val.testBit 1],[i.val == 1],[w.val.testBit i.val]] = true
  revert w i
  decide

example : (2-(0+1)) * 4 + (0+1) * (2^0 * (2*2+1)^0) = 5 := rfl

/-! Numbers. Four stores of two bits, two addresses, one reply wire. -/

abbrev World := (Fin 2 → Fin 2) × Unit

def code (w : World) : Fin 4 := ⟨(w.1 0).val + 2*(w.1 1).val,by omega⟩

def store (s : Fin 4) : World := (fun i => if s.val.testBit i.val then 1 else 0,())

def stores : List World := (List.finRange 4).map store

theorem stores_unique : stores.Nodup := by
  have back : ∀ s, code (store s) = s := by decide
  exact List.pairwise_map.mpr ((List.nodup_finRange 4).imp fun ne eq =>
    ne ((back _).symm.trans ((congrArg code eq).trans (back _))))

theorem coded {p : Placement circuit Device} (release deadline : Nat)
    (enters : release ≤ p.tick (wire 0)) (at_ : p.device (wire 0) = .port) (wires : Fin 1 → circuit.Gate) :
    (⟨.port,release,deadline,0,(· = wire 0),wires⟩ : Read p 1).Released
      (fun (w : World) i => inputs (code w) i) where
  enters := by rintro g rfl; exact ⟨rfl,at_,enters⟩
  common := by rintro u v i g rfl; rfl
  fixed := by
    intro w i g _ no
    match g with
    | ⟨0,_⟩ => exact (no rfl).elim
    | ⟨1,_⟩ | ⟨2,_⟩ | ⟨3,_⟩ => rfl

/-- The port answers alone within two ticks. The one wire it drives in time is the address. -/
def alone : Read late 1 := ⟨.port,0,1,0,(· = wire 0),fun _ => wire 0⟩

theorem alone_hardware : alone.Hardware keeps (· = .port) apart
    (fun (w : World) i => inputs (code w) i) (fun _ => (Fin.elim0 : Bits 0)) where
  legal := keeps_legal
  speed := ⟨late_delayed,fun _ => (by decide : late.tick (wire 0) + apart .port .port < 2),
    far alone rfl (Nat.le_refl _)⟩
  fresh := coded 0 1 (Nat.le_refl _) rfl _
  coins := by
    intro u v _ g _ here _ no
    match g with
    | ⟨0,_⟩ => exact (no rfl).elim
    | ⟨1,_⟩ | ⟨2,_⟩ | ⟨3,_⟩ => cases here

/-- **Out of reach.** The helper holds the store one tick away and the
    deadline leaves two ticks. Whatever the pass, the replies and the
    check, at most six of the eight pairs of a store and a fresh address
    pass. -/
theorem out_of_reach (pass : World → Fin 2 → Prop) (decode : Rounds.Message → Fin 2)
    (pack : Bits 1 → Rounds.Message)
    (attested : Attested pass decode alone eval (fun (w : World) i => inputs (code w) i) pack) :
    hits (stores.flatMap fun w => (List.finRange 2).map (Prod.mk w)) (fun z => pass z.1 z.2) ≤ 6 := by
  have bound := timed_storage pass alone_hardware attested stores_unique 0 fun _ _ _ _ _ _ => rfl
  change _ ≤ (1+1-(0+1)) * stores.length + (0+1) * (2^((keeps.resident (· = .port) 0).length +
    keeps.delivered (· = .port) ⟨0,2⟩ + 0 + 1) * Storage.patches 2 (1+1) 0) at bound
  rw [nothing keeps ⟨0,2⟩ (keeps_away _) keeps_out] at bound
  exact bound

/-- **In reach.** One more tick before the deadline and the helper must
    be charged. Its two store bits enter the count, which then allows
    all eight pairs: 4 + 2^3 = 12. -/
def helped : Read late 1 := read 0 2

theorem helped_hardware : helped.Hardware keeps (fun _ => True) apart
    (fun (w : World) i => inputs (code w) i) (fun w j => (code w).val.testBit j.val : World → Bits 2) where
  legal := keeps_legal
  speed := ⟨late_delayed,fun _ => (by decide : late.tick (wire 3) + apart .helper .port < 3),
    fun _ _ => trivial⟩
  fresh := coded 0 2 (Nat.le_refl _) rfl _
  coins := by
    intro u v same g input _ _ no
    match g with
    | ⟨0,_⟩ => exact (no rfl).elim
    | ⟨1,_⟩ => exact congrFun same 0
    | ⟨2,_⟩ => exact congrFun same 1
    | ⟨3,_⟩ => cases input

theorem helper_in_reach : helped.near apart .helper :=
  (by decide : 0 - 0 + apart .port .helper + apart .helper .port < 2 + 0 + 1)

example : (1+1-(0+1)) * 4 + (0+1) * (2^(0+0+2+1) * ((1+1)*2+1)^0) = 12 := rfl

/-! `resident_bits` for the store of Core's matrix example, eight words of
    eight bits. The list holds 2^64 distinct stores, so B = 64. A reply is
    one word, r = 8. The charged devices have no other input, c = 0. The
    verdict is any that carries the store, the period's included. The
    conclusion counts one-bit copies resident on the charged devices when
    the window opens plus one-bit deliveries to them in the window. With
    no delivery it is resident copies alone. -/

section
variable {Op : Nat → Type} {C : CircuitDescription Op} {L : Type} {p : Placement C L}
  {worlds : List ((Fin 8 → Fin 256) × Unit)} (pass : (Fin 8 → Fin 256) × Unit → Fin 8 → Prop)
  {decode : Rounds.Message → Fin 256} {R : Read p 8} {run : Pebbling p} {devices : L → Prop}
  {delay : L → L → Nat} {eval : ∀ {k}, Op k → Bits k → Bool}
  {x : (Fin 8 → Fin 256) × Unit → Fin 8 → C.Trace} {side : (Fin 8 → Fin 256) × Unit → Bits 0}
  {pack : Bits 8 → Rounds.Message}
  (hardware : R.Hardware run devices delay x side) (attested : Attested pass decode R eval x pack)
  (unique : worlds.Nodup) (stores : worlds.length = 2^64)

include hardware attested unique stores in
/-- Pass rate one over the 2^64 stores and eight addresses: at least 56
    copies, 64 less the 8 bits of one reply. -/
theorem all_pass (often : 8 * worlds.length ≤
      hits (worlds.flatMap fun w => (List.finRange 8).map (Prod.mk w)) (fun z => pass z.1 z.2)) :
    56 ≤ (run.resident devices R.window.lower).length + run.delivered devices R.window := by
  have h := resident_bits (m := 7) (a := 0) (e := 0) pass hardware attested unique stores
    (by decide) often (by decide) fun _ _ _ _ _ _ => rfl
  omega

include hardware attested unique stores in
/-- Pass rate 7/8 over the same pairs: at least 43 copies, 64 less the
    reply and 13 bits for one missed word and where it is. -/
theorem one_miss (often : 7 * worlds.length ≤
      hits (worlds.flatMap fun w => (List.finRange 8).map (Prod.mk w)) (fun z => pass z.1 z.2)) :
    43 ≤ (run.resident devices R.window.lower).length + run.delivered devices R.window := by
  have h := resident_bits (m := 7) (a := 13) (e := 1) pass hardware attested unique stores
    (by decide) often (by decide) fun _ _ _ _ _ _ => rfl
  omega

end

end Verity.Example.Reach
