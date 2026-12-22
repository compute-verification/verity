import security.Definitions.Protocols.Read
import security.Proofs.Protocols.Reads
import security.Proofs.Accounting.Space
import security.Proofs.Accounting.Probes
import security.Proofs.Accounting.Several
import security.Proofs.Accounting.Patches

/-! The storage a pass of timed reads certifies, in three parts.

    | | Materialization | Functional correspondence | Complexity |
    |---|---|---|---|
    | Says | on a passed run the reply wires of the placed circuit carry one word, read at the port inside the window | that word is the word of the declared store at the released address | how many bits the charged devices held when the window opened |
    | Theorems | `attested_store`, `attested_declared` give `Attested.carried`; `Read.fixed` | the premise `checked`, or `declared` under a period | `Read.replies`, `timed_high`, `timed_storage`, `resident_bits`, `timed_space`, `timed_probes` |
    | Assumes | the port: the prover's reply is the reply wires' values. Core's runtime for the verdict (`Pass.passed_iff`, `Pass.reads_in_checks`) | the attester's check passes only on the stored word. Under a period, that it reads the store out of the declaration | `Read.Hardware`: a legal schedule, fresh address, c other input bits, and `Read.Speed`. A list of distinct stores and the pass rate. `timed_space` adds one device with one link |
    | Does not say | which gates hold the store, or that anything else reads those copies | that the declaration's store is what PoUW computes on | anything after the window, between probes or out of reach |

    Signal speed enters only through `Read.Speed`, in `Read.fixed`: what
    crosses into the devices in reach is the same for every address and is
    charged once. Without it the count is Core's `Pebbling.probes`, which
    charges later deliveries once per address. -/
set_option autoImplicit false
namespace Verity
open Accounting
variable {Op : Nat → Type} {C : CircuitDescription Op} {L W : Type}

theorem CircuitDescription.Reaches.input {g h : C.Gate} (path : C.Reaches g h)
    (input : C.computed h = false) : g = h := by
  cases path with
  | refl => rfl
  | step _ wire =>
    unfold computed at input
    unfold sources at wire
    split at input <;> simp_all

theorem CircuitDescription.Reaches.trans {g h k : C.Gate} (first : C.Reaches g h)
    (second : C.Reaches h k) : C.Reaches g k := by
  induction second with
  | refl => exact first
  | step _ wire ih => exact .step ih wire

/-- A value changes only below an input that changed. -/
theorem CircuitDescription.unreached {V : Type} (eval : ∀ {n}, Op n → (Fin n → V) → V)
    (x y : C.Gate → V) (moved : C.Gate → Prop)
    (same : ∀ g, C.computed g = false → ¬moved g → x g = y g)
    (g : C.Gate) (clear : ∀ a, moved a → ¬C.Reaches a g) :
    C.evaluate eval x g = C.evaluate eval y g := by
  let pick := fun b : Bool => if b then x else y
  have fixed := C.cut eval (fun h => ∀ a, moved a → ¬C.Reaches a h) pick (fun _ => ())
    (fun h cross u v _ => by
      rcases cross with ⟨inside,input⟩ | ⟨outside,k,inside,wire⟩
      · have eq := same h input fun is => inside h is (.refl h)
        simp only [C.evaluate_input eval _ h input]
        cases u <;> cases v <;> first | rfl | exact eq | exact eq.symm
      · exact (outside fun a is path => inside a is (.step path wire)).elim)
    g clear (u := true) (v := false) rfl
  exact fixed

/-- Along any wire path the delays add up to at least the direct delay. -/
theorem Placement.Delayed.cone {p : Placement C L} {delay : L → L → Nat} (signal : p.Delayed delay)
    {g h : C.Gate} (path : C.Reaches g h) :
    p.tick g + delay (p.device g) (p.device h) ≤ p.tick h := by
  induction path with
  | refl => rw [signal.here]; exact Nat.le_refl _
  | step _ wire ih =>
    rename_i h k _
    have last := signal.wire wire
    have short := signal.triangle (p.device g) (p.device h) (p.device k)
    omega

namespace PoUS
variable {p : Placement C L} {r m c : Nat}

/-- A gate below the address and above a reply wire is the address itself
    or an operation on a device in reach, inside the window. -/
theorem Read.confined (R : Read p r) {delay : L → L → Nat} (signal : p.Delayed delay)
    (due : R.Due delay) {x : W → Fin (m+1) → C.Trace} (fresh : R.Released x)
    {a g : C.Gate} {j : Fin r} (is : R.address a) (down : C.Reaches a g)
    (up : C.Reaches g (R.wires j)) :
    R.address g ∨ p.block (R.near delay) R.window g := by
  obtain ⟨_,at_,open_⟩ := fresh.enters a is
  have out := signal.cone down
  have back := signal.cone up
  have last := due j
  have short := signal.triangle (p.device g) (p.device (R.wires j)) R.port
  rw [at_] at out
  cases op : C.computed g with
  | false => exact .inl (down.input op ▸ is)
  | true => exact .inr ⟨op,by unfold Read.near; omega,by omega,by omega⟩

/-- What is charged for one read. The values, at address zero, of the
    copies the devices hold when the window opens and of every delivery
    to them in the window, c bits of their other inputs, and the reply
    to address zero. -/
noncomputable def Read.record (R : Read p r) (q : Pebbling p) (devices : L → Prop)
    (eval : ∀ {k}, Op k → Bits k → Bool) (x : W → Fin (m+1) → C.Trace) (side : W → Bits c)
    (w : W) :=
  let first := q.resident devices R.window.lower ++ q.received devices R.window
  let τ := C.evaluate eval (x w 0)
  ((Pebbling.contents first.length first τ,side w),fun j => τ (R.wires j))

/-- **Fixed at release.** The record fixes the reply to every address.
    Later deliveries are in it once: none of them can both depend on the
    address and reach the reply. -/
theorem Read.fixed (R : Read p r) {q : Pebbling p} {devices : L → Prop} {delay : L → L → Nat}
    {x : W → Fin (m+1) → C.Trace} {side : W → Bits c} (h : R.Hardware q devices delay x side)
    (eval : ∀ {k}, Op k → Bits k → Bool) :
    R.record q devices eval x side ⟶[∞,0] (fun w i j => C.evaluate eval (x w i) (R.wires j)) := by
  let τ := fun w i => C.evaluate eval (x w i)
  let S := p.block devices R.window
  let record := R.record q devices eval x side
  intro u v same
  -- With address zero the record covers the block of the devices.
  have zero (a b : W) (eq : record a = record b) (g : C.Gate) (at_ : S g ∨ C.enters S g) :
      τ a 0 g = τ b 0 g := by
    obtain ⟨pair,_⟩ := Prod.mk.inj eq
    obtain ⟨base,extra⟩ := Prod.mk.inj pair
    have boundary (k : C.Gate) (cross : C.enters S k) : τ a 0 k = τ b 0 k := by
      rcases q.boundary devices R.window h.legal k cross with held | moved | supplied
      · exact Pebbling.contents_eq (Nat.le_refl _) base k (List.mem_append_left _ held)
      · exact Pebbling.contents_eq (Nat.le_refl _) base k
          (List.mem_append_right _ (q.received_of_enters devices R.window moved))
      · simp only [τ,C.evaluate_input eval _ k supplied.2.2.2]
        by_cases is : R.address k
        · exact h.fresh.common a b 0 k is
        · exact h.coins a b extra k supplied.2.2.2 supplied.2.1 supplied.2.2.1 is
    rcases at_ with at_ | at_
    · exact C.determines S eval (fun w => x w 0) (E := fun w => w = a ∨ w = b) (record := record)
        (fun k cross c d hc hd same => by
          rcases hc with rfl | rfl <;> rcases hd with rfl | rfl
          · rfl
          · exact boundary k cross
          · exact (boundary k cross).symm
          · rfl) a b (.inl rfl) (.inr rfl) eq |> (congrFun · ⟨g,at_⟩)
    · exact boundary g at_
  -- A value the address cannot reach is its value at address zero.
  have still (w : W) (i : Fin (m+1)) (g : C.Gate) (clear : ∀ a, R.address a → ¬C.Reaches a g) :
      τ w i g = τ w 0 g :=
    C.unreached eval (x w i) (x w 0) R.address (fun k input no => h.fresh.fixed w i k input no) g clear
  funext i j
  let between := fun g => (∃ a, R.address a ∧ C.Reaches a g) ∧ ∃ j, C.Reaches g (R.wires j)
  have moving (g : C.Gate) (at_ : between g) : τ u i g = τ v i g :=
    C.cut eval between (fun w : W => x w i) record (fun k cross a b eq => by
      rcases cross with ⟨⟨⟨a0,is,down⟩,_⟩,input⟩ | ⟨outside,g',⟨⟨a0,is,down⟩,j,up⟩,wire⟩
      · simp only [C.evaluate_input eval _ k input]
        exact h.fresh.common a b i k (down.input input ▸ is)
      · have clear (a' : C.Gate) (is' : R.address a') (path : C.Reaches a' k) : False :=
          outside ⟨⟨a',is',path⟩,j,(CircuitDescription.Reaches.step (.refl k) wire).trans up⟩
        have block : S g' := by
          rcases R.confined h.speed.signal h.speed.due h.fresh is down up with input | ⟨op,close,ticks⟩
          · have same := (CircuitDescription.Reaches.step (.refl k) wire).input (h.fresh.enters g' input).1
            exact (clear a0 is (same ▸ down)).elim
          · exact ⟨op,h.speed.reach _ close,ticks⟩
        have base : τ a 0 k = τ b 0 k := by
          by_cases here : S k
          · exact zero a b eq k (.inl here)
          · exact zero a b eq k (.inr (.inr ⟨here,g',block,wire⟩))
        exact (still a i k clear).trans (base.trans (still b i k clear).symm)) g at_ same
  by_cases dep : ∃ a, R.address a ∧ C.Reaches a (R.wires j)
  · exact moving _ ⟨dep,j,.refl _⟩
  · have clear (a : C.Gate) (is : R.address a) (path : C.Reaches a (R.wires j)) : False :=
      dep ⟨a,is,path⟩
    exact (still u i _ clear).trans ((congrFun (Prod.mk.inj same).2 j).trans (still v i _ clear).symm)

/-- All replies of one device state: at most 2^(s+b+c+r) tables, for s
    copies held, b deliveries, c other input bits and r reply wires. -/
theorem Read.replies (R : Read p r) {q : Pebbling p} {devices : L → Prop} {delay : L → L → Nat}
    {x : W → Fin (m+1) → C.Trace} {side : W → Bits c} (h : R.Hardware q devices delay x side)
    (eval : ∀ {k}, Op k → Bits k → Bool) :
    possibilities (fun _ => True) (fun w i j => C.evaluate eval (x w i) (R.wires j))
      (2^((q.resident devices R.window.lower).length + q.delivered devices R.window + c + r)) := by
  have size : (q.resident devices R.window.lower ++ q.received devices R.window).length =
      (q.resident devices R.window.lower).length + q.delivered devices R.window := List.length_append
  have cap : possibilities (fun _ => True) (R.record q devices eval x side)
      (2^((q.resident devices R.window.lower ++ q.received devices R.window).length + c + r)) := by
    rw [Nat.pow_add,Nat.pow_add]
    exact ((bits _ _).pair (bits _ side)).pair (bits _ _)
  rw [← size]
  exact cap.determines fun _ _ _ _ same => R.fixed h eval same

end PoUS

namespace Accounting
open Properties
open Rounds (Party Inputs Message)

section
variable {X : Type} {m qn c r : Nat} {p : Placement C L}

/-- How passes meet the hardware. A world is a store and a second target,
    and `pass w i` is the verdict when address i is released. -/
structure Attested (pass : (Fin (m+1) → Fin qn) × X → Fin (m+1) → Prop)
    (decode : Message → Fin qn) (R : PoUS.Read p r) (eval : ∀ {k}, Op k → Bits k → Bool)
    (x : (Fin (m+1) → Fin qn) × X → Fin (m+1) → C.Trace) (pack : Bits r → Message) : Prop where
  /-- On a passed run the reply wires carry the world's stored word: the
      attester checked the reply it read at its port against that store. -/
  carried : ∀ w i, pass w i → decode (pack fun j => C.evaluate eval (x w i) (R.wires j)) = w.1 i

variable (pass : (Fin (m+1) → Fin qn) × X → Fin (m+1) → Prop)
  {decode : Message → Fin qn} {R : PoUS.Read p r} {run : Pebbling p}
  {devices : L → Prop} {delay : L → L → Nat} {eval : ∀ {k}, Op k → Bits k → Bool}
  {x : (Fin (m+1) → Fin qn) × X → Fin (m+1) → C.Trace}
  {side : (Fin (m+1) → Fin qn) × X → Bits c} {pack : Bits r → Message}
  (hardware : R.Hardware run devices delay x side) (attested : Attested pass decode R eval x pack)

open Classical in
/-- Core's pass table for one world: which addresses pass. -/
noncomputable def outcome (w : (Fin (m+1) → Fin qn) × X) (i : Fin (m+1)) : Bool :=
  decide (pass w i)

include attested in
private theorem read_off (w : (Fin (m+1) → Fin qn) × X) (i : Fin (m+1))
    (ok : outcome pass w i = true) :
    decode (pack fun j => C.evaluate eval (x w i) (R.wires j)) = w.1 i := by
  classical
  exact attested.carried w i (of_decide_eq_true ok)

include hardware attested in
/-- **What a pass establishes.** Among the stores that pass at all but e
    addresses, the record at release and e corrections fix the store: it
    is a function of values the charged devices held or received. Which
    gates hold them, and whether anything else read them, is not fixed. -/
theorem timed_recovery (e : Nat) :
    ∃ code : {w // PoUS.high e (outcome pass w) = true} → Fin (((m+1)*qn+1)^e),
      (fun w => (R.record run devices eval x side w.val,code w)) ⟶[∞,0] (fun w => w.val.1) :=
  Storage.recovery (W := {w // PoUS.high e (outcome pass w) = true})
    (fun w => R.record run devices eval x side w.val)
    (fun w i => decode (pack fun j => C.evaluate eval (x w.val i) (R.wires j))) (fun w => w.val.1)
    (fun w => outcome pass w.val)
    (fun u v same => by
      have replies := R.fixed hardware eval same
      funext i
      exact congrArg (fun f => decode (pack (f i))) replies)
    (fun w i ok => read_off pass attested w.val i ok)
    (fun w => of_decide_eq_true w.property)

variable {worlds : List ((Fin (m+1) → Fin qn) × X)} (unique : worlds.Nodup)

include hardware attested unique in
/-- **How many.** Stores that pass at all but e addresses are few: at
    most 2^k times the ways to replace e words, where k counts what the charged
    devices held when the window opened, what was delivered to them in
    the window, c bits of their other inputs and one reply. The second
    target need only follow from the replies and the store among such
    stores. Other probes and other parties are part of the run. -/
theorem timed_high (e : Nat)
    (target : ∀ u v, PoUS.high e (outcome pass u) = true → PoUS.high e (outcome pass v) = true →
      (∀ i j, C.evaluate eval (x u i) (R.wires j) = C.evaluate eval (x v i) (R.wires j)) →
      u.1 = v.1 → u.2 = v.2) :
    worlds.countP (PoUS.high e ∘ outcome pass) ≤
      2^((run.resident devices R.window.lower).length + run.delivered devices R.window + c + r) *
        Storage.patches qn (m+1) e :=
  Storage.space_patched worlds unique (fun w i j => C.evaluate eval (x w i) (R.wires j))
    (fun f i => decode (pack (f i))) _ e (read_off pass attested)
    ((R.replies hardware eval).restrict fun _ _ => trivial)
    (fun u v hu hv same => target u v hu hv fun i j => congrFun (congrFun same i) j)

include hardware attested unique in
/-- **Timed storage.** Count every store and every fresh address at one
    probe, rejections included. -/
theorem timed_storage (e : Nat)
    (target : ∀ u v, PoUS.high e (outcome pass u) = true → PoUS.high e (outcome pass v) = true →
      (∀ i j, C.evaluate eval (x u i) (R.wires j) = C.evaluate eval (x v i) (R.wires j)) →
      u.1 = v.1 → u.2 = v.2) :
    hits (worlds.flatMap fun w => (List.finRange (m+1)).map (Prod.mk w)) (fun z => pass z.1 z.2) ≤
      (m+1-(e+1)) * worlds.length + (e+1) *
        (2^((run.resident devices R.window.lower).length + run.delivered devices R.window + c + r) *
          Storage.patches qn (m+1) e) := by
  rw [hits.count _ (fun z => outcome pass z.1 z.2) (fun z => by simp [outcome])]
  exact Nat.le_trans (Storage.one_read worlds _ e) (Nat.add_le_add_left (Nat.mul_le_mul_left _
    (timed_high pass hardware attested unique e target)) _)

include hardware attested unique in
/-- If every listed store passes at every address, the stores number at
    most 2^k. For all stores of n bits this is n ≤ s + b + c + r. -/
theorem timed_required
    (target : ∀ u v, (∀ i j, C.evaluate eval (x u i) (R.wires j) = C.evaluate eval (x v i) (R.wires j)) →
      u.1 = v.1 → u.2 = v.2)
    (all : ∀ w ∈ worlds, ∀ i, pass w i) :
    worlds.length ≤
      2^((run.resident devices R.window.lower).length + run.delivered devices R.window + c + r) := by
  classical
  have high := timed_high pass hardware attested unique 0 fun u v _ _ => target u v
  have every : worlds.countP (PoUS.high 0 ∘ outcome pass) = worlds.length := by
    rw [List.countP_eq_length]
    intro w mem
    have full : (List.finRange (m+1)).countP (outcome pass w) = m+1 := by
      rw [List.countP_eq_length.mpr fun i _ => by simp [outcome,all w mem i],List.length_finRange]
    simp [PoUS.high,full]
  simpa [every,Storage.patches_zero] using high

include hardware attested unique in
/-- **Resident bits.** B ≤ s + b + c + r + a, every term a count of bits.

    * B is the base-two logarithm of the number of listed stores, all
      distinct: the entropy of a store drawn uniformly from the list. It
      is not the size of one store. A list of one store gives B = 0.
    * s is the number of one-bit copies held on the charged devices at the
      tick the window opens, in the one schedule that serves every run.
    * The side information allowed to those devices: b, the one-bit
      deliveries to them from other devices during the window, repeats
      included; c, the bits that fix their other inputs in the window;
      r, the width of one reply; a, the bits that say which e words
      differ from the prediction and what they are.
    * The pass rate is taken over every listed store with every address,
      rejections included: a uniform listed store and a uniform fresh
      address. The device may know the list and the store. It learns the
      address only at the port, at release (`Read.Released`).

    The bound is on the machine, for the family: a schedule with fewer
    resident copies cannot reach the pass rate over the list. It does not
    say which copies hold which store bits. -/
theorem resident_bits {B a e : Nat} (stores : worlds.length = 2^B) (few : e < m+1)
    (often : (m+1-e) * worlds.length ≤
      hits (worlds.flatMap fun w => (List.finRange (m+1)).map (Prod.mk w)) (fun z => pass z.1 z.2))
    (codes : (e+1) * Storage.patches qn (m+1) e ≤ 2^a)
    (target : ∀ u v, PoUS.high e (outcome pass u) = true → PoUS.high e (outcome pass v) = true →
      (∀ i j, C.evaluate eval (x u i) (R.wires j) = C.evaluate eval (x v i) (R.wires j)) →
      u.1 = v.1 → u.2 = v.2) :
    B ≤ (run.resident devices R.window.lower).length + run.delivered devices R.window + c + r + a := by
  have bound := Nat.le_trans often (timed_storage pass hardware attested unique e target)
  rw [show m+1-e = (m+1-(e+1)) + 1 by omega,Nat.add_mul,Nat.one_mul] at bound
  have size := Nat.le_of_add_le_add_left bound
  rw [stores,Nat.mul_left_comm] at size
  have all := Nat.le_trans size (Nat.mul_le_mul_left _ codes)
  rw [← Nat.pow_add] at all
  exact (Nat.pow_le_pow_iff_right (by decide : 1 < 2)).mp all

end

section
variable {I : Inputs} {S A Y X : Type} {n m qn r : Nat} {p : Placement C L}
  (P : Pass I A Y S) (t : (Fin (m+1) → Fin qn) × X → Fin (m+1) → RunInputs I n)
  (probe : Fin P.count) {decode : Message → Fin qn} {R : PoUS.Read p r}
  {eval : ∀ {k}, Op k → Bits k → Bool} {x : (Fin (m+1) → Fin qn) × X → Fin (m+1) → C.Trace}
  {pack : Bits r → Message}

/-- The pass alone, with the attester's own store. Its check passes only
    on the word of the world's store at the released address, and on a
    passed run the prover's reply is what the reply wires carried. -/
theorem attested_store
    (checked : ∀ w i s q b y, (t w i).input 0 P.stored = some s →
      (t w i).input (3*probe.val+1) (P.address probe) = some q →
      (t w i).input (3*probe.val+3) (P.measurement probe) = some y →
      P.timely probe y [P.encode s,q,b] = true → decode b = w.1 i)
    (port : ∀ w i, P.passed (t w i) →
      (t w i).reply (3*probe.val+2) = some (pack fun j => C.evaluate eval (x w i) (R.wires j))) :
    Attested (fun w i => P.passed (t w i)) decode R eval x pack where
  carried w i yes := by
    obtain ⟨_,s,hs,each⟩ := (P.passed_iff (t w i)).mp yes
    obtain ⟨q,b,y,hq,hb,hy,good⟩ := each probe
    cases Option.some.inj ((port w i yes).symm.trans hb)
    exact checked w i s q _ y hs hq hy good

/-- The pass as a child of a period, in the period's final schedule. Its
    check reads the store out of the period's declaration: whenever it
    passes on a declaration d, the reply is the word at the released
    address of the store the world declares. The same d is what
    registration, PoUB and PoUW read. -/
theorem attested_declared {v : Party} {a b combined proof : Rounds.Protocol I}
    {policy : Message → Bool} {accounting : List (Rounds.Protocol I)} {k : Nat}
    (built : Rounds.checks v a policy proof accounting = .ok b)
    (joined : b.conjunction v = .ok combined)
    (member : (Rounds.components v policy proof accounting)[k]? = some P.child)
    (declared : ∀ w i d q bits y, P.timely probe y [d,q,bits] = true →
      (t w i).input (Rounds.route a (Rounds.components v policy proof accounting) k
        (3*probe.val+3)) (P.measurement probe) = some y → decode bits = w.1 i)
    (port : ∀ w i bits, (t w i).reply (Rounds.route a (Rounds.components v policy proof accounting) k
        (3*probe.val+2)) = some bits →
      bits = pack fun j => C.evaluate eval (x w i) (R.wires j)) :
    Attested (fun w i => ∃ h, Program.play combined P.prover (t w i).input (t w i).reply = .ok h ∧
      h[Rounds.route a (Rounds.components v policy proof accounting) k (3*P.count+2)]?.join =
        some [true]) decode R eval x pack where
  carried w i := by
    rintro ⟨h,ran,yes⟩
    obtain ⟨d,q,bits,y,_,_,hb,hy,good⟩ :=
      P.reads_in_period (t w i) built joined member ran yes probe
    rw [← port w i bits hb]
    exact declared w i d q bits y good hy

end

/-- **Capacity and time.** With one charged device and one link into it,
    the exponent of the bounds above is at most the device's storage, the
    link's rate times the window, c and r. The window is the deadline
    less the release, plus twice the skew and one tick. The number of
    addresses does not multiply the traffic. -/
theorem timed_space {p : Placement C L} {r : Nat} (R : PoUS.Read p r) {run : Pebbling p}
    {space : L → Nat} {rate : L → L → Nat} {from_ b : L}
    (fits : run.Fits space rate) (cut : Mediated (· = b) rate from_ b) (c : Nat) :
    (run.resident (· = b) R.window.lower).length + run.delivered (· = b) R.window + c + r ≤
      space b + (R.deadline + R.skew + 1 - (R.release - R.skew)) * rate from_ b + c + r := by
  have held := run.required fits cut R.window.lower R.window.upper 0 (c+r)
    ((run.resident (· = b) R.window.lower).length + run.delivered (· = b) R.window + c + r)
    (by
      have whole : (⟨R.window.lower,R.window.upper⟩ : Std.Rco Nat) = R.window := rfl
      simp only [whole,Nat.mul_zero,Nat.add_zero]
      omega)
  simp only [PoUS.Read.window] at held ⊢
  omega

/-- **Several probes.** Count every world and every vector of fresh
    addresses, one for each probe. `ok` is the outcome of a probe given
    the addresses released before it, so a pass passes every probe along
    its vector. `node` is the conclusion of `timed_high` at the cut of
    each probe, with the earlier addresses part of the run. -/
theorem timed_reads {I : Inputs} {S A Y W : Type} {n k : Nat} (P : Pass I A Y S)
    (worlds : List W) (t : W → List (Fin k) → RunInputs I n)
    (ok : W → List (Fin k) → Fin k → Bool) (e N : Nat)
    (causal : ∀ w ι, ι.length = P.count → P.passed (t w ι) → Storage.reads (ok w) [] ι = true)
    (node : ∀ before : List (Fin k), before.length < P.count →
      worlds.countP (fun w => PoUS.high e (ok w before)) ≤ N) :
    hits (worlds.flatMap fun w => (Storage.vectors k P.count).map (Prod.mk w))
      (fun z => P.passed (t z.1 z.2)) ≤
      (k-(e+1))^P.count * worlds.length + k^P.count * (((List.range P.count).map (k^·)).sum * N) := by
  classical
  refine Nat.le_trans (List.countP_mono_left fun z mem yes => ?_)
    (Storage.several worlds ok e P.count N node)
  obtain ⟨w,_,at_⟩ := List.mem_flatMap.mp mem
  obtain ⟨ι,inside,rfl⟩ := List.mem_map.mp at_
  exact causal w ι (Storage.mem_vectors.mp inside) (of_decide_eq_true yes)

/-- **Causality of the pass.** If runs that share their first j+1
    addresses agree on everything before probe j's check ends, each
    probe has one outcome per choice of the addresses so far, and a
    passed run passes all of them. -/
theorem probes_of_agree {I : Inputs} {S A Y W : Type} {n k : Nat} (P : Pass I A Y S)
    (t : W → List (Fin k) → RunInputs I n)
    (agree : ∀ w (ι κ : List (Fin k)) j, ι.take (j+1) = κ.take (j+1) →
      Agree (3*j+4) (t w ι).input (t w κ).input (t w ι).reply (t w κ).reply) :
    ∃ ok : W → List (Fin k) → Fin k → Bool,
      (∀ w ι j (h : j < ι.length), ok w (ι.take j) ι[j] = true ↔ P.probed (t w ι) j) ∧
      ∀ w ι, ι.length = P.count → P.passed (t w ι) →
        ∀ j (h : j < ι.length), ok w (ι.take j) ι[j] = true := by
  classical
  let ok := fun w (b : List (Fin k)) (i : Fin k) =>
    decide (∃ ι : List (Fin k), ι.take (b.length+1) = b ++ [i] ∧ P.probed (t w ι) b.length)
  have spec (w) (ι : List (Fin k)) (j) (h : j < ι.length) :
      ok w (ι.take j) ι[j] = true ↔ P.probed (t w ι) j := by
    have size : (ι.take j).length = j := by simp; omega
    simp only [ok,decide_eq_true_eq,size]
    constructor
    · rintro ⟨κ,same,yes⟩
      refine P.probed_of_agree (agree w κ ι j ?_) yes
      rw [same,List.take_succ_eq_append_getElem h]
    · exact fun yes => ⟨ι,List.take_succ_eq_append_getElem h,yes⟩
  refine ⟨ok,spec,fun w ι size yes j h => (spec w ι j h).mpr ?_⟩
  exact P.probed_of_passed yes ⟨j,size ▸ h⟩

/-- **Several probes on one machine.** One placed circuit and one
    schedule serve the whole pass. Each probe has its own read, after each
    choice of earlier addresses, with the hardware assumptions at its own
    window. If every such read's exponent is at most K, the probes
    compound: only worlds that are high at some read escape the product. -/
theorem timed_probes {I : Inputs} {S A Y X : Type} {n m qn c r K : Nat} {p : Placement C L}
    (P : Pass I A Y S) {worlds : List ((Fin (m+1) → Fin qn) × X)} (unique : worlds.Nodup)
    (t : (Fin (m+1) → Fin qn) × X → List (Fin (m+1)) → RunInputs I n)
    (ok : (Fin (m+1) → Fin qn) × X → List (Fin (m+1)) → Fin (m+1) → Bool)
    (probes : ∀ w ι, ι.length = P.count → P.passed (t w ι) →
      ∀ j (h : j < ι.length), ok w (ι.take j) ι[j] = true)
    {decode : Message → Fin qn} {pack : Bits r → Message} {eval : ∀ {k}, Op k → Bits k → Bool}
    {run : Pebbling p} {devices : L → Prop} {delay : L → L → Nat}
    (R : List (Fin (m+1)) → PoUS.Read p r)
    (x : List (Fin (m+1)) → (Fin (m+1) → Fin qn) × X → Fin (m+1) → C.Trace)
    (side : List (Fin (m+1)) → (Fin (m+1) → Fin qn) × X → Bits c)
    (hardware : ∀ b, b.length < P.count → (R b).Hardware run devices delay (x b) (side b))
    (attested : ∀ b, b.length < P.count →
      Attested (fun w i => ok w b i = true) decode (R b) eval (x b) pack)
    (target : ∀ b u v, (∀ i j, C.evaluate eval (x b u i) ((R b).wires j) =
      C.evaluate eval (x b v i) ((R b).wires j)) → u.1 = v.1 → u.2 = v.2)
    (within : ∀ b, b.length < P.count → (run.resident devices (R b).window.lower).length +
      run.delivered devices (R b).window + c + r ≤ K) (e : Nat) :
    hits (worlds.flatMap fun w => (Storage.vectors (m+1) P.count).map (Prod.mk w))
      (fun z => P.passed (t z.1 z.2)) ≤
      (m+1-(e+1))^P.count * worlds.length +
        (m+1)^P.count * (((List.range P.count).map ((m+1)^·)).sum * (2^K * Storage.patches qn (m+1) e)) := by
  refine timed_reads P worlds t ok e _ (fun w ι size yes =>
    Storage.reads_of_each (ok w) [] ι fun j h => by simpa using probes w ι size yes j h) ?_
  intro b short
  have high := timed_high (fun w i => ok w b i = true) (hardware b short) (attested b short)
    unique e fun u v _ _ => target b u v
  have same : (PoUS.high e ∘ outcome fun w i => ok w b i = true) = fun w => PoUS.high e (ok w b) := by
    funext w
    have table : outcome (fun w i => ok w b i = true) w = ok w b := by
      funext i
      simp [outcome]
    simp only [Function.comp_apply,table]
  rw [same] at high
  exact Nat.le_trans high (Nat.mul_le_mul_right _ (Nat.pow_le_pow_right (by decide) (within b short)))

end Accounting
end Verity
