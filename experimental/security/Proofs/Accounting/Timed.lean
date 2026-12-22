import security.Definitions.Protocols.Timed
import security.Proofs.Protocols.Timed
import security.Proofs.Accounting.Space
import security.Proofs.Accounting.Probes
import security.Proofs.Accounting.Several

/-! From an accepted timed read to what the devices in reach held.
    Signal delay confines everything that both depends on the address and
    reaches the reply to the devices in reach, inside the window. What
    crosses into them from outside is therefore the same for every
    address and is charged once. -/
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
theorem Read.fixed (R : Read p r) (q : Pebbling p) (legal : q.Legal) (devices : L → Prop)
    {delay : L → L → Nat} (signal : p.Delayed delay) (reach : ∀ y, R.near delay y → devices y)
    (due : R.Due delay) (eval : ∀ {k}, Op k → Bits k → Bool)
    (x : W → Fin (m+1) → C.Trace) (fresh : R.Released x) (side : W → Bits c)
    (coins : ∀ u v, side u = side v → ∀ g, p.supplied devices R.window g → ¬R.address g →
      x u 0 g = x v 0 g) :
    R.record q devices eval x side ⟶[∞,0] (fun w i j => C.evaluate eval (x w i) (R.wires j)) := by
  let τ := fun w i => C.evaluate eval (x w i)
  let S := p.block devices R.window
  let record := R.record q devices eval x side
  intro u v same
  -- With address zero the record covers the block of the devices.
  have zero (a b : W) (eq : record a = record b) (g : C.Gate) (h : S g ∨ C.enters S g) :
      τ a 0 g = τ b 0 g := by
    obtain ⟨pair,_⟩ := Prod.mk.inj eq
    obtain ⟨base,extra⟩ := Prod.mk.inj pair
    have boundary (k : C.Gate) (cross : C.enters S k) : τ a 0 k = τ b 0 k := by
      rcases q.boundary devices R.window legal k cross with held | moved | supplied
      · exact Pebbling.contents_eq (Nat.le_refl _) base k (List.mem_append_left _ held)
      · exact Pebbling.contents_eq (Nat.le_refl _) base k
          (List.mem_append_right _ (q.received_of_enters devices R.window moved))
      · simp only [τ,C.evaluate_input eval _ k supplied.2.2.2]
        by_cases is : R.address k
        · exact fresh.common a b 0 k is
        · exact coins a b extra k supplied is
    rcases h with h | h
    · exact C.determines S eval (fun w => x w 0) (E := fun w => w = a ∨ w = b) (record := record)
        (fun k cross c d hc hd same => by
          rcases hc with rfl | rfl <;> rcases hd with rfl | rfl
          · rfl
          · exact boundary k cross
          · exact (boundary k cross).symm
          · rfl) a b (.inl rfl) (.inr rfl) eq |> (congrFun · ⟨g,h⟩)
    · exact boundary g h
  -- A value the address cannot reach is its value at address zero.
  have still (w : W) (i : Fin (m+1)) (g : C.Gate) (clear : ∀ a, R.address a → ¬C.Reaches a g) :
      τ w i g = τ w 0 g :=
    C.unreached eval (x w i) (x w 0) R.address (fun h input no => fresh.fixed w i h input no) g clear
  funext i j
  let between := fun g => (∃ a, R.address a ∧ C.Reaches a g) ∧ ∃ j, C.Reaches g (R.wires j)
  have moving (g : C.Gate) (h : between g) : τ u i g = τ v i g :=
    C.cut eval between (fun w : W => x w i) record (fun k cross a b eq => by
      rcases cross with ⟨⟨⟨a0,is,down⟩,_⟩,input⟩ | ⟨outside,h,⟨⟨a0,is,down⟩,j,up⟩,wire⟩
      · simp only [C.evaluate_input eval _ k input]
        exact fresh.common a b i k (down.input input ▸ is)
      · have clear (a' : C.Gate) (is' : R.address a') (path : C.Reaches a' k) : False :=
          outside ⟨⟨a',is',path⟩,j,(CircuitDescription.Reaches.step (.refl k) wire).trans up⟩
        have block : S h := by
          rcases R.confined signal due fresh is down up with input | ⟨op,close,ticks⟩
          · have same := (CircuitDescription.Reaches.step (.refl k) wire).input (fresh.enters h input).1
            exact (clear a0 is (same ▸ down)).elim
          · exact ⟨op,reach _ close,ticks⟩
        have base : τ a 0 k = τ b 0 k := by
          by_cases here : S k
          · exact zero a b eq k (.inl here)
          · exact zero a b eq k (.inr (.inr ⟨here,h,block,wire⟩))
        exact (still a i k clear).trans (base.trans (still b i k clear).symm)) g h same
  by_cases dep : ∃ a, R.address a ∧ C.Reaches a (R.wires j)
  · exact moving _ ⟨dep,j,.refl _⟩
  · have clear (a : C.Gate) (is : R.address a) (path : C.Reaches a (R.wires j)) : False :=
      dep ⟨a,is,path⟩
    exact (still u i _ clear).trans ((congrFun (Prod.mk.inj same).2 j).trans (still v i _ clear).symm)

/-- All replies of one device state: at most 2^(s+b+c+r) tables, for s
    copies held, b deliveries, c other input bits and r reply wires. -/
theorem Read.replies (R : Read p r) (q : Pebbling p) (legal : q.Legal) (devices : L → Prop)
    {delay : L → L → Nat} (signal : p.Delayed delay) (reach : ∀ y, R.near delay y → devices y)
    (due : R.Due delay) (eval : ∀ {k}, Op k → Bits k → Bool)
    (x : W → Fin (m+1) → C.Trace) (fresh : R.Released x) (side : W → Bits c)
    (coins : ∀ u v, side u = side v → ∀ g, p.supplied devices R.window g → ¬R.address g →
      x u 0 g = x v 0 g) :
    possibilities (fun _ => True) (fun w i j => C.evaluate eval (x w i) (R.wires j))
      (2^((q.resident devices R.window.lower).length + q.delivered devices R.window + c + r)) := by
  have size : (q.resident devices R.window.lower ++ q.received devices R.window).length =
      (q.resident devices R.window.lower).length + q.delivered devices R.window := List.length_append
  have cap : possibilities (fun _ => True) (R.record q devices eval x side)
      (2^((q.resident devices R.window.lower ++ q.received devices R.window).length + c + r)) := by
    rw [Nat.pow_add,Nat.pow_add]
    exact ((bits _ _).pair (bits _ side)).pair (bits _ _)
  rw [← size]
  exact cap.determines fun _ _ _ _ same =>
    R.fixed q legal devices signal reach due eval x fresh side coins same

end PoUS

namespace Accounting
open Properties
open Rounds (Party Inputs Message)

section
variable {I : Inputs} {S A Y X : Type} {count n m qn c r : Nat}
  (prover a v : Party) (stored : I a S) (encode : S → Message) (witness : I prover A)
  (address : Fin count → I a Message) (measurement : Fin count → I a Y)
  (honest : A → Message → Option Message) (timely : Fin count → Y → List Message → Bool)
  (attester : a ≠ prover) (verifier : v ≠ prover)
  -- Vary the store and a second target. One fresh address goes to one probe.
  (worlds : List ((Fin (m+1) → Fin qn) × X)) (unique : worlds.Nodup)
  (t : (Fin (m+1) → Fin qn) × X → Fin (m+1) → RunInputs I n) (probe : Fin count)
  (decode : Message → Fin qn)
  (checked : ∀ w i s q b y, (t w i).input 0 stored = some s →
    (t w i).input (3*probe.val+1) (address probe) = some q →
    (t w i).input (3*probe.val+3) (measurement probe) = some y →
    timely probe y [encode s,q,b] = true → decode b = w.1 i)
  -- The same runs on placed hardware.
  {p : Placement C L} (R : PoUS.Read p r) (run : Pebbling p) (legal : run.Legal)
  {delay : L → L → Nat} (signal : p.Delayed delay) (due : R.Due delay)
  (eval : ∀ {k}, Op k → Bits k → Bool) (x : (Fin (m+1) → Fin qn) × X → Fin (m+1) → C.Trace)
  (fresh : R.Released x) (side : (Fin (m+1) → Fin qn) × X → Bits c) (pack : Bits r → Message)
  (port : ∀ w i, passed prover a v count stored encode witness address measurement honest timely (t w i) →
    (t w i).reply (3*probe.val+2) = some (pack fun j => C.evaluate eval (x w i) (R.wires j)))
  (target : ∀ u v, (∀ i j, C.evaluate eval (x u i) (R.wires j) = C.evaluate eval (x v i) (R.wires j)) →
    u.1 = v.1 → u.2 = v.2)

open Classical in
/-- Core's pass table for one world: which addresses the pass accepts. -/
noncomputable def outcome (w : (Fin (m+1) → Fin qn) × X) (i : Fin (m+1)) : Bool :=
  decide (passed prover a v count stored encode witness address measurement honest timely (t w i))

include attester verifier checked port in
/-- On a passed run the reply wires carry the stored word. -/
private theorem read_off (w : (Fin (m+1) → Fin qn) × X) (i : Fin (m+1))
    (ok : outcome prover a v stored encode witness address measurement honest timely t w i = true) :
    decode (pack fun j => C.evaluate eval (x w i) (R.wires j)) = w.1 i := by
  classical
  have yes := of_decide_eq_true ok
  obtain ⟨_,s,hs,each⟩ := (passed_iff prover a v count stored encode witness address
    measurement honest timely (t w i) attester verifier).mp yes
  obtain ⟨q,b,y,hq,hb,hy,good⟩ := each probe
  cases Option.some.inj ((port w i yes).symm.trans hb)
  exact checked w i s q _ y hs hq hy good

include attester verifier checked legal signal due fresh port in
/-- **What a pass establishes.** Among the stores that pass at all but e
    addresses, the record at release and e corrections fix the store: it
    is a function of values the devices in reach held or received. Which
    gates hold them, and whether anything else read them, is not fixed. -/
theorem timed_recovery (devices : L → Prop) (reach : ∀ y, R.near delay y → devices y)
    (coins : ∀ u v, side u = side v → ∀ g, p.supplied devices R.window g → ¬R.address g →
      x u 0 g = x v 0 g) (e : Nat) :
    ∃ code : {w // PoUS.high e (outcome prover a v stored encode witness address measurement
        honest timely t w) = true} → Fin (((m+1)*qn+1)^e),
      (fun w => (R.record run devices eval x side w.val,code w)) ⟶[∞,0] (fun w => w.val.1) :=
  Storage.recovery (W := {w // PoUS.high e (outcome prover a v stored encode witness address
      measurement honest timely t w) = true}) (fun w => R.record run devices eval x side w.val)
    (fun w i => decode (pack fun j => C.evaluate eval (x w.val i) (R.wires j))) (fun w => w.val.1)
    (fun w => outcome prover a v stored encode witness address measurement honest timely t w.val)
    (fun u v same => by
      have replies := R.fixed run legal devices signal reach due eval x fresh side coins same
      funext i
      exact congrArg (fun f => decode (pack (f i))) replies)
    (fun w i ok => read_off prover a v stored encode witness address measurement honest timely
      attester verifier t probe decode checked R eval x pack port w.val i ok)
    (fun w => of_decide_eq_true w.property)

include attester verifier unique checked legal signal due fresh port target in
/-- **How many.** Stores that pass at all but e addresses are few: at
    most 2^k times the corrections, where k counts what the devices in
    reach held when the address was released, what was delivered to them
    before the deadline, c bits of their other inputs and one reply.
    Other probes and other parties are part of the run. -/
theorem timed_high (devices : L → Prop) (reach : ∀ y, R.near delay y → devices y)
    (coins : ∀ u v, side u = side v → ∀ g, p.supplied devices R.window g → ¬R.address g →
      x u 0 g = x v 0 g) (e : Nat) :
    let k := (run.resident devices R.window.lower).length + run.delivered devices R.window + c + r
    worlds.countP (PoUS.high e ∘ outcome prover a v stored encode witness address measurement
      honest timely t) ≤ 2^k * ((m+1)*qn+1)^e := by
  classical
  intro k
  have limit := R.replies run legal devices signal reach due eval x fresh side coins
  exact Storage.space worlds unique (fun w i j => C.evaluate eval (x w i) (R.wires j))
    (fun f i => decode (pack (f i))) _ e
    (read_off prover a v stored encode witness address measurement honest timely attester verifier
      t probe decode checked R eval x pack port)
    (limit.restrict fun _ _ => trivial)
    (fun u v _ _ same => target u v fun i j => congrFun (congrFun same i) j)

include attester verifier unique checked legal signal due fresh port target in
/-- **Timed storage.** Count every store and every fresh address at one
    probe, rejections included. -/
theorem timed_storage (devices : L → Prop) (reach : ∀ y, R.near delay y → devices y)
    (coins : ∀ u v, side u = side v → ∀ g, p.supplied devices R.window g → ¬R.address g →
      x u 0 g = x v 0 g) (e : Nat) :
    let k := (run.resident devices R.window.lower).length + run.delivered devices R.window + c + r
    hits (worlds.flatMap fun w => (List.finRange (m+1)).map (Prod.mk w))
      (fun z => passed prover a v count stored encode witness address measurement honest timely
        (t z.1 z.2)) ≤
      (m+1-(e+1)) * worlds.length + (e+1) * (2^k * ((m+1)*qn+1)^e) := by
  intro k
  rw [hits.count _ (fun z => outcome prover a v stored encode witness address measurement honest
    timely t z.1 z.2) (fun z => by simp [outcome])]
  exact Nat.le_trans (Storage.one_read worlds _ e) (Nat.add_le_add_left (Nat.mul_le_mul_left _
    (timed_high prover a v stored encode witness address measurement honest timely attester
      verifier worlds unique t probe decode checked R run legal signal due eval x fresh side pack
      port target devices reach coins e)) _)

include attester verifier unique checked legal signal due fresh port target in
/-- If every listed store passes at every address, the stores number at
    most 2^k. For all stores of n bits this is n ≤ s + b + c + r. -/
theorem timed_required (devices : L → Prop) (reach : ∀ y, R.near delay y → devices y)
    (coins : ∀ u v, side u = side v → ∀ g, p.supplied devices R.window g → ¬R.address g →
      x u 0 g = x v 0 g)
    (all : ∀ w ∈ worlds, ∀ i, passed prover a v count stored encode witness address measurement
      honest timely (t w i)) :
    worlds.length ≤
      2^((run.resident devices R.window.lower).length + run.delivered devices R.window + c + r) := by
  classical
  have high := timed_high prover a v stored encode witness address measurement honest timely
    attester verifier worlds unique t probe decode checked R run legal signal due eval x fresh side
    pack port target devices reach coins 0
  have every : worlds.countP (PoUS.high 0 ∘ outcome prover a v stored encode witness address
      measurement honest timely t) = worlds.length := by
    rw [List.countP_eq_length]
    intro w mem
    have full : (List.finRange (m+1)).countP (outcome prover a v stored encode witness address
        measurement honest timely t w) = m+1 := by
      rw [List.countP_eq_length.mpr fun i _ => by simp [outcome,all w mem i],List.length_finRange]
    simp [PoUS.high,full]
  simpa [every] using high

include attester verifier unique checked legal signal due fresh port target in
/-- The same count as capacity and time. One device is in reach, with one
    link into it. Its storage, the link's rate times the length of the
    window, c other input bits and one reply bound what a pass can use.
    The number of addresses does not multiply the traffic. -/
theorem timed_space {space : L → Nat} {rate : L → L → Nat} {from_ b : L}
    (fits : run.Fits space rate) (cut : Mediated (· = b) rate from_ b)
    (reach : ∀ y, R.near delay y → y = b)
    (coins : ∀ u v, side u = side v → ∀ g, p.supplied (· = b) R.window g → ¬R.address g →
      x u 0 g = x v 0 g) (e : Nat) :
    let k := space b + (R.window.upper - R.window.lower) * rate from_ b + c + r
    hits (worlds.flatMap fun w => (List.finRange (m+1)).map (Prod.mk w))
      (fun z => passed prover a v count stored encode witness address measurement honest timely
        (t z.1 z.2)) ≤
      (m+1-(e+1)) * worlds.length + (e+1) * (2^k * ((m+1)*qn+1)^e) := by
  intro k
  have held := run.required fits cut R.window.lower R.window.upper 0 (c+r)
    ((run.resident (· = b) R.window.lower).length + run.delivered (· = b) R.window + c + r)
    (by
      have whole : (⟨R.window.lower,R.window.upper⟩ : Std.Rco Nat) = R.window := rfl
      simp only [whole,Nat.mul_zero,Nat.add_zero]
      omega)
  refine Nat.le_trans (timed_storage prover a v stored encode witness address measurement honest
    timely attester verifier worlds unique t probe decode checked R run legal signal due eval x
    fresh side pack port target (· = b) reach coins e) ?_
  apply Nat.add_le_add_left
  apply Nat.mul_le_mul_left
  apply Nat.mul_le_mul_right
  apply Nat.pow_le_pow_right (by decide)
  simp only [k]
  omega

end

/-- **Several probes.** Count every world and every vector of fresh
    addresses, one for each probe. `ok` is the outcome of a probe given
    the addresses released before it, so a pass passes every probe along
    its vector. `node` is the conclusion of `timed_high` at the cut of
    each probe, with the earlier addresses part of the run. -/
theorem timed_reads {I : Inputs} {S A Y W : Type} {count n k : Nat}
    (prover a v : Party) (stored : I a S) (encode : S → Message) (witness : I prover A)
    (address : Fin count → I a Message) (measurement : Fin count → I a Y)
    (honest : A → Message → Option Message) (timely : Fin count → Y → List Message → Bool)
    (worlds : List W) (t : W → List (Fin k) → RunInputs I n)
    (ok : W → List (Fin k) → Fin k → Bool) (e N : Nat)
    (causal : ∀ w ι, ι.length = count →
      passed prover a v count stored encode witness address measurement honest timely (t w ι) →
      Storage.reads (ok w) [] ι = true)
    (node : ∀ before : List (Fin k), before.length < count →
      worlds.countP (fun w => PoUS.high e (ok w before)) ≤ N) :
    hits (worlds.flatMap fun w => (Storage.vectors k count).map (Prod.mk w))
      (fun z => passed prover a v count stored encode witness address measurement honest timely
        (t z.1 z.2)) ≤
      (k-(e+1))^count * worlds.length + k^count * (((List.range count).map (k^·)).sum * N) := by
  classical
  refine Nat.le_trans (List.countP_mono_left fun z mem yes => ?_)
    (Storage.several worlds ok e count N node)
  obtain ⟨w,_,at_⟩ := List.mem_flatMap.mp mem
  obtain ⟨ι,inside,rfl⟩ := List.mem_map.mp at_
  exact causal w ι (Storage.mem_vectors.mp inside) (of_decide_eq_true yes)

end Accounting
end Verity
