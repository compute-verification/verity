import security.Proofs.Accounting.Compute
import security.Proofs.Accounting.Network
import security.Proofs.Accounting.Fixed

/- A single cut for a single period. The witness is the request derived
   by the parent verifier. None of the properties mention a learner. -/
set_option autoImplicit false
namespace Verity.Matrix
open Party Accounting
variable {O : Nat → Type} {C : CircuitDescription O} {L : Type}
  {p : Placement C L} (devices : L → Prop) (ticks : Std.Rco Nat) (q : Pebbling p)

abbrev Grid := Fin 32 → List Bool

noncomputable def incoming (devices : L → Prop) (start : Nat) (q : Pebbling p) (τ : C.Trace) : Grid :=
  q.arrived devices start 32 τ

def stream (d : Declaration) : Grid :=
  fun i => payload (Link.expected (k := 16) d.roots i)

theorem slot_eq (d : Declaration) (g : Gate) :
    stream d ⟨2*g.val,by omega⟩ = List.ofFn (root d g) := by
  simp [stream,Link.expected,Link.scheduled,Link.label,payload,root]

theorem unpack_byte (x : Bits 8) (i : Fin 8) :
    (byte x).toBitVec.getLsbD i.val = x i := by
  simp only [byte,UInt8.toBitVec_ofBitVec,BitVec.getLsbD_cast,BitVec.getLsbD_ofBoolListLE,
    List.getD_eq_getElem?_getD,List.getElem?_ofFn,dite_eq_left i.isLt,Option.getD_some]

/-- The 16 declared bytes, distinct from the extra 128 bits of blinding. -/
def declaredBit (d : Declaration) (i : Gate × Fin 8) : Bool :=
  (recover d i.1).toBitVec.getLsbD i.2.val

/-- Actual gates supplying those positions in this transparent format. -/
noncomputable def actualSource (devices : L → Prop) (start : Nat) (q : Pebbling p)
    (i : Gate × Fin 8) : Option C.Gate :=
  (q.incoming devices (start+2*i.1.val))[i.2.val]?

/-- A fixed readout locates the memory replies inside the actual block. -/
abbrev Readout {G : Type} (S : G → Prop) :=
  ({g // S g} → Bool) → Fin 5 → Bits 8

variable (read : Readout (p.block devices ticks)) (data : Store.Data)

/-- A conjunction about the same measured computation. The schedule
    constrains every arrival, including the unchecked words and blinds.
    Correctness covers exactly the sampled pair. -/
structure Requirements (τ : C.Trace) (s : Request) : Prop where
  policy : valid s = true
  bound : pinned (register data) s.declaration = true
  tiles : ∀ j, ¬M s.declaration (pair s.start j)
  replies : read (C.values (p.block devices ticks) τ) = Store.selected data
  frames : incoming devices ticks.lower q τ = stream s.declaration
  volume : q.delivered devices ticks = 256

section
variable {devices ticks q read data} {τ : C.Trace} {s : Request}

/-- Both memory services refer to one tuple. The read at address six
    and the third byte of the opening denote the same value. -/
theorem Requirements.memory (h : Requirements devices ticks q read data τ s) :
    let out := read (C.values (p.block devices ticks) τ)
    (out 0 = data 1 ∧ out 3 = data 6) ∧
    ∀ j : Fin 4, out j.succ = data (Store.block 1 j) := by
  rw [h.replies]
  exact ⟨⟨rfl,rfl⟩,fun _ => rfl⟩

/-- The four registered operands in the declaration agree with the
    four bytes the selected block supplies for the bandwidth opening. -/
theorem Requirements.registered (h : Requirements devices ticks q read data τ s) (i : Fin 4) :
    recover s.declaration (registeredInput i) =
      byte (read (C.values (p.block devices ticks) τ) i.succ) := by
  rw [h.memory.2 i]
  exact values_agree h.bound _ i ((registeredAt_iff _ i).mpr rfl)

/-- This construction sends values directly. Its ordered deliveries
    supply actual source gates for all 128 bits, including unsampled
    ones. This says nothing about the cost of computing those bits. -/
theorem Requirements.materialized (h : Requirements devices ticks q read data τ s) :
    PoUW.Materialized τ (declaredBit s.declaration) (actualSource devices ticks.lower q) := by
  rintro ⟨g,b⟩
  have atSlot := congrFun h.frames (⟨2*g.val,by omega⟩ : Fin 32)
  rw [slot_eq] at atSlot
  change (q.incoming devices (ticks.lower+2*g.val)).map τ = List.ofFn (root s.declaration g) at atSlot
  have bit := congrArg (fun l : List Bool => l[b.val]?) atSlot
  simp only [List.getElem?_map,List.getElem?_ofFn,dite_eq_left (show b.val < 16 by omega)] at bit
  unfold declaredBit recover
  rw [unpack_byte]
  exact bit

/-- The same source locations work across inputs when the delivery
    schedule is fixed. The salt, sample, store and values may all vary. -/
theorem Requirements.matches_all {W : Type} {E : W → Prop} {x : W → C.Trace}
    {d : W → Store.Data} {r : W → Request} (nonempty : ∃ w, E w)
    (h : ∀ w, E w → Requirements devices ticks q read (d w) (x w) (r w)) :
    PoUW.Matches E x (fun w => declaredBit (r w).declaration) (fun _ => True) (fun _ => True) :=
  PoUW.match_inputs (source := actualSource devices ticks.lower q) (fun _ _ _ => trivial) nonempty
    fun w hw => (h w hw).materialized
end

/-- The formed (salted) product and the ordinary result occupy distinct slots. -/
def productPosition (formed : Bool) (i : Fin 4 × Fin 8) : Gate × Fin 8 :=
  ((if formed then raw else result) i.1,i.2)

/-- A fixed tile, evaluated on the operands of the common declaration. -/
def productBit (formed : Bool) (d : Declaration) (i : Fin 4 × Fin 8) : Bool :=
  let v := recover d ∘ source i.1
  let z := if formed then (Pearl.tile d.salt i.1 v).1 else Pearl.dot (v 0,v 1) (v 2,v 3)
  z.toBitVec.getLsbD i.2.val

/-- A tile can be justified by sampling it or by another argument excluding
    it from M. This implication works for any actual source restriction S. -/
theorem match_products (formed : Bool) {W G : Type} {E : W → Prop} {x : W → G → Bool}
    {d : W → Declaration} {S : G → Prop} {keep : Fin 4 → Prop}
    (seen : PoUW.Matches E x (fun w => declaredBit (d w) ∘ productPosition formed)
      S (fun i => keep i.1))
    (good : ∀ t, keep t → ∀ w, E w → ¬M (d w) t) :
    PoUW.Matches E x (fun w => productBit formed (d w)) S (fun i => keep i.1) := by
  apply seen.project id (fun _ k => k)
  intro i hi w hw
  simp only [Function.comp_apply,id_eq,productPosition]
  have ok := good i.1 hi w hw
  cases formed
  · simp only [declaredBit,productBit,Bool.false_eq_true,↓reduceIte,product ok,Function.comp_apply]
  · have tile := (check_iff ..).mpr (Classical.byContradiction ok)
    have eq := congrArg Prod.fst (of_decide_eq_true tile)
    change recover (d w) (raw i.1) =
      (Pearl.tile (d w).salt i.1 (recover (d w) ∘ source i.1)).1 at eq
    simp only [declaredBit,productBit,↓reduceIte,eq]

/-- A common delivery schedule locates the result bits of each tile sampled
    throughout E. A different sampled tile per run would change the claim. -/
theorem Requirements.sampled_products (formed : Bool) {W : Type} {E : W → Prop} {x : W → C.Trace}
    {d : W → Store.Data} {r : W → Request} (nonempty : ∃ w, E w)
    (h : ∀ w, E w → Requirements devices ticks q read (d w) (x w) (r w)) :
    PoUW.Matches E x (fun w => productBit formed (r w).declaration) (fun _ => True)
      (fun i => ∀ w, E w → ∃ j, pair (r w).start j = i.1) := by
  apply match_products formed (keep := fun t => ∀ w, E w → ∃ j, pair (r w).start j = t)
    ((Requirements.matches_all nonempty h).project (productPosition formed)
      (fun _ _ => trivial) (fun _ _ _ _ => rfl))
  intro t sampled w hw
  obtain ⟨j,rfl⟩ := sampled w hw
  exact (h w hw).tiles j

/-- The verifier sees neither the internal placement nor the trace.
    The hypotheses specify how reports and responses relate to both. -/
theorem enforces {a b : L} {space : L → Nat} {rate : L → L → Nat}
    (τ : C.Trace) (child : Child) (sound : proves child)
    (t : (system child).order.Tape Obs) (m : (system child).order.Messages)
    (store : (system child).order.sent (attester 0)
      ((system child).sends (attester 0) ((),Store.inputs data data (attester 0)))
      t ((system child).order.visible (attester 0) m))
    (net : (system child).order.sent (attester 1) ((system child).sends (attester 1) ((),()))
      t ((system child).order.visible (attester 1) m))
    (fits : q.Fits space rate) (cut : Mediated devices rate a b)
    (tap : sees q τ a b ticks.lower (Period.messages t).network)
    (duration : ticks.upper = ticks.lower + 32)
    (produced : let h := Period.messages m
                read (C.values (p.block devices ticks) τ) = Store.answers (Net := Net) (h.storage,h.bandwidth))
    (one : (system child).verify (register data,())
      ((system child).order.visible verifier m) = true) :
    Requirements devices ticks q read data τ (request child ((system child).order.visible verifier m)) := by
  obtain ⟨pin,validity,tiles,_⟩ := checked child sound (register data) _ one
  have mem := memory child (register data) (Store.inputs data data (attester 0)) t m store one
  obtain ⟨_,frames,count⟩ := network child (register data) t m net one devices ticks q τ fits cut tap duration
  exact ⟨validity,pin,tiles,produced.trans (Store.selected_eq (Net := Net) data _ _ mem).1,
    funext fun i => (frames i).2,count⟩

/-- A pointwise prohibited set can be ruled out directly. -/
theorem no_excess {τ : C.Trace}
    (ok : Security.enforced (Requirements devices ticks q read data) τ) :
    ¬ 256 < q.delivered devices ticks := by
  obtain ⟨_,proof⟩ := ok
  exact Nat.not_lt_of_ge (Nat.le_of_eq proof.volume)

end Verity.Matrix
