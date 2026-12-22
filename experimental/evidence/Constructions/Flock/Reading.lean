import evidence.Constructions.Flock.Spot

/-! An instance of Flock's table read as a child of the chain. Flock proves
    the statement of one independent instance. In the chain the same rows
    are the gates of a child, but for a fed first port, which is the
    output of the instance before. A witness of the first statement gives
    one of the second, whose trace reads each gate of the chain at the
    position the instance has it. -/
set_option autoImplicit false
namespace Verity.Flock.Argument
open Verity.Security

namespace Chain
variable (c : Chain)

/-- A gate's position as instance h reads it: its own, or for a gate of
    the instance before, the first-port position that borrows it. -/
def seen (h g : Nat) : Nat :=
  if g / c.wiring.stride = h then g % c.wiring.stride else 1 + c.out.toList.idxOf (g % c.wiring.stride)

theorem stride_pos : 0 < c.wiring.stride := by unfold Wiring.stride; omega

variable {c}

theorem seen_place (ok : c.wellFormed = true) (h : Nat) {p : Nat} (lt : p < c.wiring.stride) :
    c.seen h (c.place h p) = p := by
  simp only [wellFormed, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at ok
  obtain ⟨⟨⟨⟨-,size⟩,-⟩,distinct⟩,inside⟩ := ok
  have pos := c.stride_pos
  unfold seen place
  by_cases b : c.borrowed h p = true
  · simp only [borrowed, fed, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at b
    obtain ⟨⟨odd,positive⟩,le⟩ := b
    have at_ : p - 1 < c.out.size := by omega
    have value : c.out.getD (p-1) 0 = c.out[p-1] := by simp [Array.getD, at_]
    have small : c.out[p-1] < c.wiring.stride := by
      have := Array.all_eq_true.mp inside (p-1) at_
      simpa using this
    have hb : c.borrowed h p = true := by simp [borrowed, fed, odd, positive, le]
    rw [ite_eq_left hb, value]
    have q : ((h-1)*c.wiring.stride + c.out[p-1]) / c.wiring.stride = h-1 := by
      rw [Nat.add_comm, Nat.add_mul_div_right _ _ pos, Nat.div_eq_of_lt small, Nat.zero_add]
    have r : ((h-1)*c.wiring.stride + c.out[p-1]) % c.wiring.stride = c.out[p-1] := by
      rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt small]
    rw [q, r, ite_eq_right (by omega)]
    have index : c.out.toList.idxOf c.out[p-1] = p-1 := by
      have := List.Nodup.idxOf_getElem distinct (p-1) (by simpa using at_)
      simpa using this
    rw [index]
    omega
  · rw [ite_eq_right b]
    have q : (h*c.wiring.stride + p) / c.wiring.stride = h := by
      rw [Nat.add_comm, Nat.add_mul_div_right _ _ pos, Nat.div_eq_of_lt lt, Nat.zero_add]
    have r : (h*c.wiring.stride + p) % c.wiring.stride = p := by
      rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt lt]
    rw [q, r, ite_eq_left rfl]


/-- Rows read earlier positions of the instance. -/
theorem earlier (ok : c.wellFormed = true) {i : Nat} (past : c.wiring.inputs < i) (lt : i < c.wiring.stride) :
    ∀ p ∈ (c.wiring.at_ i).1 ++ (c.wiring.at_ i).2, p < i := by
  simp only [wellFormed, Bool.and_eq_true] at ok
  have ordered := ok.1.1.1.1
  have rows : 0 < c.wiring.rows := Nat.pos_of_ne_zero fun zero => by
    unfold Wiring.stride at lt; rw [zero] at lt; omega
  have split := Nat.div_add_mod (i-1-c.wiring.inputs) c.wiring.rows
  have unit : (i-1-c.wiring.inputs) / c.wiring.rows < c.wiring.units := by
    apply (Nat.div_lt_iff_lt_mul rows).mpr
    unfold Wiring.stride at lt; omega
  have row := Nat.mod_lt (i-1-c.wiring.inputs) rows
  have all := List.all_eq_true.mp (List.all_eq_true.mp ordered _ (List.mem_range.mpr unit)) _ (List.mem_range.mpr row)
  intro p mem
  have := of_decide_eq_true (List.all_eq_true.mp all p mem)
  have same : c.wiring.rows * ((i-1-c.wiring.inputs) / c.wiring.rows) =
      (i-1-c.wiring.inputs) / c.wiring.rows * c.wiring.rows := Nat.mul_comm _ _
  omega

variable (c) in
/-- A trace of the chain from a trace of independent instances: each gate
    as instance h reads it. -/
def lift {n : Nat} (τ : (c.wiring.circuit n).Trace) (h : Nat) : (c.circuit n).Trace := fun g =>
  if lt : h < n then
    τ ⟨h*c.wiring.stride + min (c.seen h g.val) (c.wiring.stride-1),by
      have pos := c.stride_pos
      have : (h+1)*c.wiring.stride ≤ n*c.wiring.stride := Nat.mul_le_mul_right _ lt
      rw [Nat.succ_mul] at this
      show _ < n*c.wiring.stride
      omega⟩
  else false

/-- At a position of instance h, the lifted trace is the instance's. -/
theorem lift_place (ok : c.wellFormed = true) {n h : Nat} (τ : (c.wiring.circuit n).Trace) (lt : h < n)
    {p : Nat} (inside : p < c.wiring.stride) (g : (c.circuit n).Gate) (at_ : g.val = c.place h p)
    (g' : (c.wiring.circuit n).Gate) (at' : g'.val = c.wiring.place h p) : c.lift τ h g = τ g' := by
  unfold lift
  rw [dite_eq_left lt]
  congr 1
  apply Fin.ext
  show h*c.wiring.stride + min (c.seen h g.val) (c.wiring.stride-1) = g'.val
  rw [at_, seen_place ok h inside, at', Wiring.place, Nat.min_eq_left (by omega)]


/-- A placed position is a gate before any later position of the instance. -/
theorem place_lt (ok : c.wellFormed = true) (h : Nat) {p i : Nat} (lt : p < i) :
    c.place h p < h*c.wiring.stride + i := by
  simp only [wellFormed, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at ok
  obtain ⟨⟨⟨⟨-,size⟩,-⟩,-⟩,inside⟩ := ok
  unfold place
  by_cases b : c.borrowed h p = true
  · rw [ite_eq_left b]
    simp only [borrowed, fed, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at b
    obtain ⟨⟨odd,positive⟩,le⟩ := b
    have at_ : p - 1 < c.out.size := by omega
    have small : c.out.getD (p-1) 0 < c.wiring.stride := by
      have := Array.all_eq_true.mp inside (p-1) at_
      simpa [Array.getD, at_] using this
    obtain ⟨k,rfl⟩ : ∃ k, h = k+1 := ⟨h-1,by omega⟩
    rw [Nat.add_sub_cancel, Nat.succ_mul]
    omega
  · rw [ite_eq_right b]
    omega

private theorem eval_congr {A B A' B' : Nat} (x : Bits (A+B)) (y : Bits (A'+B')) (ha : A = A') (hb : B = B')
    (same : ∀ i (h : i < A+B), x ⟨i,h⟩ = y ⟨i,by omega⟩) :
    Op.eval (.product A B) x = Op.eval (.product A' B') y := by
  subst ha hb
  congr
  funext i
  exact same i.val i.isLt

/-- A gate of instance h that the chain does not borrow follows its wires
    in the lifted trace when it does among independent instances. -/
theorem correct (ok : c.wellFormed = true) {n : Nat} (τ : (c.wiring.circuit n).Trace) (g : (c.circuit n).Gate)
    (own : c.borrowed (g.val / c.wiring.stride) (g.val % c.wiring.stride) = false)
    (plain : (c.wiring.circuit n).correctAt Op.eval τ g) :
    (c.circuit n).correctAt Op.eval (c.lift τ (g.val / c.wiring.stride)) g := by
  have pos := c.stride_pos
  have size : g.val < n*c.wiring.stride := g.isLt
  have lt : g.val / c.wiring.stride < n := Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm]; exact size)
  have inside : g.val % c.wiring.stride < c.wiring.stride := Nat.mod_lt _ pos
  have whole : g.val / c.wiring.stride * c.wiring.stride + g.val % c.wiring.stride = g.val := by
    rw [Nat.mul_comm]; exact Nat.div_add_mod _ _
  have here : c.lift τ (g.val / c.wiring.stride) g = τ g :=
    lift_place ok τ lt inside g (by unfold place; rw [own]; exact whole.symm) g (by unfold Wiring.place; exact whole.symm)
  unfold CircuitDescription.correctAt at plain ⊢
  have gc : (c.circuit n).gate g = c.wiring.gate (c.place (g.val / c.wiring.stride)) g.val (g.val % c.wiring.stride) := rfl
  have gp : (c.wiring.circuit n).gate g =
      c.wiring.gate (c.wiring.place (g.val / c.wiring.stride)) g.val (g.val % c.wiring.stride) := rfl
  rw [gp] at plain
  rw [gc]
  unfold Wiring.gate at plain ⊢
  by_cases zero : g.val % c.wiring.stride = 0
  · rw [ite_eq_left zero] at plain ⊢
    rw [here]
    exact plain
  · rw [ite_eq_right zero] at plain ⊢
    by_cases input : g.val % c.wiring.stride ≤ c.wiring.inputs
    · rw [ite_eq_left input]
      trivial
    · rw [ite_eq_right input] at plain ⊢
      have before := earlier ok (Nat.lt_of_not_le input) inside
      have guard_c : ∀ s ∈ (c.wiring.at_ (g.val % c.wiring.stride)).1.map (c.place (g.val / c.wiring.stride)) ++
          (c.wiring.at_ (g.val % c.wiring.stride)).2.map (c.place (g.val / c.wiring.stride)), s < g.val := by
        intro s mem
        rw [← List.map_append] at mem
        obtain ⟨p,hp,rfl⟩ := List.mem_map.mp mem
        exact Nat.lt_of_lt_of_eq (place_lt ok _ (before p hp)) whole
      have guard_p : ∀ s ∈ (c.wiring.at_ (g.val % c.wiring.stride)).1.map (c.wiring.place (g.val / c.wiring.stride)) ++
          (c.wiring.at_ (g.val % c.wiring.stride)).2.map (c.wiring.place (g.val / c.wiring.stride)), s < g.val := by
        intro s mem
        rw [← List.map_append] at mem
        obtain ⟨p,hp,rfl⟩ := List.mem_map.mp mem
        have := before p hp
        unfold Wiring.place
        omega
      unfold apply at plain ⊢
      rw [dite_eq_left guard_p] at plain
      rw [dite_eq_left guard_c]
      rw [here, plain]
      refine (eval_congr _ _ (by simp) (by simp) fun j hj => ?_).symm
      have hj' : j < ((c.wiring.at_ (g.val % c.wiring.stride)).1 ++ (c.wiring.at_ (g.val % c.wiring.stride)).2).length := by
        simpa using hj
      exact lift_place ok τ lt (Nat.lt_trans (before _ (List.getElem_mem hj')) inside) _
        (by simp [← List.map_append]) _ (by simp [← List.map_append])


private theorem ofFn_read {G : Type} (p : Port G) (t : G → Bool) : List.ofFn (p.read t) = p.gates.map t := by
  apply List.ext_getElem (by simp)
  intro i h₁ h₂
  simp [Port.read]

private theorem rowBytes_congr {n m : Nat} (x : Bits n) (y : Bits m) (salt : Bits 1536)
    (same : List.ofFn x = List.ofFn y) : rowBytes x salt = rowBytes y salt := by
  obtain rfl : n = m := by simpa using congrArg List.length same
  have : x = y := funext fun i => by
    have := congrArg (fun l => l[i.val]?) same
    simpa using this
  rw [this]

private theorem read_same (ok : c.wellFormed = true) {n h : Nat} (τ : (c.wiring.circuit n).Trace) (lt : h < n)
    {chained : List (c.circuit n).Gate} {plain : List (c.wiring.circuit n).Gate} {r : List Nat}
    (small : ∀ p ∈ r, p < c.wiring.stride) (there : chained.map Fin.val = r.map (c.place h))
    (here : plain.map Fin.val = r.map (c.wiring.place h)) : chained.map (c.lift τ h) = plain.map τ := by
  induction r generalizing chained plain with
  | nil =>
    rw [List.map_nil, List.map_eq_nil_iff] at there here
    rw [there, here]
    rfl
  | cons p r ih =>
    match chained, plain, there, here with
    | a :: as, b :: bs, there, here =>
      rw [List.map_cons, List.map_cons, List.cons.injEq] at there here
      rw [List.map_cons, List.map_cons, lift_place ok τ lt (small p List.mem_cons_self) a there.1 b here.1,
        ih (fun q hq => small q (List.mem_cons_of_mem _ hq)) there.2 here.2]

/-- **An instance read in the chain.** A statement about instance h among
    independent instances and one about the chain, with the child's gates
    among the instance's that the chain does not borrow, and the same
    ports: the same positions, placed in each circuit, under the same
    commitments. A witness of the first gives one of the second: its trace
    lifted, with the same salts. -/
theorem holds (ok : c.wellFormed = true) {n h : Nat} (lt : h < n)
    (sp : CircuitStatement (c.wiring.circuit n) rowCommitment) (sc : CircuitStatement (c.circuit n) rowCommitment)
    (inside : ∀ g, sc.inside g →
      g.val / c.wiring.stride = h ∧ c.borrowed h (g.val % c.wiring.stride) = false ∧ sp.inside g)
    (length : sc.ports.length = sp.ports.length)
    (ports : ∀ i : Fin sc.ports.length, (sc.ports.get i).2 = (sp.ports.get (i.cast length)).2 ∧
      ∃ r : List Nat, (∀ p ∈ r, p < c.wiring.stride) ∧
        (sc.ports.get i).1.gates.map Fin.val = r.map (c.place h) ∧
        (sp.ports.get (i.cast length)).1.gates.map Fin.val = r.map (c.wiring.place h))
    (w : sp.Witness) (sound : sp.Holds Op.eval w) :
    sc.Holds Op.eval ⟨c.lift w.trace h,fun i => w.blind (i.cast length)⟩ := by
  refine ⟨fun g own => ?_,fun i => ?_⟩
  · obtain ⟨rfl,free,claimed⟩ := inside g own
    exact correct ok w.trace g free (sound.1 g claimed)
  · obtain ⟨commitment,r,small,chain,plain⟩ := ports i
    have opened := sound.2 (i.cast length)
    rw [commitment, ← opened]
    refine congrArg (rowBits 1024) (rowBytes_congr _ _ _ ?_)
    rw [ofFn_read, ofFn_read]
    exact read_same ok w.trace lt small chain plain

/-- A well-formed chain places every position of an instance in the circuit. -/
theorem gates_val (ok : c.wellFormed = true) {n h : Nat} (lt : h < n) {r : List Nat}
    (small : ∀ p ∈ r, p < c.wiring.stride) : (c.gates n h r).map Fin.val = r.map (c.place h) := by
  unfold gates
  induction r with
  | nil => rfl
  | cons p r ih =>
    have inside : c.place h p < n*c.wiring.stride := by
      have := place_lt ok h (small p List.mem_cons_self)
      have : (h+1)*c.wiring.stride ≤ n*c.wiring.stride := Nat.mul_le_mul_right _ lt
      rw [Nat.succ_mul] at this
      omega
    rw [List.filterMap_cons, dite_eq_left inside, List.map_cons, List.map_cons,
      ih fun q hq => small q (List.mem_cons_of_mem _ hq)]

/-- The gates a child of the layout owns are its instance's, but for the
    positions the instance borrows. -/
theorem layout_child {rows : List (List Nat)} {blocks : Nat} {i : Fin blocks} {k : Fin 2}
    {g : (c.circuit (2*blocks)).Gate} (own : (c.layout rows blocks).child i k g) :
    g.val / c.wiring.stride = 2*i.val + k.val ∧
      c.borrowed (2*i.val + k.val) (g.val % c.wiring.stride) = false := by
  have owned : c.owner blocks g.val = some (i,k) := own
  unfold owner at owned
  dsimp only at owned
  split at owned
  · cases owned
  · rename_i free
    split at owned
    · rename_i lt
      have eq := Option.some.inj owned
      have hi : g.val / c.wiring.stride / 2 = i.val := congrArg (fun x => x.1.val) eq
      have hk : g.val / c.wiring.stride % 2 = k.val := congrArg (fun x => x.2.val) eq
      have whole : g.val / c.wiring.stride = 2*i.val + k.val := by omega
      exact ⟨whole,by rw [← whole]; simpa using free⟩
    · cases owned


/-- `holds` with both port lists given as one table of positions and
    commitments, placed in each circuit. -/
theorem holds_table (ok : c.wellFormed = true) {n h : Nat} (lt : h < n)
    (sp : CircuitStatement (c.wiring.circuit n) rowCommitment) (sc : CircuitStatement (c.circuit n) rowCommitment)
    (inside : ∀ g, sc.inside g →
      g.val / c.wiring.stride = h ∧ c.borrowed h (g.val % c.wiring.stride) = false ∧ sp.inside g)
    (table : List (List Nat × Bits 1024)) (small : ∀ e ∈ table, ∀ p ∈ e.1, p < c.wiring.stride)
    (chained : sc.ports.map (fun e => (e.1.gates.map Fin.val,e.2)) = table.map fun e => (e.1.map (c.place h),e.2))
    (plain : sp.ports.map (fun e => (e.1.gates.map Fin.val,e.2)) = table.map fun e => (e.1.map (c.wiring.place h),e.2))
    (w : sp.Witness) (sound : sp.Holds Op.eval w) :
    ∃ length : sc.ports.length = sp.ports.length,
      sc.Holds Op.eval ⟨c.lift w.trace h,fun i => w.blind (i.cast length)⟩ := by
  have lc : sc.ports.length = table.length := by simpa using congrArg List.length chained
  have lp : sp.ports.length = table.length := by simpa using congrArg List.length plain
  refine ⟨lc.trans lp.symm,holds ok lt sp sc inside (lc.trans lp.symm) (fun i => ?_) w sound⟩
  have it : i.val < table.length := lc ▸ i.isLt
  have a := congrArg (fun l => l[i.val]?) chained
  have b := congrArg (fun l => l[i.val]?) plain
  simp only [List.getElem?_map, List.getElem?_eq_getElem it, List.getElem?_eq_getElem i.isLt,
    List.getElem?_eq_getElem (lp ▸ it : i.val < sp.ports.length), Option.map_some, Option.some.injEq,
    Prod.mk.injEq] at a b
  exact ⟨a.2.trans b.2.symm,table[i.val].1,small _ (List.getElem_mem it),a.1,b.1⟩


/-- What a fed instance reads at its first port is the output before it. -/
theorem place_fed (ok : c.wellFormed = true) (j : Nat) :
    ((List.range c.first).map (· + 1)).map (c.place (2*j+1)) = c.out.toList.map (c.place (2*j)) := by
  simp only [wellFormed, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at ok
  have size := ok.1.1.1.2
  apply List.ext_getElem (by simp [size])
  intro q h₁ h₂
  have lt : q < c.first := by simpa using h₁
  have at_ : q < c.out.size := size ▸ lt
  have odd : c.borrowed (2*j+1) (q+1) = true := by simp [borrowed, fed]; omega
  have even : c.borrowed (2*j) c.out[q] = false := by simp [borrowed, fed]
  simp [place, odd, even, Array.getD, at_]

variable (c) in
/-- The rows of a child's instance with the commitments its shape selects:
    the first port, the other input, the output. -/
def table (r₁ : List Nat) {blocks : Nat} (i : Fin blocks) (k : Fin 2)
    (one : Fin blocks → Nat → Bits 1024) (two : Nat → Bits 1024) : List (List Nat × Bits 1024) :=
  if k.val = 0 then [((List.range c.first).map (· + 1),one i 0),(r₁,one i 1),(c.out.toList,two 0)]
  else [((List.range c.first).map (· + 1),two 0),(r₁,one i 2),(c.out.toList,one i 3)]

theorem table_small (ok : c.wellFormed = true) {r₁ : List Nat} (small : ∀ p ∈ r₁, p < c.wiring.stride)
    {blocks : Nat} (i : Fin blocks) (k : Fin 2) (one : Fin blocks → Nat → Bits 1024) (two : Nat → Bits 1024) :
    ∀ e ∈ c.table r₁ i k one two, ∀ p ∈ e.1, p < c.wiring.stride := by
  simp only [wellFormed, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at ok
  have le := ok.1.1.2
  have stride : c.wiring.inputs < c.wiring.stride := by unfold Wiring.stride; omega
  have s₀ : ∀ p ∈ (List.range c.first).map (· + 1), p < c.wiring.stride := by
    intro p mem
    obtain ⟨q,hq,rfl⟩ := List.mem_map.mp mem
    have := List.mem_range.mp hq
    omega
  have s₂ : ∀ p ∈ c.out.toList, p < c.wiring.stride := by
    intro p mem
    obtain ⟨q,hq,rfl⟩ := List.getElem_of_mem mem
    have := Array.all_eq_true.mp ok.2 q (by simpa using hq)
    simpa using this
  intro e mem
  unfold table at mem
  split at mem <;> simp only [List.mem_cons, List.not_mem_nil, or_false] at mem <;>
    rcases mem with rfl | rfl | rfl <;> first | exact s₀ | exact small | exact s₂

/-- The ports of a child of the layout: the rows of its instance, placed
    in the chain, with the commitments its shape selects. -/
theorem layout_ports (ok : c.wellFormed = true) {r₁ : List Nat} {blocks : Nat}
    (small : ∀ p ∈ r₁, p < c.wiring.stride) (i : Fin blocks) (k : Fin 2)
    (one : Fin blocks → Nat → Bits 1024) (two : Nat → Bits 1024) :
    ((c.layout [(List.range c.first).map (· + 1),r₁,c.out.toList] blocks).ports one two i k).map
        (fun e => (e.1.gates.map Fin.val,e.2)) =
      (c.table r₁ i k one two).map
        fun e => (e.1.map (c.place (2*i.val + k.val)),e.2) := by
  have s₀ : ∀ p ∈ (List.range c.first).map (· + 1), p < c.wiring.stride :=
    c.table_small ok small i ⟨0,by decide⟩ one two ((List.range c.first).map (· + 1),one i 0) (by simp [table])
  have s₂ : ∀ p ∈ c.out.toList, p < c.wiring.stride :=
    c.table_small ok small i ⟨0,by decide⟩ one two (c.out.toList,two 0) (by simp [table])
  have even : 2*i.val < 2*blocks := by omega
  have odd : 2*i.val + 1 < 2*blocks := by omega
  match k with
  | ⟨0,_⟩ =>
    simp [table, Sampled.PortLayout.ports, Sampled.PortShape.read, layout, pairs, Array.getD, i.isLt,
      gates_val ok even s₀, gates_val ok even small, gates_val ok even s₂]
  | ⟨1,_⟩ =>
    simp [table, Sampled.PortLayout.ports, Sampled.PortShape.read, layout, pairs, Array.getD, i.isLt,
      gates_val ok odd small, gates_val ok odd s₂, gates_val ok even s₂, place_fed ok]


/-- **A child of the chain from Flock's statement of its instance.** The
    statement `sp` is about instance 2i+k among independent instances: it
    claims that instance's gates and lists its three rows, placed there,
    under the commitments the shape selects for child k of block i. Any
    witness of it gives a witness of the child's statement in the layout:
    its trace lifted, with the same salts. -/
theorem child_holds (ok : c.wellFormed = true) {r₁ : List Nat} (small : ∀ p ∈ r₁, p < c.wiring.stride)
    {blocks : Nat} (i : Fin blocks) (k : Fin 2) (one : Fin blocks → Nat → Bits 1024) (two : Nat → Bits 1024)
    (sp : CircuitStatement (c.wiring.circuit (2*blocks)) rowCommitment)
    (claims : ∀ g : (c.wiring.circuit (2*blocks)).Gate, g.val / c.wiring.stride = 2*i.val + k.val → sp.inside g)
    (plain : sp.ports.map (fun e => (e.1.gates.map Fin.val,e.2)) =
      (c.table r₁ i k one two).map fun e => (e.1.map (c.wiring.place (2*i.val + k.val)),e.2))
    (w : sp.Witness) (sound : sp.Holds Op.eval w) :
    let L := c.layout [(List.range c.first).map (· + 1),r₁,c.out.toList] blocks
    ∃ length : (L.statement rowCommitment one two i k).ports.length = sp.ports.length,
      (L.statement rowCommitment one two i k).Holds Op.eval
        ⟨c.lift w.trace (2*i.val + k.val),fun q => w.blind (q.cast length)⟩ :=
  holds_table ok (by omega) sp _ (fun g own => ⟨(layout_child own).1,(layout_child own).2,claims g (layout_child own).1⟩)
    (c.table r₁ i k one two) (c.table_small ok small i k one two) (layout_ports ok small i k one two) plain w sound

end Chain
/-! ## The table's own side -/

/-- What `Table.layout` returns: the chain's pure layout of the table's
    three rows, for a well-formed chain whose first row is positions 1 to
    `first` and whose last is the output. -/
theorem Table.layout_eq {t : Table} {L : Sampled.PortLayout (t.chain.circuit (2*(t.population/2)))}
    (h : t.layout = .ok L) :
    L = t.chain.layout (t.rows.map (·.gates)) (t.population/2) ∧ t.chain.wellFormed = true ∧
      t.population = 2*(t.population/2) ∧
      ∃ r₁, t.rows.map (·.gates) = [(List.range t.chain.first).map (· + 1),r₁,t.chain.out.toList] ∧
        ∀ p ∈ r₁, p < t.chain.wiring.stride := by
  unfold Table.layout at h
  dsimp only at h
  split at h
  case isFalse => cases h
  rename_i checked
  cases h
  simp only [Bool.and_eq_true, beq_iff_eq, List.all_eq_true, decide_eq_true_eq] at checked
  obtain ⟨⟨⟨⟨pairs,three⟩,formed⟩,small⟩,head⟩ := checked
  refine ⟨rfl,formed,pairs,?_⟩
  match rows : t.rows, three with
  | [a,b,z], _ =>
    rw [rows] at head small
    refine ⟨b.gates,?_,fun p hp => small b (by simp) p hp⟩
    have first : a.gates = (List.range t.chain.first).map (· + 1) := by simpa using head
    have last : t.chain.out.toList = z.gates := by simp [Table.chain, rows]
    simp [first, last]

private theorem mapM_ok {α β : Type} {f : α → _root_.Flock.V β} {val : β → Nat} {g : α → Nat}
    (each : ∀ a b, f a = .ok b → val b = g a) :
    ∀ {l : List α} {out : List β}, l.mapM f = .ok out → out.map val = l.map g := by
  intro l
  induction l with
  | nil => intro out h; cases h; rfl
  | cons a l ih =>
    intro out h
    rw [List.mapM_cons] at h
    obtain ⟨b,hb,h⟩ := bind_ok h
    obtain ⟨bs,hbs,h⟩ := bind_ok h
    cases h
    rw [List.map_cons, List.map_cons, each a b hb, ih hbs]

/-- A port of the table lists its row's positions, placed in its instance. -/
theorem Table.port_gates {t : Table} {h p : Nat} {port : Port t.circuit.Gate} (ok : t.port h p = .ok port) :
    ∃ r, t.rows[p]? = some r ∧ port.gates.map Fin.val = r.gates.map (t.wiring.place h) := by
  unfold Table.port at ok
  split at ok
  case h_2 => cases ok
  rename_i r found
  obtain ⟨gates,placed,ok⟩ := bind_ok ok
  cases ok
  refine ⟨r,found,mapM_ok (fun i b hb => ?_) placed⟩
  split at hb
  · cases hb; rfl
  · cases hb

/-- The ports of a table that claims one instance of three rows: its two
    inputs, then its output, each with its commitment. -/
theorem Table.ports_one {t : Table} {h : Nat} {l : Ports t.circuit.Gate 1024} (ids : t.ids = [h])
    (three : t.rows.length = 3) (ok : t.ports = .ok l) :
    ∃ p₀ p₁ p₂, t.port h 0 = .ok p₀ ∧ t.port h 1 = .ok p₁ ∧ t.port h 2 = .ok p₂ ∧
      l = [(p₀,rowBits 1024 (t.commitments.getD 0 .empty)),(p₁,rowBits 1024 (t.commitments.getD 1 .empty)),
        (p₂,rowBits 1024 (t.commitments.getD 2 .empty))] := by
  unfold Table.ports at ok
  dsimp only at ok
  split at ok
  case isFalse => cases ok
  rw [ids, three] at ok
  simp only [List.zipIdx_cons, List.zipIdx_nil, List.flatMap_cons, List.flatMap_nil, List.append_nil,
    List.range_succ, List.range_zero, List.nil_append, List.cons_append] at ok
  have inputs : List.filterMap (fun p => if ((p + 1 == 3) == false) = true then some (0,h,p) else none) [0,1,2] =
      [(0,h,0),(0,h,1)] := by simp [List.filterMap]
  have output : List.filterMap (fun p => if ((p + 1 == 3) == true) = true then some (0,h,p) else none) [0,1,2] =
      [(0,h,2)] := by simp [List.filterMap]
  rw [inputs, output] at ok
  simp only [List.mapM_cons, List.mapM_nil] at ok
  obtain ⟨_,first,ok⟩ := bind_ok ok
  obtain ⟨_,second,ok⟩ := bind_ok ok
  cases ok
  obtain ⟨_,a,first⟩ := bind_ok first
  obtain ⟨p₀,port₀,a⟩ := bind_ok a
  cases a
  obtain ⟨_,b,first⟩ := bind_ok first
  obtain ⟨_,c,b⟩ := bind_ok b
  obtain ⟨p₁,port₁,c⟩ := bind_ok c
  cases c
  obtain ⟨_,d,b⟩ := bind_ok b
  cases d
  cases b
  cases first
  obtain ⟨_,e,second⟩ := bind_ok second
  obtain ⟨p₂,port₂,e⟩ := bind_ok e
  cases e
  obtain ⟨_,f,second⟩ := bind_ok second
  cases f
  cases second
  exact ⟨p₀,p₁,p₂,port₀,port₁,port₂,rfl⟩

/-- The same as positions: each row placed in the instance, under its
    commitment in the public file. -/
theorem Table.ports_placed {t : Table} {h : Nat} {l : Ports t.circuit.Gate 1024} (ids : t.ids = [h])
    (three : t.rows.length = 3) (ok : t.ports = .ok l) :
    l.map (fun e => (e.1.gates.map Fin.val,e.2)) =
      t.rows.zipIdx.map fun e => (e.1.gates.map (t.wiring.place h),rowBits 1024 (t.commitments.getD e.2 .empty)) := by
  obtain ⟨p₀,p₁,p₂,port₀,port₁,port₂,rfl⟩ := Table.ports_one ids three ok
  obtain ⟨r₀,at₀,gates₀⟩ := Table.port_gates port₀
  obtain ⟨r₁,at₁,gates₁⟩ := Table.port_gates port₁
  obtain ⟨r₂,at₂,gates₂⟩ := Table.port_gates port₂
  match rows : t.rows, three with
  | [a,b,z], _ =>
    rw [rows] at at₀ at₁ at₂
    cases at₀
    cases at₁
    cases at₂
    simp [gates₀, gates₁, gates₂, List.zipIdx]

/-- The `plain` premise of `Chain.child_holds`, from the table. The table
    claims instance h, its rows are the chain's, and its three commitments
    are the ones the shape selects for the child. That last equation and
    `ids` are facts of the registration: `Registered.setting_eq` names the
    public file the verifier wrote, and `selected_commitments` what the
    statement's commitments are. -/
theorem Table.ports_table {t : Table} {h : Nat} {l : Ports t.circuit.Gate 1024} (ids : t.ids = [h])
    (ok : t.ports = .ok l) {r₁ : List Nat} {blocks : Nat} (i : Fin blocks) (k : Fin 2)
    (one : Fin blocks → Nat → Bits 1024) (two : Nat → Bits 1024)
    (rows : t.rows.map (·.gates) = [(List.range t.chain.first).map (· + 1),r₁,t.chain.out.toList])
    (selected : (List.range 3).map (fun p => rowBits 1024 (t.commitments.getD p .empty)) =
      (t.chain.table r₁ i k one two).map (·.2)) :
    l.map (fun e => (e.1.gates.map Fin.val,e.2)) =
      (t.chain.table r₁ i k one two).map fun e => (e.1.map (t.wiring.place h),e.2) := by
  have three : t.rows.length = 3 := by simpa using congrArg List.length rows
  rw [Table.ports_placed ids three ok]
  match shape : t.rows, three with
  | [a,b,z], _ =>
    rw [shape] at rows
    simp only [List.map_cons, List.map_nil, List.cons.injEq, and_true] at rows
    obtain ⟨ra,rb,rz⟩ := rows
    unfold Chain.table at selected ⊢
    split at selected <;>
      simp_all [List.zipIdx, List.range_succ]

end Verity.Flock.Argument
