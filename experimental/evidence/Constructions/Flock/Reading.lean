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

end Chain
end Verity.Flock.Argument
