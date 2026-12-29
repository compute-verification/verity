module

public import security.Definitions.Protocols.Leakage
public import security.Definitions.Protocols.Recursion

@[expose] public section

set_option autoImplicit false
namespace Verity.Security.Leakage
variable {E C Z X R A T V B : Type} {inner : Inner X R E C Z}
    {rs : List R} {supported : X → Prop} {ui : Interface A T E C Z V} {ts : List T}

theorem play_mapEnd (f : Z → B) (p : Policy E C) (d : Dialogue E C Z) :
    play p (mapEnd f d) = ((play p d).1,f (play p d).2) := by
  induction d generalizing p with
  | stop => rfl
  | ask e next ih => simp only [play,mapEnd,ih]

/-- Every envelope issues exactly d challenges, including on overflow. -/
theorem pad_length (d : Nat) (p : Policy Unit C) (g : Dialogue E C Z) :
    (play p (pad d g)).1 = List.replicate d () := by
  induction d generalizing g p with
  | zero => cases g <;> rfl
  | succ d ih => cases g <;> simp [pad,play,play_mapEnd,ih,List.replicate_succ]

/-- Preserve the entire active trace privately. Answers after the last
    active request are irrelevant, even for a secret-dependent stop. -/
theorem pad_replay (d : Nat) (cs : Nat → C) (g : Dialogue E C Z) :
    (play (fixed cs) (pad d g)).2 =
      if (play (fixed cs) g).1.length ≤ d then some (play (fixed cs) g) else none := by
  induction d generalizing g cs with
  | zero => cases g <;> simp [pad,play]
  | succ d ih =>
    have shift {D : Type} (e : D) :
        (fun l => fixed cs (e :: l)) = fixed (fun i => cs (i+1)) := by
      funext l
      rfl
    cases g with
    | stop z => simp [pad,play,shift,ih]
    | ask e next =>
      simp only [pad,play,play_mapEnd,shift,ih,List.length_cons,Nat.succ_le_succ_iff]
      rw [show fixed cs [()] = cs 1 from rfl,show fixed cs [e] = cs 1 from rfl]
      split <;> rfl

theorem padded_fixed (inner : Inner X R E C Z) (d : Nat) :
    FixedSchedule (fun x r => mapEnd (fun _ => ()) (pad d (inner x r))) rs supported := by
  refine ⟨(List.replicate d (),()),?_⟩
  intro cs x _ r _
  rw [play_mapEnd,pad_length]

/-- Follow the candidate trace to predict an adaptive auditor's answers.
    A different candidate can require a different fixed script. -/
theorem fiber (p : Policy E C) (d : Dialogue E C Z) (es : List E) (z : Z) :
    play p d = (es,z) ↔ play (fixed (fun i => p (es.take i))) d = (es,z) := by
  induction es generalizing p d with
  | nil => cases d <;> simp [play]
  | cons e es ih =>
    cases d with
    | stop => simp [play]
    | ask f next =>
      by_cases h : f = e
      · subst f
        have eq : (fun l : List E => fixed (fun i => p ((e :: es).take i)) (e :: l)) =
            fixed (fun i => p (e :: es.take i)) := by
          funext l
          cases l <;> simp [fixed]
        rw [play,play,eq]
        have head : fixed (fun i => p ((e :: es).take i)) [e] = p [e] := rfl
        rw [head]
        simpa only [Prod.mk.injEq,List.cons.injEq,true_and,Prod.ext_iff] using
          ih (fun l => p (e :: l)) (next (p [e]))
      · simp [play,h]

private theorem count_fiber (p : Policy E C) (x : X) (es : List E) (z : Z)
    [BEq (Trace E Z)] [LawfulBEq (Trace E Z)] :
    (traces inner rs p x).count (es,z) =
      (traces inner rs (fixed (fun i => p (es.take i))) x).count (es,z) := by
  simp only [traces,List.count_eq_countP,List.countP_map]
  apply List.countP_congr
  intro r _
  simp only [Function.comp_apply,beq_iff_eq]
  exact fiber _ _ _ _

theorem adaptive_iff :
    (∀ p, Invariant supported (traces inner rs p)) ↔ ScriptPrivate inner rs supported := by
  classical
  refine ⟨fun h cs => h (fixed cs),?_⟩
  intro h p x hx y hy
  apply List.perm_iff_count.mpr
  rintro ⟨es,z⟩
  rw [count_fiber p x,count_fiber p y]
  exact (h _ x hx y hy).count_eq _

theorem postprocess {law : X → List B} (h : Invariant supported law) (f : B → V) :
    Invariant supported (fun x => (law x).map f) :=
  fun x hx y hy => (h x hx y hy).map f

theorem rounds_of_scripts (h : ScriptPrivate inner rs supported) :
    RoundPrivate inner rs supported :=
  fun cs => postprocess (h cs) (fun t => t.1.length)

theorem of_control {control : Control X R C B}
    (records : Determines control inner rs supported)
    (hidden : ControlPrivate control rs supported) :
    ScriptPrivate inner rs supported := by
  intro cs x hx y hy
  obtain ⟨decode,eq⟩ := records cs
  have act (w : X) (hw : supported w) :
      (rs.map (control cs w)).map decode = traces inner rs (fixed cs) w := by
    rw [List.map_map]
    exact List.map_congr_left (eq w hw)
  rw [← act x hx,← act y hy]
  exact (hidden cs x hx y hy).map decode

theorem of_public {control : Control X R C B} (h : Public control rs supported) :
    ControlPrivate control rs supported := by
  intro cs x hx y hy
  obtain ⟨b,eq⟩ := h cs
  dsimp only
  rw [List.map_eq_replicate_iff.mpr (eq x hx),List.map_eq_replicate_iff.mpr (eq y hy)]

theorem of_fixed (h : FixedSchedule inner rs supported) :
    ScriptPrivate inner rs supported := by
  obtain ⟨trace,eq⟩ := h
  apply of_control (control := fun cs x r => play (fixed cs) (inner x r))
  · exact fun _ => ⟨id,fun _ _ _ _ => rfl⟩
  · exact of_public fun cs => ⟨trace,eq cs⟩

/-- Alternating, single-format requests with a single visible ending.
    One can also apply of_control whenever script and length reconstruct
    all headers and the ending, even if the format varies by round. -/
theorem rounds_iff {inner : Inner X R Unit C Unit} :
    RoundPrivate inner rs supported ↔ ScriptPrivate inner rs supported := by
  refine ⟨fun h => ?_,rounds_of_scripts⟩
  apply of_control (control := fun cs x r => (play (fixed cs) (inner x r)).1.length)
  · intro cs
    refine ⟨fun n => (List.replicate n (),()),?_⟩
    intro x _ r _
    apply Prod.ext
    · exact (List.eq_replicate_iff.mpr ⟨rfl,fun _ _ => Subsingleton.elim _ _⟩).symm
    · exact Subsingleton.elim _ _
  · intro cs x hx y hy
    simpa only [traces,List.map_map,Function.comp_def] using h cs x hx y hy

/-- Public rendering, including the auditor's adaptive challenges and
    the proof continuation, preserves the common distribution. -/
theorem render (h : ScriptPrivate inner rs supported) (a : A) :
    Invariant supported (ideal inner rs ui ts a) := by
  intro x hx y hy
  induction ts with
  | nil => exact .nil
  | cons t ts ih =>
    exact (((adaptive_iff.mpr h) (ui.policy a t) x hx y hy).map (ui.render a t)).append ih

private theorem read_count (cs : Nat → C) (a : A) (read : V → Trace E Z) (x : X)
    (recover : ∀ r ∈ rs, ∀ t ∈ ts,
      read (ui.render a t (play (ui.policy a t) (inner x r))) = play (fixed cs) (inner x r))
    (test : Trace E Z → Bool) :
    (ideal inner rs ui ts a x).countP (test ∘ read) =
      ts.length * (traces inner rs (fixed cs) x).countP test := by
  induction ts with
  | nil => simp [ideal]
  | cons t ts ih =>
    have eq : ((traces inner rs (ui.policy a t) x).map (ui.render a t)).map read =
        traces inner rs (fixed cs) x := by
      simp only [traces,List.map_map]
      exact List.map_congr_left fun r hr => recover r hr t (by simp)
    have step := ih fun r hr u hu => recover r hr u (by simp [hu])
    unfold ideal at *
    rw [List.flatMap_cons,List.countP_append,step,← List.countP_map,eq,
      List.length_cons,Nat.succ_mul,Nat.add_comm]

theorem recover (visible : Observable inner rs supported ui ts) (nonempty : ts ≠ [])
    (h : ∀ a, Invariant supported (ideal inner rs ui ts a)) :
    ScriptPrivate inner rs supported := by
  classical
  intro cs x hx y hy
  obtain ⟨a,read,eq⟩ := visible cs
  apply List.perm_iff_count.mpr
  intro trace
  rw [List.count_eq_countP,List.count_eq_countP]
  apply Nat.eq_of_mul_eq_mul_left (List.length_pos_iff.mpr nonempty)
  rw [← read_count cs a read x (eq x hx),← read_count cs a read y (eq y hy)]
  exact (h a x hx y hy).countP_eq _

theorem exact_iff_perm {xs ys : List V} :
    Close (fun _ => True) 0 xs ys ↔ xs.Perm ys := by
  classical
  constructor
  · intro h
    apply List.perm_iff_count.mpr
    intro v
    rw [List.count_eq_countP,List.count_eq_countP]
    have := h.2 (fun x => x == v) trivial
    omega
  · intro h
    exact ⟨h.length_eq,fun test _ => by rw [h.countP_eq test]; simp⟩

/-- Exact simulation separates into equality of laws and generation of
    just one of them. No restriction on the auditor interface. -/
theorem private_iff_common {real : A → X → List V} {efficient : List V → Prop}
    (reference : X) (ok : supported reference) :
    Private (Dist := List) real supported efficient (Close (fun _ => True) 0) ↔
      (∀ a, Invariant supported (real a)) ∧ Sampleable real efficient reference := by
  constructor
  · intro h
    constructor
    · intro audit x hx y hy
      obtain ⟨_,_,sim⟩ := h audit
      exact (exact_iff_perm.mp (sim x hx)).trans (exact_iff_perm.mp (sim y hy)).symm
    · intro audit
      obtain ⟨vs,small,sim⟩ := h audit
      exact ⟨vs,small,exact_iff_perm.mp (sim reference ok)⟩
  · rintro ⟨inv,sample⟩ audit
    obtain ⟨vs,small,law⟩ := sample audit
    exact ⟨vs,small,fun x hx => exact_iff_perm.mpr ((inv audit x hx reference ok).trans law)⟩

/-- Necessary and sufficient on the inner dialogue itself when the full
    trace is observed. No implementation or decoder hypothesis. -/
theorem private_traces_iff {efficient : List (Trace E Z) → Prop}
    (reference : X) (ok : supported reference) :
    Private (Dist := List) (traces inner rs) supported efficient (Close (fun _ => True) 0) ↔
      ScriptPrivate inner rs supported ∧ Sampleable (traces inner rs) efficient reference := by
  rw [private_iff_common reference ok,adaptive_iff]

/-- A real-to-ideal error is paid only once. The structural test is still
    exact. A bound for each fixed script alone would not suffice here. -/
theorem private_of_scripts {real : A → X → List V} {efficient : List V → Prop}
    {tests : (V → Bool) → Prop} {error : Nat}
    (reference : X) (ok : supported reference)
    (faithful : ∀ a x, supported x → Close tests error (real a x) (ideal inner rs ui ts a x))
    (scripts : ScriptPrivate inner rs supported)
    (sample : Sampleable (ideal inner rs ui ts) efficient reference) :
    Private (Dist := List) real supported efficient (Close tests error) := by
  intro a
  obtain ⟨vs,small,eq⟩ := sample a
  refine ⟨vs,small,?_⟩
  intro x hx
  have same := (render scripts a x hx reference ok).trans eq
  have h := faithful a x hx
  exact ⟨h.1.trans same.length_eq,fun test allowed => by
    rw [← same.countP_eq test]
    exact h.2 test allowed⟩

/-- Exact characterization for any implementation with the indicated
    ideal laws. The sampler clause separates efficient generation from
    equality of distributions. Neither direction requires online ZK. -/
theorem private_iff {real : A → X → List V} {efficient : List V → Prop}
    (reference : X) (ok : supported reference)
    (faithful : ∀ a x, supported x → (real a x).Perm (ideal inner rs ui ts a x))
    (visible : Observable inner rs supported ui ts) (nonempty : ts ≠ []) :
    Private (Dist := List) real supported efficient (Close (fun _ => True) 0) ↔
      ScriptPrivate inner rs supported ∧ Sampleable (ideal inner rs ui ts) efficient reference := by
  constructor
  · intro h
    have sim : ∀ a, ∃ vs, efficient vs ∧ ∀ x, supported x →
        (ideal inner rs ui ts a x).Perm vs := by
      intro a
      obtain ⟨vs,small,eq⟩ := h a
      exact ⟨vs,small,fun x hx => (faithful a x hx).symm.trans (exact_iff_perm.mp (eq x hx))⟩
    constructor
    · apply recover visible nonempty
      intro a x hx y hy
      obtain ⟨_,_,eq⟩ := sim a
      exact (eq x hx).trans (eq y hy).symm
    · intro a
      obtain ⟨vs,small,eq⟩ := sim a
      exact ⟨vs,small,eq reference ok⟩
  · rintro ⟨scripts,sample⟩
    exact private_of_scripts reference ok
      (fun a x hx => exact_iff_perm.mpr (faithful a x hx)) scripts sample

end Verity.Security.Leakage
