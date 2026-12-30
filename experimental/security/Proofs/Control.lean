module

public import security.Proofs.Unroll

/-! For one closed program, branch outcomes determine the realized wiring.
    Compare two successful runs. Their input bits and gate values may differ. -/

@[expose] public section
set_option backward.privateInPublic true
set_option backward.privateInPublic.warn false
set_option autoImplicit false
namespace Verity.Program
variable {Op : Nat → Type} {n : Nat}

private def History.outcomes (h : History Op n) := h.choices.map h.value

private structure Aligned (h t : History Op n) : Prop where
  gates : h.gate = t.gate
  outputs : h.outputs = t.outputs
  choices : h.choices = t.choices
  outcomes : h.outcomes = t.outcomes

/-- A continuation can only append decisions. While both runs agree on
    those decisions, new instructions use identical wire references. -/
private structure Stable (f : Snapshot Op → State Op) : Prop where
  extendsPath : ∀ {n} {h : History Op n} {x u},
    (f ⟨_,h⟩).feed x = some u → h.outcomes <+: u.2.outcomes
  same : ∀ {n} {h t : History Op n} {x y u v}, Aligned h t →
    (f ⟨_,h⟩).feed x = some u → (f ⟨_,t⟩).feed y = some v →
    u.2.outcomes <+: v.2.outcomes →
    u.2.circuit = v.2.circuit ∧ u.2.choices.map Fin.val = v.2.choices.map Fin.val

private theorem done_stable : Stable (Op := Op) State.done := by
  constructor
  · intro n h x u a
    cases x <;> simp [State.feed] at a
    subst u
    exact List.prefix_refl _
  · intro n h t x y u v eq a b _
    cases x <;> simp [State.feed] at a
    cases y <;> simp [State.feed] at b
    subst u v
    refine ⟨?_,congrArg (List.map Fin.val) eq.choices⟩
    unfold History.circuit
    rw [eq.gates]
    exact congrArg (fun out : List (Fin n) =>
      (⟨n,t.gate,out.length,out.get,.empty⟩ : CircuitDescription Op)) eq.outputs

private theorem feed_input {h : Snapshot Op} {s : Source} {k : Bool → State Op} {x u}
    (a : (State.input h s k).feed x = some u) : ∃ b y, (k b).feed y = some u := by
  cases s <;> cases x <;> simp only [State.feed] at a <;> try contradiction
  exact ⟨_,_,a⟩

private theorem step_stable (eval : ∀ {k}, Op k → Bits k → Bool)
    {a} (op : Node Op a) (src : Fin a → Nat) :
    Preserves Stable (perform eval op src) := by
  intro k hk
  constructor
  · intro n h x u r
    cases op <;> simp only [perform] at r
    · obtain ⟨_,_,r⟩ := feed_input r
      simpa only [History.outcomes,History.choices,History.value,List.map_map,
        Function.comp_def,snoc_old] using (hk n).extendsPath r
    · split at r
      · simpa only [History.outcomes,History.choices,History.value,List.map_map,
          Function.comp_def,snoc_old] using (hk n).extendsPath r
      · cases x <;> contradiction
    · split at r
      · rw [State.feed] at r
        simpa only [History.outcomes, History.choices, History.value] using (hk _).extendsPath r
      · cases x <;> contradiction
  · intro n h t x y u v eq a b same
    cases op <;> simp only [perform] at a b
    · obtain ⟨_,_,a⟩ := feed_input a
      obtain ⟨_,_,b⟩ := feed_input b
      refine (hk n).same ?_ a b same
      refine ⟨?_,?_,?_,?_⟩
      · simp only [History.gate,eq.gates]
      · simp only [History.outputs,eq.outputs]
      · simp only [History.choices,eq.choices]
      · simpa only [History.outcomes,History.choices,History.value,List.map_map,
          Function.comp_def,snoc_old] using eq.outcomes
    · split at a
      · split at b
        · refine (hk n).same ?_ a b same
          refine ⟨?_,?_,?_,?_⟩
          · simp only [History.gate,eq.gates]
          · simp only [History.outputs,eq.outputs]
          · simp only [History.choices,eq.choices]
          · simpa only [History.outcomes,History.choices,History.value,List.map_map,
              Function.comp_def,snoc_old] using eq.outcomes
        · contradiction
      · cases x <;> contradiction
    · split at a
      · split at b
        · rw [State.feed] at a b
          refine (hk _).same ?_ a b same
          exact ⟨eq.gates,by simp [History.outputs,eq.outputs],eq.choices,eq.outcomes⟩
        · contradiction
      · cases x <;> contradiction

private theorem tested (h : History Op n) (i : Fin n) :
    (h.test i).outcomes = h.outcomes ++ [h.value i] := by
  simp [History.outcomes,History.choices,History.value]

private theorem branch_stable {a} (ops : Unit → List (Σ n, Node Op n)) (i : Nat)
    (yes no : Unit → Build Op (Fin a → Nat))
    (left : Preserves Stable (yes ())) (right : Preserves Stable (no ())) :
    Preserves Stable (choose ops i yes no) := by
  intro k hk
  have arm (b : Bool) : Stable ((if b then yes () else no ()) k) := by
    split
    · exact left k hk
    · exact right k hk
  constructor
  · intro n h x u ran
    simp only [choose] at ran
    split at ran
    · have e := (arm _).extendsPath ran
      rw [tested] at e
      exact (List.prefix_append _ _).trans e
    · cases x <;> contradiction
  · intro n h t x y u v eq r s agree
    simp only [choose] at r s
    by_cases ok : i < n
    · rw [dite_eq_left ok] at r s
      let j : Fin n := ⟨i,ok⟩
      have A := ((arm _).extendsPath r).trans agree
      have B := (arm _).extendsPath s
      rw [tested,eq.outcomes,List.prefix_iff_eq_take] at A
      rw [tested,List.prefix_iff_eq_take] at B
      simp only [List.length_append,List.length_cons,List.length_nil] at A B
      have same : h.value j = t.value j := by simpa using A.trans B.symm
      rw [show h.value ⟨i,ok⟩ = _ from same] at r
      refine (arm _).same ?_ r s agree
      exact ⟨eq.gates,eq.outputs,by simp [History.choices,eq.choices],
        by rw [tested,tested,eq.outcomes,same]⟩
    · rw [dite_eq_right ok] at r
      cases x <;> contradiction

private theorem closed_wiring {p : Program BitOp 2} {x y : Word} {u v : Snapshot BitOp}
    (r : closed p x = some u) (s : closed p y = some v)
    (agree : u.2.outcomes <+: v.2.outcomes) :
    u.2.circuit = v.2.circuit ∧ u.2.choices.map Fin.val = v.2.choices.map Fin.val := by
  have stable := fold_preserves BitOp.eval Stable (step_stable BitOp.eval)
    branch_stable p Fin.val (fun _ => State.done) (fun _ => done_stable)
  exact stable.same ⟨rfl,rfl,rfl,rfl⟩ r s agree

private theorem decisions_eq {p : Program BitOp 2} {x : Word} {u : Snapshot BitOp}
    (r : closed p x = some u) : u.2.assigned.decisions BitOp.eval = u.2.outcomes := by
  rw [Computation.decisions, u.2.evaluates _ (closed_valid r)]
  rfl

/-- For complete runs of the same F, the ordered test bits determine
    all gates, sources, output wires and tested wires. No complete
    sequence of decisions is a proper prefix of another. -/
theorem Description.wiring {F : Description} {x y : Word} {C D : Computation BitOp}
    (r : F.unroll x = some C) (s : F.unroll y = some D)
    (agree : C.decisions BitOp.eval <+: D.decisions BitOp.eval) :
    C.circuit = D.circuit ∧ C.choices.map Fin.val = D.choices.map Fin.val ∧
    C.decisions BitOp.eval = D.decisions BitOp.eval ∧ C.work = D.work := by
  suffices C.circuit = D.circuit ∧ C.choices.map Fin.val = D.choices.map Fin.val by
    obtain ⟨circuit,wires⟩ := this
    have len := congrArg List.length wires
    simp only [List.length_map] at len
    exact ⟨circuit,wires,agree.eq_of_length (by simp [Computation.decisions,len]),
      by simp [Computation.work,circuit,len]; exact congrArg (fun c => c.computedGates.length) circuit⟩
  unfold Description.unroll Description.run at r s
  split at r
  · contradiction
  rename_i p link
  rw [link] at s
  obtain ⟨u,run,rfl⟩ := Option.map_eq_some_iff.mp r
  obtain ⟨v,run',rfl⟩ := Option.map_eq_some_iff.mp s
  rw [decisions_eq run, decisions_eq run'] at agree
  exact closed_wiring run run' agree

end Verity.Program
