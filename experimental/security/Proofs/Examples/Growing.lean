import security.Proofs.Examples.History

namespace Verity.Example.Growing
open Salted

def pins (link : Fin 4) : Fin 1 → circuit.Gate := fun _ => resultGate link

/-- The second period reads a first-period output as its left operand. -/
def joined (link : Fin 4) := Chain.diagram [link]

theorem grows (link : Fin 4) : circuit.grows (joined link) :=
  Chain.grows link []

/-- The output of the earlier query is the first input of every later
    multiplication. Query paths are local. Gate identities survive growth. -/
theorem routed : ∀ link i : Fin 4,
    ((joined link).query [0,4,link.val]).map (fun b => b.outputs.map Fin.val) =
      some [(resultGate link).val] ∧
    ((joined link).query [1,4,i.val]).map (fun b => b.inputs.map Fin.val) =
      some [(resultGate link).val,23,19+i.val,23,19+i.val] := by decide

def initial : Fin 37 → Bool := fun g => g.val == 0
def periods (g : Fin 37) : Fin 2 := if g.val < 19 then 0 else 1

/-- The second period pays once for the earlier result. It also uses
    four new right operands and its own salt. -/
def charged (link : Fin 4) (j : Fin 2) : List Nat :=
  ((joined link).chargedSources initial periods j).map Fin.val

theorem costs : ∀ link : Fin 4,
    charged link 0 = [5,1,2,3,4] ∧
    charged link 1 = [(resultGate link).val,23,19,20,21,22] ∧
    (joined link).policy initial periods 13 6 = true := by decide

/-- Move the last two products, their masks and their outputs together. -/
def split (g : Fin 37) : Fin 3 :=
  if g.val < 19 then 0 else if g.val < 25 || (g.val-25)%4 < 2 then 1 else 2

theorem three : ∀ link : Fin 4, (joined link).policy initial split 13 5 = true := by decide

variable {r k n : Nat} (commit : Commit r k) (child : ProductProof (Obs k) r k)
    (link : Fin 4)

/-- The composition owns the policy on the growing circuit. The grouping
    and both limits are chosen at construction, independently of SPOT. -/
def protocol (group : Fin 37 → Fin n) (c limit : Nat) :=
  Chain.protocol commit child [link] group c limit

/-- The policy applies to the same wiring that identifies the shared value.
    No correctness premise is imposed on unvisited gates. -/
theorem trace (group : Fin 37 → Fin n) (c limit : Nat)
    (reg : Option (Bits k))
    (a b : Transcript commit child)
    (ok : (protocol commit child link group c limit).verify reg (a,b) = true) :
    (∀ j, ((joined link).groupGates group j).length ≤ c ∧
      ((joined link).chargedSources initial group j).length ≤ limit) ∧
    ∃ d e, (system commit child 2).result .verifier (reg,()) a = some d ∧
      (system commit child 2).result .verifier (some (resultCommitment d.sent link),()) b = some e ∧
      ∀ τ σ, supports commit child d a τ → supports commit child e b σ →
      ∃ ρ : (joined link).Trace, ρ ∘ circuit.earlier circuit 1 = τ ∧
        ρ ∘ circuit.later circuit (pins link) = σ ∧
        ¬ M τ (picked commit child a) ∧ ¬ M σ (picked commit child b) := by
  obtain ⟨budget,both⟩ := Bool.and_eq_true_iff.mp ok
  refine ⟨((joined link).policy_iff initial group c limit).mp budget,?_⟩
  obtain ⟨d,e,hd,he,_,same⟩ := continuity commit child link reg a b both
  refine ⟨d,e,hd,he,?_⟩
  intro τ σ old new
  obtain ⟨wire,good⟩ := same τ σ old new
  obtain ⟨ρ,l,h⟩ := (circuit.trace_iff circuit (pins link) (by decide) τ σ).mpr (by
    intro i
    obtain rfl : i = 0 := Subsingleton.elim ..
    exact wire)
  exact ⟨ρ,l,h,good⟩

-- A certificate of ten distinct external inputs, each with one actual use.
private def inputs : List (Fin 37 × Fin 37) :=
  [(1,7),(2,8),(3,9),(4,10),(5,6),(19,25),(20,26),(21,27),(22,28),(23,24)]

private def edges (link : Fin 4) : List (Fin 37 × Fin 37) :=
  [(6,7),(6,8),(6,9),(6,10),(7,15),(8,16),(9,17),(10,18),
   (11,15),(12,16),(13,17),(14,18),((resultGate link).castLE (by decide),24)]

private def between (link : Fin 4) (p : Fin 37 × Fin 37) :=
  (joined link).computed p.2 && ((joined link).sources p.2 : List (Fin 37)).contains p.1

private theorem uses : ∀ link : Fin 4,
    (inputs.all fun p => between link p && !(joined link).computed p.1 && !initial p.1) = true ∧
    ((edges link).all fun p => between link p && (joined link).computed p.1) = true := by decide

/-- The ten raw inputs exhaust the entire two-block budget. No edge
    between computed gates can cross the division. -/
private theorem together (link : Fin 4) (group : Fin 37 → Fin 2)
    (ok : (joined link).policy initial group 13 5 = true) :
    ∀ p ∈ edges link, group p.1 = group p.2 := by
  let C := joined link
  let paid : Fin 2 → List (Fin 37) := fun j => C.chargedSources initial group j
  let both : List (Fin 37) := paid 0 ++ paid 1
  have limits := (C.policy_iff initial group 13 5).mp ok
  have bound : both.length ≤ 10 := by
    rw [show both = paid 0 ++ paid 1 from rfl,List.length_append]
    exact Nat.add_le_add (limits 0).2 (limits 1).2
  have charged (p : Fin 37 × Fin 37) (use : between link p = true)
      (cost : if C.computed p.1 then group p.1 ≠ group p.2 else initial p.1 = false) :
      p.1 ∈ both := by
    obtain ⟨yes,src⟩ := Bool.and_eq_true_iff.mp use
    have got := (C.mem_chargedSources initial group (group p.2) p.1).mpr
      ⟨⟨p.2,⟨yes,rfl⟩,List.contains_iff_mem.mp src⟩,cost⟩
    apply List.mem_append.mpr
    match h : group p.2 with
    | ⟨0,_⟩ => rw [h] at got; exact .inl got
    | ⟨1,_⟩ => rw [h] at got; exact .inr got
  have raw (g) (mem : g ∈ inputs.map Prod.fst) : g ∈ both ∧ C.computed g = false := by
    obtain ⟨p,hp,rfl⟩ := List.mem_map.mp mem
    have hit := List.all_eq_true.mp (uses link).1 p hp
    simp only [Bool.and_eq_true,Bool.not_eq_true'] at hit
    exact ⟨charged p hit.1.1 (by rw [show C.computed p.1 = false from hit.1.2]; exact hit.2),hit.1.2⟩
  intro p hp
  obtain ⟨edge,op⟩ := Bool.and_eq_true_iff.mp (List.all_eq_true.mp (uses link).2 p hp)
  apply Decidable.byContradiction
  intro diff
  have extra := charged p edge (by rw [show C.computed p.1 = true from op]; exact diff)
  have unique : (p.1 :: inputs.map Prod.fst).Nodup := List.nodup_cons.mpr
    ⟨fun mem => Bool.noConfusion (op.symm.trans (raw _ mem).2),by decide⟩
  have tooMany := unique.length_le_of_subset (l₂ := both) (by
    intro g mem
    rcases List.mem_cons.mp mem with rfl | old
    · exact extra
    · exact (raw _ old).1)
  exact absurd (Nat.le_trans tooMany bound) (by decide : ¬11 ≤ 10)

private def component : List (Fin 37) := [6,7,8,9,10,11,12,13,14,15,16,17,18,24]

private theorem component_uses :
    ∀ link : Fin 4, component.all (joined link).computed = true ∧
      (resultGate link).castLE (by decide) ∈ ([15,16,17,18] : List (Fin 37)) := by decide

/-- This rules out every assignment to two blocks, including partitions
    that ignore the period boundary. -/
theorem two_impossible (link : Fin 4) (group : Fin 37 → Fin 2) :
    (joined link).policy initial group 13 5 = false := by
  apply Bool.eq_false_iff.mpr
  intro ok
  have eq := together link group ok
  obtain ⟨used,mem⟩ := component_uses link
  have all : ∀ g ∈ component, group g = group 6 := by
    simp [edges] at eq
    simp at mem
    simp [component]
    grind (splits := 24)
  have size := (((joined link).policy_iff initial group 13 5).mp ok (group 6)).1
  have unique : component.Nodup := by decide
  have big := unique.length_le_of_subset (l₂ := (joined link).groupGates group (group 6)) (by
    intro g h
    exact ((joined link).mem_groupGates group (group 6) g).mpr
      ⟨List.all_eq_true.mp used _ h,all g h⟩)
  exact absurd (Nat.le_trans big size) (by decide : ¬14 ≤ 13)

/-- All three budgets use the same transcript, including the samples
    and the earlier output that the next period must read. -/
theorem budgets (v : Option (Bits k))
    (t : Transcript commit child × Transcript commit child) :
    let localChecks := (linked commit child link).verify v t
    (∀ g : Fin 37 → Fin 2, (protocol commit child link g 13 5).verify v t = false) ∧
      (protocol commit child link periods 13 6).verify v t = localChecks ∧
      (protocol commit child link split 13 5).verify v t = localChecks := by
  have low : ∀ g : Fin 37 → Fin 2,
      (Chain.diagram [link]).policy (fun g => g.val == 0) g 13 5 = false := two_impossible link
  have a : (Chain.diagram [link]).policy (fun g => g.val == 0) periods 13 6 = true :=
    (costs link).2.2
  have b : (Chain.diagram [link]).policy (fun g => g.val == 0) split 13 5 = true :=
    three link
  simp only [protocol,Chain.protocol,Protocol.requiring,linked,low,a,b,
    Bool.false_and,Bool.true_and,and_self,forall_const]

end Verity.Example.Growing
