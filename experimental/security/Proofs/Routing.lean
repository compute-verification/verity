import security.Proofs.Conjunction

/-! Follow a local round through composition. Read the same history at
    the translated positions, including the private input at each request.
    No independence between children is needed for this projection. -/
set_option autoImplicit false
namespace Rounds
variable {I : Inputs} {gs : List (Protocol I)} {g a b : Protocol I}
  {n k i : Nat} {r : Round I}

/-- One turn per child, skipping finished children. Each entry retains
    its child's index and local round number until routing is complete. -/
def weave (children : List (Protocol I)) :=
  let lengths := 0 :: children.map List.length
  let rows := (children.map List.toArray).zipIdx
  (List.range (lengths.max (by simp [lengths]))).flatMap fun i =>
    rows.filterMap fun (g,k) => g[i]?.map fun r => ((k,i),r)

/-- Place a child's reference. The first n indices are parent inputs. -/
def place (order : List ((Nat × Nat) × Round I)) (n k i : Nat) :=
  if i < n then i else n + order.findIdx fun entry => entry.1 == (k,i-n)

def routed (order : List ((Nat × Nat) × Round I)) (n : Nat) :=
  order.map fun ((k,_),r) => r.reindex (place order n k)

def interleave (children : List (Protocol I)) (n := 0) : Except String (Protocol I) := do
  unless children.all (fun g => g.valid n) do throw "invalid child inputs"
  return routed (weave children) n

namespace Protocol

/-- Plug labelled outputs into a child's input positions, in order. -/
def plug (a : Protocol I) (n : Nat) (i : Nat) :=
  if i < n then (a.outputs[i]?).getD 0 else a.length + (i - n)

/-- Plug the labelled outputs of a into the first n inputs of b, in order. -/
def connect (a : Protocol I) (n : Nat) (b : Protocol I) : Except String (Protocol I) := do
  unless a.valid && b.valid n && a.outputs.length == n do throw "incompatible inputs"
  return a.unmark ++ b.map (·.reindex (a.plug n))

end Protocol

/-- Reference layout for projecting a scheduled period onto each child. -/
def components (v : Party) (policy : Message → Bool)
    (proof : Protocol I) (accounting : List (Protocol I)) : List (Protocol I) :=
  [verdict (I := I) v [0] (fun xs => xs.head?.any policy)] :: proof :: accounting

/-- Each child sees one common declaration at index zero. -/
def checks (v : Party) (declaration : Protocol I) (policy : Message → Bool)
    (proof : Protocol I) (accounting : List (Protocol I)) : Except String (Protocol I) := do
  let children := components v policy proof accounting
  unless children.all (fun child => (Protocol.outputs child).length == 1) do throw "expected one verdict per child"
  let body ← interleave children 1
  declaration.connect 1 body

private theorem woven (child : gs[k]? = some g) (localRound : g[i]? = some r) :
    ((k,i),r) ∈ weave gs := by
  obtain ⟨lt,_⟩ := List.getElem?_eq_some_iff.mp localRound
  apply List.mem_flatMap.mpr
  have h : g.length ∈ 0 :: gs.map List.length :=
    List.mem_cons_of_mem _ (List.mem_map_of_mem (List.mem_of_getElem? child))
  refine ⟨i,List.mem_range.mpr (Nat.lt_of_lt_of_le lt (List.le_max_of_mem h)),?_⟩
  exact List.mem_filterMap.mpr ⟨(g.toArray,k),List.mem_iff_getElem?.mpr
    ⟨k,by simp [List.getElem?_zipIdx,child]⟩,by simp [List.getElem?_toArray,localRound]⟩

private theorem origin {r' : Round I} (child : gs[k]? = some g)
    (localRound : g[i]? = some r) (atKey : ((k,i),r') ∈ weave gs) : r' = r := by
  obtain ⟨j,_,js⟩ := List.mem_flatMap.mp atKey
  obtain ⟨⟨b,l⟩,mem,h⟩ := List.mem_filterMap.mp js
  obtain ⟨s,atB,eq⟩ := Option.map_eq_some_iff.mp h
  change ((l,j),s) = ((k,i),r') at eq
  cases eq
  obtain ⟨u,hu⟩ := List.mem_iff_getElem?.mp mem
  simp only [List.getElem?_zipIdx,Nat.zero_add] at hu
  obtain ⟨t,ht,eq⟩ := Option.map_eq_some_iff.mp hu
  cases eq
  rw [List.getElem?_map,child] at ht
  cases Option.some.inj ht
  rw [List.getElem?_toArray] at atB
  exact Option.some.inj (atB.symm.trans localRound)

/-- The actual interleaving contains every local round with exactly its
    original request and function. Only the dependency indices change. -/
theorem interleave_at (built : interleave gs n = .ok b)
    (child : gs[k]? = some g) (localRound : g[i]? = some r) :
    b[place (weave gs) n k (n+i) - n]? = some (r.reindex (place (weave gs) n k)) := by
  unfold interleave at built
  split at built <;> try contradiction
  cases built
  let test := fun e : (Nat × Nat) × Round I => e.1 == (k,i)
  have lt : (weave gs).findIdx test < (weave gs).length :=
    List.findIdx_lt_length_of_exists ⟨_,woven child localRound,by simp [test]⟩
  have key : ((weave gs)[(weave gs).findIdx test]).1 = (k,i) :=
    eq_of_beq (List.findIdx_getElem (w := lt) (p := test))
  have eq : (weave gs)[(weave gs).findIdx test] = ((k,i),r) := by
    have mem := List.getElem_mem lt
    generalize (weave gs)[(weave gs).findIdx test] = e at key mem ⊢
    obtain ⟨u,v⟩ := e
    change u = (k,i) at key
    subst u
    rw [origin child localRound mem]
  have index : place (weave gs) n k (n+i) - n = (weave gs).findIdx test := by simp [place,test,show ¬ n+i < n by omega]
  rw [index,routed,List.getElem?_map,List.getElem?_eq_getElem lt,eq]
  rfl

theorem Protocol.connect_at {u : Protocol I} (built : a.connect n b = .ok u)
    (atB : b[i]? = some r) : u[a.length+i]? = some (r.reindex (a.plug n)) := by
  unfold connect at built
  split at built <;> try contradiction
  cases built
  rw [List.getElem?_append_right (by simp [unmark])]
  simp [unmark,atB]

/-- Child indices include the common declaration at zero. -/
def route (a : Protocol I) (gs : List (Protocol I)) (k : Nat) :=
  a.plug 1 ∘ place (weave gs) 1 k

variable {v : Party} {policy : Message → Bool}
  {proof : Protocol I} {accounting : List (Protocol I)}

theorem checks_at (built : checks v a policy proof accounting = .ok b)
    (child : (components v policy proof accounting)[k]? = some g) (localRound : g[i]? = some r) :
    let f := route a (components v policy proof accounting) k
    b[f (1+i)]? = some (r.reindex f) := by
  intro f
  unfold checks at built
  simp only [Bind.bind,Except.bind] at built
  split at built <;> try contradiction
  cases inter : interleave (components v policy proof accounting) 1 <;>
    simp only [inter] at built <;> try contradiction
  have got := Protocol.connect_at built (interleave_at inter child localRound)
  have atLeast : 1 ≤ place (weave (components v policy proof accounting)) 1 k (1+i) := by
    simp [place]
  have index : f (1+i) = a.length + (place (weave (components v policy proof accounting)) 1 k (1+i) - 1) :=
    ite_eq_right (Nat.not_lt_of_le atLeast)
  rw [index,got]
  simp [f,route,Round.reindex,List.map_map]

theorem Protocol.output_at (atRound : a[i]? = some r) (marked : r.output = true) : i ∈ a.outputs :=
  List.mem_filterMap.mpr ⟨(r,i),List.mem_iff_getElem?.mpr
    ⟨i,by simp [List.getElem?_zipIdx,atRound]⟩,by simp [marked]⟩

end Rounds

namespace Verity.Properties
open Rounds
variable {I : Inputs} {n : Nat} {Op : Nat → Type} {p v : Party}
    {a b combined proof : Protocol I} {policy : Rounds.Message → Bool}
    {accounting : List (Protocol I)}

/-- One history for all children. Only labelled child outputs are required
    to be one. Other messages, including aborts, stay in their original slots. -/
theorem children_true (built : checks v a policy proof accounting = .ok b)
    (joined : b.conjunction v = .ok combined)
    (eval : ∀ {k}, Op k → Bits k → Bool) (P : Program Op n) (t : RunInputs I n)
    (yes : (observe eval combined p v 0 P t).verdict = some true) :
    ∃ m, Program.play combined p t.input t.reply = .ok m ∧
      ∀ {k : Nat} {g : Protocol I}, (components v policy proof accounting)[k]? = some g →
      ∀ i ∈ g.outputs, m[route a (components v policy proof accounting) k (1+i)]?.join = some [true] := by
  obtain ⟨m,ran,ok⟩ := all_true joined eval P t yes
  refine ⟨m,ran,?_⟩
  intro k g child i out
  obtain ⟨⟨r,j⟩,mem,mark⟩ := List.mem_filterMap.mp out
  obtain ⟨u,hu⟩ := List.mem_iff_getElem?.mp mem
  simp only [List.getElem?_zipIdx,Nat.zero_add] at hu
  obtain ⟨s,localRound,eq⟩ := Option.map_eq_some_iff.mp hu
  cases eq
  simp at mark
  obtain ⟨flag,rfl⟩ := mark
  rw [ok _ (Protocol.output_at (checks_at built child localRound) flag)]
  rfl

/-- Recover exactly the declaration checked by the first child.
    The parent may have computed it in any number of rounds. -/
theorem policy_true (built : checks v a policy proof accounting = .ok b)
    (joined : b.conjunction v = .ok combined)
    (t : RunInputs I n) {m : History} (ran : Program.play combined p t.input t.reply = .ok m)
    (other : v ≠ p)
    (yes : m[route a (components v policy proof accounting) 0 1]?.join = some [true]) :
    ∃ d, m[a.plug 1 0]?.join = some d ∧ policy d = true := by
  let test := verdict (I := I) v [0] (fun xs => xs.head?.any policy)
  let i := route a (components v policy proof accounting) 0 1
  have atB : b[i]? = some (test.reindex (route a (components v policy proof accounting) 0)) :=
    checks_at built (k := 0) (g := [test]) (i := 0) rfl rfl
  have atA : combined[i]? = some {test with dependencies := [a.plug 1 0], output := false} := by
    have lt := (List.getElem?_eq_some_iff.mp atB).choose
    rw [conjunction_shape joined,List.getElem?_append_left (by simpa [Protocol.unmark] using lt)]
    simp only [Protocol.unmark,List.getElem?_map,atB,Option.map_some]
    rfl
  obtain ⟨xs,read,ok⟩ := answered t ran atA other yes
  change [a.plug 1 0].mapM (fun j => m[j]?.join) = some xs at read
  change some [xs.head?.any policy] = some [true] at ok
  cases h : m[a.plug 1 0]?.join <;> simp [List.mapM_cons,h] at read
  subst xs
  exact ⟨_,rfl,(List.cons.inj (Option.some.inj ok)).1⟩

end Verity.Properties
