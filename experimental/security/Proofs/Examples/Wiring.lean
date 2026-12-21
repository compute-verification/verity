import verity.Constructions.Policy
import verity.Constructions.PoUW
import security.Proofs.Examples.Boolean
import verity.Semantics.Period
import security.Proofs.Examples.Memory
import verity.Constructions.Traffic
import verity.Constructions.Opening
import verity.Semantics.SPOT
import verity.Circuit.Repeat
namespace Verity.Wiring
open Party Protocol Parties Binary

/-- The first declared bit chooses dependency on the previous product.
    All other advice consists of the four right and four result roots. -/
structure Declaration (k : Nat) where
  initial : Bits k
  message : Bits (1 + 8*k)

abbrev Witness (r : Nat) := Bool × (Fin 9 → Opening r)
variable {k r : Nat}

-- Four products with one shared left operand or a running product.
private def sharedInput (j : Fin 4) (i : Fin 2) : Fin 5 :=
  if i == 0 then 0 else ⟨1 + j.val, by omega⟩

private def carriedInput (j : Fin 4) (i : Fin 2) : Fin (5 + j.val) :=
  if i == 0 then ⟨if j.val == 0 then 0 else 4 + j.val, by split <;> omega⟩
  else ⟨1 + j.val, by omega⟩

def ports (chain : Bool) (j : Fin 4) (i : Fin 2) : Fin (5 + j.val) :=
  if chain then carriedInput j i else (sharedInput j i).castLE (by omega)

def diagram (chain : Bool) := Repeat.scan (fun _ => Op.mul) (ports chain)

theorem independent : diagram false = Repeat.map (fun _ => Op.mul) sharedInput := rfl

def declare (commit : Commit r k) (_ : Option (Bits k)) (w : Witness r) : Message (1 + 8*k) :=
  let sent := pack (n := 8) fun i => commit (w.2 i.succ)
  .pure (Fin.addCases (fun _ => w.1) sent.get)

def decode (x : Bits (1 + 8*k) × Option (Bits k)) : Option (Declaration k) :=
  let (sent,reg) := x
  reg.map (⟨·,sent⟩)

def start {O : Inputs} (commit : Commit r k) :=
  mapShared (publish (O := O) (1 + 8*k) (declare commit)) decode

def chain (d : Declaration k) := d.message 0

/-- References to a gate always use the same commitment, including when a
    result of one multiplication is the input to another. -/
def root (d : Declaration k) : Fin 9 → Bits k :=
  Fin.cases d.initial (word (d.message ∘ Fin.natAdd 1))

/-- One group per result. A carried input crosses a group boundary, while
    the common registered input is exempt. -/
def policy (limit : Nat) (d : Declaration k) : Bool :=
  (diagram (chain d)).policy (n := 4) (fun g => g.val == 0)
    (fun g : Fin 9 => ⟨g.val-5, by omega⟩) 1 limit

/-- Every subcircuit in this restricted language is a single multiplication.
    Nominations do not determine the sampler's population. -/
def products (paths : List (List Nat)) (d : Declaration k) : Bool :=
  let c := diagram (chain d)
  PoUW.check c (fun _ subcircuit => subcircuit.inputs.length == 2 && subcircuit.outputs.length == 1) paths

/-- Port order comes from the same circuit query used for work nominations. -/
def address (mode : Bool) (j : Fin 4) : Option (Fin 3 → Fin 9) := do
  let block ← (diagram mode).query [j.val]
  let [x,y] := block.inputs | none
  let [z] := block.outputs | none
  return fun i => if i == 0 then x else if i == 1 then y else z

abbrev Statement (k : Nat) := (Fin 3 → Fin 9) × (Fin 3 → Bits k)

def select (d : Declaration k) (coins : Bits 2) : Option (Statement k) :=
  (address (chain d) (Example.index (coins 0) (coins 1))).map fun g => (g,root d ∘ g)

def predicate (bits : Bits 3) := bits 2 == (bits 0 && bits 1)

def relation (commit : Commit r k) (s : Statement k) :=
  Opening.check commit s.2 predicate

private def project (s : Statement k) (w : Witness r) := w.2 ∘ s.1

def audit {O : Inputs} (child : Protocol O (Parties (Statement k) (Fin 3 → Opening r)) Done) :
    Protocol O (Parties (Declaration k) (Witness r)) Done :=
  let sample := mapShared (random 2) (fun (c,d) => select d c)
  sample.andThen (prove project child)

abbrev Obs (k : Nat) := Memory.Obs (Bits (1 + 8*k))

/-- A single measured frame covers the entire declaration, including its mode. -/
def network (k : Nat) : Protocol (Obs k) (Period.Report (Declaration k)) Done :=
  let slot : Traffic.Slot := ⟨0,0,0⟩
  Traffic.protocol [slot] (1 + 8*k) (fun _ f => .pure (f ∘ Fin.cast (by simp)))
    (fun d => d.message ∘ Fin.cast (by simp))

def system (commit : Commit r k)
    (child : Protocol (Obs k) (Parties (Statement k) (Fin 3 → Opening r)) Done)
    (limit : Nat) (paths : List (List Nat)) :=
  Period.period (start commit) (fun d => policy limit d && products paths d) (audit child)
    (Memory.storage 2) Memory.bandwidth (network k)

/-- A query returns the actual ordered inputs of this operation.
    No search for a matching multiplication is needed. -/
theorem equation (mode : Bool) (j : Fin 4) (g : Fin 3 → Fin 9)
    (found : address mode j = some g) (τ : Bits 9) :
    (diagram mode).correctAt eval τ (Repeat.result 5 j) ↔
      τ (g 2) = (τ (g 0) && τ (g 1)) := by
  obtain ⟨query,gate⟩ := Repeat.addresses (fun _ => Op.mul) (ports mode) j
  unfold address diagram at found
  rw [query] at found
  cases Option.some.inj found
  unfold CircuitDescription.correctAt diagram
  rw [gate]
  rfl

variable (commit : Commit r k)

def fixed (d : Declaration k) (τ : Bits 9) :=
  ∀ g, Opening.fixes commit (root d g) (τ g)

variable {O : Inputs} (child : Protocol O (Parties (Statement k) (Fin 3 → Opening r)) Done)

private theorem selection (d : Declaration k) (c : Bits 2) (h : child.order.Seen verifier)
    (sound : establishes child.verify (hasWitness (relation commit)) (select d c) h)
    (one : (audit child).verify d (c,h) = true) :
    ∃ g, ∃ v : Fin 3 → Opening r, address (chain d) (Example.index (c 0) (c 1)) = some g ∧
      Opening.check commit (root d ∘ g) predicate v = true := by
  obtain ⟨s,found,v,ok⟩ := Parties.proved project child sound one
  obtain ⟨g,query,rfl⟩ := Option.map_eq_some_iff.mp found
  exact ⟨g,v,query,ok⟩

theorem opened (d : Declaration k) (c : Bits 2) (h : child.order.Seen verifier)
    (sound : establishes child.verify (hasWitness (relation commit)) (select d c) h)
    (one : (audit child).verify d (c,h) = true) :
    ∃ g, ∃ v : Fin 3 → Opening r, address (chain d) (Example.index (c 0) (c 1)) = some g ∧
      (∀ i, (commit (v i)).get = root d (g i)) ∧ (v 2).value = ((v 0).value && (v 1).value) := by
  obtain ⟨g,v,query,ok⟩ := selection commit child d c h sound one
  have ⟨opens,eq⟩ := Opening.checked ok
  unfold predicate at eq
  exact ⟨g,v,query,opens,eq_of_beq eq⟩

/-- A family of successful audits of one declaration has a common explanation.
    The assignment may depend on the transcripts and says nothing about unsampled equations. -/
theorem joint {I : Type} (d : Declaration k) (c : I → Bits 2) (h : I → child.order.Seen verifier)
    (binding : ∀ i g, address (chain d) (Example.index (c i 0) (c i 1)) = some g →
      ∀ a, ∃ bit, Opening.fixes commit (root d (g a)) bit)
    (sound : ∀ i, establishes child.verify (hasWitness (relation commit)) (select d (c i)) (h i))
    (one : ∀ i, (audit child).verify d (c i,h i) = true) :
    SPOT.sampled (fun i => Example.index (c i 0) (c i 1))
      (fun j (τ : Bits 9) => ∃ g, address (chain d) j = some g ∧
        ∀ a, ∃ u, (commit u).get = root d (g a) ∧ u.value = τ (g a))
      (fun j τ => (diagram (chain d)).correctAt eval τ (Repeat.result 5 j)) := by
  obtain ⟨g,found⟩ := Classical.skolem.mp fun i =>
    selection commit child d (c i) (h i) (sound i) (one i)
  obtain ⟨v,valid⟩ := Classical.skolem.mp found
  obtain ⟨τ,combined⟩ := Opening.joint (arity := fun _ : I => 3) (root d) g (fun _ => predicate) v
    (fun i => binding i _ (valid i).1) (fun i => (valid i).2)
  refine ⟨τ,fun i => ⟨⟨g i,(valid i).1,?_⟩, (equation _ _ _ (valid i).1 τ).mpr ?_⟩⟩
  · exact fun a => ⟨v i a,(Opening.checked (valid i).2).1 a,(congrFun (combined i).1 a).symm⟩
  · exact eq_of_beq (combined i).2

/-- For arbitrary messages, the selected equation is about the *declared*
    wiring and the same assignment as every other use of these gates. -/
theorem sampled (d : Declaration k) (τ : Bits 9) (pinned : fixed commit d τ)
    (c : Bits 2) (h : child.order.Seen verifier)
    (sound : establishes child.verify (hasWitness (relation commit)) (select d c) h)
    (one : (audit child).verify d (c,h) = true) :
    (diagram (chain d)).correctAt eval τ (Repeat.result 5 (Example.index (c 0) (c 1))) := by
  obtain ⟨g,v,found,opens,correct⟩ := opened commit child d c h sound one
  have agree (i : Fin 3) : (v i).value = τ (g i) := pinned (g i) (v i) (opens i)
  rw [equation _ _ g found, ← agree, ← agree, ← agree]
  exact correct

/-- The earlier period's fixed bit transfers through an opening only
    if the selected gate actually reads the earlier output. -/
theorem carry (d : Declaration k) (τ : Bits 9) (pinned : fixed commit d τ)
    (prior : Bool) (old : Opening.fixes commit d.initial prior)
    (c : Bits 2) (h : child.order.Seen verifier)
    (reads : chain d = false ∨ Example.index (c 0) (c 1) = 0)
    (sound : establishes child.verify (hasWitness (relation commit)) (select d c) h)
    (one : (audit child).verify d (c,h) = true) :
    τ 0 = prior := by
  obtain ⟨g,v,found,opens,_⟩ := opened commit child d c h sound one
  have left : g 0 = 0 := by
    obtain ⟨query,_⟩ := Repeat.addresses (fun _ => Op.mul) (ports (chain d)) (Example.index (c 0) (c 1))
    unfold address diagram at found
    rw [query] at found
    cases Option.some.inj found
    rcases reads with shared | first
    · rw [shared]; rfl
    · rw [first]; cases chain d <;> rfl
  let u := v 0
  have eq : (commit u).get = root d 0 := left ▸ opens 0
  exact Opening.agree (pinned 0) old u eq

/-- The same bit string determines the circuit, every claimed product, the
    policy, and the full payload measured on the link. -/
theorem outcome (child : Protocol (Obs k) (Parties (Statement k) (Fin 3 → Opening r)) Done)
    (limit : Nat) (paths : List (List Nat)) (initial : Bits k)
    (τ : Bits 9)
    (t : (system commit child limit paths).order.Seen verifier)
    (one : (system commit child limit paths).verify (some initial,()) t = true) :
    let m := Period.messages t
    let d : Declaration k := ⟨initial,m.declaration⟩
    policy limit d = true ∧ products paths d = true ∧
    (Memory.storage (Net := Bits (1 + 8*k)) 2).verify () m.storage = true ∧
    (Memory.bandwidth (Net := Bits (1 + 8*k))).verify () m.bandwidth = true ∧
    List.ofFn d.message = List.ofFn m.network ∧
    (fixed commit d τ → establishes child.verify (hasWitness (relation commit)) (select d m.audit.1) m.audit.2 →
      (diagram (chain d)).correctAt eval τ (Repeat.result 5 (Example.index (m.audit.1 0) (m.audit.1 1)))) := by
  intro m d
  obtain ⟨_,e,dec,valid,pass,store,band,report⟩ :=
    (Period.checked (start commit) (fun d => policy limit d && products paths d)
      (audit child) (Memory.storage 2) Memory.bandwidth (network k) (some initial) () t).mp one
  obtain ⟨pol,work⟩ := Bool.and_eq_true_iff.mp valid
  change some d = some e at dec
  cases Option.some.inj dec
  let slot : Traffic.Slot := ⟨0,0,0⟩
  change Traffic.check [slot] (1 + 8*k) (d.message ∘ Fin.cast (by simp)) m.network = true at report
  refine ⟨pol,work,store,band,?_,fun pinned sound =>
    sampled commit child d τ pinned m.audit.1 m.audit.2 sound pass⟩
  have eq := ((Traffic.accounted ..).mp report).2.2
  rw [← eq]
  apply List.ext_getElem
  · simp
  · intro i hi hj
    simp

theorem agreement :
    Parties.agree (start (O := O) commit) := fun _ _ _ => rfl
end Verity.Wiring
