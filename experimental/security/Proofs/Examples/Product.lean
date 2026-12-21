import verity.Constructions.Policy
import security.Proofs.Examples.Salted
import verity.Semantics.SPOT
import verity.Constructions.Opening

/- A period over the fixed example circuit. One opening contains its bit
   followed by private blinding bits. Commit is supplied at construction. -/
namespace Verity.Example
open Party Protocol Parties Salted

abbrev Witness (r : Nat) := Bool → Fin 19 → Opening r
structure Declaration (k : Nat) where
  left : Bits k
  salt : Bool
  sent : Bits (13*k)

variable {r k : Nat}

/-- Four right operands, the shared noisy operand, four raw products and
    four results are fixed before sampling. The left operand is already fixed. -/
def early (i : Fin 13) : Fin 19 :=
  if h : i.val < 4 then right ⟨i.val,h⟩
  else if l : i.val = 4 then noisy
  else if m : i.val < 9 then witness ⟨i.val-5,by omega⟩
  else resultGate ⟨i.val-9,by omega⟩

def rightSlot (j : Fin 4) : Fin 13 := ⟨j.val,by omega⟩
def witnessSlot (j : Fin 4) : Fin 13 := ⟨5+j.val,by omega⟩
def resultSlot (j : Fin 4) : Fin 13 := ⟨9+j.val,by omega⟩

@[simp] theorem early_rightSlot (j : Fin 4) : early (rightSlot j) = right j := by revert j; decide
@[simp] theorem early_witnessSlot (j : Fin 4) : early (witnessSlot j) = witness j := by revert j; decide
@[simp] theorem early_resultSlot (j : Fin 4) : early (resultSlot j) = resultGate j := by revert j; decide

def declare (commit : Commit r k) (salt : Bool) (w : Witness r) :=
  pack fun i => commit (w salt (early i))

def decode (x : Bits (13*k) × Bits 1 × Option (Bits k)) : Option (Declaration k) :=
  let (sent,salt,reg) := x
  reg.map (⟨·,salt 0,sent⟩)

/-- Read this output's original commitment directly from the announcement. -/
def resultCommitment (sent : Bits (13*k)) (j : Fin 4) : Bits k :=
  word sent (resultSlot j)

-- The whole-history policy is applied by Chain.protocol. This is just
-- the size of one fixed circuit when its left input is excluded.
theorem fixed_policy :
    circuit.policy (fun g => g.val == 0) (fun _ => (0 : Fin 1)) 13 5 = true := by decide

def validProducts (paths : List (List Nat)) (_ : Declaration k) :=
  paths.length == 4 && work paths

/-- Only the selected pair's two internal correction masks are added.
    No work claim here assumes those masks were fixed at the first sample. -/
def interior (commit : Commit r k) (d : Declaration k) (group : Bits 1) (w : Witness r) :=
  pack (n := 2) fun i => commit (w d.salt (mask (index (group 0) (i == 1))))

structure Statement (k : Nat) where
  j : Fin 4
  salt : Bool
  expected : Fin 6 → Bits k

/-- Each slot denotes both a gate to open and the message that fixes it. -/
private inductive Source where
  | left
  | initial (i : Fin 13)
  | interior

private def source (j : Fin 4) : Fin 6 → Source
  | ⟨0,_⟩ => .left
  | ⟨1,_⟩ => .initial (rightSlot j)
  | ⟨2,_⟩ => .initial 4
  | ⟨3,_⟩ => .initial (witnessSlot j)
  | ⟨4,_⟩ => .interior
  | ⟨5,_⟩ => .initial (resultSlot j)

def derive (d : Declaration k) (a : Bits 1) (m : Bits (2*k)) (b : Bits 1) :
    Option (Statement k) :=
  let j := index (a 0) (b 0)
  some ⟨j,d.salt,fun i => match source j i with
    | .left => d.left
    | .initial g => word d.sent g
    | .interior => word m (if b 0 then (1 : Fin 2) else 0)⟩

def wanted (j : Fin 4) (i : Fin 6) : Fin 19 :=
  match source j i with
  | .left => 0
  | .initial g => early g
  | .interior => mask j

def project (s : Statement k) (w : Witness r) := w s.salt ∘ wanted s.j

def predicate (σ : Bool) (v : Bits 6) :=
  decide (equations σ (v 0) (v 1) (v 2) (v 3) (v 4) (v 5))

/-- Every full trace agrees with the local check on these gates.
    No value for a gate outside the selection enters the verifier. -/
theorem predicate_iff (τ : Bits 19) (j : Fin 4) :
    predicate (τ salt) (τ ∘ wanted j) = true ↔ correct τ j := by
  rw [predicate,decide_eq_true_eq,correct_iff]
  match j with
  | ⟨0,_⟩ | ⟨1,_⟩ | ⟨2,_⟩ | ⟨3,_⟩ => rfl

def relation (commit : Commit r k) (s : Statement k) :=
  Opening.check commit s.expected (predicate s.salt)

theorem checked (commit : Commit r k) (s : Statement k) (v : Fin 6 → Opening r)
    (h : relation commit s v = true) :
    (∀ i, (commit (v i)).get = s.expected i) ∧
      equations s.salt (v 0).value (v 1).value (v 2).value (v 3).value (v 4).value (v 5).value := by
  obtain ⟨opens,ok⟩ := Opening.checked h
  exact ⟨opens,of_decide_eq_true ok⟩

abbrev ProductProof (O : Inputs) (r k : Nat) :=
  Protocol O (Parties (Statement k) (Fin 6 → Opening r)) Done

def audit {O : Inputs} (commit : Commit r k) (child : ProductProof O r k) :
    Protocol O (Parties (Declaration k) (Witness r)) Done :=
  SPOT.audit 1 (2*k) 1 (interior commit) derive project child
end Verity.Example
