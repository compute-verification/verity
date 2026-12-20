import Constructions.Batch
import Constructions.Argument
import Constructions.Memory
import Constructions.Link
import security.Protocols.Registration

namespace Verity.Matrix
open Party Accounting
abbrev Net := Link.Observation 16
abbrev Obs := Store.Obs Net
abbrev Registration := Fin 4 → Bits 16
abbrev Private := Bits 8 → Table
abbrev Child := Protocol Obs (Parties Request Answer) Done

def register (data : Store.Data) : Registration :=
  fun j => (Rows.encode (⟨data (Fin.natAdd 4 j),fun _ => false⟩ : Rows.Row 8 8)).get

def pinned (reg : Registration) (d : Declaration) : Bool :=
  (List.finRange 4).all fun j => (List.finRange 16).all fun k =>
    root d (registeredInput j) k == reg j k

def registeredValues (data : Store.Data) (j : Fin 4) := byte (data (Fin.natAdd 4 j))

/-- Frame equality implies value equality in the transparent encoding. -/
theorem values_agree {d : Declaration} {data : Store.Data} (pin : pinned (register data) d = true) :
    Security.Registered (registeredValues data) registeredAt (recover d) := by
  intro g j ref
  rw [(registeredAt_iff g j).mp ref]
  have eq : root d (registeredInput j) = register data j := by
    funext k
    exact eq_of_beq (List.all_eq_true.mp (List.all_eq_true.mp pin j (List.mem_finRange _))
      k (List.mem_finRange _))
  unfold recover registeredValues
  rw [eq,register,Rows.roundtrip]

def first (bits : Bits 2) : Fin 4 :=
  if bits 0 then (if bits 1 then 3 else 2) else (if bits 1 then 1 else 0)

def sampleBits (i : Fin 4) : Bits 2 :=
  fun j => if j == 0 then i.val ≥ 2 else i.val % 2 == 1

theorem sampledIndex (i : Fin 4) : first (sampleBits i) = i := by revert i; decide

def declare (salt : Bits 8) (w : Private) := Rows.publish Rows.encode (w salt).get

def start : Protocol Obs (Parties Registration Private) (Parties (Option Request) Private) :=
  SPOT.sample 8 (16*16) 2 (fun _ => declare) fun reg salt roots bits =>
    let d := (⟨salt, roots⟩ : Declaration)
    if pinned reg d then some ⟨d, first bits⟩ else none

def valid (_ : Request) := validTiles (List.finRange 4) && policy 4 2

def report : Protocol Obs (Period.Report Request) Done :=
  Link.protocol (k := 16) (fun s : Request => s.declaration.roots) id

def plain : Child := Argument.plain relation
def recursive : Child := Argument.recursive relation

variable (child : Child)

def audit :=
  let proof := child.mapInput (Parties.privateInput fun _ (m : Message (12*16)) => m.get)
  proof.mapInput (Parties.privateInput fun s (w : Private) => answer s (w s.declaration.salt))

def system := Period.period start valid (audit child) Store.storage Store.bandwidth report

abbrev Transcript := (system child).order.Seen verifier

def request (t : Transcript child) : Request :=
  let (salt,roots,bits) := (Period.messages t).declaration
  ⟨⟨salt,roots⟩, first bits⟩

/-- A successful verifier check must imply this relation for the statement
    the parent derived. The resource checks remain separate obligations. -/
def proves := ∀ s h, establishes child.verify (hasWitness relation) (some s) h

theorem plain_proves : proves plain := fun s h =>
  Argument.plain_establishes (O := Obs) relation (some s) h

theorem recursive_proves : proves recursive := fun s h =>
  Argument.recursive_establishes (O := Obs) relation (some s) h

theorem checked (sound : proves child) (reg : Registration) (t : Transcript child)
    (ok : (system child).verify (reg,()) t = true) :
    let s := request child t
    let m := Period.messages t
    pinned reg s.declaration = true ∧ valid s = true ∧
    (∀ j, ¬M s.declaration (pair s.start j)) ∧
    (Store.storage (Net := Net)).verify () m.storage = true ∧
    (Store.bandwidth (Net := Net)).verify () m.bandwidth = true ∧
    report.verify s m.network = true := by
  intro s m
  obtain ⟨_,d,read,shape,proof,stored,rate,link⟩ :=
    (Period.checked start valid (audit child) Store.storage Store.bandwidth report reg () t).mp ok
  change (if pinned reg s.declaration then some s else none) = some d at read
  split at read
  · rename_i pin
    have eq := Option.some.inj read
    subst d
    obtain ⟨a,h⟩ := sound s m.audit s rfl proof
    exact ⟨pin,shape,fun j bad => bad (selected h j),stored,rate,link⟩
  · cases read

/-- Use the same initial store for all periods of a setup. Checking the
    registered frames needs no soundness premise about the child proof. -/
theorem registration {W S : Type} (setup : W → S) (data : S → Store.Data)
    (t : W → Transcript child) :
    Security.RegisteredAtSetup (Gate := fun _ => Gate) setup
      (fun w => registeredValues (data (setup w)))
      (fun w => (system child).verify (register (data (setup w)),()) (t w) = true)
      (fun _ => registeredAt) (fun w => recover (request child (t w)).declaration) := by
  refine ⟨fun _ _ same => congrArg (registeredValues ∘ data) same, ?_⟩
  intro w one
  apply values_agree
  let reg := register (data (setup w))
  obtain ⟨_,d,read,_⟩ :=
    (Period.checked start valid (audit child) Store.storage Store.bandwidth report reg () (t w)).mp one
  let s := request child (t w)
  change (if pinned reg s.declaration then some s else none) = some d at read
  split at read
  · assumption
  · cases read

end Verity.Matrix
