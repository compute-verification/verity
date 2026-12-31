module

public import security.Proofs.Examples.SharedWork
public import security.Proofs.Accounting.Compute.Block
public import security.Proofs.Accounting.Hardware

/-! Place the two-period example once. Input 0 is a bit in memory.
Inputs 1 and 3 are fresh salts at the chip. Gates 2 and 4 compute
the two XORs. The two consumers of gate 0 see one distinct value. -/

@[expose] public section
set_option backward.privateInPublic true
set_option backward.privateInPublic.warn false
namespace Verity.Example.SharedWork
open Binary Accounting Security

inductive Device | memory | chip deriving DecidableEq

def location (g : source.Gate) := if g.val = 0 then Device.memory else Device.chip
def time (g : source.Gate) := (g.val + 1) / 2

def placement : Placement source Device where
  device := location
  tick := time
  forward := by intro g h; revert g h; decide

def chip : Device → Prop := (· = .chip)
def server : Device → Prop := fun _ => True

private def gate (i : Fin 5) : source.Gate := i

/-- At the chip, both periods use the same off-chip source. -/
theorem crossing : placement.ingress chip ⟨1,3⟩ (gate 0) ∧ placement.supplied chip ⟨1,3⟩ (gate 1) ∧
    placement.supplied chip ⟨1,3⟩ (gate 3) ∧ placement.reads chip ⟨1,2⟩ (gate 0) ∧
    placement.reads chip ⟨2,3⟩ (gate 0) := by
  unfold Placement.ingress Placement.supplied Placement.reads Placement.block
  dsimp only [chip,placement]
  decide

/-- Selecting the entire server changes the classification of the source. -/
theorem stored : placement.carried server ⟨1,3⟩ (gate 0) ∧ ¬placement.ingress server ⟨1,3⟩ (gate 0) := by
  unfold Placement.carried Placement.ingress Placement.reads Placement.block
  dsimp only [server,placement]
  decide

/-- One bit varies across runs with both salts fixed. The same bit can
    be delivered twice. The link description here counts alternatives. -/
theorem one_bit (a b : Bool) :
    possibilities (fun w : Bits 3 => w 1 = a ∧ w 2 = b)
      (fun w => source.values (placement.block chip ⟨1,3⟩) (actual w)) (2^1) := by
  let empty := fun _ : Bits 3 => (Fin.elim0 : Bits 0)
  let incoming := fun (w : Bits 3) (_ : Fin 1) => w 0
  apply block_bound source (placement.block chip ⟨1,3⟩) eval delivered empty incoming empty (bits _ incoming)
  intro g h u v hu hv same
  have eq : u 0 = v 0 := congrFun (congrArg (fun r => r.2.1) same) 0
  have inputs : u = v := by
    funext i
    match i with
    | ⟨0,_⟩ => exact eq
    | ⟨1,_⟩ => exact hu.1.trans hv.1.symm
    | ⟨2,_⟩ => exact hu.2.trans hv.2.symm
  rw [inputs]

/-- Omitting that shared bit from the record fails coverage. -/
theorem missing : ¬ source.covers (placement.block chip ⟨1,3⟩) actual (fun _ => True) (fun w => (w 1,w 2)) := by
  intro h
  have cross := (placement.boundary_iff chip ⟨1,3⟩ (gate 0)).mpr (.inr (.inl crossing.1))
  have eq := h (gate 0) cross (fun _ => false) (fun i => i == 0) trivial trivial rfl
  rw [values,values] at eq
  contradiction

/-- The first result is fixed before the second salt is available. -/
theorem first_fixed : (fun w : Bits 3 => (w 0,w 1)) ⟶[∞,0] (fun w => actual w (gate 2)) := by
  apply placement.before eval delivered 2 _ _ _ (by decide)
  intro g input early u v same
  simp only [placement,time] at early
  match g with
  | ⟨0,_⟩ => exact (Prod.mk.inj same).1
  | ⟨1,_⟩ => exact (Prod.mk.inj same).2
  | ⟨2,_⟩ => contradiction
  | ⟨3,_⟩ | ⟨4,_⟩ => simp at early

/-- Eight nominated positions share two actual gates on this chip.
    Supplying one bit per period leaves a comparison using only wires. -/
theorem two_credits :
    let credit : List Position := [(false,0),(true,0)]
    (Replay.available source actual value credit) ⟶[eval, (fun _ => True), 0] (fun w => actual w ∘ source.output) := by
  intro credit
  have sep : credit.Pairwise (fun i j => ∃ w, True ∧ value w i ≠ value w j) := by
    simp [credit,List.pairwise_cons]
    exact ⟨fun i => i == 2,by decide⟩
  have inside (g) (h : g ∈ source.computedGates) : placement.block chip ⟨1,3⟩ g := by
    match g with
    | ⟨0,_⟩ | ⟨1,_⟩ | ⟨3,_⟩ => have no := (List.mem_filter.mp h).2; contradiction
    | ⟨2,_⟩ | ⟨4,_⟩ => unfold Placement.block; dsimp only [chip,placement]; decide +revert
  refine (compute source (placement.block chip ⟨1,3⟩) (fun _ h => h.1) eval delivered (fun _ => True) value credit ?_ sep).2
  intro i _
  obtain ⟨g,h,eq⟩ := supplied i trivial
  exact ⟨g,inside g h,eq⟩

end Verity.Example.SharedWork
