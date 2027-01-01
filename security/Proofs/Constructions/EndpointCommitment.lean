module
public import Proofs.Core.Game.StatClose
public import security.Definitions.Protocols.Commitment
public import security.Proofs.Argument

/-! Correlate the openings in extractor reruns. Perfect hiding suffices
for a permutation of finite randomness, without an efficiency claim. -/
@[expose] public section
set_option autoImplicit false
namespace Verity.Commitment
variable {R M : Type} {n : Nat}

/-- A binding experiment reports one slot, one receipt, and two certified
values. Failure to produce a pair loses. No protocol state or prover
witness enters the test. -/
def equivocation {V W : Type} (check : Nat → M → V → W → Bool) :
    Set (Option (Nat × M × (V × W) × (V × W))) :=
  {out | ∃ i m u v, out = some (i,m,u,v) ∧ u.1 ≠ v.1 ∧
    check i m u.1 u.2 = true ∧ check i m v.1 v.2 = true}

/-- A reduction that picks its slot after both runs still submits just
one pair, so there is no union bound over the number of slots. -/
theorem equivocation_map {Ω V W : Type} (check : Nat → M → V → W → Bool)
    (receipt : Nat → M) (P : PMF Ω) (pair : Ω → Option (Nat × (V × W) × (V × W))) :
    (P.map fun r => (pair r).map fun (i,u,v) => (i,receipt i,u,v)).toOuterMeasure
        (equivocation check) =
      P.toOuterMeasure {r | ∃ i u v, pair r = some (i,u,v) ∧ u.1 ≠ v.1 ∧
        check i (receipt i) u.1 u.2 = true ∧ check i (receipt i) v.1 v.2 = true} := by
  rw [PMF.toOuterMeasure_map_apply]
  apply congrArg P.toOuterMeasure
  ext r
  simp only [Set.mem_preimage,equivocation,Set.mem_ofPred_eq]
  cases pair r with
  | none => simp
  | some z =>
    rcases z with ⟨i,u,v⟩
    simp

/-- A perfectly binding slot cannot also have identical receipt laws
for two correctly opened bits. -/
theorem binding_not_perfectly_hiding [Fintype R] [Nonempty R]
    (issue : Bool → R → M) (opens : M → Bool → Prop)
    (correct : ∀ b r, opens (issue b r) b) (binding : Binding opens) :
    (PMF.uniformOfFintype R).map (issue false) ≠ (PMF.uniformOfFintype R).map (issue true) := by
  intro h
  obtain ⟨e,eq⟩ := (uniform_map_eq_iff_perm _ _).mp h
  obtain ⟨r⟩ := ‹Nonempty R›
  exact Bool.false_ne_true (binding _ _ _ (correct false r) (eq r ▸ correct true (e r)))

/-- Independently relabel each slot's randomness using just its own bit.
The same base draw works on every tape, with the receipt vector fixed. -/
theorem relabel [Fintype R] [Nonempty R] (issue : Fin n → Bool → R → M)
    (hide : ∀ i, (PMF.uniformOfFintype R).map (issue i false) =
      (PMF.uniformOfFintype R).map (issue i true)) :
    ∃ shift : Fin n → Bool → Equiv.Perm R, ∀ i b r, issue i b (shift i b r) = issue i false r := by
  choose e eq using fun i => (uniform_map_eq_iff_perm _ _).mp (hide i)
  refine ⟨fun i b => if b then e i else Equiv.refl _,?_⟩
  intro i b r
  cases b with
  | false => rfl
  | true => exact (eq i r).symm

def rerandomize (shift : Fin n → Bool → Equiv.Perm R) (bs : List Bool) : Equiv.Perm (Fin n → R) :=
  Equiv.piCongrRight fun i => shift i (bs[i.val]?.getD false)

/-- Conditional on any given challenge tape, even the full verifier
randomness has its original product law. Reruns need not be independent. -/
theorem rerandomize_uniform [Fintype R] [Nonempty R] (shift : Fin n → Bool → Equiv.Perm R)
    (bs : List Bool) :
    (PMF.uniformOfFintype (Fin n → R)).map (rerandomize shift bs) = PMF.uniformOfFintype _ :=
  uniform_map_bijective _ (rerandomize shift bs).bijective

def openings (write : Fin n → Bool → R → List Bool) (bs : List Bool) (r : Fin n → R)
    (i : Nat) : List Bool :=
  if h : i < n then write ⟨i,h⟩ (bs[i]?.getD false) (r ⟨i,h⟩) else []

def online (write : Fin n → Bool → R → List Bool) (shift : Fin n → Bool → Equiv.Perm R)
    (r : Fin n → R) (seen : List Bool) :=
  openings write seen (rerandomize shift seen r) (seen.length - 1)

theorem openings_online (write : Fin n → Bool → R → List Bool)
    (shift : Fin n → Bool → Equiv.Perm R) (r : Fin n → R)
    (bs : List Bool) (i : Nat) (hi : i < bs.length) :
    openings write bs (rerandomize shift bs r) i = online write shift r (bs.take (i+1)) := by
  simp only [online,List.length_take,min_eq_left (show i+1 ≤ bs.length from hi),Nat.add_sub_cancel,openings]
  split
  · simp [rerandomize,List.getElem?_take]
  · rfl

end Verity.Commitment

namespace Verity.Security
variable {P Q X W C R T : Type}

/-- Lift a fixed-query extractor through a family of coupled runs.
One decoder works for every value of the shared randomness. Only the
seed generator needs to know the coupling. -/
theorem KnowledgeSound.sharedRandomness
    {rel : X → W → Prop} {accepts : X → T → Prop}
    {run : P → C → X → T} {wire : Q → C × R → X → T}
    {within : P → X → (C × List C → Prop) → Prop}
    (shift : C → Equiv.Perm R) (play : Q → R → P)
    (same : ∀ p r c x, wire p (c,shift c r) x = run (play p r) c x)
    (sound : KnowledgeSound rel id run accepts QueriesSeed within) :
    KnowledgeSound rel id wire accepts QueriesSeed (fun p x bad => ∀ r,
      let write := fun c => (c,shift c r)
      within (play p r) x (fun z => bad (Prod.map write (List.map write) z))) := by
  obtain ⟨E,queries,h⟩ := sound
  let answer (x : X) (cs : List C) := (queries x cs).choose
  refine ⟨fun x seed => Extractor.rerunAll seed (answer x (seed.map Prod.fst)),
    fun _ _ => ⟨_,rfl⟩,?_⟩
  intro p x r
  specialize h (play p r) x
  unfold Sound at h
  apply Eq.mp _ h
  congr 1
  funext z
  simp only [Prod.map,id_eq,Extractor.extract_rerunAll,List.map_map,Function.comp_def,same]
  rw [show z.2.map (fun c => c) = z.2 from List.map_id _]
  rw [(queries x z.2).choose_spec,Extractor.extract_rerunAll]

end Verity.Security
