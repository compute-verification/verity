module

public import security.Proofs.Training.Task
public import evidence.Examples.Matrix.Memory

@[expose] public section
set_option backward.privateInPublic true
set_option backward.privateInPublic.warn false

/- Vary the eight registered bytes independently of the training data.
   Count the complete experiment, including all refusals. -/
set_option autoImplicit false
namespace Verity.Learning
open Accounting
variable {d : Nat} {K A : Type} {N M : Nat}

abbrev Trial (d : Nat) := Store.Data × Data d

private def unpack (x : Bits 64) : Store.Data := fun i j => x ⟨8*i.val + j.val,by omega⟩

def stores := (vectors 64).map unpack
def trials (d : Nat) := product stores (worlds d)

theorem stores_size : stores.length = 2^64 := by rw [stores,List.length_map,size]

theorem trial_size (d : Nat) : (trials d).length = 2^64 * (2^d * 2^d) := by
  rw [trials,product_size,stores_size,population]

theorem trial_unique (d : Nat) : (trials d).Nodup := by
  apply product_unique _ (unique d)
  apply List.pairwise_map.mpr
  refine (distinct 64).imp fun ne eq => ne ?_
  funext i
  have b := congrFun (congrFun eq ⟨i.val / 8,by omega⟩) ⟨i.val % 8,by omega⟩
  simpa only [unpack,Nat.div_add_mod] using b

/-- Condition a work bound on the independent store, and then sum. -/
theorem across_stores (E : Trial d → Prop)
    (each : ∀ s, hits (worlds d) (fun w => E (s,w)) ≤ N) :
    hits (trials d) E ≤ 2^64 * N := by
  have le (l : List Store.Data) : hits (product l (worlds d)) E ≤ l.length * N := by
    induction l with
    | nil => simp [product,hits]
    | cons s l ih =>
      have pair := Nat.add_le_add (each s) ih
      rw [List.length_cons,Nat.succ_mul,Nat.add_comm]
      simpa only [product,List.flatMap_cons,hits,List.countP_append,List.countP_map,
        Function.comp_def] using pair
  simpa only [trials,stores_size] using le stores

/-- The same observed record must account for the memory answers and the
    trained model. The decoder may even be given the entire store for free.
    A correction accounts for bytes the memory check leaves undetermined. -/
theorem shared {E : Trial d → Prop} {seen : Trial d → K} {extra : Trial d → A}
    (limit : possibilities E seen N) (ambiguity : possibilities E extra M)
    (store : ∀ u v, E u → E v → seen u = seen v → extra u = extra v → u.1 = v.1)
    (model : Store.Data → K → Bits d → Bool)
    (success : ∀ w, E w → learned w.2 (model w.1 (seen w))) :
    hits (trials d) E ≤ (N * M) * 2^d := by
  apply ((limit.pair ambiguity).pair (bits E (fun w => w.2.1))).count _ (trial_unique d)
  intro u v hu hv same
  obtain ⟨records,left⟩ := Prod.mk.inj same
  obtain ⟨record,correction⟩ := Prod.mk.inj records
  have eq := store u v hu hv record correction
  have one := success u hu
  rw [eq,record] at one
  exact Prod.ext eq (recover (left := true) left (identifies one (success v hv)))

/-- No correction if all eight bytes are determined. -/
theorem shared_all {E : Trial d → Prop} {seen : Trial d → K}
    (limit : possibilities E seen N)
    (store : ∀ u v, E u → E v → seen u = seen v → u.1 = v.1)
    (model : Store.Data → K → Bits d → Bool)
    (success : ∀ w, E w → learned w.2 (model w.1 (seen w))) :
    hits (trials d) E ≤ N * 2^d := by
  have trivial : possibilities E (fun _ => ()) 1 := ⟨[()],by decide,fun _ _ => List.mem_cons_self⟩
  simpa only [Nat.mul_one] using shared limit trivial
    (fun u v a b eq _ => store u v a b eq) model success

end Verity.Learning
