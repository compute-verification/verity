import constructions.Flock.Plain.Session
import evidence.Proofs.Flock.Plain.Wiring

set_option autoImplicit false
namespace Constructions.Flock.Plain
open Verity.Dataflow Layout
open Wiring

variable {Table Salt Cap Links Request Pending : Type}
  [Layout Table] [Layout Salt] [Layout Cap] [Layout Links] [Layout Request] [Layout Pending]
  {Witness Tape Points Challenges Answer : Type}
  [Layout Witness] [Layout Tape] [Layout Points] [Layout Challenges] [Layout Answer]

/-- One local law for a repetition suffices for both uses of it. The
    verifier's verdict requires both reductions and both deferred answers. -/
theorem plain_eq (commit : Witness × Tape → Table × Salt × Salt × Cap)
    (link : Points → Links)
    (rep : Flow (Table × Salt × Cap × Links × Links × Challenges) (Request × Pending × Bool))
    (answer : Table × Salt × Request → Answer)
    (verify : Cap × Pending × Answer → Bool)
    (f : Table × Salt × Cap × Links × Links × Challenges → Request × Pending × Bool)
    (ok : ∀ x, run rep (encode x) = encode (f x))
    (w : Witness) (t : Tape) (p : Points) (a b : Challenges) :
    run (plain commit link rep answer verify) (encode (w,t,p,a,b)) =
      let (z,s,u,c) := commit (w,t)
      let l := link p
      let (q,v,g) := f (z,s,c,l,l,a)
      let (r,y,h) := f (z,u,c,l,l,b)
      encode (g && h && verify (c,v,answer (z,s,q)) && verify (c,y,answer (z,u,r))) := by
  simp only [plain, let_eq, ret_eq, place_eq, name_eq, Function.id_comp]
  simp -index only [Sum.comp_elim, reassoc, Wiring.fst, Wiring.snd, pair, run_compute, ok]
end Constructions.Flock.Plain
