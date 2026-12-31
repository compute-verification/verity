module

public import constructions.Flock.Plain.Session
public import evidence.Proofs.Flock.Plain.Wiring

@[expose] public section

set_option autoImplicit false
namespace Constructions.Flock.Plain
open Verity.Dataflow Layout
open Wiring

variable {Table Salt Cap Links Request Pending : Type}
  [Layout Table] [Layout Salt] [Layout Cap] [Layout Links] [Layout Request] [Layout Pending]
  {Witness Tape Points Challenges Answer : Type}
  [Layout Witness] [Layout Tape] [Layout Points] [Layout Challenges] [Layout Answer]

/-- Each phase can be verified independently with its own two local outputs.
    The opening receives the two resulting batches, even when they differ. -/
theorem repetition_eq {Z L R O Evaluations Claim Batch : Type}
    [Layout Z] [Layout L] [Layout R] [Layout O]
    [Layout Evaluations] [Layout Claim] [Layout Batch]
    (zero : Flow (Table × Z) (Evaluations × Evaluations × Bool))
    (linear : Flow (Table × Evaluations × Evaluations × L) (Claim × Claim × Bool))
    (switch : Flow (Table × Evaluations × Evaluations × Claim × Claim × Links × Links × R)
      (Batch × Batch × Bool))
    (opening : Flow (Table × Salt × Cap × Batch × Batch × O) (Request × Pending × Bool))
    {fz : Table × Z → Evaluations × Evaluations × Bool}
    {fl : Table × Evaluations × Evaluations × L → Claim × Claim × Bool}
    {fr : Table × Evaluations × Evaluations × Claim × Claim × Links × Links × R → Batch × Batch × Bool}
    {fo : Table × Salt × Cap × Batch × Batch × O → Request × Pending × Bool}
    (hz : ∀ x, run zero (encode x) = encode (fz x))
    (hl : ∀ x, run linear (encode x) = encode (fl x))
    (hr : ∀ x, run switch (encode x) = encode (fr x))
    (ho : ∀ x, run opening (encode x) = encode (fo x))
    (t : Table) (s : Salt) (c : Cap) (p v : Links) (z : Z) (l : L) (r : R) (o : O) :
    run (repetition zero linear switch opening) (encode (t,s,c,p,v,z,l,r,o)) =
      let (pe,ve,a) := fz (t,z)
      let (pc,vc,b) := fl (t,pe,ve,l)
      let (pb,vb,d) := fr (t,pe,ve,pc,vc,p,v,r)
      let (q,u,e) := fo (t,s,c,pb,vb,o)
      encode (q,u,a && b && d && e) := by
  simp only [repetition, let_eq, ret_eq, place_eq, name_eq, Function.id_comp]
  simp -index only [Sum.comp_elim, reassoc, Wiring.fst, Wiring.snd, pair, run_compute, hz, hl, hr, ho]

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
