import verity.Semantics.Protocol
namespace Verity
open Party
variable {O X Y Z : Inputs}

namespace Schedule

/-- A party followed its sending functions on its own message history.
    Incoming messages are unconstrained. The verifier supplies challenges.
    This is a proposition about execution, with no new protocol state. -/
def sent (p : Party) : (s : Schedule) → s.Sends O p → s.Tape O → s.Seen p → Prop
  | empty, _, _, _ => True
  | send src dst n, f, t, h => ∀ e : p = src, h = (send src dst n).visible p (f e t)
  | challenge n, _, t, h => p = verifier → h = (challenge n).visible p t
  | seq a b, f, t, h => a.sent p f.1 t.1 h.1 ∧ b.sent p (f.2 h.1) t.2 h.2
  | par a b, f, t, h => a.sent p f.1 t.1 h.1 ∧ b.sent p f.2 t.2 h.2

theorem sent_play (s : Schedule) (f : ∀ p, s.Sends O p) (t : s.Tape O) (p : Party) :
    s.sent p (f p) t (s.visible p (s.play f t)) := by
  induction s with
  | empty => trivial
  | send => exact fun e => by cases e; rfl
  | challenge => exact fun _ => rfl
  | seq a b u v =>
    let m := a.play (fun i => (f i).1) t.1
    exact ⟨u (fun i => (f i).1) t.1,v (fun i => (f i).2 (a.visible i m)) t.2⟩
  | par _ _ u v => exact ⟨u (fun i => (f i).1) t.1,v (fun i => (f i).2) t.2⟩

/-- Matching each party’s sends on its own history characterizes a
    reference run up to the payloads that every party can observe. -/
theorem sent_iff (s : Schedule) (f : ∀ p, s.Sends O p) (t : s.Tape O) (m : s.Messages) :
    (∀ p, s.sent p (f p) t (s.visible p m)) ↔
      ∀ p, s.visible p m = s.visible p (s.play f t) := by
  refine ⟨?_,fun same p => (same p).symm ▸ s.sent_play f t p⟩
  induction s with
  | empty => exact fun _ _ => rfl
  | challenge =>
    intro sent p
    have equal : m = t := sent verifier rfl
    rw [equal]
    rfl
  | send src dst n =>
    intro sent p
    have inject {A B : Type} {e : A = B} {x y : A} (h : cast e x = cast e y) : x = y := by
      cases e; exact h
    have h := sent src rfl
    simp [visible] at h
    have equal := inject h
    simp only [play,interpret,visible]
    split <;> simp [equal]
  | par a b u v =>
    intro sent p
    exact Prod.ext (u (fun i => (f i).1) t.1 m.1 (fun i => (sent i).1) p)
      (v (fun i => (f i).2) t.2 m.2 (fun i => (sent i).2) p)
  | seq a b u v =>
    intro sent p
    have first := u (fun i => (f i).1) t.1 m.1 (fun i => (sent i).1)
    refine Prod.ext (first p) (v (fun i => (f i).2 (a.visible i (a.play (fun j => (f j).1) t.1)))
      t.2 m.2 ?_ p)
    intro i
    rw [← first i]
    exact (sent i).2

def issued : (s : Schedule) → s.Seen verifier → List Bool
  | empty, _ | send .., _ => []
  | challenge _, bits => List.ofFn bits
  | seq a b, m | par a b, m => a.issued m.1 ++ b.issued m.2

/-- For arbitrary send functions, the verifier sees exactly the supplied
    challenge bits in structural order, including across parallel branches. -/
theorem issued_assign (s : Schedule) (f : ∀ p, s.Sends O p)
    (observe : ∀ p, O p) (bits : Bits s.challengeBits) :
    s.issued (s.visible verifier (s.play f (s.assign observe bits))) = List.ofFn bits := by
  induction s with
  | empty | send => exact (List.ofFn_zero).symm
  | challenge => rfl
  | par a b ha hb =>
    exact (congr (congrArg List.append
      (ha (fun p => (f p).1) (bits ∘ Fin.castAdd b.challengeBits)))
      (hb (fun p => (f p).2) (bits ∘ Fin.natAdd a.challengeBits))).trans List.ofFn_add.symm
  | seq a b ha hb =>
    let left := bits ∘ Fin.castAdd b.challengeBits
    let m := a.play (fun p => (f p).1) (a.assign observe left)
    exact (congr (congrArg List.append (ha (fun p => (f p).1) left))
      (hb (fun p => (f p).2 (a.visible p m)) (bits ∘ Fin.natAdd a.challengeBits))).trans
      List.ofFn_add.symm
end Schedule

namespace Protocol
variable {U V : Inputs} (a : Protocol O X U) (b : Protocol O Y V)
theorem independent (left : ∀ p, Z p → X p) (right : ∀ p, Z p → Y p)
    (z : ∀ p, Z p) (t : a.order.Tape O) (u : b.order.Tape O) :
    ((a.parallel b).mapInput (fun p x => (left p x,right p x))).play z (t,u) =
    (a.play (fun p => left p (z p)) t,b.play (fun p => right p (z p)) u) := rfl

theorem dependent (a : Protocol O X Y)
    (x : ∀ p, X p) (t : a.order.Tape O) (u : b.order.Tape O) :
    let m := a.play x t
    (a.andThen b).play x (t,u) =
    (m,b.play (fun p => a.result p (x p) (a.order.visible p m)) u) := rfl

theorem both (left : ∀ p, Z p → X p) (right : ∀ p, Z p → Y p)
    (z : Z verifier) (m : a.order.Seen verifier) (n : b.order.Seen verifier) :
    ((a.parallel b).mapInput (fun p x => (left p x,right p x))).verify z (m,n) = true ↔
    a.verify (left verifier z) m = true ∧ b.verify (right verifier z) n = true :=
  Bool.and_eq_true_iff

theorem sequential (a : Protocol O X Y)
    (x : X verifier) (m : a.order.Seen verifier) (n : b.order.Seen verifier) :
    (a.andThen b).verify x (m,n) = true ↔
    a.verify x m = true ∧ b.verify (a.result verifier x m) n = true :=
  Bool.and_eq_true_iff

/-- Exactly what any later verifier can distinguish at a serial boundary.
    This compares decisions on the same later messages. Sending functions
    and the distribution of future observations are separate questions. -/
theorem continuations (a : Protocol O X Y) (b : Protocol O U Y)
    (x : X verifier) (h : a.order.Seen verifier)
    (u : U verifier) (i : b.order.Seen verifier) :
    (∀ q : Protocol O Y Done, ∀ t : q.order.Seen verifier,
      (a.andThen q).verify x (h,t) = (b.andThen q).verify u (i,t)) ↔
    a.verify x h = b.verify u i ∧
      (a.verify x h = true → a.result verifier x h = b.result verifier u i) := by
  constructor
  · intro same
    let stop : Protocol O Y Done := pure fun _ _ => ()
    have eq : a.verify x h = b.verify u i := by
      simpa [andThen,stop,pure] using same stop ()
    refine ⟨eq,fun ok => ?_⟩
    classical
    have test := same (stop.requiring fun y => decide (a.result verifier x h = y)) ()
    simpa [andThen,requiring,stop,pure,← eq,ok] using test
  · rintro ⟨eq,out⟩ q t
    change (a.verify x h && q.verify (a.result verifier x h) t) =
      (b.verify u i && q.verify (b.result verifier u i) t)
    rw [← eq]
    cases ok : a.verify x h with
    | false => rfl
    | true => rw [out ok]

theorem fusion (f : Local U Y) (g : Local Y Z) :
    (a.map f).map g = a.map (fun p x => g p (f p x)) := rfl

/-- Reassociation preserves each party's local result, all messages and
    the decision, including when the next round depends on earlier replies. -/
theorem assoc (d : Protocol O X Y) (e : Protocol O V Z) (x : ∀ p, X p)
    (t : d.order.Tape O) (u : b.order.Tape O) (v : e.order.Tape O)
    (p : Party) (m : d.order.Seen p) (n : b.order.Seen p) (o : e.order.Seen p)
    (h : d.order.Seen verifier) (i : b.order.Seen verifier) (j : e.order.Seen verifier) :
    let l := (d.andThen b).andThen e
    let r := d.andThen (b.andThen e)
    let out := l.play x ((t,u),v)
    (out.1.1,out.1.2,out.2) = r.play x (t,u,v) ∧
      l.result p (x p) ((m,n),o) = r.result p (x p) (m,n,o) ∧
      l.verify (x verifier) ((h,i),j) = r.verify (x verifier) (h,i,j) :=
  ⟨rfl,rfl,Bool.and_assoc ..⟩

/-- Carrying private data for later changes neither the messages nor the decision. -/
theorem carried (x : ∀ p, X p) (later : ∀ p, Y p) (t : a.order.Tape O)
    (m : a.order.Seen verifier) :
    (a.carry Y).play (fun p => (x p,later p)) t = a.play x t ∧
    (a.carry Y).verify (x verifier,later verifier) m = a.verify (x verifier) m :=
  ⟨rfl,rfl⟩

/-- Regrouping parallel branches preserves every sent message as well as
    the verdict on arbitrary verifier inputs. Branch order stays fixed. -/
theorem parallel_assoc {W : Inputs} (c : Protocol O Z W)
    (x : ∀ p, X p) (y : ∀ p, Y p) (z : ∀ p, Z p)
    (t : a.order.Tape O) (u : b.order.Tape O) (v : c.order.Tape O)
    (m : a.order.Seen verifier) (n : b.order.Seen verifier) (o : c.order.Seen verifier) :
    let l := (a.parallel b).parallel c
    let r := a.parallel (b.parallel c)
    let xs := fun p => ((x p,y p),z p)
    let ys := fun p => (x p,y p,z p)
    let out := l.play xs ((t,u),v)
    (out.1.1,out.1.2,out.2) = r.play ys (t,u,v) ∧
      l.verify (xs verifier) ((m,n),o) = r.verify (ys verifier) (m,n,o) :=
  ⟨rfl,Bool.and_assoc ..⟩

end Protocol
end Verity
