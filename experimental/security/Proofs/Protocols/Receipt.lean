import security.Properties.PoUB
import security.Proofs.Play
import security.Proofs.Straight
import security.Proofs.Conjunction
import security.Proofs.Computation
import security.Proofs.Protocols.Commitment
import security.Proofs.Causality

/-! What an accepted pass of Core's `poub` fixes, and when. -/
set_option autoImplicit false
namespace Verity.Properties
open Rounds (Party Inputs Protocol Round)
variable {I : Inputs} {n : Nat}

namespace PoUB
open Security Commitment
variable {X Y Z : Type} {a : Pass I X Y Z} {g : Protocol I} {slot : Nat → Nat}

/-- The rounds of g that run the pass, in the form Core's lemmas read. -/
private theorem wires (placed : a.Placed g slot) :
    (∃ l, g[slot 1]? = some ⟨a.attester,[slot 0],.ask a.seed,fun bits _ => some bits,l⟩) ∧
    (∃ l, g[slot 2]? = some ⟨a.prover,[slot 1],.ask a.witness,
      fun x xs => xs.head?.bind (a.receipt x),l⟩) ∧
    (∃ l, g[slot 3]? = some ⟨a.attester,[slot 1,slot 2],.ask a.sample,fun y xs => match xs with
      | [s,r] => a.position y s r
      | _ => none,l⟩) ∧
    (∃ l, g[slot 4]? = some ⟨a.prover,[slot 1,slot 3],.ask a.witness,fun x xs => match xs with
      | [s,i] => a.opening x s i
      | _ => none,l⟩) ∧
    (∃ l, g[slot 5]? = some ⟨a.attester,[slot 0,slot 1,slot 2,slot 3,slot 4],.ask a.measurement,
      fun z xs => some [a.check z xs],l⟩) ∧
    (∃ l, g[slot 6]? = some ⟨a.verifier,[slot 5],.none,fun _ => Protocol.andBits,l⟩) :=
  ⟨placed 0 _ rfl,placed 1 _ rfl,placed 2 _ rfl,placed 3 _ rfl,placed 4 _ rfl,placed 5 _ rfl⟩

/-- Core's runtime orders the pass: statement, seed, receipt, position,
    opening, check, verdict. In particular the receipt precedes the
    round at which the attester draws its sample. -/
theorem ordered {p : Party} {t : RunInputs I n} {m : Rounds.History}
    (placed : a.Placed g slot) (ran : Program.play g p t.input t.reply = .ok m) :
    slot 0 < slot 1 ∧ slot 1 < slot 2 ∧ slot 2 < slot 3 ∧ slot 3 < slot 4 ∧
      slot 4 < slot 5 ∧ slot 5 < slot 6 := by
  have valid : g.valid = true := by
    cases v : g.valid with
    | true => rfl
    | false =>
      unfold Program.play Protocol.interact at ran
      rw [v] at ran
      contradiction
  have earlier {i : Nat} {r : Round I} (wire : g[i]? = some r) :
      ∀ d ∈ r.dependencies, d < i := by
    have lt : i < g.length := by
      apply Classical.byContradiction
      intro no
      simp [List.getElem?_eq_none (Nat.le_of_not_gt no)] at wire
    have mem : (r,i) ∈ g.zipIdx := by
      rw [List.mem_zipIdx_iff_getElem?]
      simpa using wire
    have all := List.all_eq_true.mp valid (r,i) mem
    intro d hd
    simpa using List.all_eq_true.mp all d hd
  obtain ⟨⟨_,w1⟩,⟨_,w2⟩,⟨_,w3⟩,⟨_,w4⟩,⟨_,w5⟩,⟨_,w6⟩⟩ := wires placed
  exact ⟨earlier w1 _ (by simp),earlier w2 _ (by simp),earlier w3 _ (by simp),
    earlier w4 _ (by simp),earlier w5 _ (by simp),earlier w6 _ (by simp)⟩

/-- An accepted pass exposes, in the joint history of Core's runtime, the
    statement the parent fixed, the seed and position the attester drew at
    its own rounds, the receipt and opening the prover replied, and a
    measurement under which the executable check passed on exactly those
    five messages. The prover's replies are arbitrary. -/
theorem accepted_pass {t : RunInputs I n} {m : Rounds.History}
    (placed : a.Placed g slot) (attester : a.attester ≠ a.prover)
    (verifier : a.verifier ≠ a.prover) (yes : a.Accepts g slot t m) :
    ∃ x y z, a.Run slot t m x y z := by
  obtain ⟨ran,one⟩ := yes
  obtain ⟨⟨_,w1⟩,⟨_,w2⟩,⟨_,w3⟩,⟨_,w4⟩,⟨_,w5⟩,⟨_,w6⟩⟩ := wires placed
  have passed := conjuncts t ran verifier w6 one (slot 5) (by simp)
  obtain ⟨z,gotZ,xs,args,ok⟩ := supplied t ran attester w5 passed
  simp only [List.mapM_cons,List.mapM_nil,bind,Option.bind_eq_some_iff,pure,
    Option.some.injEq] at args
  obtain ⟨σ,h0,_,⟨s,h1,_,⟨r,h2,_,⟨q,h3,_,⟨o,h4,_,rfl,rfl⟩,rfl⟩,rfl⟩,rfl⟩,rfl⟩ := args
  obtain ⟨s',gotS,_,_,sent⟩ := supplied t ran attester w1 h1
  cases Option.some.inj sent
  obtain ⟨y,gotY,ys,read,pos⟩ := supplied t ran attester w3 h3
  simp only [List.mapM_cons,List.mapM_nil,bind,Option.bind_eq_some_iff,pure,
    Option.some.injEq] at read
  obtain ⟨_,e1,_,⟨_,e2,_,rfl,rfl⟩,rfl⟩ := read
  cases Option.some.inj (e1.symm.trans h1)
  cases Option.some.inj (e2.symm.trans h2)
  refine ⟨⟨⟨σ,s,r,q⟩,o⟩,y,z,?_,gotS,replied ran w2 rfl h2,gotY,pos,
    replied ran w4 rfl h4,gotZ,?_⟩
  · simp [Pass.read,h0,h1,h2,h3,h4]
  · simpa [Opened.args] using ok

/-- What is fixed before the attester's sample. Runs that agree before the
    sample round hold the same store statement, seed and receipt. -/
theorem fixed_before_sample {t u : RunInputs I n} {m w : Rounds.History}
    {x x' : Opened} {y y' : Y} {z z' : Z} (placed : a.Placed g slot)
    (left : Program.play g a.prover t.input t.reply = .ok m)
    (right : Program.play g a.prover u.input u.reply = .ok w)
    (same : Agree (slot 3) t.input u.input t.reply u.reply) (l : a.Run slot t m x y z) (r : a.Run slot u w x' y' z') :
    x.key.store = x'.key.store ∧ x.key.seed = x'.key.seed ∧ x.key.receipt = x'.key.receipt := by
  obtain ⟨o01,o12,o23,_⟩ := ordered placed left
  have early := before left right same
  have field (j : Nat) (lt : slot j < slot 3) {c d : Rounds.Message}
      (hc : m[slot j]?.join = some c) (hd : w[slot j]?.join = some d) : c = d := by
    rw [early _ lt] at hc
    exact Option.some.inj (hc.symm.trans hd)
  have lr := l.read
  have rr := r.read
  simp only [Pass.read,bind,Option.bind_eq_some_iff,pure,Option.some.injEq] at lr rr
  obtain ⟨_,a0,_,a1,_,a2,_,_,_,_,rfl⟩ := lr
  obtain ⟨_,b0,_,b1,_,b2,_,_,_,_,rfl⟩ := rr
  exact ⟨field 0 (by omega) a0 b0,field 1 (by omega) a1 b1,field 2 (by omega) a2 b2⟩

theorem Pass.Run.opened {t : RunInputs I n} {m : Rounds.History} {x : Opened} {y : Y} {z : Z}
    (h : a.Run slot t m x y z) : a.opens x.key x.opening :=
  ⟨z,h.check⟩

/-- The receipt binds the store the openings are checked against. Two
    accepted continuations of one history before the sample that draw the
    same position open the same value, or they are a collision. -/
theorem binds {t u : RunInputs I n} {m w : Rounds.History}
    {x x' : Opened} {y y' : Y} {z z' : Z} (placed : a.Placed g slot)
    (left : Program.play g a.prover t.input t.reply = .ok m)
    (right : Program.play g a.prover u.input u.reply = .ok w)
    (same : Agree (slot 3) t.input u.input t.reply u.reply) (l : a.Run slot t m x y z) (r : a.Run slot u w x' y' z')
    (position : x.key.position = x'.key.position) :
    x.opening = x'.opening ∨
      ∃ c : a.Collision, c.key = x.key ∧ c.left = x.opening ∧ c.right = x'.opening := by
  obtain ⟨store,seed,receipt⟩ := fixed_before_sample placed left right same l r
  have key : x'.key = x.key := by
    obtain ⟨⟨_,_,_,_⟩,_⟩ := x
    obtain ⟨⟨_,_,_,_⟩,_⟩ := x'
    simp_all
  by_cases eq : x.opening = x'.opening
  · exact .inl eq
  · exact .inr ⟨⟨x.key,_,_,eq,l.opened,key ▸ r.opened⟩,rfl,rfl,rfl⟩

/-- On the runs where Core's `Binding` holds for the executable check, one
    table, a function of the statement, seed and receipt alone, gives the
    opening at every position. It exists before the sample is drawn. -/
theorem table (binding : Binding a.opens) :
    ∃ value : Rounds.Message → Rounds.Message → Rounds.Message → Rounds.Message →
        Option Rounds.Message,
      ∀ {t : RunInputs I n} {m : Rounds.History} {x : Opened} {y : Y} {z : Z},
        a.Run slot t m x y z →
          value x.key.store x.key.seed x.key.receipt x.key.position = some x.opening := by
  obtain ⟨read,spec⟩ := binding.assignment
  exact ⟨fun σ s r q => read ⟨σ,s,r,q⟩,fun h => (spec _ _).mpr h.opened⟩

/-- Core's causality statement for the pass, over any family of accepted
    runs. The first `slot 3` messages and the position fix the opening.
    `before` shows which inputs fix those messages. -/
theorem opening_fixed {W : Type} (binding : Binding a.opens) (placed : a.Placed g slot)
    (t : W → RunInputs I n) (m : W → Rounds.History) (x : W → Opened)
    (ran : ∀ w, Program.play g a.prover (t w).input (t w).reply = .ok (m w))
    (accepted : ∀ w, ∃ y z, a.Run slot (t w) (m w) (x w) y z) :
    (fun w => ((fun i : Fin (slot 3) => (m w)[i.val]?),(x w).key.position)) ⟶[∞,0]
      (fun w => (x w).opening) := by
  intro u v eq
  obtain ⟨past,position⟩ := Prod.mk.inj eq
  obtain ⟨_,_,l⟩ := accepted u
  obtain ⟨_,_,r⟩ := accepted v
  obtain ⟨o01,o12,o23,_⟩ := ordered placed (ran u)
  have field (j : Nat) (lt : slot j < slot 3) {c d : Rounds.Message}
      (hc : (m u)[slot j]?.join = some c) (hd : (m v)[slot j]?.join = some d) : c = d := by
    have at' := congrFun past ⟨slot j,lt⟩
    dsimp only at at'
    rw [at'] at hc
    exact Option.some.inj (hc.symm.trans hd)
  have lr := l.read
  have rr := r.read
  simp only [Pass.read,bind,Option.bind_eq_some_iff,pure,Option.some.injEq] at lr rr
  obtain ⟨_,a0,_,a1,_,a2,_,a3,_,a4,ex⟩ := lr
  obtain ⟨_,b0,_,b1,_,b2,_,b3,_,b4,ey⟩ := rr
  have key : (x u).key = (x v).key := by
    rw [← ex,← ey] at position ⊢
    dsimp only at position ⊢
    rw [field 0 (by omega) a0 b0,field 1 (by omega) a1 b1,field 2 (by omega) a2 b2,position]
  exact binding _ _ _ l.opened (key ▸ r.opened)

/-- Charge the exceptional event separately. Over any finite list of
    accepted continuations of one statement, seed and receipt, one table
    of openings is right on every run except those that carry a collision. -/
theorem binds_except {W : Type} (runs : List W) (ok : W → Prop) (x : W → Opened)
    (opened : ∀ w, ok w → a.opens (x w).key (x w).opening)
    (common : ∀ u v, ok u → ok v → (x u).key.position = (x v).key.position →
      (x u).key = (x v).key) :
    ∃ value : Rounds.Message → Option Rounds.Message,
      hits runs (fun w => ok w ∧ value (x w).key.position ≠ some (x w).opening) ≤
      hits runs (fun w => ok w ∧ ∃ c : a.Collision, c.key = (x w).key) := by
  classical
  let value := fun q : Rounds.Message =>
    if h : ∃ w, ok w ∧ (x w).key.position = q then some (x h.choose).opening else none
  refine ⟨value,hits.mono runs ?_⟩
  rintro w ⟨good,wrong⟩
  have some : ∃ v, ok v ∧ (x v).key.position = (x w).key.position := ⟨w,good,rfl⟩
  simp only [value,dite_eq_left some] at wrong
  obtain ⟨other,position⟩ := some.choose_spec
  generalize some.choose = v at wrong other position
  have first := opened v other
  rw [common _ _ other good position] at first
  exact ⟨good,⟨(x w).key,(x v).opening,(x w).opening,
    fun eq => wrong (congrArg Option.some eq),first,opened _ good⟩,rfl⟩

/-- Composition. Another check of the same run that selects the pass's
    store statement by its index verified its claim about that very
    message. Agreement needs the shared index: two checks reading
    different rounds can both pass on different stores. -/
theorem same_statement {t : RunInputs I n} {m : Rounds.History} {x : Opened} {y : Y} {z : Z}
    {S : Type} {select : Rounds.Message → Option S} {check : S → List Rounds.Message → Bool}
    {v : Party} {i : Nat} {ids : List Nat} {label : Bool}
    (ran : Program.play g a.prover t.input t.reply = .ok m) (run : a.Run slot t m x y z)
    (other : v ≠ a.prover)
    (wire : g[i]? = some {Rounds.verdict v (slot 0 :: ids) (Rounds.onStatement select check)
      with output := label})
    (yes : m[i]?.join = some [true]) :
    ∃ s, select x.key.store = some s ∧
      ∃ xs, ids.mapM (fun j => m[j]?.join) = some xs ∧ check s xs = true := by
  obtain ⟨s,chosen,ok⟩ := checked t ran other wire yes
  refine ⟨s,?_,ok⟩
  have read := run.read
  simp only [Pass.read,bind,Option.bind_eq_some_iff,pure,Option.some.injEq] at read
  obtain ⟨_,store,_,_,_,_,_,_,_,_,rfl⟩ := read
  simpa [store] using chosen

end PoUB
end Verity.Properties

namespace Verity.Properties.PoUB
open Rounds (Inputs Protocol)
variable {I : Inputs} {n : Nat} {X Y Z : Type} {a : Pass I X Y Z} {g : Protocol I}
  {slot : Nat → Nat}

/-- The committed values occur in the actual circuit. When one program
    explains the prover's replies through a cut after the receipt, each
    receipt bit is the value of the output gate of C_P that Core's
    `replySource` names. Nothing is said about where that gate ran. -/
theorem receipt_carried {Op : Nat → Type} {eval : ∀ {k}, Op k → Bits k → Bool}
    {P : Program Op n} {t : RunInputs I n} {m : Rounds.History} {cut width : Nat}
    {h : Σ k, Program.History Op k} {x : Opened} {y : Y} {z : Z} {bits : Bits width}
    (placed : a.Placed g slot) (run : a.Run slot t m x y z)
    (ran : Program.play g a.prover t.input t.reply = .ok m)
    (ok : Program.Realizes eval P t.initial t.fresh g a.prover t.input m cut h)
    (early : slot 2 < cut) (receipt : x.key.receipt = List.ofFn bits) :
    Materialized (h.2.circuit.evaluate eval h.2.inputs) bits
      (Program.replySource h.2.circuit
        (((Program.turns g a.prover m).take (slot 2)).flatMap Program.Turn.outgoing).length) := by
  obtain ⟨_,⟨_,wire⟩,_⟩ := wires placed
  have read := run.read
  simp only [Pass.read,bind,Option.bind_eq_some_iff,pure,Option.some.injEq] at read
  obtain ⟨_,_,_,_,_,sent,_,_,_,_,rfl⟩ := read
  exact ok.materialized early (transmitted t ran wire rfl (receipt ▸ sent))

/-- The receipt is fixed by the prover's own past. Two accepted runs of
    one program P whose local events through the receipt round agree sent
    the same receipt, whatever the attester samples afterwards. Equal
    reply tables are not assumed. -/
theorem receipt_fixed {Op : Nat → Type} {eval : ∀ {k}, Op k → Bits k → Bool}
    {P : Program Op n} {t u : RunInputs I n} {m w : Rounds.History} {cut cut' : Nat}
    {h h' : Σ k, Program.History Op k} {x x' : Opened} {y y' : Y} {z z' : Z}
    (placed : a.Placed g slot) (l : a.Run slot t m x y z) (r : a.Run slot u w x' y' z')
    (left : Program.play g a.prover t.input t.reply = .ok m)
    (right : Program.play g a.prover u.input u.reply = .ok w)
    (first : Program.Realizes eval P t.initial t.fresh g a.prover t.input m cut h)
    (second : Program.Realizes eval P t.initial u.fresh g a.prover u.input w cut' h')
    (early : slot 2 < cut) (early' : slot 2 < cut')
    (offset : (((Program.turns g a.prover m).take (slot 2)).flatMap Program.Turn.outgoing).length =
      (((Program.turns g a.prover w).take (slot 2)).flatMap Program.Turn.outgoing).length)
    (width : x.key.receipt.length = x'.key.receipt.length)
    (same : Program.events ((Program.turns g a.prover m).take (slot 2+1)) t.fresh =
      Program.events ((Program.turns g a.prover w).take (slot 2+1)) u.fresh) :
    x.key.receipt = x'.key.receipt := by
  obtain ⟨_,⟨_,wire⟩,_⟩ := wires placed
  have lr := l.read
  have rr := r.read
  simp only [Pass.read,bind,Option.bind_eq_some_iff,pure,Option.some.injEq] at lr rr
  obtain ⟨_,_,_,_,_,sent,_,_,_,_,rfl⟩ := lr
  obtain ⟨_,_,_,_,_,sent',_,_,_,_,rfl⟩ := rr
  exact first.fixed second early early' (transmitted t left wire rfl sent)
    (transmitted u right wire rfl sent') offset width same

/-- Sampling in place of opening every position. Fix the history before
    the sample and list the continuations with their weights. If a wrong
    receipt is accepted only at the listed surviving positions, and each
    position is drawn on at most μ of the runs, at most that many runs
    accept a wrong receipt. -/
theorem sampled {W : Type} (runs : List W) (accepted wrong : W → Prop) (x : W → Opened)
    (survivors : List Rounds.Message) (μ : Nat)
    (few : ∀ w, accepted w → wrong w → (x w).key.position ∈ survivors)
    (uniform : ∀ q ∈ survivors, hits runs (fun w => (x w).key.position = q) ≤ μ) :
    hits runs (fun w => accepted w ∧ wrong w) ≤ survivors.length * μ := by
  have total := hits.union runs survivors (fun q w => (x w).key.position = q) (fun _ => μ) uniform
  rw [List.map_const',List.sum_replicate_nat] at total
  exact Nat.le_trans (hits.mono runs fun w bad => ⟨_,few w bad.1 bad.2,rfl⟩) total

private theorem transport {Op : Nat → Type} {D C : CircuitDescription Op} (e : D = C)
    (t : D.Trace) (holds : (C : CircuitDescription Op) → C.Trace → Prop) (h : holds D t) :
    ∃ t' : C.Trace, (⟨D,t⟩ : Computation Op) = ⟨C,t'⟩ ∧ holds C t' := by
  subst e
  exact ⟨t,rfl,h⟩

/-- One circuit for the whole family. A branch-free prover program whose
    receive and send pattern through the cut is the same on every run
    unrolls to one circuit C, and the receipt of every accepted run sits at
    the same output gates of C. This is materialization in C_P. It does
    not place those gates on a device or in a window. -/
theorem receipts_share_circuit {Op : Nat → Type} {eval : ∀ {k}, Op k → Bits k → Bool}
    {P : Program Op n} {W : Type} {cut width off : Nat} (straight : P.straight)
    (placed : a.Placed g slot) (t : W → RunInputs I n) (m : W → Rounds.History)
    (h : W → Σ k, Program.History Op k) (x : W → Opened) (bits : W → Bits width)
    (run : ∀ w, ∃ y z, a.Run slot (t w) (m w) (x w) y z)
    (ran : ∀ w, Program.play g a.prover (t w).input (t w).reply = .ok (m w))
    (ok : ∀ w, Program.Realizes eval P (t w).initial (t w).fresh g a.prover (t w).input
      (m w) cut (h w))
    (early : slot 2 < cut) (receipt : ∀ w, (x w).key.receipt = List.ofFn (bits w)) (w₀ : W)
    (shape : ∀ w, (Program.events ((Program.turns g a.prover (m w)).take cut) (t w).fresh).map
        Program.Event.shape =
      (Program.events ((Program.turns g a.prover (m w₀)).take cut) (t w₀).fresh).map
        Program.Event.shape)
    (offset : ∀ w, (((Program.turns g a.prover (m w)).take (slot 2)).flatMap
      Program.Turn.outgoing).length = off) :
    ∃ (C : CircuitDescription Op) (τ : W → C.Trace),
      (∀ w, (⟨(h w).2.circuit,(h w).2.circuit.evaluate eval (h w).2.inputs⟩ : Computation Op) =
        ⟨C,τ w⟩) ∧
      ∀ w, Materialized (τ w) (bits w) (Program.replySource C off) := by
  have each (w : W) := transport ((ok w).unrolled straight (ok w₀) (shape w)) _
    (fun C τ => Materialized τ (bits w) (Program.replySource C off)) (by
      obtain ⟨_,_,r⟩ := run w
      have carried := receipt_carried placed r (ran w) (ok w) early (receipt w)
      rwa [offset w] at carried)
  exact ⟨_,fun w => (each w).choose,fun w => (each w).choose_spec.1,
    fun w => (each w).choose_spec.2⟩

end Verity.Properties.PoUB
