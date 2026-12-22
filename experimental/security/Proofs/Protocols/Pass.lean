import security.Properties.PoUB
import security.Proofs.Conjunction
import security.Proofs.Computation
import security.Proofs.Protocols.Commitment
import security.Proofs.Causality

/-! What an accepted pass of Core's `poub` fixes, and when. The runtime
    facts hold for any protocol and any table of prover replies. -/
set_option autoImplicit false
namespace Verity.Properties
open Rounds (Party Inputs Protocol Round)
variable {I : Inputs} {n : Nat}

/-- The message at round i as a function of the earlier messages. -/
def said (p : Party) (t : RunInputs I n) (i : Nat) (r : Round I)
    (read : Nat → Option Rounds.Message) : Option Rounds.Message :=
  (r.dependencies.mapM read).bind fun xs =>
    if r.party == p then t.reply i else r.respond (t.input i) xs

private theorem folded {p : Party} (t : RunInputs I n) (g : Protocol I) (h m : Rounds.History)
    (ran : g.foldlM (Protocol.step (Program.answer p t.input t.reply)) h = .ok m) :
    m.size = h.size + g.length ∧ (∀ j, j < h.size → m[j]? = h[j]?) ∧
    ∀ i r, g[i]? = some r → m[h.size+i]? =
      some (said p t (h.size+i) r fun j => if j < h.size+i then m[j]?.join else none) := by
  induction g generalizing h with
  | nil =>
    change (Except.ok h : Except String _) = Except.ok m at ran
    cases ran
    exact ⟨rfl,fun _ _ => rfl,fun _ _ no => by simp at no⟩
  | cons a g ih =>
    let y := said p t h.size a fun j => h[j]?.join
    have step : Protocol.step (Program.answer p t.input t.reply) h a = .ok (h.push y) := by
      unfold Protocol.step Round.dispatch y said
      cases a.dependencies.mapM (fun j => h[j]?.join) <;> rfl
    rw [List.foldlM_cons,step] at ran
    obtain ⟨size,old,rest⟩ := ih (h.push y) ran
    have kept (j : Nat) (lt : j < h.size) : m[j]? = h[j]? := by
      rw [old j (by simp; omega),Array.getElem?_push_lt lt,Array.getElem?_eq_getElem lt]
    refine ⟨by simp at size; simp; omega,kept,?_⟩
    intro i r wire
    cases i with
    | zero =>
      simp only [List.getElem?_cons_zero,Option.some.injEq] at wire
      subst wire
      rw [Nat.add_zero,old h.size (by simp),Array.getElem?_push_size]
      apply congrArg some
      unfold y
      apply congrArg
      funext j
      split
      · rename_i lt; rw [kept j lt]
      · rename_i ge; simp [Array.getElem?_eq_none (Nat.le_of_not_gt ge)]
    | succ i =>
      simp only [List.getElem?_cons_succ] at wire
      have eq := rest i r wire
      simp only [Array.size_push] at eq
      rwa [show h.size + 1 + i = h.size + (i+1) by omega] at eq

/-- The whole joint history, round by round. A round reads only earlier
    messages, whatever its declared dependencies. -/
theorem history {p : Party} (t : RunInputs I n) {g : Protocol I} {m : Rounds.History}
    (ran : Program.play g p t.input t.reply = .ok m) :
    m.size = g.length ∧ ∀ i r, g[i]? = some r →
      m[i]? = some (said p t i r fun j => if j < i then m[j]?.join else none) := by
  unfold Program.play Protocol.interact at ran
  split at ran <;> try contradiction
  obtain ⟨size,_,rounds⟩ := folded t g #[] m ran
  exact ⟨by simpa using size,fun i r wire => by simpa using rounds i r wire⟩

/-- A reached prover round holds exactly the reply the table gave it. -/
theorem replied {p : Party} (t : RunInputs I n) {g : Protocol I} {m : Rounds.History}
    {i : Nat} {r : Round I} {msg : Rounds.Message}
    (ran : Program.play g p t.input t.reply = .ok m) (wire : g[i]? = some r)
    (own : r.party = p) (sent : m[i]?.join = some msg) : t.reply i = some msg := by
  have eq := (history t ran).2 i r wire
  rw [eq] at sent
  change said p t i r _ = some msg at sent
  unfold said at sent
  cases args : r.dependencies.mapM (fun j => if j < i then m[j]?.join else none) with
  | none => simp [args] at sent
  | some xs => simpa [args,own] using sent

open PoUB in
/-- Causality in Core's runtime. Runs that agree on every reply and every
    answer before round k have the same first k messages. Later replies,
    samples and clocks may differ arbitrarily. -/
theorem before {p : Party} {t u : RunInputs I n} {g : Protocol I} {m w : Rounds.History}
    {k : Nat} (left : Program.play g p t.input t.reply = .ok m)
    (right : Program.play g p u.input u.reply = .ok w) (same : Agree k t u) :
    ∀ i, i < k → m[i]? = w[i]? := by
  obtain ⟨sizeL,roundsL⟩ := history t left
  obtain ⟨sizeR,roundsR⟩ := history u right
  intro i
  induction i using Nat.strongRecOn with
  | _ i ih =>
    intro lt
    cases wire : g[i]? with
    | none =>
      have out : g.length ≤ i := by simpa using wire
      rw [Array.getElem?_eq_none (by omega),Array.getElem?_eq_none (by omega)]
    | some r =>
      rw [roundsL i r wire,roundsR i r wire]
      apply congrArg some
      have reads : (fun j => if j < i then m[j]?.join else none) =
          fun j => if j < i then w[j]?.join else none := by
        funext j
        split
        · rename_i early; rw [ih j early (Nat.lt_trans early lt)]
        · rfl
      obtain ⟨reply,input⟩ := same i lt
      unfold said
      rw [reads,reply]
      apply congrArg
      funext xs
      split
      · rfl
      · obtain ⟨_,_,request,_,_⟩ := r
        cases request <;> simp only [Round.respond,input]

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
  refine ⟨⟨⟨σ,s,r,q⟩,o⟩,y,z,?_,gotS,replied t ran w2 rfl h2,gotY,pos,
    replied t ran w4 rfl h4,gotZ,?_⟩
  · simp [Pass.read,h0,h1,h2,h3,h4]
  · simpa [Opened.args] using ok

/-- What is fixed before the attester's sample. Runs that agree before the
    sample round hold the same store statement, seed and receipt. -/
theorem fixed_before_sample {t u : RunInputs I n} {m w : Rounds.History}
    {x x' : Opened} {y y' : Y} {z z' : Z} (placed : a.Placed g slot)
    (left : Program.play g a.prover t.input t.reply = .ok m)
    (right : Program.play g a.prover u.input u.reply = .ok w)
    (same : Agree (slot 3) t u) (l : a.Run slot t m x y z) (r : a.Run slot u w x' y' z') :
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
    (same : Agree (slot 3) t u) (l : a.Run slot t m x y z) (r : a.Run slot u w x' y' z')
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

namespace Verity.Program
open Rounds (Party Inputs Protocol Round)
variable {I : Inputs}

private theorem body_bit (xs : Rounds.Message) (k : Nat) :
    (xs.flatMap fun b => [true,b])[2*k+1]? = xs[k]? := by
  induction xs generalizing k with
  | nil => simp
  | cons x xs ih =>
    cases k with
    | zero => simp
    | succ k =>
      rw [show 2*(k+1)+1 = (2*k+1)+2 by omega]
      simpa using ih k

private theorem body_length (xs : Rounds.Message) :
    (xs.flatMap fun b => [true,b]).length = 2*xs.length := by
  induction xs with
  | nil => rfl
  | cons x xs ih => rw [List.flatMap_cons,List.length_append,ih]; simp; omega

private theorem frame_bit (xs : Rounds.Message) (k : Nat) (lt : k < xs.length) :
    (frame (some xs))[2*k+2]? = some xs[k] := by
  have len := body_length xs
  change (true :: ((xs.flatMap fun b => [true,b]) ++ [false]))[2*k+1+1]? = _
  rw [List.getElem?_cons_succ,List.getElem?_append_left (by omega),body_bit,
    List.getElem?_eq_getElem lt]

private theorem flat_at {A B : Type} (f : A → List B) (ts : List A) (i j : Nat) (t : A) (b : B)
    (here : ts[i]? = some t) (there : (f t)[j]? = some b) :
    ∃ k : Nat, (ts.flatMap f)[k]? = some b := by
  induction ts generalizing i with
  | nil => simp at here
  | cons s ts ih =>
    cases i with
    | zero =>
      simp only [List.getElem?_cons_zero,Option.some.injEq] at here
      subst here
      have lt : j < (f s).length := by
        apply Classical.byContradiction
        intro no
        simp [List.getElem?_eq_none (Nat.le_of_not_gt no)] at there
      exact ⟨j,by rw [List.flatMap_cons,List.getElem?_append_left lt]; exact there⟩
    | succ i =>
      obtain ⟨k,eq⟩ := ih i (by simpa using here)
      exact ⟨(f s).length + k,by rw [List.flatMap_cons,List.getElem?_append_right (by omega)]; simpa using eq⟩

private theorem each {A B : Type} {f : A → Option B} {l : List A} {ys : List B}
    (h : l.mapM f = some ys) : ∀ d ∈ l, ∃ y, f d = some y := by
  induction l generalizing ys with
  | nil => simp
  | cons a l ih =>
    rw [List.mapM_cons] at h
    cases first : f a <;> cases rest : l.mapM f <;> simp [first,rest] at h
    intro d mem
    rcases List.mem_cons.mp mem with rfl | later
    · exact ⟨_,first⟩
    · exact ih rest d later

private theorem every {A B : Type} {f : A → Option B} {l : List A}
    (h : ∀ d ∈ l, ∃ y, f d = some y) : ∃ ys, l.mapM f = some ys := by
  induction l with
  | nil => exact ⟨[],rfl⟩
  | cons a l ih =>
    obtain ⟨y,first⟩ := h a List.mem_cons_self
    obtain ⟨ys,rest⟩ := ih fun d mem => h d (List.mem_cons_of_mem _ mem)
    exact ⟨y :: ys,by simp [List.mapM_cons,first,rest]⟩

/-- A reached prover round sends the frame of its message. -/
theorem turn_at {n : Nat} {p : Party} (t : Properties.RunInputs I n) {g : Protocol I}
    {m : Rounds.History} {i : Nat} {r : Round I} {msg : Rounds.Message}
    (ran : play g p t.input t.reply = .ok m) (wire : g[i]? = some r) (own : r.party = p)
    (sent : m[i]?.join = some msg) :
    ∃ turn, (turns g p m)[i]? = some turn ∧ turn.outgoing = frame (some msg) := by
  obtain ⟨size,rounds⟩ := Properties.history t ran
  have lt : i < g.length := by
    apply Classical.byContradiction
    intro no
    simp [List.getElem?_eq_none (Nat.le_of_not_gt no)] at wire
  have eq := rounds i r wire
  rw [eq] at sent
  change Properties.said p t i r _ = some msg at sent
  unfold Properties.said at sent
  cases args : r.dependencies.mapM (fun j => if j < i then m[j]?.join else none) with
  | none => simp [args] at sent
  | some xs =>
    have deps := each args
    obtain ⟨inputs,read⟩ := every (l := r.dependencies) (f := fun j => do
      let sender ← g[j]?.map Round.party
      let xs ← (m.toList.take i)[j]?.join
      if sender == p then return []
      return (frame (some xs)).map (Event.deliver (.message sender))) (by
        intro d mem
        obtain ⟨y,ok⟩ := deps d mem
        split at ok
        · rename_i early
          have inside : d < g.length := Nat.lt_trans early lt
          have got : (m.toList.take i)[d]?.join = some y := by
            rw [List.getElem?_take_of_lt early]
            simpa using ok
          simp only [List.getElem?_eq_getElem inside,Option.map_some,got,bind,Option.bind_some]
          split <;> exact ⟨_,rfl⟩
        · contradiction)
    have again : m[i]?.join = some msg := by rw [eq]; simpa [Properties.said,args,own] using sent
    simp only [turns,List.getElem?_map,List.getElem?_range lt,Option.map_some,wire,own,
      Id.run,beq_self_eq_true]
    rw [read]
    simp [again]
    rfl

/-- The committed values occur in the actual circuit. When one program
    explains the prover's replies through a cut after round i, every bit
    of the message at round i is the value of an output gate of the
    unrolled circuit C_P. Nothing is said about where that gate ran. -/
theorem carried {n : Nat} {Op : Nat → Type} {eval : ∀ {k}, Op k → Bits k → Bool}
    {P : Program Op n} {p : Party} (t : Properties.RunInputs I n) {g : Protocol I}
    {m : Rounds.History} {cut i : Nat} {h : Σ k, History Op k} {r : Round I}
    {msg : Rounds.Message}
    (ok : Realizes eval P t.initial t.fresh g p t.input m cut h)
    (ran : play g p t.input t.reply = .ok m) (wire : g[i]? = some r) (own : r.party = p)
    (sent : m[i]?.join = some msg) (early : i < cut) (k : Nat) (lt : k < msg.length) :
    ∃ out, h.2.circuit.evaluate eval h.2.inputs (h.2.circuit.output out) = msg[k] := by
  obtain ⟨turn,here,frames⟩ := turn_at t ran wire own sent
  obtain ⟨at',eq⟩ := flat_at Turn.outgoing ((turns g p m).take cut) i (2*k+2) turn msg[k]
    (by rw [List.getElem?_take_of_lt early]; exact here)
    (by rw [frames]; exact frame_bit msg k lt)
  rw [← ok.outputs,List.getElem?_ofFn] at eq
  split at eq
  · rename_i inside
    exact ⟨⟨at',inside⟩,Option.some.inj eq⟩
  · contradiction

end Verity.Program

namespace Verity.Properties.PoUB
open Rounds (Inputs Protocol)
variable {I : Inputs} {n : Nat} {X Y Z : Type} {a : Pass I X Y Z} {g : Protocol I}
  {slot : Nat → Nat}

/-- The receipt of an accepted pass is carried by output gates of the
    prover's actual circuit, replayed through any cut after its round. -/
theorem receipt_carried {Op : Nat → Type} {eval : ∀ {k}, Op k → Bits k → Bool}
    {P : Program Op n} {t : RunInputs I n} {m : Rounds.History} {cut : Nat}
    {h : Σ k, Program.History Op k} {x : Opened} {y : Y} {z : Z}
    (placed : a.Placed g slot) (run : a.Run slot t m x y z)
    (ran : Program.play g a.prover t.input t.reply = .ok m)
    (ok : Program.Realizes eval P t.initial t.fresh g a.prover t.input m cut h)
    (early : slot 2 < cut) (k : Nat) (lt : k < x.key.receipt.length) :
    ∃ out, h.2.circuit.evaluate eval h.2.inputs (h.2.circuit.output out) = x.key.receipt[k] := by
  obtain ⟨_,⟨_,wire⟩,_⟩ := wires placed
  have read := run.read
  simp only [Pass.read,bind,Option.bind_eq_some_iff,pure,Option.some.injEq] at read
  obtain ⟨_,_,_,_,_,sent,_,_,_,_,rfl⟩ := read
  exact Program.carried t ok ran wire rfl sent early k lt

end Verity.Properties.PoUB
