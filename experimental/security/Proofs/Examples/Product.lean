import security.Proofs.Accounting.Compute.Source
import security.Proofs.Accounting.Compute.Trace
import security.Proofs.Straight
import security.Proofs.Period
import security.Proofs.Examples.Boolean
import verity.protocols.accounting.compute.PoUW

/-! One salted multiplication under Core's `pouw`, run against two prover
    programs. Both are accepted on all eight runs and both send the formed
    product from one fixed output gate. Only one of them computes it. -/
set_option autoImplicit false
namespace Verity.Example.Product
open Binary Program Properties
open Rounds (Message)

/-- The declared bit. The salt s arrives after the data a and b are fixed. -/
def product (a b s : Bool) : Bool := (a ^^ s) && b

inductive Input : Rounds.Inputs where
  | data : Input "P" (Bool × Bool)
  | coins : Input "V" Message

def form (x : Bool × Bool) (s : Message) : Option Message := do
  return [product x.1 x.2 (← s.head?)]

/-- Transparent reference. The opening reveals both operands. -/
def opening (x : Bool × Bool) (_ _ : Message) : Option Message := some [x.1,x.2]

def check : List Message → Bool
  | [_,[s],[z],_,[a,b]] => z == product a b s
  | _ => false

/-- An empty declaration at index zero, then the salt, the formed
    product, an empty sample, the opening and the verdict. -/
def audit : Rounds.Protocol Input :=
  ⟨"V",[],.none,fun _ _ => some [],false⟩ ::
    Rounds.pouw "P" "V" .data .coins .coins form opening check

abbrev Run := Bool × Bool × Bool

/-- Gates 0 and 1 hold the data. Gates 2 and 3 are the framing constants.
    A helper, when present, sees the data and the salt. -/
def inputs (helper : Bool) (w : Run) : RunInputs Input 4 where
  initial i := if i = 0 then (.privateInput,w.1) else if i = 1 then (.privateInput,w.2.1)
    else (.publicInput,i = 2)
  fresh i := if helper && i == 2 then [.external (product w.1 w.2.1 w.2.2)] else []
  input i := fun {_ _} request => match request with
    | .data => some (w.1,w.2.1)
    | .coins => some (if i = 1 then [w.2.2] else [])
  reply i := if i = 2 then some [product w.1 w.2.1 w.2.2]
    else if i = 4 then some [w.1,w.2.1] else none

private def pair (i j : Nat) {n : Nat} [NeZero n] : Fin 2 → Fin n :=
  fun k => if k = 0 then Fin.ofNat n i else Fin.ofNat n j

private abbrev v : Source := .message "V"

private def send {n : Nat} [NeZero n] (gates : List Nat) (next : Program Op n) : Program Op n :=
  gates.foldr (fun g rest => .send (Fin.ofNat n g) rest) next

private def salt {n : Nat} (next : Program Op (n+1+1+1+1)) : Program Op n :=
  .receive v (.receive v (.receive v (.receive v next)))

/-- Both programs end by opening the operands after the sample. -/
private def finish {n : Nat} : Program Op n :=
  salt (.receive v (.receive v (send [2,2,0,2,1,3] .halt)))

/-- Read the salt at gate 6, form a ⊕ s at gate 8 and multiply at gate 9. -/
def honest : Program Op 4 :=
  salt (.compute .add (pair 0 6) (.compute .mul (pair 8 1) (send [2,2,9,3] finish)))

/-- Take the formed product from the helper at gate 8. Spend the same
    two operations on gates that never reach a message. -/
def helped : Program Op 4 :=
  salt (.receive .external (.compute .mul (pair 0 1) (.compute .add (pair 9 6)
    (send [2,2,8,3] finish))))

private def emitted {n : Nat} [NeZero n] (h : History Op n) (gates : List Nat) : History Op n :=
  gates.foldl (fun h g => h.emit (Fin.ofNat n g)) h

private def salted {n : Nat} (h : History Op n) (s : Bool) : History Op (n+1+1+1+1) :=
  (((h.input v true).input v true).input v s).input v false

private def opened {n : Nat} (h : History Op n) (s : Bool) : History Op (n+1+1+1+1+1+1) :=
  emitted (((salted h s).input v true).input v false) [2,2,0,2,1,3]

/-- The unrolled history of each program on run w. -/
def path (w : Run) : History Op 16 :=
  let start : History Op 4 := .start (inputs false w).initial
  let formed := ((salted start w.2.2).apply .add (pair 0 6) (w.1 ^^ w.2.2)).apply .mul (pair 8 1)
    (product w.1 w.2.1 w.2.2)
  opened (emitted formed [2,2,9,3]) w.2.2

def helpedPath (w : Run) : History Op 17 :=
  let start : History Op 4 := .start (inputs true w).initial
  let got := (salted start w.2.2).input .external (product w.1 w.2.1 w.2.2)
  let spent := (got.apply .mul (pair 0 1) (w.1 && w.2.1)).apply .add (pair 9 6)
    ((w.1 && w.2.1) ^^ w.2.2)
  opened (emitted spent [2,2,8,3]) w.2.2

def history (w : Run) : Rounds.History :=
  #[some [],some [w.2.2],some [product w.1 w.2.1 w.2.2],some [],some [w.1,w.2.1],some [true]]

/-- What P receives and when it sends, in order. The helper's bit
    arrives after the salt and before the first reply. -/
private def stream (s : Bool) (help : List Event) : List Event :=
  .deliver v true :: .deliver v true :: .deliver v s :: .deliver v false :: help.foldr .cons
    [.transmit,.transmit,.transmit,.transmit,.deliver v true,.deliver v true,.deliver v s,
      .deliver v false,.deliver v true,.deliver v false,.transmit,.transmit,.transmit,
      .transmit,.transmit,.transmit]

private theorem realized {n k : Nat} (P : Program Op n) (t : RunInputs Input n)
    (m : Rounds.History) (h : History Op k) (es : List Event) (size : m.size = 6)
    (arrive : events ((turns audit "P" m).take 6) t.fresh = es)
    (ran : execute eval false P (.start t.initial) es = some ⟨k,h⟩)
    (sent : h.sent = ((turns audit "P" m).take 6).flatMap Turn.outgoing)
    (played : Program.play audit "P" t.input t.reply = .ok m) :
    Realizes eval P t.initial t.fresh audit "P" t.input m 6 ⟨k,h⟩ := by
  refine ⟨?_,t.reply,played⟩
  have fits : (6 ≤ audit.length && 6 ≤ m.size) = true := by rw [size]; rfl
  simp only [replay,Option.getD_some,fits,↓reduceIte,Option.isNone_some,arrive,ran,
    Option.filter_some,sent,beq_self_eq_true]

private theorem played (w : Run) :
    Program.play audit "P" (inputs false w).input (inputs false w).reply = .ok (history w) := by
  obtain ⟨a,b,s⟩ := w
  cases a <;> cases b <;> cases s <;> rfl

/-- Both programs realize the same accepted transcript. -/
theorem accepted (w : Run) :
    (observe eval audit "P" "V" 0 honest (inputs false w)).verdict = some true ∧
    (observe eval audit "P" "V" 0 helped (inputs true w)).verdict = some true ∧
    Realizes eval honest (inputs false w).initial (inputs false w).fresh audit "P"
      (inputs false w).input (history w) 6 ⟨16,path w⟩ ∧
    Realizes eval helped (inputs true w).initial (inputs true w).fresh audit "P"
      (inputs true w).input (history w) 6 ⟨17,helpedPath w⟩ := by
  have played := played w
  let frames := [true,true,product w.1 w.2.1 w.2.2,false,true,true,w.1,true,w.2.1,false]
  have sent : (path w).sent = frames ∧ (helpedPath w).sent = frames := by
    obtain ⟨a,b,s⟩ := w
    cases a <;> cases b <;> cases s <;> decide +kernel
  refine ⟨?_,?_,realized honest _ _ _ (stream w.2.2 []) rfl rfl rfl (sent.1.trans rfl) played,
    realized helped _ _ _ (stream w.2.2 [.deliver .external (product w.1 w.2.1 w.2.2)])
      rfl rfl rfl (sent.2.trans rfl) played⟩ <;>
  · obtain ⟨a,b,s⟩ := w
    cases a <;> cases b <;> cases s <;> rfl

/-- The gates and the output positions are the same on every run. -/
def circuit : CircuitDescription Op := (path (false,false,false)).circuit
def helpedCircuit : CircuitDescription Op := (helpedPath (false,false,false)).circuit
def trace (w : Run) : circuit.Trace := (path w).value
def helpedTrace (w : Run) : helpedCircuit.Trace := (helpedPath w).value

local instance : NeZero circuit.size := ⟨by decide⟩
local instance : NeZero helpedCircuit.size := ⟨by decide⟩

def formed (w : Run) : Bits 1 := fun _ => product w.1 w.2.1 w.2.2
def all : Run → Prop := fun _ => True

/-- Neither program branches, and each receives and sends in one
    pattern. The gates and the output positions then cannot move. -/
private theorem aligned (u w : Run) :
    (path u).outputs = (path w).outputs ∧ (helpedPath u).outputs = (helpedPath w).outputs := by
  have outs {k : Nat} {h h' : History Op k} (eq : h.circuit = h'.circuit) : h.outputs = h'.outputs := by
    have list (h : History Op k) : List.ofFn h.circuit.output = h.outputs :=
      show List.ofFn h.outputs.get = h.outputs from List.ofFn_getElem
    have vals := congrArg (fun C : CircuitDescription Op => (List.ofFn C.output).map Fin.val) eq
    simp only [list] at vals
    exact (List.map_inj_right fun _ _ => Fin.ext).mp vals
  exact ⟨outs ((accepted u).2.2.1.unrolled (show honest.straight from trivial) (accepted w).2.2.1 rfl),
    outs ((accepted u).2.2.2.unrolled (show helped.straight from trivial) (accepted w).2.2.2 rfl)⟩

private theorem valid (w : Run) :
    (∀ g, circuit.correctAt eval (trace w) g) ∧
    ∀ g, helpedCircuit.correctAt eval (helpedTrace w) g := by
  have same {x y : Σ k, History Op k} (eq : x = y) (ok : x.2.Valid eval) : y.2.Valid eval := eq ▸ ok
  obtain ⟨⟨q,_,eq⟩,_⟩ := (accepted w).2.2.1.path
  obtain ⟨⟨q',_,eq'⟩,_⟩ := (accepted w).2.2.2.path
  exact ⟨same eq q.valid,same eq' q'.valid⟩

/-- **The verdict locates the formed product.** In both unrollings one
    output gate carries it on every run, by the position of a reply bit. -/
theorem located :
    Matches all trace formed (fun _ => True) (fun _ => True) ∧
    Matches all helpedTrace formed (fun _ => True) (fun _ => True) := by
  have sent (w : Run) := transmitted (inputs false w) (played w) (i := 2) rfl rfl
    (msg := List.ofFn (formed w)) rfl
  have source {k : Nat} {h base : History Op k} (same : h.outputs = base.outputs) :
      replySource h.circuit 0 (width := 1) = replySource base.circuit 0 := by
    have list (h : History Op k) : List.ofFn h.circuit.output = h.outputs :=
      show List.ofFn h.outputs.get = h.outputs from List.ofFn_getElem
    funext i
    unfold replySource
    rw [list h,list base,same]
    rfl
  constructor
  · refine match_inputs (source := replySource circuit 0) (fun _ _ _ => trivial)
      ⟨(false,false,false),trivial⟩ fun w _ => ?_
    have bit : Materialized _ (formed w) (replySource (path w).circuit 0) :=
      (accepted w).2.2.1.materialized (j := 2) (by decide) (sent w)
    rw [(path w).evaluates eval (valid w).1,source (aligned w (false,false,false)).1] at bit
    exact bit
  · refine match_inputs (source := replySource helpedCircuit 0) (fun _ _ _ => trivial)
      ⟨(false,false,false),trivial⟩ fun w _ => ?_
    have bit : Materialized _ (formed w) (replySource (helpedPath w).circuit 0) :=
      (accepted w).2.2.2.materialized (j := 2) (by decide) (sent w)
    rw [(helpedPath w).evaluates eval (valid w).2,source (aligned w (false,false,false)).2] at bit
    exact bit

/-- **Positive.** Hold the data fixed and the product still changes with
    the salt. Hold everything delivered from the salt on fixed and it still
    changes with the data. A computed gate of C_P therefore supplies it. -/
theorem honest_computed :
    Matches all trace formed (fun g => circuit.computed g = true) (fun _ => True) := by
  refine located.1.computed_of_sides (fun g => g.val < 4) ?_ ?_
  · exact fun _ _ => ⟨(true,true,false),(true,true,true),trivial,trivial,
      by simp [formed,product],by decide +kernel⟩
  · exact fun _ _ => ⟨(true,true,false),(true,false,false),trivial,trivial,
      by simp [formed,product],by decide +kernel⟩

/-- **Negative.** Same verdicts, same messages, same number of executed
    operations and the same fixed source. No computed gate carries the
    product, and no two runs separate it from what arrives after the salt. -/
theorem helped_not_computed :
    (helpedPath (false,false,false)).operations = (path (false,false,false)).operations ∧
    ¬Matches all helpedTrace formed (fun g => helpedCircuit.computed g = true) (fun _ => True) ∧
    ∀ a b : Run, (∀ g, helpedCircuit.computed g = false → ¬g.val < 4 →
      helpedTrace a g = helpedTrace b g) → formed a = formed b := by
  refine ⟨rfl,?_,fun a b same => funext fun _ => same (8 : Fin 17) rfl (by decide)⟩
  simp only [Matches,all,formed,forall_const,Prod.forall]
  decide +kernel

/-- **Credit.** Price the whole trace of each unrolling with one circuit
    for all eight runs, from its raw inputs and then with the declared
    bit added. The declared bit saves one gate of the honest program and
    none of the helped one. -/
theorem credit {u : Nat} :
    ((given circuit trace formed []) ⟶[eval, all, u] trace ↔ 2 ≤ u) ∧
    ((given circuit trace formed [0]) ⟶[eval, all, u] trace ↔ 1 ≤ u) ∧
    ((given helpedCircuit helpedTrace formed []) ⟶[eval, all, u] helpedTrace ↔ 2 ≤ u) ∧
    ((given helpedCircuit helpedTrace formed [0]) ⟶[eval, all, u] helpedTrace ↔ 2 ≤ u) := by
  refine ⟨?_,?_,?_,?_⟩
  · apply PoUW.price circuit _ _ _ eval (fun w _ => (valid w).1) _ [8,9] (by decide)
    all_goals (simp only [all,given,forall_const,Prod.forall,Sum.exists,Subtype.exists]; decide +kernel)
  · apply PoUW.price circuit _ _ _ eval (fun w _ => (valid w).1) _ [8] (by decide)
    all_goals (simp only [all,given,forall_const,Prod.forall,Sum.exists,Subtype.exists]; decide +kernel)
  · apply PoUW.price helpedCircuit _ _ _ eval (fun w _ => (valid w).2) _ [9,10] (by decide)
    all_goals (simp only [all,given,forall_const,Prod.forall,Sum.exists,Subtype.exists]; decide +kernel)
  · apply PoUW.price helpedCircuit _ _ _ eval (fun w _ => (valid w).2) _ [9,10] (by decide)
    all_goals (simp only [all,given,forall_const,Prod.forall,Sum.exists,Subtype.exists]; decide +kernel)

end Verity.Example.Product
