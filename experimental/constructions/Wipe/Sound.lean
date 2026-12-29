import constructions.Wipe.Honest
import constructions.Common.Break
import security.Proofs.Dataflow
import security.Definitions.Causality

/-! What acceptance establishes for any prover, on Core's execution.

    ONE execution: the run of the graph is its turns one after another, each delivered the wires it
    reads; an accepted run's record is the attester's own, complete, or the finder `forgery`
    returns the forgery this run holds. -/
set_option autoImplicit false
namespace Constructions.Wipe
open Verity Rounds Rounds.Execution Verity.Security
open Constructions.Common (Forgery Finder)

variable {I : Inputs}

/-- The replies a log records, in order. -/
def said (h : Log) : List (Option Message) := h.filterMap fun
  | .turn _ _ _ y => some y
  | .choice .. => none

/-- The message on a wire, among the graph's input and the replies so far. -/
def pick (ms : List (Option Message)) : Wire → Option Message
  | .at i => (ms[i % ms.length]?).join
  | .back d => (ms[ms.length - 1 - d % ms.length]?).join

/-- What a turn is delivered after the log h: the messages on its wires, if every one is there. -/
def args (x : Option Message) (h : Log) (t : Turn I) : Option (List Message) :=
  (t.reads.map (pick (x :: said h))).mapM id

variable (σ : Strategy) (p : Party) (input : Nat → Provider I Id) (x : Option Message)

/-- The reply of a turn after the log h, and the log with it. -/
def reply (h : Log) (t : Turn I) : Option Message := ((σ.record p input t.action (args x h t)).run h).1
def step (h : Log) (t : Turn I) : Log := ((σ.record p input t.action (args x h t)).run h).2

theorem said_step (h : Log) (t : Turn I) : said (step σ p input x h t) = said h ++ [reply σ p input x h t] := by
  simp [step,reply,Strategy.record,StateT.run,said,List.filterMap_append]

theorem length_step (h : Log) (t : Turn I) : (step σ p input x h t).length = h.length + 1 := by
  simp [step,Strategy.record,StateT.run]

/-- A turn of another party than the prover's follows the graph. -/
theorem reply_other (h : Log) (t : Turn I) (ne : (t.action.party == p) = false) :
    reply σ p input x h t = (args x h t).bind fun xs => t.action.respond (m := Id) (input (nextTurn h t.action.party)) xs := by
  simp [reply,Strategy.record,StateT.run,ne]

/-- A turn of the prover's party is the prover's reply to everything delivered to it. -/
theorem reply_self (h : Log) (t : Turn I) (eq : (t.action.party == p) = true) :
    reply σ p input x h t = (args x h t).bind fun xs => σ (delivered p h ++ [xs]) := by
  simp [reply,Strategy.record,StateT.run,eq]

private def snoc {k : Nat} (xs : Fin (k+1) → Option Message) (y : Option Message) : Fin (k+2) → Option Message :=
  fun j => if h : j.val < k+1 then xs ⟨j.val,h⟩ else y

private theorem ofFn_snoc {k : Nat} (xs : Fin (k+1) → Option Message) (y : Option Message) :
    List.ofFn (snoc xs y) = List.ofFn xs ++ [y] := by
  rw [List.ofFn_succ_last]
  congr 1
  · congr 1; funext i; simp [snoc]
  · simp [snoc]

private theorem picks {k : Nat} (xs : Fin (k+1) → Option Message) (w : Wire) :
    xs (w.fin k) = pick (List.ofFn xs) w := by
  cases w with
  | «at» i =>
    simp only [pick,Wire.fin,List.length_ofFn,List.getElem?_ofFn]
    rw [dite_eq_left_of_eq_true (eq_true (Nat.mod_lt _ (Nat.succ_pos k)))]
    rfl
  | back d =>
    simp only [pick,Wire.fin,List.length_ofFn,List.getElem?_ofFn]
    have lt : k + 1 - 1 - d % (k+1) < k + 1 := by omega
    rw [dite_eq_left_of_eq_true (eq_true lt)]
    simp only [Option.join_some]
    congr 1
    apply Fin.ext
    simp [Fin.rev,Fin.ofNat]

private theorem play_flow (ts : List (Turn I)) : ∀ (k : Nat) (h : Log) (xs : Fin (k+1) → Option Message),
    k = h.length → List.ofFn xs = x :: said h →
    ((σ.play p input (flow k ts) xs).run h).1 () = (x :: said (ts.foldl (step σ p input x) h)).getLast?.join := by
  induction ts with
  | nil =>
    intro k h xs hk inv
    subst hk
    simp only [List.foldl_nil]
    rw [← inv,List.getLast?_eq_getElem?,List.length_ofFn,List.getElem?_ofFn]
    simp [Strategy.play,interactFlow,flow,Dataflow.foldM,StateT.run,Fin.last]
    rfl
  | cons t ts ih =>
    intro k h xs hk inv
    subst hk
    have delivered : (List.ofFn (xs ∘ (Vector.ofFn fun i : Fin t.reads.length => (t.reads[i]).fin h.length).get)).mapM id =
        args x h t := by
      unfold args
      rw [← inv]
      congr 1
      apply List.ext_getElem (by simp)
      intro i h1 h2
      simp [picks,Vector.get]
      rfl
    have run : ((σ.play p input (flow h.length (t :: ts)) xs).run h) =
        ((σ.play p input (flow (h.length + 1) ts) (snoc xs (reply σ p input x h t))).run (step σ p input x h t)) := by
      simp only [Strategy.play,interactFlow,flow,Dataflow.step,Dataflow.foldM,Dataflow.foldM_rewire]
      have env : ∀ y : Option Message, ((Sum.elim xs fun _ => y) ∘ fun j : Fin (h.length + 1 + 1) =>
          if c : j.val < h.length + 1 then Sum.inl ⟨j.val,c⟩ else Sum.inr ()) = snoc xs y := by
        intro y; funext j
        simp only [snoc,Function.comp]
        split <;> rfl
      simp only [delivered,StateT.run_bind,env]
      rfl
    rw [run,ih (h.length + 1) _ _ (length_step σ p input x h t).symm (by rw [ofFn_snoc,inv,said_step]; rfl)]
    rfl

/-- **The run of the graph is its turns one after another**, each delivered the messages on its wires;
    the result is the last reply. ONE execution, any prover, any private inputs. -/
theorem play_turns (ts : List (Turn I)) (s : Message) :
    ((σ.play p input (flow 0 ts) (fun _ => some s)).run []).1 () =
      (some s :: said (ts.foldl (step σ p input (some s)) [])).getLast?.join :=
  play_flow σ p input (some s) ts 0 [] _ rfl (by simp [said])

theorem mapM_some {α : Type} : ∀ (l : List (Option α)) (xs : List α), l.mapM id = some xs → l = xs.map some
  | [], xs, h => by cases xs <;> simp_all
  | none :: l, xs, h => by simp at h
  | some a :: l, xs, h => by
    cases e : l.mapM id with
    | none => simp [e] at h
    | some ys =>
      simp [e] at h
      subst h
      simp [mapM_some l ys e]

theorem pick_back (ms : List (Option Message)) (d : Nat) (lt : d < ms.length) :
    pick ms (.back d) = (ms.reverse[d]?).join := by
  rw [pick,Nat.mod_eq_of_lt lt,List.getElem?_reverse lt]

/-! The wipe. -/

variable (S : Scheme) (P : Params) (d : Attesters) (session : Message)

/-- The log of a run after the turns before the record. -/
def before : Log := (opening S P).foldl (step σ PROVER d.inputs (some session)) []

/-- What the attester's record turn is delivered: its secret, its coins, the start mark when the
    wipe is counted, and the prover's k answers. -/
def recordReads : Option (List Message) := args (some session) (before σ S P d session) (recordTurn S P)

/-- **The attester attests**: on what its record turn read and its clock, no read was late and every
    read was answered with its label. -/
def Attested (clock : Nat × List (Nat × Nat)) : List Message → Prop
  | secret :: coins :: rest =>
    lateRead P clock.2 = none ∧ answered S P secret coins (if P.counted then rest.tail else rest) = true
  | _ => False

/-- What the verifier's check is delivered: the session id, the commitment, the record and signature
    the prover relayed, the openings, and the count when there is one. -/
def verdictReads : Option (List Message) :=
  args (some session) ((closing S P).foldl (step σ PROVER d.inputs (some session))
    (step σ PROVER d.inputs (some session) (before σ S P d session) (recordTurn S P))) (verdictTurn S P)

/-- The record the attester signs in this run: none if it aborts. -/
def signedRecord : Option Message := (recordReads σ S P d session).bind (recorded S P (d.fillEnd, d.times))

/-- **A forgery in a run**: a signature of the session that verifies under a key, on a message other than
    the record the attester signed in that run. -/
abbrev RecordForgery : Type :=
  Forgery (fun pk m s => S.verify pk session m s = true) fun _ m => signedRecord σ S P d session = some m

/-- **The finder of the forgery**: the record and signature the prover relayed to the verifier in this run,
    under the first trusted key they verify under, when the attester signed another record; or none. -/
def forgery : Option (RecordForgery σ S P d session) :=
  match verdictReads σ S P d session with
  | some (_ :: _ :: relayed :: signature :: _) => P.trusted.findSome? fun pk =>
      if h : S.verify pk session relayed signature = true ∧ signedRecord σ S P d session ≠ some relayed then
        some ⟨pk, relayed, signature, h.1, h.2⟩ else none
  | _ => none

/-- A relayed record the attester did not sign, which verifies under a trusted key, makes the finder return. -/
theorem forgery_isSome {s c relayed signature pk : Message} {rest : List Message}
    (reads : verdictReads σ S P d session = some (s :: c :: relayed :: signature :: rest)) (mem : pk ∈ P.trusted)
    (verifies : S.verify pk session relayed signature = true) (other : signedRecord σ S P d session ≠ some relayed) :
    (forgery σ S P d session).isSome = true := by
  simp only [forgery,reads]
  exact List.findSome?_isSome_iff.mpr ⟨pk,mem,by simp [verifies,other]⟩

/-- What the finder returns is this run's: the record and signature relayed to the verifier, and a trusted key. -/
theorem forgery_mem {b : RecordForgery σ S P d session} (found : forgery σ S P d session = some b) :
    b.key ∈ P.trusted ∧ ∃ s c rest, verdictReads σ S P d session = some (s :: c :: b.message :: b.signature :: rest) := by
  unfold forgery at found
  split at found
  · rename_i s c relayed signature rest reads
    obtain ⟨pk,mem,at_⟩ := List.exists_of_findSome?_eq_some found
    split at at_
    · cases at_
      exact ⟨mem,s,c,rest,reads⟩
    · cases at_
  · cases found

theorem last_reply (ts : List (Turn I)) (t : Turn I) (h : Log) :
    (x :: said ((ts ++ [t]).foldl (step σ p input x) h)).getLast?.join = reply σ p input x (ts.foldl (step σ p input x) h) t := by
  rw [List.foldl_append,List.foldl_cons,List.foldl_nil,said_step,← List.cons_append,List.getLast?_concat]
  rfl

/-- The verdict is the verifier's check of what it is delivered. -/
theorem verdict_checked : verdict S P σ PROVER d session =
    (verdictReads σ S P d session).bind fun xs => some [accepts S P xs] := by
  unfold verdict graph
  rw [play_turns,turns,show opening S P ++ recordTurn S P :: closing S P ++ [verdictTurn S P] =
      (opening S P ++ recordTurn S P :: closing S P) ++ [verdictTurn S P] by simp,last_reply,
    reply_other _ _ _ _ _ _ (by rfl),List.foldl_append,List.foldl_cons]
  rfl

theorem accepted (ok : verdict S P σ PROVER d session = some [true]) :
    ∃ xs, verdictReads σ S P d session = some xs ∧ accepts S P xs = true := by
  rw [verdict_checked] at ok
  obtain ⟨xs,reads,ok⟩ := Option.bind_eq_some_iff.mp ok
  exact ⟨xs,reads,by simpa using ok⟩

theorem pick_suffix (a : Option Message) (pre suf : List (Option Message)) (d : Nat) (lt : d < suf.length) :
    pick (a :: (pre ++ suf)) (.back d) = (suf.reverse[d]?).join := by
  rw [pick_back _ _ (by simp; omega),List.reverse_cons,List.reverse_append,List.append_assoc,
    List.getElem?_append_left (by simpa using lt)]

/-- A complete record the attester made: no read was late and every read was answered with its label. -/
theorem recorded_complete {clock : Nat × List (Nat × Nat)} {xs : List Message} {record : Message} {r : Record}
    (made : recorded S P clock xs = some record) (read : Record.read record = some r) (complete : r.late = false) :
    Attested S P clock xs := by
  have head : ∀ q : Record, Record.read q.message = some r → q.late = false := by
    intro q h
    simp only [Record.message,Record.read,Option.some.injEq] at h
    rw [← h] at complete
    exact complete
  have core : ∀ secret coins mark answers, attesterRecord S P secret coins mark answers clock = some record →
      lateRead P clock.2 = none ∧ answered S P secret coins answers = true := by
    intro secret coins mark answers h
    unfold attesterRecord at h
    split at h
    · injection h with h
      subst h
      exact absurd (head _ read) (by simp)
    · split at h
      · exact ⟨by assumption,by assumption⟩
      · cases h
  match xs, made with
  | secret :: coins :: rest, made =>
    unfold recorded at made
    unfold Attested
    cases c : P.counted
    · simp only [c,Bool.false_eq_true,↓reduceIte] at made ⊢
      exact core _ _ _ _ made
    · simp only [c,↓reduceIte] at made ⊢
      exact core _ _ _ _ made
  | [], made => cases made
  | [_], made => cases made

theorem singleton_some {α : Type} {a : Option α} : ∀ {zs : List α}, [a] = zs.map some → ∃ z, a = some z
  | [z], h => ⟨z,by simpa using h⟩
  | [], h => by simp at h
  | _ :: _ :: _, h => by simp at h

/-- **An accepted wipe is the attester's, or a forgery.** ONE execution, any prover, any inputs of the
    devices. No read was late and every read was answered with its label, or the finder
    `forgery` returns the record and signature the prover relayed in this run, which the attester did not sign. -/
theorem attested (ok : verdict S P σ PROVER d session = some [true]) :
    ∃ xs, recordReads σ S P d session = some xs ∧
      (Attested S P (d.fillEnd, d.times) xs ∨ (forgery σ S P d session).isSome = true) := by
  obtain ⟨ys,del,acc⟩ := accepted σ S P d session ok
  have eq := mapM_some _ _ del
  match ys, del, acc, eq with
  | s' :: c :: rr :: rs :: op :: rest, del, acc, eq =>
    have relayed : ∃ record, reply σ PROVER d.inputs (some session) (before σ S P d session) (recordTurn S P) =
        some record ∧ s' = session := by
      cases cnt : P.counted
      · simp only [closing,cnt,verdictTurn,shift,List.foldl_cons,List.foldl_nil,said_step,List.append_assoc,
          List.cons_append,List.nil_append,List.map_cons,List.map_nil,List.cons.injEq,Bool.false_eq_true,
          ↓reduceIte] at eq
        obtain ⟨h0,-,h2,-⟩ := eq
        rw [pick_suffix _ _ _ 2 (by simp)] at h2
        simp only [List.reverse_cons,List.reverse_nil,List.nil_append,List.cons_append,List.getElem?_cons_succ,
          List.getElem?_cons_zero,Option.join_some] at h2
        rw [reply_self _ _ _ _ _ _ (by rfl)] at h2
        obtain ⟨zs,hz,-⟩ := Option.bind_eq_some_iff.mp h2
        have ez := mapM_some _ _ hz
        simp only [relayTurn,turn,said_step,List.append_assoc,List.cons_append,List.nil_append,List.map_cons,
          List.map_nil] at ez
        rw [pick_suffix _ _ _ 1 (by simp)] at ez
        simp only [List.reverse_cons,List.reverse_nil,List.nil_append,List.cons_append,List.getElem?_cons_succ,
          List.getElem?_cons_zero,Option.join_some] at ez
        obtain ⟨record,er⟩ := singleton_some ez
        exact ⟨record,er,by simpa [pick] using h0.symm⟩
      · simp only [closing,cnt,verdictTurn,shift,List.foldl_cons,List.foldl_nil,said_step,List.append_assoc,
          List.cons_append,List.nil_append,List.map_cons,List.map_nil,List.cons.injEq,↓reduceIte,Nat.reduceAdd] at eq
        obtain ⟨h0,-,h2,-⟩ := eq
        rw [pick_suffix _ _ _ 3 (by simp)] at h2
        simp only [List.reverse_cons,List.reverse_nil,List.nil_append,List.cons_append,List.getElem?_cons_succ,
          List.getElem?_cons_zero,Option.join_some] at h2
        rw [reply_self _ _ _ _ _ _ (by rfl)] at h2
        obtain ⟨zs,hz,-⟩ := Option.bind_eq_some_iff.mp h2
        have ez := mapM_some _ _ hz
        simp only [relayTurn,turn,said_step,List.append_assoc,List.cons_append,List.nil_append,List.map_cons,
          List.map_nil] at ez
        rw [pick_suffix _ _ _ 1 (by simp)] at ez
        simp only [List.reverse_cons,List.reverse_nil,List.nil_append,List.cons_append,List.getElem?_cons_succ,
          List.getElem?_cons_zero,Option.join_some] at ez
        obtain ⟨record,er⟩ := singleton_some ez
        exact ⟨record,er,by simpa [pick] using h0.symm⟩
    obtain ⟨record,made,rfl⟩ := relayed
    rw [reply_other _ _ _ _ _ _ (by rfl)] at made
    obtain ⟨xs,reads,made⟩ := Option.bind_eq_some_iff.mp made
    have made : recorded S P (d.fillEnd, d.times) xs = some record := made
    refine ⟨xs,reads,?_⟩
    simp only [accepts,checks,Option.any_eq_true,Bool.and_eq_true,List.any_eq_true] at acc
    obtain ⟨r,read,⟨⟨⟨pk,mem,signed⟩,passes⟩,-⟩,-⟩ := acc
    by_cases same : rr = record
    · subst same
      exact .inl (recorded_complete S P made read (by simp [Record.passes] at passes; exact passes.1.1.1))
    · exact .inr (forgery_isSome σ S P d s' del mem signed (by
        rw [signedRecord,recordReads,reads,Option.bind_some,made]; exact fun e => same (Option.some.inj e).symm))

/-- **What the prover holds when the fill ends is fixed before the reads' coins.** Over the runs of one
    prover as the devices' inputs vary: the log through its acknowledgement is fixed by the attester's
    secret and the start mark. -/
theorem kept_fixed :
    (fun d : Attesters => (d.secret, d.mark)) ⟶[∞,0]
      (fun d => (early S P).foldl (step σ PROVER d.inputs (some session)) []) := by
  intro u v same
  obtain ⟨secret,mark⟩ := Prod.mk.inj same
  cases cnt : P.counted <;>
    simp [early,cnt,step,Strategy.record,StateT.run,turn,Action.respond,PrivateInput.respond,Attesters.inputs,
      secret,mark,NETWORK,ATTESTER,PROVER]

/-- **A wipe that is not counted certifies nothing**, whatever the run: it publishes every declared
    bit of memory as what may survive, since no attester counts what the server sent out. -/
theorem uncounted_certifies_nothing (uncounted : P.counted = false) (egress : Option Nat) :
    published P egress = ⟨false, memoryBits P⟩ := by
  simp [published,uncounted]

/-- **What the counted wipe adds**: with the network attester's count e and a ratio that samples, an
    accept publishes a certified bound, `threshold` + e bits. -/
theorem counted_certifies (counted : P.counted = true) (ratio : 0 < P.ratio) (reads : 0 < P.reads)
    (sampled : samples P.ratio P.reads = true) (e : Nat) : published P (some e) = ⟨true, threshold P + e⟩ := by
  simp [published,counted,ratio,reads,sampled]

end Constructions.Wipe
