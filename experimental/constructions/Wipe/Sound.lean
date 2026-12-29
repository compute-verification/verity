import constructions.Wipe.Honest
import constructions.Common.Break
import security.Definitions.Causality

/-! What acceptance establishes for any prover, on Core's execution.

    ONE execution: the run of the graph is its turns one after another, each delivered the wires it
    reads; an accepted run's record is the attester's own, complete, or the finder `findBreak`
    returns the forgery this run holds. -/
set_option autoImplicit false
namespace Constructions.Wipe
open Verity Rounds Rounds.Execution Verity.Security Constructions.Common

variable {I : Inputs}

/-- The message on a wire, among the graph's input and the replies so far. -/
def pick (ms : List (Option Message)) : Wire → Option Message
  | .at i => (ms[i % ms.length]?).join
  | .back d => (ms[ms.length - 1 - d % ms.length]?).join

/-- The log h is of turns whose replies are ms. -/
def Says (h : Log) (ms : List (Option Message)) : Prop := said h = ms ∧ ms.length = h.length

variable (σ : Strategy) (p : Party) (input : Nat → Provider I Id) (x : Message)

theorem Says.next {h : Log} {ms : List (Option Message)} (s : Says h ms) (t : Turn I) :
    Says (lineTurn σ p input x h t) (ms ++ [lineReply σ p input x h t]) :=
  ⟨by rw [said_lineTurn,s.1],by rw [List.length_append,length_lineTurn,s.2]; rfl⟩

/-- The same, the replies left as the log's. -/
theorem Says.self {h : Log} {ms : List (Option Message)} (s : Says h ms) (t : Turn I) :
    Says (lineTurn σ p input x h t) (said (lineTurn σ p input x h t)) :=
  ⟨rfl,by rw [(s.next σ p input x t).1,(s.next σ p input x t).2]⟩

theorem says_turns (ts : List (Turn I)) : ∀ {h : Log} {ms : List (Option Message)}, Says h ms →
    Says (ts.foldl (lineTurn σ p input x) h) (said (ts.foldl (lineTurn σ p input x) h)) := by
  induction ts with
  | nil => exact fun s => ⟨rfl,by rw [List.foldl_nil,s.1,s.2]⟩
  | cons t ts ih => exact fun s => ih (s.next σ p input x t)

/-- What a turn is delivered after a log that says ms: the messages on the wires it names, if every one is there. -/
theorem Says.args {h : Log} {ms : List (Option Message)} (s : Says h ms) (reads : List Wire) (a : Action I reads.length) :
    (reading reads a).args x h = (reads.map (pick (some x :: ms))).mapM id := by
  obtain ⟨rfl,len⟩ := s
  unfold Turn.args
  congr 1
  refine List.ext_getElem (by simp [reading]) fun i h1 h2 => ?_
  have lt : i < reads.length := by simpa using h2
  have wire : (((reading reads a).wires h.length).get ⟨i,lt⟩) = (reads[i]).fin h.length := by
    simp [reading,Vector.get]; rfl
  simp only [List.getElem_ofFn,List.getElem_map]
  rw [show ((reading reads a).wires h.length).get ⟨i,_⟩ = _ from wire]
  cases reads[i] with
  | «at» j => simp [pick,Wire.fin,len]
  | back j => simp [pick,Wire.fin,len,Fin.rev,Fin.ofNat]

/-- A turn of another party than the prover's follows the graph. -/
theorem reply_other (h : Log) (t : Turn I) (ne : ((t.action h.length).party == p) = false) :
    lineReply σ p input x h t = (t.args x h).bind fun xs =>
      (t.action h.length).respond (m := Id) (input (nextTurn h (t.action h.length).party)) xs := by
  simp [lineReply,Strategy.record,StateT.run,ne]

/-- A turn of the prover's party is the prover's reply to everything delivered to it. -/
theorem reply_self (h : Log) (t : Turn I) (eq : ((t.action h.length).party == p) = true) :
    lineReply σ p input x h t = (t.args x h).bind fun xs => σ (delivered p h ++ [xs]) := by
  simp [lineReply,Strategy.record,StateT.run,eq]

theorem pick_back (ms : List (Option Message)) (d : Nat) (lt : d < ms.length) :
    pick ms (.back d) = (ms.reverse[d]?).join := by
  rw [pick,Nat.mod_eq_of_lt lt,List.getElem?_reverse lt]

/-! The wipe. -/

variable (S : Scheme) (P : Params) (d : Attesters) (session : Message)

/-- The log of a run after the turns before the record. -/
def before : Log := (opening S P).foldl (lineTurn σ PROVER d.inputs session) []

theorem before_says : Says (before σ S P d session) (said (before σ S P d session)) := says_turns _ _ _ _ _ ⟨rfl,rfl⟩

/-- What the attester's record turn is delivered: its secret, its coins, the start mark when the
    wipe is counted, and the prover's k answers. -/
def recordReads : Option (List Message) := (recordTurn S P).args session (before σ S P d session)

/-- **The attester attests**: on what its record turn read and its clock, no read was late and every
    read was answered with its label. -/
def Record.Holds (clock : Nat × List (Nat × Nat)) : List Message → Prop
  | secret :: coins :: rest =>
    lateRead P clock.2 = none ∧ answered S P secret coins (if P.counted then rest.tail else rest) = true
  | _ => False

/-- What the verifier's check is delivered: the session id, the commitment, the record and signature
    the prover relayed, the openings, and the count when there is one. -/
def verdictReads : Option (List Message) :=
  (verdictTurn S P).args session ((closing S P).foldl (lineTurn σ PROVER d.inputs session)
    (lineTurn σ PROVER d.inputs session (before σ S P d session) (recordTurn S P)))

/-- The record the attester signs in this run: none if it aborts. -/
def signedRecord : Option Message := (recordReads σ S P d session).bind (recorded S P (d.fillEnd, d.times))

/-- **A forgery in a run**: a signature of the session that verifies under a key, on a message other than
    the record the attester signed in that run. -/
abbrev RecordForgery : Type :=
  Forgery (fun pk m s => S.verify pk session m s = true) fun _ m => signedRecord σ S P d session = some m

/-- **The finder of the forgery**: the record and signature the prover relayed to the verifier in this run,
    under the first trusted key they verify under, when the attester signed another record; or none. -/
def findBreak : Option (RecordForgery σ S P d session) :=
  match verdictReads σ S P d session with
  | some (_ :: _ :: relayed :: signature :: _) => P.trusted.findSome? fun pk =>
      if h : S.verify pk session relayed signature = true ∧ signedRecord σ S P d session ≠ some relayed then
        some ⟨pk, relayed, signature, h.1, h.2⟩ else none
  | _ => none

/-- A relayed record the attester did not sign, which verifies under a trusted key, makes the finder return. -/
theorem findBreak_isSome {s c relayed signature pk : Message} {rest : List Message}
    (reads : verdictReads σ S P d session = some (s :: c :: relayed :: signature :: rest)) (mem : pk ∈ P.trusted)
    (verifies : S.verify pk session relayed signature = true) (other : signedRecord σ S P d session ≠ some relayed) :
    (findBreak σ S P d session).isSome = true := by
  simp only [findBreak,reads]
  exact List.findSome?_isSome_iff.mpr ⟨pk,mem,by simp [verifies,other]⟩

/-- What the finder returns is this run's: the record and signature relayed to the verifier, and a trusted key. -/
theorem findBreak_mem {b : RecordForgery σ S P d session} (found : findBreak σ S P d session = some b) :
    b.key ∈ P.trusted ∧ ∃ s c rest, verdictReads σ S P d session = some (s :: c :: b.message :: b.signature :: rest) := by
  unfold findBreak at found
  split at found
  · rename_i s c relayed signature rest reads
    obtain ⟨pk,mem,at_⟩ := List.exists_of_findSome?_eq_some found
    split at at_
    · cases at_
      exact ⟨mem,s,c,rest,reads⟩
    · cases at_
  · cases found

/-- What the verifier's check is delivered, each wire's message. -/
theorem verdict_wires {xs : List Message} (reads : verdictReads σ S P d session = some xs) :
    (verdictWires P).map (pick (some session :: said ((closing S P).foldl (lineTurn σ PROVER d.inputs session)
      (lineTurn σ PROVER d.inputs session (before σ S P d session) (recordTurn S P))))) = xs.map some :=
  eq_map_some ((Says.args _ (says_turns σ PROVER d.inputs session (closing S P)
    ((before_says σ S P d session).self σ PROVER d.inputs session (recordTurn S P))) _ _).symm.trans reads)

/-- The verdict is the verifier's check of what it is delivered. -/
theorem verdict_checked : verdict S P σ PROVER d session =
    (verdictReads σ S P d session).bind fun xs => some [accepts S P xs] := by
  rw [verdict,graph,outcome,outcomeOf,(play_line ..).2,turns,List.foldl_append,List.foldl_cons,List.foldl_nil,said_lineTurn,
    ← List.cons_append,List.getLast?_concat,Option.join_some,reply_other _ _ _ _ _ _ (by rfl),List.foldl_append,List.foldl_cons]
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
    Record.Holds S P clock xs := by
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
    unfold Record.Holds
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
    `findBreak` returns the record and signature the prover relayed in this run, which the attester did not sign. -/
theorem accepts_holds (ok : verdict S P σ PROVER d session = some [true]) :
    ∃ xs, recordReads σ S P d session = some xs ∧
      (Record.Holds S P (d.fillEnd, d.times) xs ∨ (findBreak σ S P d session).isSome = true) := by
  obtain ⟨ys,del,acc⟩ := accepted σ S P d session ok
  have signed_ := ((before_says σ S P d session).self σ PROVER d.inputs session (recordTurn S P)).self σ PROVER d.inputs session (signatureTurn S)
  have eq := verdict_wires σ S P d session del
  match ys, del, acc, eq with
  | s' :: c :: rr :: rs :: op :: rest, del, acc, eq =>
    have relayed : ∃ record, lineReply σ PROVER d.inputs session (before σ S P d session) (recordTurn S P) =
        some record ∧ s' = session := by
      cases cnt : P.counted
      · simp only [closing,cnt,verdictWires,shift,List.foldl_cons,List.foldl_nil,said_lineTurn,List.append_assoc,
          List.cons_append,List.nil_append,List.map_cons,List.map_nil,List.cons.injEq,Bool.false_eq_true,
          ↓reduceIte] at eq
        obtain ⟨h0,-,h2,-⟩ := eq
        rw [pick_suffix _ _ _ 2 (by simp)] at h2
        simp only [List.reverse_cons,List.reverse_nil,List.nil_append,List.cons_append,List.getElem?_cons_succ,
          List.getElem?_cons_zero,Option.join_some] at h2
        rw [reply_self _ _ _ _ _ _ (by rfl)] at h2
        obtain ⟨zs,hz,-⟩ := Option.bind_eq_some_iff.mp h2
        have ez := eq_map_some ((Says.args _ signed_ _ _).symm.trans hz)
        simp only [said_lineTurn,List.append_assoc,List.cons_append,List.nil_append,List.map_cons,
          List.map_nil] at ez
        rw [pick_suffix _ _ _ 1 (by simp)] at ez
        simp only [List.reverse_cons,List.reverse_nil,List.nil_append,List.cons_append,List.getElem?_cons_succ,
          List.getElem?_cons_zero,Option.join_some] at ez
        obtain ⟨record,er⟩ := singleton_some ez
        exact ⟨record,er,by simpa [pick] using h0.symm⟩
      · simp only [closing,cnt,verdictWires,shift,List.foldl_cons,List.foldl_nil,said_lineTurn,List.append_assoc,
          List.cons_append,List.nil_append,List.map_cons,List.map_nil,List.cons.injEq,↓reduceIte,Nat.reduceAdd] at eq
        obtain ⟨h0,-,h2,-⟩ := eq
        rw [pick_suffix _ _ _ 3 (by simp)] at h2
        simp only [List.reverse_cons,List.reverse_nil,List.nil_append,List.cons_append,List.getElem?_cons_succ,
          List.getElem?_cons_zero,Option.join_some] at h2
        rw [reply_self _ _ _ _ _ _ (by rfl)] at h2
        obtain ⟨zs,hz,-⟩ := Option.bind_eq_some_iff.mp h2
        have ez := eq_map_some ((Says.args _ signed_ _ _).symm.trans hz)
        simp only [said_lineTurn,List.append_assoc,List.cons_append,List.nil_append,List.map_cons,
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
    · exact .inr (findBreak_isSome σ S P d s' del mem signed (by
        rw [signedRecord,recordReads,reads,Option.bind_some,made]; exact fun e => same (Option.some.inj e).symm))

/-- **What the prover holds when the fill ends is fixed before the reads' coins.** Over the runs of one
    prover as the devices' inputs vary: the log through its acknowledgement is fixed by the attester's
    secret and the start mark. -/
theorem kept_fixed :
    (fun d : Attesters => (d.secret, d.mark)) ⟶[∞,0]
      (fun d => (early S P).foldl (lineTurn σ PROVER d.inputs session) []) := by
  intro u v same
  obtain ⟨secret,mark⟩ := Prod.mk.inj same
  cases cnt : P.counted <;>
    simp [early,fillTurn,ackTurn,cnt,lineTurn,Strategy.record,StateT.run,Turn.args,says,reading,Action.respond,PrivateInput.respond,Attesters.inputs,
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
