import constructions.Wipe.Join

/-! Completeness at every size: a prover that answers every read with its label in time is accepted, its
    count is the network attester's, and the finder returns no forgery. ONE execution. -/
set_option autoImplicit false
namespace Constructions.Wipe
open Verity Rounds Rounds.Execution

variable (σ : Strategy) (S : Scheme) (P : Params) (d : Attesters) (session : Message)

/-- **The count the run's accept reads**: the network attester's, among the messages the verifier's check
    is delivered. -/
def reported : Option Nat := (verdictReads σ S P d session).bind egress

/-- A prover that acknowledges the fill, answers every read with its label and relays what it is sent. -/
structure Truthful : Prop where
  ack : σ [[session, filled S P d]] = some []
  reads : ∀ j < P.reads, σ (heard S P d session (j+1)) = some (S.label d.secret (named S P d j))
  relays : ∀ h xs, P.reads < h.length → σ (h ++ [xs]) = xs.head?

/-- The attester's clock in a session on time: one pair of times a read, each answer within the deadline,
    the first index after the fill ended; every time, and the counts of reads and of bits out, below 2^64. -/
structure Punctual : Prop where
  length : d.times.length = P.reads
  prompt : ∀ st ∈ d.times, st.1 ≤ st.2 ∧ st.2 - st.1 ≤ P.limit
  after : ∀ st ∈ d.times.head?, d.fillEnd ≤ st.1
  small : ∀ st ∈ d.times, st.1 < 2^64 ∧ st.2 < 2^64
  fillEnd : d.fillEnd < 2^64
  reads : P.reads < 2^64
  egress : d.egress < 2^64

/-- The attester's record of a session on time. -/
def onTime : Record := ⟨false, d.fillEnd, d.times, if P.counted then d.mark else []⟩

variable {σ S P d session}

theorem Punctual.timely (on : Punctual P d) : ∀ st ∈ d.times, late P st = false := fun st m => by
  simpa [late] using (on.prompt st m).2

/-- What is said and heard before the record, when every read is answered with its label. -/
theorem before_words (true_ : Truthful σ S P d session) (on : Punctual P d) :
    said (before σ S P d session) = words S P d session P.reads ∧
      delivered PROVER (before σ S P d session) = heard S P d session P.reads := by
  rw [before_eq]
  have run : ∀ j ≤ P.reads,
      let h := ((List.range j).flatMap (readTurns S P)).foldl (step σ PROVER d.inputs (some session))
        (opened σ S P d session)
      said h = words S P d session j ∧ delivered PROVER h = heard S P d session j := by
    intro j
    induction j with
    | zero =>
      intro _
      obtain ⟨s,h⟩ := opened_said σ S P d session true_.ack
      exact ⟨by simpa [words] using s,by simpa [heard] using h⟩
    | succ j ih =>
      intro le
      obtain ⟨spoken,told⟩ := ih (by omega)
      have timely : (d.times.take j).any (late P) = false :=
        List.any_eq_false.mpr fun st m => by simp [on.timely st (List.mem_of_mem_take m)]
      have next := read_step σ S P d session _ j timely spoken told
      rw [true_.reads j le,← words_succ] at next
      simpa [List.range_succ] using next
  exact run P.reads (Nat.le_refl _)

theorem words_mark (j : Nat) (counted : P.counted = true) :
    pick (some session :: words S P d session j) (.at 2) = some d.mark :=
  pick_at _ _ _ (by simp [words,firstWords,counted])

theorem words_commitment (j : Nat) :
    pick (some session :: words S P d session j) (.at (5 + shift P)) = some (S.commit session d.coins) :=
  pick_at _ _ _ (by cases cnt : P.counted <;> simp [words,firstWords,shift,cnt])

theorem words_answer (j k : Nat) (lt : j < k) :
    pick (some session :: words S P d session k) (.at (7 + shift P + 2 * j)) = some (S.label d.secret (named S P d j)) := by
  obtain ⟨t,all⟩ : words S P d session (j+1) <+: words S P d session k := by
    refine ⟨((List.range k).drop (j+1)).flatMap fun i =>
      [some (word 64 (named S P d i)), some (S.label d.secret (named S P d i))],?_⟩
    rw [words,words,List.append_assoc,← List.flatMap_append]
    congr 2
    rw [← List.take_append_drop (j+1) (List.range k),List.take_range,Nat.min_eq_left lt]; simp
  rw [← all,show 7 + shift P + 2 * j = (6 + shift P + 2 * j) + 1 by omega]
  refine pick_prefix _ _ _ (List.prefix_append _ _) _ _ ?_
  rw [words_succ,List.getElem?_append_right (by rw [length_words]; omega),length_words,
    show 6 + shift P + 2 * j - (5 + shift P + 2 * j) = 1 by omega]
  rfl

/-- A wire named from the start keeps its message as more is said. -/
theorem pick_grown (a : Option Message) (ms t : List (Option Message)) (i : Nat) (lt : i ≤ ms.length) :
    pick (a :: (ms ++ t)) (.at i) = pick (a :: ms) (.at i) := by
  rw [← List.cons_append]
  simp only [pick]
  rw [Nat.mod_eq_of_lt (by simp; omega),Nat.mod_eq_of_lt (by simp; omega),
    List.getElem?_append_left (by simp; omega)]

theorem mapM_somes {α : Type} (xs : List α) : (xs.map some).mapM id = some xs := by
  induction xs with
  | nil => rfl
  | cons a xs ih => simp [ih]

/-- What the attester's record turn is delivered, and its record. -/
theorem record_made (true_ : Truthful σ S P d session) (on : Punctual P d) :
    ∃ xs, recordReads σ S P d session = some xs ∧
      recorded S P (d.fillEnd, d.times) xs = some (onTime P d).message := by
  have spoken := (before_words true_ on).1
  obtain ⟨w1,-,w4⟩ := words_wires S P d session P.reads
  refine ⟨d.secret :: d.coins :: ((if P.counted then [d.mark] else []) ++
    (List.range P.reads).map fun j => S.label d.secret (named S P d j)),?_,?_⟩
  · rw [recordReads,args,spoken]
    refine Eq.trans ?_ (mapM_somes _)
    congr 1
    have answers : ((List.range P.reads).map fun j => Wire.at (7 + shift P + 2 * j)).map
        (pick (some session :: words S P d session P.reads)) =
        ((List.range P.reads).map fun j => S.label d.secret (named S P d j)).map some := by
      simp only [List.map_map]
      exact List.map_congr_left fun j m => words_answer j _ (List.mem_range.mp m)
    cases cnt : P.counted
    · simp only [recordTurn,turn,cnt,Bool.false_eq_true,↓reduceIte,List.map_cons,w1,w4,answers,
        List.cons_append,List.nil_append]
    · simp only [recordTurn,turn,cnt,↓reduceIte,List.map_cons,w1,w4,answers,
        words_mark _ cnt,List.cons_append,List.nil_append]
  · have right : answered S P d.secret d.coins ((List.range P.reads).map fun j => S.label d.secret (named S P d j)) = true := by
      simp +contextual [answered,named]
    have none_ : lateRead P d.times = none := by
      simp only [lateRead,List.findIdx?_eq_none_iff]
      exact fun st m => on.timely st (List.mem_of_mem_take m)
    have all : d.times.take P.reads = d.times := by rw [← on.length,List.take_length]
    cases cnt : P.counted <;> simp [recorded,attesterRecord,cnt,none_,right,all,onTime]

/-- A step of another party's turn, and one of the prover's. -/
theorem said_other (h : Log) (t : Turn Ask) {xs : List Message} {y : Message} (ne : (t.action.party == PROVER) = false)
    (got : args (some session) h t = some xs)
    (made : t.action.respond (m := Id) (d.inputs (nextTurn h t.action.party)) xs = some y) :
    said (step σ PROVER d.inputs (some session) h t) = said h ++ [some y] ∧
      delivered PROVER (step σ PROVER d.inputs (some session) h t) = delivered PROVER h := by
  refine ⟨by rw [said_step,reply_other _ _ _ _ _ _ ne,got]; exact congrArg (said h ++ [·]) made,?_⟩
  rw [delivered_step _ _ _ _ _ _ _ got]
  simp [show t.action.party ≠ PROVER by simpa using ne]

theorem said_self (h : Log) (t : Turn Ask) {xs : List Message} {m : Message} (eq : (t.action.party == PROVER) = true)
    (got : args (some session) h t = some xs) (made : σ (delivered PROVER h ++ [xs]) = some m) :
    said (step σ PROVER d.inputs (some session) h t) = said h ++ [some m] ∧
      delivered PROVER (step σ PROVER d.inputs (some session) h t) = delivered PROVER h ++ [xs] := by
  refine ⟨by rw [said_step,reply_self _ _ _ _ _ _ eq,got]; exact congrArg (said h ++ [·]) made,?_⟩
  rw [delivered_step _ _ _ _ _ _ _ got]
  simp [show t.action.party = PROVER by simpa using eq]

/-- What the verifier's check is delivered: the attester's own record, and its count. -/
theorem verdict_reads (true_ : Truthful σ S P d session) (on : Punctual P d) :
    verdictReads σ S P d session = some ([session, S.commit session d.coins, (onTime P d).message,
      S.sign d.key session (onTime P d).message, S.opening d.coins P.reads] ++
        if P.counted then [word 64 d.egress ++ d.mark] else []) := by
  obtain ⟨spoken,told⟩ := before_words true_ on
  obtain ⟨xs,reads,made⟩ := record_made true_ on
  obtain ⟨-,-,w4⟩ := words_wires S P d session P.reads
  have size := length_words S P d session P.reads
  have read : Record.read (onTime P d).message = some (onTime P d) :=
    read_message _ on.fillEnd (by simpa [onTime,on.length] using on.reads) on.small
  have long : P.reads < (heard S P d session P.reads).length := by simp [heard]
  unfold verdictReads
  generalize hw : words S P d session P.reads = w at spoken w4 size
  have wm := words_mark (S := S) (P := P) (d := d) (session := session) P.reads
  have wc := words_commitment (S := S) (P := P) (d := d) (session := session) P.reads
  rw [hw] at wm wc
  unfold recordReads at reads
  generalize before σ S P d session = h0 at spoken told reads
  generalize heard S P d session P.reads = hd at told long
  generalize hr : (onTime P d).message = record at made read
  have relay : ∀ (h : Log) (suf : List (Option Message)) (t : List (List Message)) (m : Message),
      said h = w ++ suf → 1 < suf.length → (suf.reverse[1]?).join = some m → delivered PROVER h = hd ++ t →
      said (step σ PROVER d.inputs (some session) h relayTurn) = w ++ (suf ++ [some m]) ∧
        delivered PROVER (step σ PROVER d.inputs (some session) h relayTurn) = hd ++ (t ++ [[m]]) := by
    intro h suf t m s lt at_ told
    have got : args (some session) h relayTurn = some [m] := by
      simp [args,relayTurn,turn,s,pick_suffix _ _ _ 1 lt,at_]
    obtain ⟨s',d'⟩ := said_self (σ := σ) h relayTurn (m := m) (by rfl) got (by
      rw [told,true_.relays _ _ (by simp; omega)]; rfl)
    exact ⟨by rw [s',s,List.append_assoc],by rw [d',told,List.append_assoc]⟩
  obtain ⟨s1,d1⟩ := said_other (σ := σ) h0 (recordTurn S P) (y := record) (by rfl) reads made
  rw [spoken] at s1
  rw [told] at d1
  simp only [closing,List.foldl_append,List.foldl_cons,List.foldl_nil]
  generalize step σ PROVER d.inputs (some session) h0 (recordTurn S P) = h1 at s1 d1
  obtain ⟨s2,d2⟩ := said_other (σ := σ) (d := d) (session := session) h1 (signatureTurn S) (xs := [session,record])
    (y := S.sign d.key session record) (by rfl)
    (by simp [args,signatureTurn,turn,s1,pick_suffix _ _ _ 0]; simp [pick]) (by rfl)
  rw [s1,List.append_assoc] at s2
  rw [d1] at d2
  generalize step σ PROVER d.inputs (some session) h1 (signatureTurn S) = h2 at s2 d2
  obtain ⟨s3,d3⟩ := relay h2 _ [] record s2 (by simp) (by simp) (by simpa using d2)
  generalize step σ PROVER d.inputs (some session) h2 relayTurn = h3 at s3 d3
  obtain ⟨s4,-⟩ := relay h3 _ _ (S.sign d.key session record) s3 (by simp) (by simp) d3
  generalize step σ PROVER d.inputs (some session) h3 relayTurn = h4 at s4
  have times : (onTime P d).times.length = P.reads := on.length
  cases cnt : P.counted
  · simp only [shift,cnt,Bool.false_eq_true,↓reduceIte,Nat.add_zero] at size w4 wc ⊢
    obtain ⟨s5,-⟩ := said_other (σ := σ) (d := d) (session := session) h4 (openingsTurn S P) (xs := [d.coins,record])
      (y := S.opening d.coins P.reads) (by rfl)
      (by simp [args,openingsTurn,turn,shift,cnt,s4,pick_suffix _ _ _ 3,pick_grown _ w _ 4 (by omega),w4])
      (by change (Record.read record).map _ = _; rw [read,Option.map_some,times])
    rw [s4] at s5
    simp only [List.foldl_nil]
    generalize step σ PROVER d.inputs (some session) h4 (openingsTurn S P) = h5 at s5
    have zero : ∀ l : List (Option Message), pick (some session :: l) (.at 0) = some session := fun l => by simp [pick]
    simp [args,verdictTurn,shift,cnt,s5,zero,pick_suffix _ _ _ 0,pick_suffix _ _ _ 1,pick_suffix _ _ _ 2,
      pick_grown _ w _ 5 (by omega),wc]
  · simp only [shift,cnt,↓reduceIte] at size w4 wc ⊢
    simp only [List.foldl_cons,List.foldl_nil]
    obtain ⟨s5,-⟩ := said_other (σ := σ) (d := d) (session := session) h4 countTurn
      (xs := [d.mark,record,S.sign d.key session record]) (y := word 64 d.egress ++ d.mark) (by rfl)
      (by simp [args,countTurn,turn,s4,pick_suffix _ _ _ 3,pick_suffix _ _ _ 2,pick_grown _ w _ 2 (by omega),wm cnt])
      (by rfl)
    rw [s4,List.append_assoc] at s5
    generalize step σ PROVER d.inputs (some session) h4 countTurn = h5 at s5
    obtain ⟨s6,-⟩ := said_other (σ := σ) (d := d) (session := session) h5 (openingsTurn S P) (xs := [d.coins,record])
      (y := S.opening d.coins P.reads) (by rfl)
      (by simp [args,openingsTurn,turn,shift,cnt,s5,pick_suffix _ _ _ 4,pick_grown _ w _ 5 (by omega),w4])
      (by change (Record.read record).map _ = _; rw [read,Option.map_some,times])
    rw [s5] at s6
    generalize step σ PROVER d.inputs (some session) h5 (openingsTurn S P) = h6 at s6
    have zero : ∀ l : List (Option Message), pick (some session :: l) (.at 0) = some session := fun l => by simp [pick]
    simp [args,verdictTurn,shift,cnt,s6,zero,pick_suffix _ _ _ 0,pick_suffix _ _ _ 1,pick_suffix _ _ _ 2,
      pick_suffix _ _ _ 3,pick_grown _ w _ 6 (by omega),wc]

/-- **Completeness, at every size.** ONE execution of Core's graph, at any parameters. The prover answers
    every read with its label and relays what it is sent; the attester's session is on time; its key's
    signature verifies under a trusted key and its opening under its commitment; when the wipe is
    counted, the start mark is not empty. Then the run is accepted, the count its accept reads is the
    network attester's, and the finder returns no forgery. -/
theorem complete (true_ : Truthful σ S P d session) (on : Punctual P d)
    (signed : ∃ pk ∈ P.trusted, S.verify pk session (onTime P d).message (S.sign d.key session (onTime P d).message) = true)
    (opens : S.opens session (S.commit session d.coins) P.reads (S.opening d.coins P.reads) = true)
    (marked : P.counted = true → d.mark ≠ []) :
    verdict S P σ PROVER d session = some [true] ∧
      (P.counted = true → reported σ S P d session = some d.egress) ∧ forgery σ S P d session = none := by
  have del := verdict_reads true_ on
  have read : Record.read (onTime P d).message = some (onTime P d) :=
    read_message _ on.fillEnd (by simpa [onTime,on.length] using on.reads) on.small
  refine ⟨?_,fun counted => ?_,?_⟩
  · rw [verdict_checked,del,Option.bind_some,Option.some.injEq,List.cons.injEq,and_iff_left rfl]
    have passes : (onTime P d).passes P = true := by
      have after := on.after
      cases h : d.times.head? <;> simp [h] at after <;>
        simpa [Record.passes,onTime,on.length,h,after] using on.prompt
    have trusted : P.trusted.any (fun pk => S.verify pk session (onTime P d).message
        (S.sign d.key session (onTime P d).message)) = true := by simpa using signed
    have count : counts P (onTime P d) (if P.counted then [word 64 d.egress ++ d.mark] else []) = true := by
      cases c : P.counted
      · simp [counts,onTime,c]
      · simp [counts,onTime,c,marked c,drop_word]
    simp only [List.cons_append,List.nil_append,accepts,read,Option.any_some,checks,trusted,passes,opens,count,Bool.and_self]
  · rw [reported,del]
    simp [counted,egress,take_word,unword_word 64 _ on.egress]
  · obtain ⟨ys,reads,made⟩ := record_made true_ on
    have signed : signedRecord σ S P d session = some (onTime P d).message := by
      rw [signedRecord,reads,Option.bind_some,made]
    refine Option.eq_none_iff_forall_ne_some.mpr fun b found => b.unsigned ?_
    obtain ⟨-,s,c,rest,relayed⟩ := forgery_mem _ _ _ _ _ found
    rw [del] at relayed
    simp only [List.cons_append,Option.some.injEq,List.cons.injEq] at relayed
    exact signed.trans (congrArg some relayed.2.2.1)

/-- A server whose answers are its labels, on the table of the attester's, is such a prover. -/
theorem Device.truthful {Z K : Type} (V : Device Z K) (z : Z) (width : ∀ i, (S.label d.secret i).length = P.bits)
    (inside : ∀ j < P.reads, S.index d.coins P.labels j < min P.labels (2^64))
    (right : V.Accepted z ((List.range P.labels).map (S.label d.secret))
      ((List.range P.reads).map (S.index d.coins P.labels))) : Truthful (V.strategy P z) S P d session where
  ack := rfl
  reads j lt := by
    have small : ∀ i ≤ j, named S P d i < 2^64 := fun i le => by
      have := inside i (by omega); unfold named; omega
    rw [V.replies S P d session z j lt width small]
    have := right j (named S P d j) (by simp [lt,named])
    have bound : named S P d j < P.labels := by have := inside j lt; unfold named; omega
    rw [← List.map_take,List.take_range,Nat.min_eq_left (Nat.le_of_lt lt)] at this
    simp only [List.getElem?_map,List.getElem?_range bound,Option.map_some,Option.some.injEq] at this
    exact congrArg some this
  relays h xs lt := by
    match h, lt with
    | first :: rest, lt =>
      have : P.reads < rest.length + 1 := by simpa using lt
      simp only [List.cons_append,Device.strategy]
      rw [ite_eq_right (by simp),ite_eq_right (by simp; omega),← List.cons_append,List.getLast?_concat]
      rfl

/-- The honest prover of `Honest.lean` is such a prover. -/
theorem honest_truthful (width : ∀ i, (S.label d.secret i).length = P.bits)
    (inside : ∀ j < P.reads, S.index d.coins P.labels j < min P.labels (2^64)) :
    Truthful (honest P) S P d session where
  ack := rfl
  reads j lt := by
    have bound := inside j lt
    have small : named S P d j < 2^64 := by unfold named; omega
    have cut := congrArg (·[named S P d j]?) (table_labels P (S.label d.secret) width)
    have in_ : named S P d j < P.labels := by unfold named; omega
    simp only [table,List.getElem?_map,List.getElem?_range in_,Option.map_some,Option.some.injEq] at cut
    have filled_ : word 64 (named S P d j) ≠ [] := fun e => by simpa [e] using length_word 64 (named S P d j)
    rw [heard,List.range_succ,List.map_append,← List.cons_append]
    simp only [honest,Strategy.turns,List.map_cons,List.map_nil,List.getLast?_concat,Option.bind_some]
    simp [Nat.succ_le_of_lt lt,answer,filled_,unword_word 64 _ small,filled,cut]
  relays h xs lt := by
    simp only [honest,Strategy.turns,List.getLast?_append,List.length_append]
    simp [show ¬h.length = 0 by omega,show ¬h.length ≤ P.reads by omega]

/-- **The honest server's run is accepted and counted, at every size**: `complete` for the honest prover. -/
theorem honest_accepted (width : ∀ i, (S.label d.secret i).length = P.bits)
    (inside : ∀ j < P.reads, S.index d.coins P.labels j < min P.labels (2^64)) (on : Punctual P d)
    (signed : ∃ pk ∈ P.trusted, S.verify pk session (onTime P d).message (S.sign d.key session (onTime P d).message) = true)
    (opens : S.opens session (S.commit session d.coins) P.reads (S.opening d.coins P.reads) = true)
    (marked : P.counted = true → d.mark ≠ []) :
    verdict S P (honest P) PROVER d session = some [true] ∧
      (P.counted = true → reported (honest P) S P d session = some d.egress) ∧
      forgery (honest P) S P d session = none :=
  complete (honest_truthful width inside) on signed opens marked

end Constructions.Wipe
