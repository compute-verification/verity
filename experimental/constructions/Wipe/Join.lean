import constructions.Wipe.Sound
import constructions.Wipe.Device
import constructions.Wipe.Words

/-! The server of the count as a prover on Core's graph, and the join: a run it is accepted in is one
    the count counts. ONE execution. -/
set_option autoImplicit false
namespace Constructions.Wipe
open Verity Rounds Rounds.Execution Constructions.Common

variable {Z K : Type} (V : Device Z K)

/-- The labels of a fill, by index. -/
def table (P : Params) (fill : Message) : List Message :=
  (List.range P.labels).map fun i => (fill.drop (i * P.bits)).take P.bits

/-- The prover a server with prior content z is, on Core's graph: it acknowledges the fill, answers
    each index from what it holds when the fill ends and the indices so far, and relays the record
    and the signature. Its turns are delivered the session id and the fill, then the fill and an index. -/
def Device.strategy (P : Params) (z : Z) : Strategy := fun d =>
  match d with
  | [] => none
  | first :: reads =>
    let indices := reads.map fun xs => unword (xs.getD 1 [])
    if reads.isEmpty then some []
    else if reads.length ≤ P.reads then
      some (V.answer (V.fill z (table P (first.getD 1 []))) indices.dropLast (indices.getLastD 0))
    else d.getLast?.bind List.head?

/-- A block of a sequence of blocks, each of w bits. -/
theorem flatten_block (w : Nat) : ∀ (L : List Message), (∀ l ∈ L, l.length = w) → ∀ (i : Nat) (l : Message),
    L[i]? = some l → ∀ t, (L.flatten.drop (i * w) ++ t).take w = l
  | [], _, i, l, h, _ => by simp at h
  | m :: L, width, 0, l, h, t => by
    cases h
    have : m.length = w := width m List.mem_cons_self
    simp [List.append_assoc,← this]
  | m :: L, width, i+1, l, h, t => by
    have : m.length = w := width m List.mem_cons_self
    rw [show (i+1) * w = m.length + i * w by rw [this,Nat.succ_mul,Nat.add_comm],List.flatten_cons,← List.drop_drop,
      List.drop_left]
    exact flatten_block w L (fun l m => width l (List.mem_cons_of_mem _ m)) i l (by simpa using h) t

/-- The labels of the attester's fill are the labels it made. -/
theorem table_labels (P : Params) (label : Nat → Message) (width : ∀ i, (label i).length = P.bits) :
    table P ((List.range P.labels).flatMap label) = (List.range P.labels).map label := by
  refine List.map_congr_left fun i mem => ?_
  have cut := flatten_block P.bits ((List.range P.labels).map label) (by simp [width]) i (label i)
    (by simp [List.mem_range.mp mem]) []
  rwa [List.append_nil,← List.flatMap_def] at cut

variable {I : Inputs} (σ : Strategy) (p : Party) (input : Nat → Provider I Id) (x : Message)

theorem said_prefix (ts : List (Turn I)) : ∀ h : Log, said h <+: said (ts.foldl (lineTurn σ p input x) h) := by
  induction ts with
  | nil => exact fun h => List.prefix_refl _
  | cons t ts ih =>
    intro h
    exact (List.prefix_append _ _).trans ((said_lineTurn σ p input x h t) ▸ ih _)

theorem delivered_lineTurn (h : Log) (t : Turn I) (xs : List Message) (got : t.args x h = some xs) :
    delivered p (lineTurn σ p input x h t) = delivered p h ++ (if (t.action h.length).party = p then [xs] else []) := by
  simp only [lineTurn,Strategy.record,StateT.run,Strategy.delivered_append,got]
  by_cases c : (t.action h.length).party = p <;> simp [delivered,c]

theorem pick_at (ms : List (Option Message)) (i : Nat) (a : Option Message) (at_ : ms[i]? = some a) :
    pick ms (.at i) = a := by
  have lt := (List.getElem?_eq_some_iff.mp at_).1
  rw [pick,Nat.mod_eq_of_lt lt,at_]; rfl

variable (S : Scheme) (P : Params) (d : Attesters) (session : Message)

/-- What is said through the attester's commitment to its coins. -/
def firstWords : List (Option Message) :=
  [some d.secret] ++ (if P.counted then [some d.mark] else []) ++
    [some ((List.range P.labels).flatMap (S.label d.secret)), some [], some d.coins, some (S.commit session d.coins)]

/-- The log through the attester's commitment to its coins. -/
def opened : Log :=
  (early S P ++ [coinsTurn, commitTurn S]).foldl (lineTurn σ PROVER d.inputs session) []

theorem before_eq : before σ S P d session =
    ((List.range P.reads).flatMap (readTurns S P)).foldl (lineTurn σ PROVER d.inputs session) (opened σ S P d session) := by
  rw [before,opening,List.foldl_append]; rfl

variable {σ S P d session} in
/-- A turn of another party's: what it is delivered, what it replies, and what is then said and heard. -/
theorem Says.other {h : Log} {ms : List (Option Message)} (s : Says h ms) (t : Turn Ask) {xs : List Message} {y : Message}
    (ne : ((t.action h.length).party == PROVER) = false) (got : t.args session h = some xs)
    (made : (t.action h.length).respond (m := Id) (d.inputs (nextTurn h (t.action h.length).party)) xs = some y) :
    Says (lineTurn σ PROVER d.inputs session h t) (ms ++ [some y]) ∧
      delivered PROVER (lineTurn σ PROVER d.inputs session h t) = delivered PROVER h := by
  have next := s.next σ PROVER d.inputs session t
  rw [reply_other _ _ _ _ _ _ ne,got] at next
  refine ⟨made ▸ next,?_⟩
  rw [delivered_lineTurn _ _ _ _ _ _ _ got]
  simp [show (t.action h.length).party ≠ PROVER by simpa using ne]

variable {σ S P d session} in
/-- A turn of the prover's. -/
theorem Says.prover {h : Log} {ms : List (Option Message)} (s : Says h ms) (t : Turn Ask) {xs : List Message}
    (eq : ((t.action h.length).party == PROVER) = true) (got : t.args session h = some xs) :
    Says (lineTurn σ PROVER d.inputs session h t) (ms ++ [σ (delivered PROVER h ++ [xs])]) ∧
      delivered PROVER (lineTurn σ PROVER d.inputs session h t) = delivered PROVER h ++ [xs] := by
  have next := s.next σ PROVER d.inputs session t
  rw [reply_self _ _ _ _ _ _ eq,got] at next
  refine ⟨next,?_⟩
  rw [delivered_lineTurn _ _ _ _ _ _ _ got]
  simp [show (t.action h.length).party = PROVER by simpa using eq]

/-- The attester's fill. -/
def filled : Message := (List.range P.labels).flatMap (S.label d.secret)

theorem opened_said (ack : σ [[session, filled S P d]] = some []) :
    Says (opened σ S P d session) (firstWords S P d session) ∧
      delivered PROVER (opened σ S P d session) = [[session, filled S P d]] := by
  have zero : Says ([] : Log) [] := ⟨rfl,rfl⟩
  have fill : ∀ {h : Log} {ms : List (Option Message)}, Says h ms → delivered PROVER h = [] → ms[0]? = some (some d.secret) →
      let h' := [fillTurn S P, ackTurn, coinsTurn, commitTurn S].foldl (lineTurn σ PROVER d.inputs session) h
      Says h' (ms ++ [some (filled S P d), some [], some d.coins, some (S.commit session d.coins)]) ∧
        delivered PROVER h' = [[session, filled S P d]] := by
    intro h ms s0 d0 secret
    have start : ∀ ms : List (Option Message), pick (some session :: ms) (.at 0) = some session := fun _ => by simp [pick]
    have last : ∀ (ms : List (Option Message)) a, pick (some session :: (ms ++ [a])) (.back 0) = a := fun ms a => by
      rw [pick_suffix _ _ _ 0 (by simp)]; simp
    obtain ⟨s1,d1⟩ := s0.other (σ := σ) (d := d) (session := session) (fillTurn S P) (xs := [d.secret]) (y := filled S P d) (by rfl)
      ((Says.args _ s0 _ _).trans (by
        simp [pick_at (some session :: ms) 1 (some d.secret) (by simpa using secret)])) rfl
    obtain ⟨s2,d2⟩ := s1.prover (σ := σ) (d := d) (session := session) ackTurn
      (xs := [session, filled S P d]) (by rfl) ((Says.args _ s1 _ _).trans (by simp [start,last]))
    rw [d1,d0,List.nil_append] at s2 d2
    rw [ack] at s2
    obtain ⟨s3,d3⟩ := s2.other (σ := σ) (d := d) (session := session) coinsTurn
      (xs := [[]]) (y := d.coins) (by rfl) ((Says.args _ s2 _ _).trans (by simp only [List.map_cons,List.map_nil,last]; rfl)) rfl
    obtain ⟨s4,d4⟩ := s3.other (σ := σ) (d := d) (session := session) (commitTurn S) (xs := [session, d.coins]) (y := S.commit session d.coins) (by rfl)
      ((Says.args _ s3 _ _).trans (by simp only [List.map_cons,List.map_nil,start,last]; rfl)) rfl
    exact ⟨by simpa using s4,by rw [← d2,← d3,← d4]; rfl⟩
  obtain ⟨s1,d1⟩ := zero.other (σ := σ) (d := d) (session := session) (says ATTESTER (.ask .secret) [] fun secret _ => some secret)
    (xs := []) (y := d.secret) (by rfl) (Says.args _ zero _ _) rfl
  cases c : P.counted
  · simpa [opened,early,c,firstWords,filled] using fill s1 d1 rfl
  · obtain ⟨s2,d2⟩ := s1.other (σ := σ) (d := d) (session := session) (says NETWORK (.ask .mark) [.at 0] fun mark _ => some mark)
      (xs := [session]) (y := d.mark) (by rfl) ((Says.args _ s1 _ _).trans (by simp [pick])) rfl
    simpa [opened,early,c,firstWords,filled] using fill s2 (d2.trans d1) rfl

/-- The label read j names, and its index. -/
def named (j : Nat) : Nat := S.index d.coins P.labels j

/-- What is said after j reads, each answered with its label. -/
def words (j : Nat) : List (Option Message) :=
  firstWords S P d session ++ (List.range j).flatMap fun i =>
    [some (word 64 (named S P d i)), some (S.label d.secret (named S P d i))]

theorem words_succ (j : Nat) : words S P d session (j+1) =
    words S P d session j ++ [some (word 64 (named S P d j)), some (S.label d.secret (named S P d j))] := by
  simp [words,List.range_succ]

theorem length_words (j : Nat) : (words S P d session j).length = 5 + shift P + 2 * j := by
  induction j with
  | zero => cases cnt : P.counted <;> simp [words,firstWords,shift,cnt]
  | succ j ih => rw [words_succ,List.length_append,ih]; simp; omega

theorem words_wires (j : Nat) : pick (some session :: words S P d session j) (.at 1) = some d.secret ∧
    pick (some session :: words S P d session j) (.at (2 + shift P)) =
      some ((List.range P.labels).flatMap (S.label d.secret)) ∧
    pick (some session :: words S P d session j) (.at (4 + shift P)) = some d.coins := by
  refine ⟨pick_at _ _ _ ?_,pick_at _ _ _ ?_,pick_at _ _ _ ?_⟩ <;>
    cases cnt : P.counted <;> simp [words,firstWords,shift,cnt]

/-- What the prover is delivered through read j: the session id and the fill, then the fill and each index. -/
def heard (j : Nat) : List (List Message) :=
  [session, filled S P d] :: (List.range j).map fun i => [filled S P d, word 64 (named S P d i)]

/-- One read, when none was late before it and what follows it says its label: any prover. -/
theorem read_step (h : Log) (j : Nat) (timely : (d.times.take j).any (late P) = false)
    (spoken : Says h (words S P d session j)) (told : delivered PROVER h = heard S P d session j) :
    let h' := (readTurns S P j).foldl (lineTurn σ PROVER d.inputs session) h
    Says h' (words S P d session j ++ [some (word 64 (named S P d j)), σ (heard S P d session (j+1))]) ∧
      delivered PROVER h' = heard S P d session (j+1) := by
  obtain ⟨w1,w2,w4⟩ := words_wires S P d session j
  have prev : (nameTurn S P j).args session h =
      some (d.secret :: d.coins :: if j = 0 then [] else [S.label d.secret (named S P d (j-1))]) := by
    refine (Says.args _ spoken _ _).trans ?_
    cases j with
    | zero => simp [w1,w4]
    | succ i =>
      have last : pick (some session :: words S P d session (i+1)) (.back 0) =
          some (S.label d.secret (named S P d i)) := by
        rw [words_succ,pick_suffix _ _ _ 0 (by simp)]; simp
      simp [w1,w4,last]
  obtain ⟨one,same⟩ := spoken.other (σ := σ) (d := d) (session := session) (nameTurn S P j)
    (y := word 64 (named S P d j)) (by rfl) prev (by
      change (if (d.times.take j).any (late P) then some [] else if
        (if j = 0 then [] else [S.label d.secret (named S P d (j-1))]).all
          (· == S.label d.secret (S.index d.coins P.labels (j-1)))
        then some (word 64 (S.index d.coins P.labels j)) else none) = _
      by_cases zero : j = 0 <;> simp [timely,zero,named])
  have got : (answerTurn P).args session (lineTurn σ PROVER d.inputs session h (nameTurn S P j)) = some [filled S P d, word 64 (named S P d j)] := by
    have fill : pick (some session :: (words S P d session j ++ [some (word 64 (named S P d j))])) (.at (2 + shift P)) =
        some (filled S P d) := by
      refine pick_at _ _ _ ?_
      cases cnt : P.counted <;> simp [words,firstWords,shift,cnt,filled]
    have index : pick (some session :: (words S P d session j ++ [some (word 64 (named S P d j))])) (.back 0) =
        some (word 64 (named S P d j)) := by
      rw [pick_suffix _ _ _ 0 (by simp)]; simp
    exact (Says.args _ one _ _).trans (by simp [fill,index])
  dsimp only
  have run : (readTurns S P j).foldl (lineTurn σ PROVER d.inputs session) h =
    lineTurn σ PROVER d.inputs session
      (lineTurn σ PROVER d.inputs session h (nameTurn S P j)) (answerTurn P) := rfl
  rw [run]
  obtain ⟨two,now⟩ := one.prover (σ := σ) (d := d) (answerTurn P) (by rfl) got
  rw [same,told] at two now
  exact ⟨by simpa [heard,List.range_succ] using two,by rw [now]; simp [heard,List.range_succ]⟩

/-- What the server, as a prover, replies to what it is delivered at read j: its answer to the index named. -/
theorem Device.replies (z : Z) (j : Nat) (lt : j < P.reads) (width : ∀ i, (S.label d.secret i).length = P.bits)
    (small : ∀ i ≤ j, named S P d i < 2^64) : V.strategy P z (heard S P d session (j+1)) =
      some (V.answer (V.fill z ((List.range P.labels).map (S.label d.secret))) ((List.range j).map (named S P d))
        (named S P d j)) := by
  have indices : ((List.range j).map fun i => unword (word 64 (named S P d i))) = (List.range j).map (named S P d) :=
    List.map_congr_left fun i mem => unword_word (small i (Nat.le_of_lt (List.mem_range.mp mem)))
  simp [Device.strategy,heard,filled,table_labels P _ width,List.range_succ,unword_word (small j (Nat.le_refl j)),
    Function.comp_def,indices,Nat.succ_le_of_lt lt]

theorem pick_prefix (a : Option Message) (h h' : List (Option Message)) (pre : h <+: h') (i : Nat) (y : Option Message)
    (at_ : h[i]? = some y) : pick (a :: h') (.at (i+1)) = y := by
  obtain ⟨t,rfl⟩ := pre
  refine pick_at _ _ _ ?_
  rw [List.getElem?_cons_succ,List.getElem?_append_left (List.getElem?_eq_some_iff.mp at_).1,at_]

/-- **The join.** ONE execution of Core's graph, the prover a server, labels of `bits` bits, reads among
    the labels, below 2^64; no assumption. An accepted run is accepted in the count, on the attester's
    labels and reads, or the finder `findBreak` returns this run's forgery. -/
theorem joins (z : Z) (width : ∀ i, (S.label d.secret i).length = P.bits)
    (inside : ∀ j < P.reads, S.index d.coins P.labels j < min P.labels (2^64))
    (ok : verdict S P (V.strategy P z) PROVER d session = some [true]) :
    V.Accepted z ((List.range P.labels).map (S.label d.secret))
      ((List.range P.reads).map (S.index d.coins P.labels)) ∨
      (findBreak (V.strategy P z) S P d session).isSome = true := by
  obtain ⟨xs,reads,att⟩ := accepts_holds _ S P d session ok
  refine att.imp_left fun att => ?_
  have got := eq_map_some ((Says.args _ (before_says (V.strategy P z) S P d session) _ _).symm.trans reads)
  -- the attester's secret and coins, and the answers its record turn read
  have first : words S P d session 0 <+: said (before (V.strategy P z) S P d session) := by
    rw [before_eq]
    have := (opened_said (V.strategy P z) S P d session rfl).1.1
    simpa [words,this] using said_prefix (V.strategy P z) PROVER d.inputs session
      ((List.range P.reads).flatMap (readTurns S P)) (opened (V.strategy P z) S P d session)
  have secret : pick (some session :: said (before (V.strategy P z) S P d session)) (.at 1) = some d.secret :=
    pick_prefix _ _ _ first 0 _ (by simp [words,firstWords])
  have coins : pick (some session :: said (before (V.strategy P z) S P d session)) (.at (4 + shift P)) = some d.coins := by
    rw [show 4 + shift P = 3 + shift P + 1 by omega]
    exact pick_prefix _ _ _ first _ _ (by cases cnt : P.counted <;> simp [words,firstWords,shift,cnt])
  have ⟨timely,answers⟩ : lateRead P d.times = none ∧ ∀ j < P.reads,
      pick (some session :: said (before (V.strategy P z) S P d session)) (.at (7 + shift P + 2 * j)) =
        some (S.label d.secret (named S P d j)) := by
    have split : ∃ mark rest, xs = d.secret :: d.coins :: (mark ++ rest) ∧
        mark.length = (if P.counted then 1 else 0) ∧
        (List.range P.reads).map (fun j => pick (some session :: said (before (V.strategy P z) S P d session))
          (.at (7 + shift P + 2 * j))) = rest.map some := by
      cases cnt : P.counted
      · simp only [cnt,Bool.false_eq_true,↓reduceIte,List.map_cons,secret,coins,List.cons_append,List.nil_append,List.map_map] at got
        match xs, got with
        | s' :: c' :: rest, got =>
          simp only [List.map_cons,List.cons.injEq,Option.some.injEq] at got
          obtain ⟨rfl,rfl,got⟩ := got
          exact ⟨[],rest,rfl,rfl,got⟩
        | [_], got => simp at got
        | [], got => simp at got
      · simp only [cnt,↓reduceIte,List.map_cons,secret,coins,List.cons_append,List.nil_append,List.map_map] at got
        match xs, got with
        | s' :: c' :: m :: rest, got =>
          simp only [List.map_cons,List.cons.injEq,Option.some.injEq] at got
          obtain ⟨rfl,rfl,-,got⟩ := got
          exact ⟨[m],rest,rfl,rfl,got⟩
        | [_,_], got => simp at got
        | [_], got => simp at got
        | [], got => simp at got
    obtain ⟨mark,rest,rfl,len,said_⟩ := split
    have drop : (if P.counted then (mark ++ rest).tail else mark ++ rest) = rest := by
      cases cnt : P.counted <;> simp only [cnt,Bool.false_eq_true,↓reduceIte] at len ⊢
      · rw [List.length_eq_zero_iff.mp len]; rfl
      · obtain ⟨m,rfl⟩ := List.length_eq_one_iff.mp len; rfl
    obtain ⟨timely,ans⟩ := att
    refine ⟨timely,fun j lt => ?_⟩
    rw [drop] at ans
    simp only [answered,Bool.and_eq_true,List.all_eq_true,List.mem_range,beq_iff_eq] at ans
    have at_ := congrArg (·[j]?) said_
    simp only [List.getElem?_map,List.getElem?_range lt,ans.2 j lt,Option.map_some,Option.some.injEq] at at_
    exact at_
  have early : ∀ j ≤ P.reads, (d.times.take j).any (late P) = false := by
    intro j le
    simp only [lateRead,List.findIdx?_eq_none_iff] at timely
    rw [List.any_eq_false]
    intro st mem
    have sub : st ∈ d.times.take P.reads := by
      rw [← List.take_append_drop j (d.times.take P.reads),List.take_take,Nat.min_eq_left le]
      exact List.mem_append_left _ mem
    simp [timely st sub]
  have small : ∀ j < P.reads, named S P d j < 2^64 := fun j lt => by have := inside j lt; unfold named; omega
  have run : ∀ j ≤ P.reads,
      let h := ((List.range j).flatMap (readTurns S P)).foldl (lineTurn (V.strategy P z) PROVER d.inputs session)
        (opened (V.strategy P z) S P d session)
      Says h (words S P d session j) ∧
      delivered PROVER h = heard S P d session j ∧
      ∀ i < j, V.answer (V.fill z ((List.range P.labels).map (S.label d.secret))) ((List.range i).map (named S P d))
        (named S P d i) = S.label d.secret (named S P d i) := by
    intro j
    induction j with
    | zero =>
      intro _
      obtain ⟨s,h⟩ := opened_said (V.strategy P z) S P d session rfl
      exact ⟨by simpa [words] using s,by simpa [Constructions.Wipe.heard] using h,by simp⟩
    | succ j ih =>
      intro le
      obtain ⟨spoken,heard,past⟩ := ih (by omega)
      have next := read_step (V.strategy P z) S P d session _ j (early j (by omega)) spoken heard
      rw [V.replies S P d session z j le width fun i lt => small i (by omega)] at next
      simp only [← List.foldl_append] at next
      have grow : (List.range j).flatMap (readTurns S P) ++ readTurns S P j =
          (List.range (j+1)).flatMap (readTurns S P) := by simp [List.range_succ]
      rw [grow] at next
      obtain ⟨spoken',heard'⟩ := next
      have pre : said (((List.range (j+1)).flatMap (readTurns S P)).foldl (lineTurn (V.strategy P z) PROVER d.inputs session)
          (opened (V.strategy P z) S P d session)) <+: said (before (V.strategy P z) S P d session) := by
        obtain ⟨t,all⟩ : ∃ t, List.range P.reads = List.range (j+1) ++ t :=
          ⟨(List.range P.reads).drop (j+1),by
            rw [← List.take_append_drop (j+1) (List.range P.reads),List.take_range,Nat.min_eq_left le]; simp⟩
        rw [before_eq,all,List.flatMap_append,List.foldl_append]
        exact said_prefix ..
      have is := answers j le
      rw [show 7 + shift P + 2 * j = (6 + shift P + 2 * j) + 1 by omega,
        pick_prefix _ _ _ pre (6 + shift P + 2 * j) _ (by
          rw [spoken'.1,List.getElem?_append_right (by rw [length_words]; omega),length_words,
            show 6 + shift P + 2 * j - (5 + shift P + 2 * j) = 1 by omega]
          rfl)] at is
      have is := Option.some.inj is
      refine ⟨by rw [is,← words_succ] at spoken'; exact spoken',heard',fun i lt => ?_⟩
      rcases Nat.lt_succ_iff_lt_or_eq.mp lt with lt | rfl
      · exact past i lt
      · exact is
  obtain ⟨-,-,all⟩ := run P.reads (Nat.le_refl _)
  intro j i at_
  have lt : j < P.reads := by have := (List.getElem?_eq_some_iff.mp at_).1; simpa using this
  have eq : i = named S P d j := by simpa [lt,named] using at_.symm
  subst eq
  have bound : named S P d j < P.labels := by have := inside j lt; unfold named; omega
  rw [← List.map_take,List.take_range,Nat.min_eq_left (Nat.le_of_lt lt)]
  simp only [List.getElem?_map,List.getElem?_range bound,Option.map_some]
  exact congrArg some (all j lt)

end Constructions.Wipe
