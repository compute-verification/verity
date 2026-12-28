import constructions.Wipe.Sound
import constructions.Wipe.Count

/-! The server of the count as a prover on Core's graph, and the join: a run it is accepted in is one
    the count counts. ONE execution. -/
set_option autoImplicit false
namespace Constructions.Wipe
open Verity Rounds Rounds.Execution

variable {Z K : Type} (V : Server Z K)

/-- The labels of a fill, by index. -/
def table (P : Params) (fill : Message) : List Message :=
  (List.range P.labels).map fun i => (fill.drop (i * P.bits)).take P.bits

/-- The prover a server with prior content z is, on Core's graph: it acknowledges the fill, answers
    each index from what it holds when the fill ends and the indices so far, and relays the record
    and the signature. Its turns are delivered the session id and the fill, then the fill and an index. -/
def Server.strategy (P : Params) (z : Z) : Strategy := fun d =>
  match d with
  | [] => none
  | first :: reads =>
    let indices := reads.map fun xs => unword (xs.getD 1 [])
    if reads.isEmpty then some []
    else if reads.length ≤ P.reads then
      some (V.answer (V.fill z (table P (first.getD 1 []))) indices.dropLast (indices.getLastD 0))
    else d.getLast?.bind List.head?

theorem unword_word : ∀ (w n : Nat), n < 2^w → unword (word w n) = n
  | 0, n, h => by simp at h; subst h; rfl
  | w+1, n, h => by
    have ih := unword_word w (n / 2) (by rw [Nat.pow_succ] at h; omega)
    have tail : word (w+1) n = n.testBit 0 :: word w (n / 2) := by
      simp [word,List.range_succ_eq_map,Function.comp_def,Nat.testBit_succ]
    rw [tail]
    change 2 * unword (word w (n/2)) + _ = n
    rw [ih,Nat.testBit_zero]
    rcases Nat.mod_two_eq_zero_or_one n with e | e <;> simp [e] <;> omega

theorem length_word (w n : Nat) : (word w n).length = w := by simp [word]

/-- The labels of the attester's fill are the labels it made. -/
theorem table_labels (P : Params) (label : Nat → Message) (width : ∀ i, (label i).length = P.bits) :
    table P ((List.range P.labels).flatMap label) = (List.range P.labels).map label := by
  have cut : ∀ (n i s : Nat), i < n →
      ((((List.range' s n).flatMap label).drop (i * P.bits)).take P.bits) = label (s+i) := by
    intro n
    induction n with
    | zero => intro i s h; omega
    | succ n ih =>
      intro i s h
      rw [List.range'_succ,List.flatMap_cons]
      cases i with
      | zero => simp [← width s]
      | succ i =>
        have : (i+1) * P.bits = (label s).length + i * P.bits := by rw [width,Nat.succ_mul,Nat.add_comm]
        rw [this,← List.drop_drop,List.drop_left,ih i (s+1) (by omega)]
        congr 1; omega
  unfold table
  apply List.map_congr_left
  intro i mem
  rw [List.range_eq_range',cut _ i 0 (List.mem_range.mp mem),Nat.zero_add]

variable {I : Inputs} (σ : Strategy) (p : Party) (input : Nat → Provider I Id) (x : Option Message)

theorem said_prefix (ts : List (Turn I)) : ∀ h : Log, said h <+: said (ts.foldl (step σ p input x) h) := by
  induction ts with
  | nil => exact fun h => List.prefix_refl _
  | cons t ts ih =>
    intro h
    exact (List.prefix_append _ _).trans ((said_step σ p input x h t) ▸ ih _)

theorem delivered_step (h : Log) (t : Turn I) (xs : List Message) (got : args x h t = some xs) :
    delivered p (step σ p input x h t) = delivered p h ++ (if t.action.party = p then [xs] else []) := by
  simp only [step,Strategy.record,StateT.run,Strategy.delivered_append,got]
  by_cases c : t.action.party = p <;> simp [delivered,c]

theorem pick_at (ms : List (Option Message)) (i : Nat) (a : Option Message) (at_ : ms[i]? = some a) :
    pick ms (.at i) = a := by
  have lt := (List.getElem?_eq_some_iff.mp at_).1
  rw [pick,Nat.mod_eq_of_lt lt,at_]; rfl

variable (S : Scheme) (P : Params) (d : Device) (session : Message)

/-- What is said through the attester's commitment to its coins. -/
def firstWords : List (Option Message) :=
  [some d.secret] ++ (if P.counted then [some d.mark] else []) ++
    [some ((List.range P.labels).flatMap (S.label d.secret)), some [], some d.coins, some (S.commit session d.coins)]

/-- The log through the attester's commitment to its coins. -/
def opened : Log := (early S P ++
  [turn ATTESTER (.ask .coins) [.back 0] fun coins _ => some coins,
   turn ATTESTER .none [.at 0, .back 0] fun _ xs => match xs with
      | [session, coins] => some (S.commit session coins)
      | _ => none]).foldl (step σ PROVER d.inputs (some session)) []

theorem before_eq : before σ S P d session =
    ((List.range P.reads).flatMap (readTurns S P)).foldl (step σ PROVER d.inputs (some session)) (opened σ S P d session) := by
  rw [before,opening,List.foldl_append]; rfl

private theorem pure_id {α : Type} (a : α) : (pure a : Id α) = a := rfl

theorem opened_said (z : Z) :
    said (opened (V.strategy P z) S P d session) = firstWords S P d session ∧
      delivered PROVER (opened (V.strategy P z) S P d session) =
        [[session, (List.range P.labels).flatMap (S.label d.secret)]] := by
  rcases P with ⟨_,_,_,_,_,c,_,_⟩
  cases c <;> exact ⟨rfl,rfl⟩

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

/-- One read, when none was late before it and what follows it says its label. -/
theorem read_step (z : Z) (h : Log) (j : Nat) (lt : j < P.reads)
    (width : ∀ i, (S.label d.secret i).length = P.bits) (small : named S P d j < 2^64)
    (timely : (d.times.take j).any (late P) = false)
    (spoken : said h = words S P d session j)
    (heard : delivered PROVER h = [session, (List.range P.labels).flatMap (S.label d.secret)] ::
      (List.range j).map fun i => [(List.range P.labels).flatMap (S.label d.secret), word 64 (named S P d i)])
    (small' : ∀ i < j, named S P d i < 2^64) :
    let h' := (readTurns S P j).foldl (step (V.strategy P z) PROVER d.inputs (some session)) h
    let a := V.answer (V.fill z ((List.range P.labels).map (S.label d.secret))) ((List.range j).map (named S P d))
      (named S P d j)
    said h' = words S P d session j ++ [some (word 64 (named S P d j)), some a] ∧
      delivered PROVER h' = [session, (List.range P.labels).flatMap (S.label d.secret)] ::
        (List.range (j+1)).map fun i => [(List.range P.labels).flatMap (S.label d.secret), word 64 (named S P d i)] := by
  obtain ⟨w1,w2,w4⟩ := words_wires S P d session j
  have prev : args (some session) h (nameTurn S P j) =
      some (d.secret :: d.coins :: if j = 0 then [] else [S.label d.secret (named S P d (j-1))]) := by
    cases j with
    | zero => simp [args,nameTurn,turn,spoken,w1,w4]
    | succ i =>
      have last : pick (some session :: words S P d session (i+1)) (.back 0) =
          some (S.label d.secret (named S P d i)) := by
        rw [words_succ,pick_suffix _ _ _ 0 (by simp)]; simp
      simp [args,nameTurn,turn,spoken,w1,w4,last]
  have asked : reply (V.strategy P z) PROVER d.inputs (some session) h (nameTurn S P j) =
      some (word 64 (named S P d j)) := by
    rw [reply_other _ _ _ _ _ _ (by rfl),prev]
    change (if (d.times.take j).any (late P) then some [] else if
      (if j = 0 then [] else [S.label d.secret (named S P d (j-1))]).all
        (· == S.label d.secret (S.index d.coins P.labels (j-1)))
      then some (word 64 (S.index d.coins P.labels j)) else none) = _
    by_cases zero : j = 0 <;> simp [timely,zero,named]
  have one : said (step (V.strategy P z) PROVER d.inputs (some session) h (nameTurn S P j)) =
      words S P d session j ++ [some (word 64 (named S P d j))] := by rw [said_step,asked,spoken]
  have same : delivered PROVER (step (V.strategy P z) PROVER d.inputs (some session) h (nameTurn S P j)) =
      delivered PROVER h := by
    rw [delivered_step _ _ _ _ _ _ _ prev]; simp [nameTurn,turn,ATTESTER,PROVER]
  have got : args (some session) (step (V.strategy P z) PROVER d.inputs (some session) h (nameTurn S P j))
      (answerTurn P) = some [(List.range P.labels).flatMap (S.label d.secret), word 64 (named S P d j)] := by
    have fill : pick (some session :: (words S P d session j ++ [some (word 64 (named S P d j))])) (.at (2 + shift P)) =
        some ((List.range P.labels).flatMap (S.label d.secret)) := by
      refine pick_at _ _ _ ?_
      cases cnt : P.counted <;> simp [words,firstWords,shift,cnt]
    have index : pick (some session :: (words S P d session j ++ [some (word 64 (named S P d j))])) (.back 0) =
        some (word 64 (named S P d j)) := by
      rw [pick_suffix _ _ _ 0 (by simp)]; simp
    simp [args,answerTurn,turn,one,fill,index]
  dsimp only
  have run : (readTurns S P j).foldl (step (V.strategy P z) PROVER d.inputs (some session)) h =
    step (V.strategy P z) PROVER d.inputs (some session)
      (step (V.strategy P z) PROVER d.inputs (some session) h (nameTurn S P j)) (answerTurn P) := rfl
  rw [run]
  constructor
  · rw [said_step,one,reply_self _ _ _ _ _ _ (by rfl),got,same,heard]
    have indices : ((List.range j).map fun i => unword (word 64 (named S P d i))) = (List.range j).map (named S P d) :=
      List.map_congr_left fun i mem => unword_word 64 _ (small' i (List.mem_range.mp mem))
    simp [Server.strategy,table_labels P _ width,unword_word 64 _ small,Function.comp_def,indices,
      Nat.succ_le_of_lt lt]
  · rw [delivered_step _ _ _ _ _ _ _ got,same,heard]
    simp [answerTurn,turn,List.range_succ]

theorem pick_prefix (a : Option Message) (h h' : List (Option Message)) (pre : h <+: h') (i : Nat) (y : Option Message)
    (at_ : h[i]? = some y) : pick (a :: h') (.at (i+1)) = y := by
  obtain ⟨t,rfl⟩ := pre
  refine pick_at _ _ _ ?_
  rw [List.getElem?_cons_succ,List.getElem?_append_left (List.getElem?_eq_some_iff.mp at_).1,at_]

/-- **The join.** ONE execution of Core's graph against the prover a server is, with labels of `bits`
    bits and reads among the labels, below 2^64. If the run is accepted, every read was answered, on
    the table of the attester's labels, with its label, so the server is accepted in the count; or the
    prover relayed a forgery in this run. No assumption; the break is returned. -/
theorem joins (z : Z) (width : ∀ i, (S.label d.secret i).length = P.bits)
    (inside : ∀ j < P.reads, S.index d.coins P.labels j < min P.labels (2^64))
    (ok : verdict S P (V.strategy P z) PROVER d session = some [true]) :
    V.Accepted z ((List.range P.labels).map (S.label d.secret))
      ((List.range P.reads).map (S.index d.coins P.labels)) ∨ Forged (V.strategy P z) S P d session := by
  obtain ⟨xs,reads,att⟩ := accepted_attested _ S P d session ok
  refine att.imp_left fun att => ?_
  have got := mapM_some _ _ reads
  -- the attester's secret and coins, and the answers its record turn read
  have first : words S P d session 0 <+: said (before (V.strategy P z) S P d session) := by
    rw [before_eq]
    have := (opened_said V S P d session z).1
    simpa [words,this] using said_prefix (V.strategy P z) PROVER d.inputs (some session)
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
      · simp only [recordTurn,turn,cnt,Bool.false_eq_true,↓reduceIte,List.map_cons,secret,coins,List.cons_append,List.nil_append,List.map_map] at got
        match xs, got with
        | s' :: c' :: rest, got =>
          simp only [List.map_cons,List.cons.injEq,Option.some.injEq] at got
          obtain ⟨rfl,rfl,got⟩ := got
          exact ⟨[],rest,rfl,rfl,got⟩
        | [_], got => simp at got
        | [], got => simp at got
      · simp only [recordTurn,turn,cnt,↓reduceIte,List.map_cons,secret,coins,List.cons_append,List.nil_append,List.map_map] at got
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
      let h := ((List.range j).flatMap (readTurns S P)).foldl (step (V.strategy P z) PROVER d.inputs (some session))
        (opened (V.strategy P z) S P d session)
      said h = words S P d session j ∧
      delivered PROVER h = [session, (List.range P.labels).flatMap (S.label d.secret)] ::
        ((List.range j).map fun i => [(List.range P.labels).flatMap (S.label d.secret), word 64 (named S P d i)]) ∧
      ∀ i < j, V.answer (V.fill z ((List.range P.labels).map (S.label d.secret))) ((List.range i).map (named S P d))
        (named S P d i) = S.label d.secret (named S P d i) := by
    intro j
    induction j with
    | zero =>
      intro _
      obtain ⟨s,h⟩ := opened_said V S P d session z
      exact ⟨by simpa [words] using s,by simpa using h,by simp⟩
    | succ j ih =>
      intro le
      obtain ⟨spoken,heard,past⟩ := ih (by omega)
      have next := read_step V S P d session z _ j le width (small j le) (early j (by omega)) spoken heard
        fun i lt => small i (by omega)
      simp only [← List.foldl_append] at next
      have grow : (List.range j).flatMap (readTurns S P) ++ readTurns S P j =
          (List.range (j+1)).flatMap (readTurns S P) := by simp [List.range_succ]
      rw [grow] at next
      obtain ⟨spoken',heard'⟩ := next
      have pre : said (((List.range (j+1)).flatMap (readTurns S P)).foldl (step (V.strategy P z) PROVER d.inputs (some session))
          (opened (V.strategy P z) S P d session)) <+: said (before (V.strategy P z) S P d session) := by
        obtain ⟨t,all⟩ : ∃ t, List.range P.reads = List.range (j+1) ++ t :=
          ⟨(List.range P.reads).drop (j+1),by
            rw [← List.take_append_drop (j+1) (List.range P.reads),List.take_range,Nat.min_eq_left le]; simp⟩
        rw [before_eq,all,List.flatMap_append,List.foldl_append]
        exact said_prefix ..
      have is := answers j le
      rw [show 7 + shift P + 2 * j = (6 + shift P + 2 * j) + 1 by omega,
        pick_prefix _ _ _ pre (6 + shift P + 2 * j) _ (by
          rw [spoken',List.getElem?_append_right (by rw [length_words]; omega),length_words,
            show 6 + shift P + 2 * j - (5 + shift P + 2 * j) = 1 by omega]
          rfl)] at is
      have is := Option.some.inj is
      refine ⟨by rw [spoken',is,words_succ],heard',fun i lt => ?_⟩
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
