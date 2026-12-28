import constructions.ForcedReads.Sound
import constructions.ForcedReads.Count

/-! The device as a prover of Core's graph, for any declared events.

    A device (any functions: what it retains, its calls, its digests) induces a `Strategy` on one
    execution's memory and H. The messages of that strategy's run are a script that follows from the
    events; the verifier's check on the script is its check of the openings against the reads. The join:
    if the run is accepted and no collision is opened, every sampled read carries the right digest. -/
set_option autoImplicit false
namespace Verity.ForcedReads
open Rounds Rounds.Execution Verity.PoUS

/-! The wire. -/

private theorem unword_bits (k : Nat) : ∀ x : Nat, unword ((List.range k).map x.testBit) = x % 2^k := by
  induction k with
  | zero => intro x; simp [unword,Nat.mod_one]
  | succ k ih =>
    intro x
    have shift : (List.range k).map (x.testBit ∘ Nat.succ) = (List.range k).map (x/2).testBit :=
      List.map_congr_left fun i _ => by simp [Nat.testBit_succ]
    have low : (x.testBit 0).toNat = x % 2 := by
      rw [Nat.testBit_zero]; rcases Nat.mod_two_eq_zero_or_one x with h | h <;> simp [h]
    rw [List.range_succ_eq_map,List.map_cons,List.map_map,shift]
    show 2 * unword ((List.range k).map (x/2).testBit) + (x.testBit 0).toNat = _
    rw [ih,low,Nat.pow_succ,Nat.mul_comm (2^k),Nat.mod_mul]
    omega

theorem unword_word {w x : Nat} (lt : x < 2^w) : unword (word w x) = x := by
  rw [word,unword_bits,Nat.mod_eq_of_lt lt]

/-- A message the wire carries at width w: w is positive and every word is below 2^w. -/
def Wire (w : Nat) (m : List Nat) : Prop := 0 < w ∧ ∀ x ∈ m, x < 2^w

private theorem decN_enc (w : Nat) (pos : 0 < w) : ∀ (ws : List Nat) (f : Nat), (∀ x ∈ ws, x < 2^w) →
    ws.length ≤ f → decN w f (enc w ws) = ws
  | [], f, _, _ => by cases f <;> rfl
  | x :: ws, f+1, small, le => by
    have len : (word w x).length = w := by simp [word]
    have e : enc w (x :: ws) = word w x ++ enc w ws := rfl
    obtain ⟨b,bs,cons⟩ := List.exists_cons_of_ne_nil (l := word w x ++ enc w ws) fun h => by
      have := congrArg List.length h
      simp [len] at this
      omega
    have step : decN w (f+1) (b :: bs) = unword ((b :: bs).take w) :: decN w f ((b :: bs).drop w) := rfl
    rw [e,cons,step,← cons,List.take_left' len,List.drop_left' len,unword_word (small x (by simp)),
      decN_enc w pos ws f (fun y m => small y (by simp [m])) (by simpa using le)]

/-- A message of w-bit words is read back as sent. -/
theorem dec_enc {w : Nat} {ws : List Nat} (fit : Wire w ws) : dec w (enc w ws) = ws :=
  decN_enc w fit.1 ws _ fit.2 (by
    have : ∀ ws : List Nat, (enc w ws).length = w * ws.length := fun ws => by
      induction ws with
      | nil => rfl
      | cons x ws ih => show (word w x ++ enc w ws).length = _; simp [word,ih,Nat.mul_succ]; omega
    rw [this]
    exact Nat.le_mul_of_pos_left _ fit.1)

/-- The messages on the wire, each at its own width. -/
def encs (wd : List Nat) (L : List (List Nat)) : List Message := L.mapIdx fun i m => enc (wd.getD i 0) m

/-- Every message is one the wire carries at its width. -/
def Fits (wd : List Nat) (L : List (List Nat)) : Prop := ∀ i m, L[i]? = some m → Wire (wd.getD i 0) m

theorem length_encs (wd : List Nat) (L : List (List Nat)) : (encs wd L).length = L.length := by simp [encs]

theorem encs_concat (wd : List Nat) (L : List (List Nat)) (m : List Nat) :
    encs wd (L ++ [m]) = encs wd L ++ [enc (wd.getD L.length 0) m] := by simp [encs,List.mapIdx_append]

/-- Messages that fit are read back as sent. -/
theorem decs_encs {wd : List Nat} {L : List (List Nat)} (fits : Fits wd L) : decs wd (encs wd L) = L := by
  apply List.ext_getElem?
  intro i
  simp only [decs,encs,List.getElem?_mapIdx,Option.map_map]
  cases h : L[i]? with
  | none => rfl
  | some m => simpa using dec_enc (fits i m h)

theorem Fits.concat {wd : List Nat} {L : List (List Nat)} {m : List Nat} (fits : Fits wd L)
    (fit : Wire (wd.getD L.length 0) m) : Fits wd (L ++ [m]) := fun i m' at_ => by
  by_cases lt : i < L.length
  · exact fits i m' (by rwa [List.getElem?_append_left lt] at at_)
  · rw [List.getElem?_append_right (by omega)] at at_
    have : i = L.length := by
      rcases Nat.lt_or_ge (i - L.length) 1 with h | h
      · omega
      · rw [List.getElem?_eq_none (by simpa using h)] at at_; cases at_
    subst this
    simp only [Nat.sub_self,List.getElem?_cons_zero,Option.some.injEq] at at_
    exact at_ ▸ fit

/-- The bits that hold a number below N: the least w ≥ 1 with N ≤ 2^w. -/
def width (N : Nat) : Nat := (N-1).log2 + 1

theorem le_width (N : Nat) : N ≤ 2^(width N) := by
  have := Nat.lt_log2_self (n := N-1)
  unfold width; omega

theorem fits_width {N x : Nat} (lt : x < N) : Wire (width N) [x] :=
  ⟨Nat.succ_pos _,fun y mem => by
    rw [List.mem_singleton.mp mem]; exact Nat.lt_of_lt_of_le lt (le_width N)⟩

/-- A commitment of C bits: any function, cut to C bits. -/
def cut (C : Nat) (commit : Nat → Nat → Nat) (B salt : Nat) : Nat := commit B salt % 2^C

theorem fits_cut (C : Nat) (ws : List Nat) : Wire (width (2^C)) (ws.map (· % 2^C)) :=
  ⟨Nat.succ_pos _,fun y mem => by
    obtain ⟨x,_,rfl⟩ := List.mem_map.mp mem
    exact Nat.lt_of_lt_of_le (Nat.mod_lt _ (Nat.pow_pos (by decide))) (le_width _)⟩

/-- **The widths**: the least that hold a block's index below N, a key and a seed below R, a digest
    below D and a sample coin below `coins`, with commitments of C bits and words opened of O bits. -/
def wire (N R D C O coins : Nat) : Widths :=
  { index := width N, commitment := width (2^C), key := width R, seed := width R, digest := width D, coin := width coins,
    opening := width (2^O) }

/-! A prover that answers from the messages so far, and its run. -/

/-- The strategy that sends `answer` of the words of every message so far, each message at its width. -/
def scripted (wd : List Nat) (answer : List (List Nat) → List Nat) : Strategy :=
  fun d => d.getLast?.bind fun xs => some (encAt wd xs.tail (answer (decs wd xs.tail)))

/-- The messages L follow the messages `pre` in the run, for turns given as (the prover's?, its width):
    each prover's message is `answer` of those before it, each coin is the verifier's next, and the wire
    carries each at its width. -/
def Follows (answer : List (List Nat) → List Nat) (ω : Nat → Nat) :
    List (List Nat) → Nat → List (Bool × Nat) → List (List Nat) → Prop
  | _, _, [], [] => True
  | pre, k, (true,w) :: bs, m :: L => answer pre = m ∧ Wire w m ∧ Follows answer ω (pre ++ [m]) k bs L
  | pre, k, (false,w) :: bs, m :: L => m = [ω k] ∧ Wire w m ∧ Follows answer ω (pre ++ [m]) (k+1) bs L
  | _, _, _, _ => False

/-- The turns of a run with their widths. -/
def wturns (W : Widths) (events : List Event) : List (Bool × Nat) :=
  events.flatMap (fun e => e.turns.zip (e.widths W)) ++ [(false,W.coin),(true,W.opening)]

theorem wturns_fst (W : Widths) (events : List Event) : (wturns W events).map Prod.fst = turns events := by
  simp only [wturns,turns,List.map_append,List.map_flatMap]
  congr 1
  induction events with
  | nil => rfl
  | cons e es ih => rw [List.flatMap_cons,List.flatMap_cons,ih]; cases e <;> rfl

theorem wturns_snd (W : Widths) (events : List Event) : (wturns W events).map Prod.snd = widths W events := by
  simp only [wturns,widths,List.map_append,List.map_flatMap]
  congr 1
  induction events with
  | nil => rfl
  | cons e es ih => rw [List.flatMap_cons,List.flatMap_cons,ih]; cases e <;> rfl

private theorem drop_cons {A : Type} {l : List A} {k : Nat} {a : A} {r : List A} (d : A) (h : l.drop k = a :: r) :
    l.getD k d = a ∧ l.drop (k+1) = r := by
  refine ⟨?_,by rw [← List.drop_drop,h]; rfl⟩
  have : (l.drop k)[0]? = l[k]? := by rw [List.getElem?_drop]; rfl
  rw [List.getD_eq_getElem?_getD,← this,h]; rfl

theorem Follows.fits {wd : List Nat} {answer : List (List Nat) → List Nat} {ω : Nat → Nat} : ∀ {bs : List (Bool × Nat)}
    {pre L : List (List Nat)} {k : Nat}, Follows answer ω pre k bs L → wd.drop pre.length = bs.map Prod.snd →
    Fits wd pre → Fits wd (pre ++ L)
  | [], _, [], _, _, _, fits => by simpa using fits
  | [], _, _ :: _, _, a, _, _ => a.elim
  | (true,_) :: _, _, [], _, a, _, _ => a.elim
  | (false,_) :: _, _, [], _, a, _, _ => a.elim
  | (true,w) :: _, pre, m :: L, _, a, at_, fits => by
    obtain ⟨hw,rest⟩ := drop_cons 0 at_
    have := Follows.fits a.2.2 (by simpa using rest) (fits.concat (hw ▸ a.2.1))
    rwa [List.append_assoc] at this
  | (false,w) :: _, pre, m :: L, _, a, at_, fits => by
    obtain ⟨hw,rest⟩ := drop_cons 0 at_
    have := Follows.fits a.2.2 (by simpa using rest) (fits.concat (hw ▸ a.2.1))
    rwa [List.append_assoc] at this

private theorem mapM_some {A : Type} : ∀ l : List A, (l.map some).mapM id = some l
  | [] => rfl
  | a :: l => by simp [List.mapM_cons,mapM_some l]

/-- **The run of a scripted prover.** If L follows, the log's messages are L, as sent. ONE execution. -/
theorem follows_said (S : Scheme) (events : List Event) (answer : List (List Nat) → List Nat) (ω : Nat → Nat) :
    ∀ (bs : List (Bool × Nat)) (L pre : List (List Nat)) (h : Log), h.length = pre.length →
      (widths S.widths events).drop pre.length = bs.map Prod.snd →
      said h = (encs (widths S.widths events) pre).map some →
      Fits (widths S.widths events) pre →
      Follows answer ω pre (nextTurn h "verifier") bs L →
      said ((moves S events (bs.map Prod.fst)).foldl
          (turn (scripted (widths S.widths events) answer) "prover" (coins ω)) h) =
        (encs (widths S.widths events) (pre ++ L)).map some
  | [], [], pre, h, _, _, inv, _, _ => by simpa [moves] using inv
  | [], _ :: _, _, _, _, _, _, _, f => f.elim
  | (true,_) :: _, [], _, _, _, _, _, _, f => f.elim
  | (false,_) :: _, [], _, _, _, _, _, _, f => f.elim
  | (true,w) :: bs, m :: L, pre, h, len, at_, inv, fits, f => by
    obtain ⟨hw,rest⟩ := drop_cons 0 at_
    have args : (some [] :: said h).mapM id = some ([] :: encs (widths S.widths events) pre) := by
      rw [inv]; exact mapM_some ([] :: encs (widths S.widths events) pre)
    have rep : reply (scripted (widths S.widths events) answer) "prover" (coins ω) h (proverTurn S events "prover") =
        some (enc ((widths S.widths events).getD pre.length 0) m) := by
      simp [reply,StateT.run,record_fst,args,proverTurn,scripted,decs_encs fits,f.1,encAt,length_encs]
    have next := follows_said S events answer ω bs L (pre ++ [m])
      (turn (scripted (widths S.widths events) answer) "prover" (coins ω) h (proverTurn S events "prover"))
      (by simp [turn_eq,len]) (by simpa using rest)
      (by rw [said_turn,rep,inv,encs_concat]; simp)
      (fits.concat (hw ▸ f.2.1))
      (by
        have : nextTurn (turn (scripted (widths S.widths events) answer) "prover" (coins ω) h
            (proverTurn S events "prover")) "verifier" = nextTurn h "verifier" := by
          simp [turn_eq,nextTurn,List.countP_append,args,proverTurn]
        rw [this]; exact f.2.2)
    simpa [moves] using next
  | (false,w) :: bs, m :: L, pre, h, len, at_, inv, fits, f => by
    obtain ⟨hw,rest⟩ := drop_cons 0 at_
    have args : (some [] :: said h).mapM id = some ([] :: encs (widths S.widths events) pre) := by
      rw [inv]; exact mapM_some ([] :: encs (widths S.widths events) pre)
    have rep : reply (scripted (widths S.widths events) answer) "prover" (coins ω) h
        (coinTurn (widths S.widths events) "verifier") =
        some (enc ((widths S.widths events).getD pre.length 0) m) := by
      simp [reply,StateT.run,record_fst,args,coinTurn,Action.respond,PrivateInput.respond,coins,f.1,enc,word,
        Functor.map,len]
    have next := follows_said S events answer ω bs L (pre ++ [m])
      (turn (scripted (widths S.widths events) answer) "prover" (coins ω) h (coinTurn (widths S.widths events) "verifier"))
      (by simp [turn_eq,len]) (by simpa using rest)
      (by rw [said_turn,rep,inv,encs_concat]; simp)
      (fits.concat (hw ▸ f.2.1))
      (by
        have : nextTurn (turn (scripted (widths S.widths events) answer) "prover" (coins ω) h
            (coinTurn (widths S.widths events) "verifier")) "verifier" = nextTurn h "verifier" + 1 := by
          simp [turn_eq,nextTurn,List.countP_append,args,coinTurn]
        rw [this]; exact f.2.2)
    simpa [moves] using next

/-- **An accepted run of a scripted prover passes the check on its script.** ONE execution. -/
theorem scripted_accepted (S : Scheme) (events : List Event) (answer : List (List Nat) → List Nat)
    (ω : Nat → Nat) (L : List (List Nat)) (follows : Follows answer ω [] 0 (wturns S.widths events) L)
    (ok : verdict S events (scripted (widths S.widths events) answer) ω = some [true]) :
    accepts S events L = true := by
  obtain ⟨ms,said,pass⟩ := accepted S events (scripted (widths S.widths events) answer) ω ok
  have run := follows_said S events answer ω (wturns S.widths events) L [] [] rfl
    (by simp [wturns_snd]) rfl (fun i m h => by simp at h) follows
  have fits : Fits (widths S.widths events) L := by
    simpa using follows.fits (wd := widths S.widths events) (by simp [wturns_snd]) (fun i m h => by simp at h)
  rw [wturns_fst] at run
  rw [transcript,logAt,List.take_length,run,List.nil_append,mapM_some] at said
  rw [← Option.some.inj said,decs_encs fits] at pass
  exact pass

/-! The declared events and the keys they put each read under. -/

/-- What the events so far fix: each block's key in use, as the number among the writes and re-keys of
    the one that drew it (newest first), and for each read so far the key it is under. -/
abbrev Keys := List (Nat × Nat) × List Nat

/-- One event more. Read r names block `blk r`. -/
def track (blk : Nat → Nat) (st : Keys) : Event → Keys
  | .write j | .rekey j => ((j,st.1.length) :: st.1,st.2)
  | .read => (st.1,st.2 ++ [(st.1.lookup (blk st.2.length)).getD 0])

/-- The key read r is under: the number, among the writes and re-keys, of the one that drew it. -/
def keyUnder (events : List Event) (blk : Nat → Nat) (r : Nat) : Nat :=
  ((events.foldl (track blk) ([],[])).2[r]?).getD 0

theorem length_tracked (blk : Nat → Nat) : ∀ (es : List Event) (st : Keys),
    (es.foldl (track blk) st).2.length = st.2.length + es.count .read
  | [], st => by simp
  | e :: es, st => by
    rw [List.foldl_cons,length_tracked blk es,List.count_cons]
    cases e <;> simp [track] <;> omega

/-- The word that is the key of block j's key number k: the number of the first read under it, and 0
    when no read is (nothing is checked under such a key). What is random about a key is the encoding
    of the reads under it. -/
def firstUnder (events : List Event) (blk : Nat → Nat) (R j k : Nat) : Nat :=
  ((List.range R).find? fun r => blk r == j && keyUnder events blk r == k).getD 0

theorem firstUnder_read (events : List Event) (blk : Nat → Nat) {R r : Nat} (lt : r < R) :
    firstUnder events blk R (blk r) (keyUnder events blk r) < R ∧
      blk (firstUnder events blk R (blk r) (keyUnder events blk r)) = blk r ∧
      keyUnder events blk (firstUnder events blk R (blk r) (keyUnder events blk r)) = keyUnder events blk r := by
  unfold firstUnder
  cases h : (List.range R).find? (fun r' => blk r' == blk r && keyUnder events blk r' == keyUnder events blk r) with
  | none => simpa using List.find?_eq_none.mp h r (List.mem_range.mpr lt)
  | some r0 =>
    have m := List.mem_range.mp (List.mem_of_find?_eq_some h)
    have p := List.find?_some h
    simp only [Bool.and_eq_true,beq_iff_eq] at p
    exact ⟨by simpa using m,by simpa using p.1,by simpa using p.2⟩

theorem firstUnder_fits (events : List Event) (blk : Nat → Nat) (R j k : Nat) :
    Wire (width R) [firstUnder events blk R j k] := by
  unfold firstUnder
  cases h : (List.range R).find? (fun r => blk r == j && keyUnder events blk r == k) with
  | none => exact ⟨Nat.succ_pos _,fun y mem => by rw [List.mem_singleton.mp mem]; exact Nat.pow_pos (by decide)⟩
  | some r0 => exact fits_width (by simpa using List.mem_range.mp (List.mem_of_find?_eq_some h))

/-- Reads of one block under one key are of one encoding. -/
def Agrees {R Q : Nat} (events : List Event) (blk : Nat → Nat) (E : Fin R → Fin Q) : Prop :=
  ∀ r r' : Fin R, blk r.val = blk r'.val → keyUnder events blk r.val = keyUnder events blk r'.val → E r = E r'

instance {R Q : Nat} (events : List Event) (blk : Nat → Nat) (E : Fin R → Fin Q) : Decidable (Agrees events blk E) := by
  unfold Agrees; infer_instance

/-- When no two reads are of one block under one key, every memory agrees: a pass, where no two reads
    name one block, or each block re-keyed between its reads. -/
theorem agrees_of_distinct {R Q : Nat} (events : List Event) (blk : Nat → Nat)
    (distinct : ∀ r r', r < R → r' < R → blk r = blk r' → keyUnder events blk r = keyUnder events blk r' → r = r')
    (E : Fin R → Fin Q) : Agrees events blk E :=
  fun r r' same under => congrArg E (Fin.ext (distinct _ _ r.is_lt r'.is_lt same under))

/-! The messages of a prover that commits to block j with the word `c j`, names block `blk r` at read
    r and answers it `d r`, when block j's key number k is the word `κ j k` and read r's seed is r. -/

section
variable (c : Nat → Nat) (κ : Nat → Nat → Nat) (d : Nat → Nat) (blk : Nat → Nat)

/-- The events' messages, in order. -/
def script : List Event → Keys → List (List Nat)
  | [], _ => []
  | .write j :: es, st => [c j] :: [κ j st.1.length] :: script es (track blk st (.write j))
  | .rekey j :: es, st => [κ j st.1.length] :: script es (track blk st (.rekey j))
  | .read :: es, st => [blk st.2.length] :: [st.2.length] :: [d st.2.length] :: script es (track blk st .read)

/-- The verifier's coins among them: the keys and the seeds. -/
def coinWords : List Event → Keys → List Nat
  | [], _ => []
  | .write j :: es, st => κ j st.1.length :: coinWords es (track blk st (.write j))
  | .rekey j :: es, st => κ j st.1.length :: coinWords es (track blk st (.rekey j))
  | .read :: es, st => st.2.length :: coinWords es (track blk st .read)

/-- The prover's next message, from the events left, the number of reads before them and the messages
    since: a commitment, a read's index or its digest, and after the sample coin `reveal` of it. -/
def nextMessage (reveal : Nat → List Nat) : List Event → Nat → List (List Nat) → List Nat
  | [], _, ms => reveal ((ms.getLast?.bind List.head?).getD 0)
  | .write j :: _, _, [] => [c j]
  | .write _ :: es, r, _ :: _ :: ms => nextMessage reveal es r ms
  | .rekey _ :: es, r, _ :: ms => nextMessage reveal es r ms
  | .read :: _, r, [] => [blk r]
  | .read :: _, r, [_,_] => [d r]
  | .read :: es, r, _ :: _ :: _ :: ms => nextMessage reveal es (r+1) ms
  | _, _, _ => []

/-- The script follows in the run of a prover that sends `nextMessage`, under the coins `coinWords`
    and then the sample coin, when the wire carries every word. -/
theorem follows_events {W : Widths} {R : Nat} (f : List (List Nat) → List Nat) (ω : Nat → Nat)
    (reveal : Nat → List Nat) (coin : Nat) (wc : ∀ j, Wire W.commitment [c j]) (wk : ∀ j k, Wire W.key [κ j k])
    (wi : ∀ r, r < R → Wire W.index [blk r]) (ws : ∀ r, r < R → Wire W.seed [r]) (wd : ∀ r, Wire W.digest [d r])
    (wn : Wire W.coin [coin]) (wo : Wire W.opening (reveal coin)) :
    ∀ (es : List Event) (st : Keys) (pre : List (List Nat)) (k : Nat),
      (∀ x, f (pre ++ x) = nextMessage c d blk reveal es st.2.length x) →
      (∀ i, ω (k+i) = (coinWords κ blk es st ++ [coin]).getD i 0) →
      st.2.length + es.count .read ≤ R →
      Follows f ω pre k (es.flatMap (fun e => e.turns.zip (e.widths W)) ++ [(false,W.coin),(true,W.opening)])
        (script c κ d blk es st ++ [[coin],reveal coin])
  | [], st, pre, k, next, coins, _ => by
    have c0 := coins 0
    have n1 := next [[coin]]
    simp [coinWords] at c0
    simp [nextMessage] at n1
    exact ⟨by rw [c0],wn,n1,wo,trivial⟩
  | .write j :: es, st, pre, k, next, coins, le => by
    have c0 := coins 0
    have n0 := next []
    simp [coinWords] at c0
    simp [nextMessage] at n0
    refine ⟨n0,wc j,by rw [c0],wk _ _,?_⟩
    exact follows_events f ω reveal coin wc wk wi ws wd wn wo es (track blk st (.write j)) _ (k+1)
      (fun x => by simpa [nextMessage,track] using next ([c j] :: [κ j st.1.length] :: x))
      (fun i => by simpa [coinWords,Nat.add_assoc,Nat.add_comm 1] using coins (i+1))
      (by simpa [track] using le)
  | .rekey j :: es, st, pre, k, next, coins, le => by
    have c0 := coins 0
    simp [coinWords] at c0
    refine ⟨by rw [c0],wk _ _,?_⟩
    exact follows_events f ω reveal coin wc wk wi ws wd wn wo es (track blk st (.rekey j)) _ (k+1)
      (fun x => by simpa [nextMessage,track] using next ([κ j st.1.length] :: x))
      (fun i => by simpa [coinWords,Nat.add_assoc,Nat.add_comm 1] using coins (i+1))
      (by simpa [track] using le)
  | .read :: es, st, pre, k, next, coins, le => by
    have lt : st.2.length < R := by simp at le; omega
    have c0 := coins 0
    have n0 := next []
    have n2 := next [[blk st.2.length],[st.2.length]]
    simp [coinWords] at c0
    simp [nextMessage] at n0 n2
    refine ⟨n0,wi _ lt,by rw [c0],ws _ lt,by simpa using n2,wd _,?_⟩
    exact follows_events f ω reveal coin wc wk wi ws wd wn wo es (track blk st .read) _ (k+1)
      (fun x => by simpa [nextMessage,track] using next ([blk st.2.length] :: [st.2.length] :: [d st.2.length] :: x))
      (fun i => by simpa [coinWords,Nat.add_assoc,Nat.add_comm 1] using coins (i+1))
      (by simp [track] at le ⊢; omega)

/-- The reads the verifier sees in the script: read r of block `blk r`, under its commitment and the
    key it is under, with seed r and the digest `d r`. -/
def scriptReads (under : List Nat) : List Read := under.mapIdx fun r u => ⟨blk r,c (blk r),κ (blk r) u,r,d r⟩

/-- If the script's messages parse, the reads are those. ONE execution. -/
theorem view_script (rest : List (List Nat)) : ∀ (es : List Event) (st : Keys) (v0 v : View) (rest' : List (List Nat)),
    (∀ j x, v0.data.lookup j = some x → x = c j) → (∀ j, v0.keys.lookup j = (st.1.lookup j).map (κ j)) →
    v0.reads = scriptReads c κ d blk st.2 → view es (script c κ d blk es st ++ rest) v0 = some (v,rest') →
    rest' = rest ∧ v.reads = scriptReads c κ d blk (es.foldl (track blk) st).2
  | [], st, v0, v, rest', _, _, reads, parsed => by
    simp only [script,List.nil_append,view,Option.some.injEq,Prod.mk.injEq] at parsed
    exact ⟨parsed.2.symm,parsed.1 ▸ reads⟩
  | .write j :: es, st, v0, v, rest', data, keys, reads, parsed => by
    simp only [script,List.cons_append,view] at parsed
    refine view_script rest es (track blk st (.write j))
      {v0 with data := (j,c j) :: v0.data, keys := (j,κ j st.1.length) :: v0.keys} v rest' ?_ ?_ reads parsed
    · intro j' x h
      simp only [List.lookup_cons] at h
      split at h
      · next eq => simp only [beq_iff_eq] at eq; simp_all
      · exact data _ _ h
    · intro j'
      simp only [track,List.lookup_cons]
      split
      · next eq => simp only [beq_iff_eq] at eq; simp [eq]
      · exact keys j'
  | .rekey j :: es, st, v0, v, rest', data, keys, reads, parsed => by
    simp only [script,List.cons_append,view] at parsed
    refine view_script rest es (track blk st (.rekey j)) {v0 with keys := (j,κ j st.1.length) :: v0.keys} v rest'
      data ?_ reads parsed
    intro j'
    simp only [track,List.lookup_cons]
    split
    · next eq => simp only [beq_iff_eq] at eq; simp [eq]
    · exact keys j'
  | .read :: es, st, v0, v, rest', data, keys, reads, parsed => by
    simp only [script,List.cons_append,view] at parsed
    cases hc : v0.data.lookup (blk st.2.length) with
    | none => simp [hc] at parsed
    | some c' =>
      cases hl : st.1.lookup (blk st.2.length) with
      | none => simp [hc,keys,hl] at parsed
      | some u =>
        simp only [hc,keys,hl,Option.map_some,Option.bind_eq_bind,Option.bind_some] at parsed
        refine view_script rest es (track blk st .read)
          {v0 with reads := v0.reads ++ [⟨blk st.2.length,c',κ (blk st.2.length) u,st.2.length,d st.2.length⟩]}
          v rest' data keys ?_ parsed
        simp [track,hl,scriptReads,List.mapIdx_concat,reads,data _ _ hc]

end

/-! The device. -/

/-- A call of the device: a load, a forward call on a part of a read's block, or H at a read and a word. -/
abbrev Asked (Load n k Q : Nat) := (Fin Load ⊕ Fin n × Fin k) ⊕ Fin n × Fin Q

def isLoad {Load n k Q : Nat} : Asked Load n k Q → Bool
  | .inl (.inl _) => true
  | _ => false

def isForward {Load n k Q : Nat} : Asked Load n k Q → Bool
  | .inl (.inr _) => true
  | _ => false

/-- The permutation that exchanges two words. -/
def swap (a b x : Nat) : Nat := if x = a then b else if x = b then a else x

theorem swap_swap (a b x : Nat) : swap a b (swap a b x) = x := by
  unfold swap; repeat' split
  all_goals simp_all

/-- The words opened hold a collision of the commitment with a read's block's committed data: a data
    word other than the block's and a salt that commit to the block's commitment. -/
def collides (data salt : Nat → Nat) (commit : Nat → Nat → Nat) (blk : Nat → Nat) (R : Nat) (ws : List Nat) : Bool :=
  (List.range R).any fun i => ws.any fun B => ws.any fun s =>
    B != data (blk i) && commit B s == commit (data (blk i)) (salt (blk i))

/-- A device: any functions. It holds `held E`, one of 2^space values, when the run starts. It makes
    `calls` calls, each chosen from what it has (`ask`): a load, which brings b bits, any function of
    the whole memory; a forward call, which recomputes a part of an encoding; or H. It answers every
    read from what it has then (`digests`). -/
structure Device (R Q D k Load space b : Nat) where
  held : (Fin R → Fin Q) → Fin (2^space)
  load : (Fin R → Fin Q) → Fin Load → Fin (2^b)
  part : Fin Q → Fin k → Fin (2^b)
  ask : Fin (2^space) → Had (2^b) (Fin R × Fin Q) D → Asked Load R k Q
  digests : Fin (2^space) → Had (2^b) (Fin R × Fin Q) D → Fin R → Fin D
  calls : Nat

section
variable {R Q D k Load space b : Nat}
variable (dev : Device R Q D k Load space b) (H0 : Fin R × Fin Q → Fin D)
  (data salt : Nat → Nat) (commit : Nat → Nat → Nat) (reveal : Oracles R Q D → Nat → List Nat) (samples : Nat)
  (events : List Event) (blk : Nat → Nat) (N C O : Nat)

/-- What the memory tells a call: a load's b bits or a forward call's part. The device learns of the
    memory by these alone: a hardware hypothesis, and the only one. -/
def Device.tells (E : Fin R → Fin Q) : Fin Load ⊕ Fin R × Fin k → Fin (2^b) :=
  Sum.elim (dev.load E) fun c => dev.part (E c.1) c.2

/-- The device's calls on an execution, in order. -/
def deviceCalls (x : Oracles R Q D) : List (Asked Load R k Q) :=
  calls (dev.ask (dev.held x.1)) (dev.tells x.1) (hashAt x.1 x.2 H0) dev.calls ([],[])

/-- The device's digest for read i is the right one: H of the encoding read i is of. -/
def Device.right (x : Oracles R Q D) (i : Fin R) : Bool :=
  digestRight dev.held dev.tells H0 dev.ask dev.digests dev.calls x i

/-- **The scheme of an execution**: what the verifier checks with. H is the execution's (`hashAt`: at
    read r's seed and the encoding E r the digest v r, elsewhere H0); the codec at the key that is the
    word r is a permutation that carries the committed data of read r's block to E r (the one point of
    the key's permutation that the check touches; a transposition holds the rest). -/
def schemeOf (W : Widths) (w : Oracles R Q D) : Scheme where
  codec :=
    { encode := fun σ B => if h : σ < R then swap (data (blk σ)) (w.1 ⟨σ,h⟩) B else B
      decode := fun σ E => if h : σ < R then swap (data (blk σ)) (w.1 ⟨σ,h⟩) E else E
      decode_encode := fun σ B => by split <;> simp [swap_swap]
      encode_decode := fun σ E => by split <;> simp [swap_swap] }
  hash s x := if h : s < R ∧ x < Q then (hashAt w.1 w.2 H0 (⟨s,h.1⟩,⟨x,h.2⟩)).val else 0
  commit := commit
  sample := uniform samples
  widths := W

/-- The digest the device sends for read r: its output after its t calls against the execution's
    memory and H. -/
def sent (w : Oracles R Q D) (r : Nat) : Nat :=
  if h : r < R then (dev.digests (dev.held w.1) (endState dev.held dev.tells H0 dev.ask dev.calls w) ⟨r,h⟩).val
  else 0

theorem fits_sent (w : Oracles R Q D) (r : Nat) : Wire (width D) [sent dev H0 w r] := by
  unfold sent; split
  · exact fits_width (Fin.is_lt _)
  · refine ⟨Nat.succ_pos _,fun y mem => ?_⟩
    rw [List.mem_singleton.mp mem]; exact Nat.pow_pos (by decide)

/-- **The strategy a device induces** on an execution's memory and H: it commits to each block's data
    in C bits, names block `blk r` at read r and answers with the device's digest, and after the sample
    coin sends any words (`reveal`, any function of the execution and the coin), O bits each. -/
def induced (w : Oracles R Q D) : Strategy :=
  scripted (widths (wire N R D C O (R^samples)) events)
    (nextMessage (fun j => cut C commit (data j) (salt j)) (sent dev H0 w) blk
      (fun coin => (reveal w coin).map (· % 2^O)) events 0)

/-- The verifier's coins in an execution: each key (`firstUnder`), each read's seed (its number), then
    the sample coin. -/
def coinsOf (R coin i : Nat) : Nat := (coinWords (firstUnder events blk R) blk events ([],[]) ++ [coin]).getD i 0

/-- **The run is accepted and no collision is opened.** Core's graph for the declared events, run
    against the strategy the device induces on the execution x = ((E, v), coin), under the execution's
    coins and with the execution's scheme, gives the verdict accept; and the words opened hold no
    collision of the commitment. -/
def acceptedNoCollision (x : Oracles R Q D × Nat) : Bool :=
  decide (verdict (schemeOf H0 data (cut C commit) samples blk (wire N R D C O (R^samples)) x.1) events
      (induced dev H0 data salt commit reveal samples events blk N C O x.1)
      (coinsOf events blk R x.2) = some [true]) &&
    !collides data salt (cut C commit) blk R ((reveal x.1 x.2).map (· % 2^O))

/-- **The join.** If the run of the induced strategy is accepted and no collision is opened, every
    sampled read carries the device's digest, and that digest is H of the encoding the read is of. ONE
    execution, its coin below R^samples, its memory agreeing on the reads of one block under one key.
    No assumption: the events have R reads, of blocks below N; the wire carries every value at
    `wire`'s widths; the break returned is the collision. -/
theorem join (reads : events.count .read = R) (inside : ∀ r, r < R → blk r < N) (x : Oracles R Q D × Nat)
    (below : x.2 < R^samples) (agrees : Agrees events blk x.1.1)
    (ok : acceptedNoCollision dev H0 data salt commit reveal samples events blk N C O x = true)
    (i : Fin R) (mem : i.val ∈ uniform samples x.2 R) :
    dev.right H0 x.1 i = true := by
  simp only [acceptedNoCollision,Bool.and_eq_true,decide_eq_true_eq,Bool.not_eq_true'] at ok
  obtain ⟨run,free⟩ := ok
  have follows := follows_events (W := wire N R D C O (R^samples)) (R := R)
    (fun j => cut C commit (data j) (salt j)) (firstUnder events blk R) (sent dev H0 x.1) blk
    _ (coinsOf events blk R x.2) (fun coin => (reveal x.1 coin).map (· % 2^O)) x.2
    (fun j => fits_cut C [commit (data j) (salt j)]) (firstUnder_fits events blk R)
    (fun r lt => fits_width (inside r lt)) (fun r lt => fits_width lt) (fits_sent dev H0 x.1)
    (fits_width below) (fits_cut O _) events ([],[]) [] 0 (fun _ => rfl) (fun i => by simp [coinsOf])
    (by simp [reads])
  have acc := scripted_accepted _ _ _ _ _ follows run
  obtain ⟨v,coin,ws,parsed,opens⟩ := accepts_opened _ _ _ acc
  obtain ⟨rest,seenReads⟩ := view_script _ _ _ blk _ events ([],[]) {} v _ (by simp) (by simp) (by simp [scriptReads])
    parsed
  cases rest
  have len : (events.foldl (track blk) ([],[])).2.length = R := by rw [length_tracked]; simpa using reads
  rw [seenReads,scriptReads,List.length_mapIdx,len] at opens
  obtain ⟨r,B,s,E,at_,checks,memB,memS⟩ := opened_checks _ _ _ _ opens i.val mem
  have under : (events.foldl (track blk) ([],[])).2[i.val]? = some (keyUnder events blk i.val) := by
    unfold keyUnder
    rw [List.getElem?_eq_getElem (by rw [len]; exact i.is_lt)]; rfl
  simp only [List.getElem?_mapIdx,under,Option.map_some,Option.some.injEq] at at_
  subst at_
  obtain ⟨⟨cm,h⟩,-⟩ := (Read.checks_iff _ _ _ _ _).mp checks
  by_cases e : B = data (blk i.val)
  · subst e
    obtain ⟨lt,sameB,sameK⟩ := firstUnder_read events blk i.is_lt
    have one : x.1.1 ⟨firstUnder events blk R (blk i.val) (keyUnder events blk i.val),lt⟩ = x.1.1 i :=
      agrees _ _ sameB sameK
    simp only [schemeOf,sent,i.is_lt,lt,↓reduceDIte,sameB,swap,↓reduceIte,one,Fin.eta,Fin.is_lt,and_self,
      hashAt] at h
    simp only [Device.right,digestRight,beq_iff_eq]
    exact Fin.ext h
  · have : collides data salt (cut C commit) blk R ((reveal x.1 x.2).map (· % 2^O)) = true := by
      simp only [collides,List.any_eq_true,Bool.and_eq_true,bne_iff_ne,beq_iff_eq]
      exact ⟨i.val,List.mem_range.mpr i.is_lt,B,memB,s,memS,e,cm.symm⟩
    rw [this] at free
    cases free

end

end Verity.ForcedReads
