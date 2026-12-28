import constructions.ForcedReads.Sound

/-! A prover that answers from the words of the messages so far, and its run on Core's graph: the
    log's messages are the script that follows from its answers and the verifier's coins. Each message's
    words have that message's width (`Protocol.widths`). -/
set_option autoImplicit false
namespace Verity.ForcedReads
open Rounds Rounds.Execution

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

/-- The coins among turns. -/
def coinsIn (bs : List (Bool × Nat)) : Nat := bs.countP fun b => !b.1

theorem coinsIn_nil : coinsIn [] = 0 := rfl
theorem coinsIn_append (a b : List (Bool × Nat)) : coinsIn (a ++ b) = coinsIn a + coinsIn b := by
  simp [coinsIn,List.countP_append]
theorem coinsIn_cons (b : Bool) (w : Nat) (bs : List (Bool × Nat)) :
    coinsIn ((b,w) :: bs) = coinsIn bs + if b then 0 else 1 := by cases b <;> simp [coinsIn]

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

theorem Follows.append {answer : List (List Nat) → List Nat} {ω : Nat → Nat} : ∀ {bs bs' : List (Bool × Nat)}
    {pre L L' : List (List Nat)} {k : Nat}, Follows answer ω pre k bs L →
    Follows answer ω (pre ++ L) (k + coinsIn bs) bs' L' → Follows answer ω pre k (bs ++ bs') (L ++ L')
  | [], _, _, [], _, _, _, b => by simpa [coinsIn] using b
  | [], _, _, _ :: _, _, _, a, _ => a.elim
  | (true,_) :: _, _, _, [], _, _, a, _ => a.elim
  | (false,_) :: _, _, _, [], _, _, a, _ => a.elim
  | (true,w) :: bs, _, pre, m :: L, _, k, a, b =>
    ⟨a.1,a.2.1,Follows.append a.2.2 (by simpa [coinsIn] using b)⟩
  | (false,w) :: bs, _, pre, m :: L, _, k, a, b =>
    ⟨a.1,a.2.1,Follows.append a.2.2 (by simpa [coinsIn,Nat.add_assoc,Nat.add_comm 1] using b)⟩

theorem count_rounds (bs : List (Bool × Nat)) : ∀ j : Nat,
    coinsIn ((List.range j).flatMap fun _ => bs) = j * coinsIn bs
  | 0 => by simp [coinsIn]
  | j+1 => by
    have := count_rounds bs j
    simp only [coinsIn] at this ⊢
    simp [List.range_succ,List.flatMap_append,List.countP_append,Nat.succ_mul,this]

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

/-- A loop: j rounds of the same turns, round i sending `f i`. -/
theorem Follows.loop {answer : List (List Nat) → List Nat} {ω : Nat → Nat} (bs : List (Bool × Nat))
    (f : Nat → List (List Nat)) (pre : List (List Nat)) (k : Nat) : ∀ j : Nat,
    (∀ i, i < j → Follows answer ω (pre ++ (List.range i).flatMap f) (k + i * coinsIn bs) bs (f i)) →
    Follows answer ω pre k ((List.range j).flatMap fun _ => bs) ((List.range j).flatMap f)
  | 0, _ => trivial
  | j+1, each => by
    rw [List.range_succ,List.flatMap_append,List.flatMap_append]
    refine (Follows.loop bs f pre k j fun i lt => each i (by omega)).append ?_
    simpa [count_rounds] using each j (by omega)

private theorem mapM_some {A : Type} : ∀ l : List A, (l.map some).mapM id = some l
  | [] => rfl
  | a :: l => by simp [List.mapM_cons,mapM_some l]

/-- **The run of a scripted prover.** If L follows, the log's messages are L, as sent. One execution. -/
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

/-- **An accepted run of a scripted prover passes the check on its script.** One execution. -/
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

end Verity.ForcedReads
