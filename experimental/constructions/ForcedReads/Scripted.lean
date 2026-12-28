import constructions.ForcedReads.Sample

/-! A prover that answers from the messages so far, on Core's graph, and its run.

    The wire carries each message at its width. The verifier's check on a scripted prover's messages
    is its check of the openings against the script's reads. ONE execution throughout; no
    assumption. -/
set_option autoImplicit false
namespace Constructions.ForcedReads
open Verity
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

/-- **The widths**: the least that hold a block's index below N, a key below `keys`, a seed below Z,
    a digest below D and a sample coin below `coins` (a coin of w bits: 2^w), with commitments of C
    bits and words opened of O bits. -/
def wire (N keys Z D C O coins : Nat) : Widths :=
  { index := width N, commitment := width (2^C), key := width keys, seed := width Z, digest := width D, coin := width coins,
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

/-- As `Follows`, for a prover whose answer may be none: each of its messages is some answer. -/
def FollowsBy (answer : List (List Nat) → Option (List Nat)) (ω : Nat → Nat) :
    List (List Nat) → Nat → List (Bool × Nat) → List (List Nat) → Prop
  | _, _, [], [] => True
  | pre, k, (true,w) :: bs, m :: L => answer pre = some m ∧ Wire w m ∧ FollowsBy answer ω (pre ++ [m]) k bs L
  | pre, k, (false,w) :: bs, m :: L => m = [ω k] ∧ Wire w m ∧ FollowsBy answer ω (pre ++ [m]) (k+1) bs L
  | _, _, _, _ => False

theorem Follows.by {answer : List (List Nat) → List Nat} {ω : Nat → Nat} : ∀ {pre : List (List Nat)} {k : Nat}
    {bs : List (Bool × Nat)} {L : List (List Nat)}, Follows answer ω pre k bs L → FollowsBy (some ∘ answer) ω pre k bs L
  | _, _, [], [], _ => trivial
  | _, _, [], _ :: _, f => f.elim
  | _, _, (true,_) :: _, [], f => f.elim
  | _, _, (false,_) :: _, [], f => f.elim
  | _, _, (true,_) :: _, _ :: _, f => ⟨by simp [f.1],f.2.1,Follows.by f.2.2⟩
  | _, _, (false,_) :: _, _ :: _, f => ⟨f.1,f.2.1,Follows.by f.2.2⟩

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

theorem FollowsBy.fits {wd : List Nat} {answer : List (List Nat) → Option (List Nat)} {ω : Nat → Nat} : ∀ {bs : List (Bool × Nat)}
    {pre L : List (List Nat)} {k : Nat}, FollowsBy answer ω pre k bs L → wd.drop pre.length = bs.map Prod.snd →
    Fits wd pre → Fits wd (pre ++ L)
  | [], _, [], _, _, _, fits => by simpa using fits
  | [], _, _ :: _, _, a, _, _ => a.elim
  | (true,_) :: _, _, [], _, a, _, _ => a.elim
  | (false,_) :: _, _, [], _, a, _, _ => a.elim
  | (true,w) :: _, pre, m :: L, _, a, at_, fits => by
    obtain ⟨hw,rest⟩ := drop_cons 0 at_
    have := FollowsBy.fits a.2.2 (by simpa using rest) (fits.concat (hw ▸ a.2.1))
    rwa [List.append_assoc] at this
  | (false,w) :: _, pre, m :: L, _, a, at_, fits => by
    obtain ⟨hw,rest⟩ := drop_cons 0 at_
    have := FollowsBy.fits a.2.2 (by simpa using rest) (fits.concat (hw ▸ a.2.1))
    rwa [List.append_assoc] at this

theorem Follows.fits {wd : List Nat} {answer : List (List Nat) → List Nat} {ω : Nat → Nat} {bs : List (Bool × Nat)}
    {pre L : List (List Nat)} {k : Nat} (f : Follows answer ω pre k bs L) (at_ : wd.drop pre.length = bs.map Prod.snd)
    (fits : Fits wd pre) : Fits wd (pre ++ L) :=
  FollowsBy.fits f.by at_ fits

theorem mapM_some {A : Type} : ∀ l : List A, (l.map some).mapM id = some l
  | [] => rfl
  | a :: l => by simp [List.mapM_cons,mapM_some l]

/-- The turns of a chain for a sequence of senders: the prover's action, or a coin of the verifier at
    its message's width. -/
def movesOf (wd : List Nat) (A : ∀ n, Action Ask n) (senders : List Bool) : List (∀ n, Action Ask n) :=
  senders.map fun prover => if prover then A else coinTurn wd "verifier"

/-- **The run of a prover that answers from the messages so far.** If L follows, the log's messages
    are L, as sent. ONE execution. -/
theorem follows_said_by (wd : List Nat) (A : ∀ n, Action Ask n) (party : ∀ n, (A n).party = "prover")
    (σ : Strategy) (answer : List (List Nat) → Option (List Nat)) (ω : Nat → Nat)
    (hσ : ∀ (d : List (List Message)) (pre : List (List Nat)) (m : List Nat), Fits wd pre → answer pre = some m →
      σ (d ++ [[] :: encs wd pre]) = some (enc (wd.getD pre.length 0) m)) :
    ∀ (bs : List (Bool × Nat)) (L pre : List (List Nat)) (h : Log), h.length = pre.length →
      wd.drop pre.length = bs.map Prod.snd → said h = (encs wd pre).map some → Fits wd pre →
      FollowsBy answer ω pre (nextTurn h "verifier") bs L →
      said ((movesOf wd A (bs.map Prod.fst)).foldl (turn σ "prover" (coins ω)) h) =
        (encs wd (pre ++ L)).map some
  | [], [], pre, h, _, _, inv, _, _ => by simpa [movesOf] using inv
  | [], _ :: _, _, _, _, _, _, _, f => f.elim
  | (true,_) :: _, [], _, _, _, _, _, _, f => f.elim
  | (false,_) :: _, [], _, _, _, _, _, _, f => f.elim
  | (true,w) :: bs, m :: L, pre, h, len, at_, inv, fits, f => by
    obtain ⟨hw,rest⟩ := drop_cons 0 at_
    have args : (some [] :: said h).mapM id = some ([] :: encs wd pre) := by
      rw [inv]; exact mapM_some ([] :: encs wd pre)
    have rep : reply σ "prover" (coins ω) h A = some (enc (wd.getD pre.length 0) m) := by
      simp only [reply,StateT.run,record_fst,args,party,Option.bind_some,beq_self_eq_true,↓reduceIte]
      exact hσ _ pre m fits f.1
    have next := follows_said_by wd A party σ answer ω hσ bs L (pre ++ [m]) (turn σ "prover" (coins ω) h A)
      (by simp [turn_eq,len]) (by simpa using rest) (by rw [said_turn,rep,inv,encs_concat]; simp)
      (fits.concat (hw ▸ f.2.1))
      (by
        have : nextTurn (turn σ "prover" (coins ω) h A) "verifier" = nextTurn h "verifier" := by
          simp [turn_eq,nextTurn,List.countP_append,args,party]
        rw [this]; exact f.2.2)
    simpa [movesOf] using next
  | (false,w) :: bs, m :: L, pre, h, len, at_, inv, fits, f => by
    obtain ⟨hw,rest⟩ := drop_cons 0 at_
    have args : (some [] :: said h).mapM id = some ([] :: encs wd pre) := by
      rw [inv]; exact mapM_some ([] :: encs wd pre)
    have rep : reply σ "prover" (coins ω) h (coinTurn wd "verifier") =
        some (enc (wd.getD pre.length 0) m) := by
      simp [reply,StateT.run,record_fst,args,coinTurn,Action.respond,PrivateInput.respond,coins,f.1,enc,word,
        Functor.map,len]
    have next := follows_said_by wd A party σ answer ω hσ bs L (pre ++ [m])
      (turn σ "prover" (coins ω) h (coinTurn wd "verifier"))
      (by simp [turn_eq,len]) (by simpa using rest) (by rw [said_turn,rep,inv,encs_concat]; simp)
      (fits.concat (hw ▸ f.2.1))
      (by
        have : nextTurn (turn σ "prover" (coins ω) h (coinTurn wd "verifier")) "verifier" =
            nextTurn h "verifier" + 1 := by
          simp [turn_eq,nextTurn,List.countP_append,args,coinTurn]
        rw [this]; exact f.2.2)
    simpa [movesOf] using next

/-- **The run of a scripted prover.** If L follows, the log's messages are L, as sent. ONE execution. -/
theorem follows_said (wd : List Nat) (A : ∀ n, Action Ask n) (party : ∀ n, (A n).party = "prover")
    (answer : List (List Nat) → List Nat) (ω : Nat → Nat)
    (bs : List (Bool × Nat)) (L pre : List (List Nat)) (h : Log) (len : h.length = pre.length)
    (at_ : wd.drop pre.length = bs.map Prod.snd) (inv : said h = (encs wd pre).map some) (fits : Fits wd pre)
    (f : Follows answer ω pre (nextTurn h "verifier") bs L) :
    said ((movesOf wd A (bs.map Prod.fst)).foldl (turn (scripted wd answer) "prover" (coins ω)) h) =
      (encs wd (pre ++ L)).map some :=
  follows_said_by wd A party _ (some ∘ answer) ω
    (fun d pre m fits e => by
      simp only [scripted,List.getLast?_append,List.getLast?_singleton,Option.some_or,Option.bind_some,List.tail_cons,
        decs_encs fits,encAt,length_encs]
      simp only [Function.comp,Option.some.injEq] at e; rw [e])
    bs L pre h len at_ inv fits f.by

end Constructions.ForcedReads
