module

public import constructions.ForcedReads.Sound

/-! A prover that answers from the messages so far, on Core's graph, and its run.

    The wire carries each message at its width. The verifier's check on a scripted prover's messages
    is its check of the openings against the script's reads. ONE execution throughout; no
    assumption. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.ForcedReads
open Verity Common
open Rounds Rounds.Execution

theorem lookup_mem {β : Type} {l : List (Nat × β)} {j : Nat} {u : β} (h : l.lookup j = some u) : (j,u) ∈ l := by
  obtain ⟨_,_,rfl,_⟩ := List.lookup_eq_some_iff.mp h
  simp

/-! The wire. -/

/-- A message the wire carries at width w: w is positive and every word is below 2^w. -/
def InWidth (w : Nat) (m : List Nat) : Prop := 0 < w ∧ ∀ x ∈ m, x < 2^w

/-- The messages on the wire, each at its own width. -/
def encs (wd : List Nat) (L : List (List Nat)) : List Message := L.mapIdx fun i m => enc (wd.getD i 0) m

/-- Every message is one the wire carries at its width. -/
def Fits (wd : List Nat) (L : List (List Nat)) : Prop := ∀ i m, L[i]? = some m → InWidth (wd.getD i 0) m

theorem length_encs (wd : List Nat) (L : List (List Nat)) : (encs wd L).length = L.length := by simp [encs]

theorem encs_concat (wd : List Nat) (L : List (List Nat)) (m : List Nat) :
    encs wd (L ++ [m]) = encs wd L ++ [enc (wd.getD L.length 0) m] := by simp [encs,List.mapIdx_append]

/-- Messages that fit are read back as sent. -/
theorem decs_encs {wd : List Nat} {L : List (List Nat)} (fits : Fits wd L) : decs (widthAt wd) (encs wd L) = L := by
  apply List.ext_getElem?
  intro i
  simp only [decs,encs,List.getElem?_mapIdx,Option.map_map]
  cases h : L[i]? with
  | none => rfl
  | some m => simpa using dec_enc (fits i m h).1 (fits i m h).2

theorem Fits.concat {wd : List Nat} {L : List (List Nat)} {m : List Nat} (fits : Fits wd L)
    (fit : InWidth (wd.getD L.length 0) m) : Fits wd (L ++ [m]) := fun i m' at_ => by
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

theorem le_width (N : Nat) : N ≤ 2^(width N) := le_two_pow_log2 N

theorem fits_width {N x : Nat} (lt : x < N) : InWidth (width N) [x] :=
  ⟨Nat.succ_pos _,fun y mem => by
    rw [List.mem_singleton.mp mem]; exact Nat.lt_of_lt_of_le lt (le_width N)⟩

/-- A commitment of C bits: any function, cut to C bits. -/
def cut (C : Nat) (commit : Nat → Nat → Nat) (B salt : Nat) : Nat := commit B salt % 2^C

theorem fits_cut (C : Nat) (ws : List Nat) : InWidth (width (2^C)) (ws.map (· % 2^C)) :=
  ⟨Nat.succ_pos _,fun y mem => by
    obtain ⟨x,_,rfl⟩ := List.mem_map.mp mem
    exact Nat.lt_of_lt_of_le (Nat.mod_lt _ (Nat.pow_pos (by decide))) (le_width _)⟩

/-- **The least widths**: those that hold a block's index below N, a key below `keys`, a seed below Z,
    a digest below D and a sample coin below `coins` (a coin of w bits: 2^w), with commitments of C
    bits and words opened of O bits. -/
def Widths.least (N keys Z D C O coins : Nat) : Widths :=
  { index := width N, commitment := width (2^C), key := width keys, challenge := width Z, digest := width D, coin := width coins,
    opening := width (2^O) }

/-! A prover that answers from the messages so far, and its run. -/

/-- The prover that sends `answer` of the words of every message so far, each message at its width. -/
def scripted (wd : List Nat) (answer : List (List Nat) → List Nat) : Strategy :=
  answering (widthAt wd) (some ∘ answer)

/-- The messages L follow the messages `pre` in the run, for turns given as (the prover's?, its width):
    each prover's message is `answer` of those before it, each coin is the verifier's next, and the wire
    carries each at its width. -/
def Follows (answer : List (List Nat) → Option (List Nat)) (ω : Nat → Nat) :
    List (List Nat) → Nat → List (Bool × Nat) → List (List Nat) → Prop
  | _, _, [], [] => True
  | pre, k, (true,w) :: bs, m :: L => answer pre = some m ∧ InWidth w m ∧ Follows answer ω (pre ++ [m]) k bs L
  | pre, k, (false,w) :: bs, m :: L => m = [ω k] ∧ InWidth w m ∧ Follows answer ω (pre ++ [m]) (k+1) bs L
  | _, _, _, _ => False

/-- The turns of the events with their widths, a pass's close as its sample coin and openings. -/
def closedTurns (W : Widths) (event : Option Event) : List (Bool × Nat) :=
  (event.elim closing Event.pattern).map fun t => (t.1.isSome, t.2 W)

def wturns (W : Widths) (events : List Event) : List (Bool × Nat) :=
  events.flatMap (fun e => closedTurns W (some e)) ++ closedTurns W none

/-- **The run of a prover that answers from the messages so far.** If L follows, the log's messages
    are L, as sent, and the wire carries each. ONE execution. -/
theorem follows_said (wd : List Nat) (A : ∀ n, Local Ask n) (party : ∀ n, (A n).party = "prover")
    (answer : List (List Nat) → Option (List Nat)) (ω : Nat → Nat) :
    ∀ (bs : List (Bool × Nat)) (L pre : List (List Nat)) (h : Log), h.length = pre.length →
      wd.drop pre.length = bs.map Prod.snd → said h = (encs wd pre).map some → Fits wd pre →
      Follows answer ω pre (nextTurn h "verifier") bs L →
      said ((movesOf wd A (bs.map Prod.fst)).foldl (turn (answering (widthAt wd) answer) "prover" (coins ω) []) h) =
        (encs wd (pre ++ L)).map some ∧ Fits wd (pre ++ L)
  | [], [], pre, h, _, _, inv, fits, _ => by simpa [movesOf] using ⟨inv,fits⟩
  | [], _ :: _, _, _, _, _, _, _, f => f.elim
  | (true,_) :: _, [], _, _, _, _, _, _, f => f.elim
  | (false,_) :: _, [], _, _, _, _, _, _, f => f.elim
  | (who,w) :: bs, m :: L, pre, h, len, at_, inv, fits, f => by
    obtain ⟨hw,rest⟩ := drop_cons 0 at_
    have args : (some [] :: said h).mapM id = some ([] :: encs wd pre) := by
      rw [inv]; exact mapM_map_some ([] :: encs wd pre)
    let a := if who then A else coinTurn wd "verifier"
    obtain ⟨rep,fit,f⟩ : reply (answering (widthAt wd) answer) "prover" (coins ω) [] h a = some (enc (wd.getD pre.length 0) m) ∧
        InWidth w m ∧ Follows answer ω (pre ++ [m]) (nextTurn (turn (answering (widthAt wd) answer) "prover" (coins ω) [] h a) "verifier") bs L := by
      cases who
      · refine ⟨?_,f.2.1,by simpa [a,turn_eq,nextTurn,List.countP_append,args,coinTurn] using f.2.2⟩
        simp [a,reply,StateT.run,record_fst,args,coinTurn,Local.respond,PrivateInput.respond,coins,f.1,enc,word,Functor.map,len]
      · refine ⟨?_,f.2.1,by simpa [a,turn_eq,nextTurn,List.countP_append,args,party] using f.2.2⟩
        simp only [a,reply,StateT.run,record_fst,args,party,Option.bind_some,beq_self_eq_true,↓reduceIte]
        rw [answering_last List.getLast?_concat,inWords,List.tail_cons,decs_encs fits,f.1,length_encs]; rfl
    simpa [movesOf,a] using follows_said wd A party answer ω bs L (pre ++ [m]) _ (by simp [turn_eq,len]) (by simpa using rest)
      (by rw [said_turn,rep,inv,encs_concat]; simp) (fits.concat (hw ▸ fit)) f

theorem passTurns_wturns (W : Widths) (passes : List (List Event)) :
    (passes.flatMap (wturns W)).map Prod.fst = passTurns passes := by
  simp [passTurns,pattern,List.map_flatMap,wturns,closedTurns,Function.comp_def]

theorem passWidths_wturns (W : Widths) (passes : List (List Event)) :
    (passes.flatMap (wturns W)).map Prod.snd = passWidths W passes := by
  simp [passWidths,pattern,List.map_flatMap,wturns,closedTurns,Function.comp_def]

/-- A transcript that follows the turn order is exactly what the live graph
    sends, and each message fits its declared width. -/
theorem follows_transcript (S : Scheme) (passes : List (List Event)) (answer : List (List Nat) → Option (List Nat))
    (ω : Nat → Nat) (L : List (List Nat)) (follows : Follows answer ω [] 0 (passes.flatMap (wturns S.widths)) L) :
    passTranscript S passes (answering (widthAt (passWidths S.widths passes)) answer) ω =
      (encs (passWidths S.widths passes) L).map some ∧ Fits (passWidths S.widths passes) L := by
  have run := follows_said (passWidths S.widths passes) (passProverTurn S passes "prover") (fun _ => rfl) answer ω
    (passes.flatMap (wturns S.widths)) L [] [] rfl (by simp [passWidths_wturns]) rfl (fun i m h => by simp at h) follows
  rw [List.nil_append,passTurns_wturns] at run
  rw [passTranscript, passLogAt, List.take_length]
  exact run

/-- The graph checks those same messages. -/
theorem follows_verdict (S : Scheme) (passes : List (List Event)) (answer : List (List Nat) → Option (List Nat))
    (ω : Nat → Nat) (L : List (List Nat)) (follows : Follows answer ω [] 0 (passes.flatMap (wturns S.widths)) L) :
    passVerdict S passes (answering (widthAt (passWidths S.widths passes)) answer) ω = some [acceptsPasses S passes L {}] := by
  have run := follows_transcript S passes answer ω L follows
  rw [passTranscript, passLogAt, List.take_length] at run
  rw [passVerdict, passGraph_eq]
  refine (chain_verdict (v := "verifier") (by decide) _ (fun xs =>
    acceptsPasses S passes (decs (widthAt (passWidths S.widths passes)) xs.tail) {}) run.1).trans ?_
  rw [List.tail_cons,decs_encs run.2]

end Constructions.ForcedReads
