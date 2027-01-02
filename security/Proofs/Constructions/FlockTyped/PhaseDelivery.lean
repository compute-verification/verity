module

public import Proofs.Constructions.FlockTyped.PrefixRead
public import constructions.FlockTyped.BitChannel
public import constructions.FlockTyped.MaskedConversation
public import Proofs.Constructions.FlockTyped.Network
public import Proofs.Constructions.FlockTyped.PhaseLaw
public import Mathlib.Data.List.Forall2

/-! Recover replies from one stream of bits. The phase already specifies
the readers, including the length prefixes of lists. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Endpoint Rounds

section
open Format

/-- Successful reads of sends ignore later traffic. Draws are supplied
separately by the verifier and need no such assumption. -/
def Phase.Stable {R C : Type} : Phase R C → Prop
  | .send f => Format.Stable f.read
  | .draw .. => True
  | .append p q => p.Stable ∧ q.Stable
  | .each _ p => p.Stable
  | .list xs p => ∀ x ∈ xs, (p x).Stable
  | .via p .. => p.Stable

theorem frontPhase_stable {E : Type} (coin : Codec E) (bits : Nat) (S : Constraints) :
    (frontPhase coin bits S).Stable := by
  simp only [frontPhase,zerocheckPhase,lincheckPhase,ringSwitchPhase,Phase.rounds,Phase.Stable,
    Format.number,stable_vector,stable_fixed,stable_pair,and_true]

theorem sessionPhase_stable {E D : Type} (coin : Codec E) (bits : Nat) (digest : Codec D)
    (width : Nat) (S : Constraints) : (sessionPhase coin bits digest width S).Stable := by
  simp only [sessionPhase,twicePhase,repetitionPhase,frontPhase_stable,
    openingPhase,lastPhase,lanesPhase,foldPhase,closePhase,samplePhase,Phase.rounds,Phase.Stable,
    stable_said,stable_queries,Format.fixedList,Format.fields_eq,Format.number,stable_fixed,
    stable_pair,stable_list,and_true,implies_true]

theorem maskedSessionPhase_stable {E D : Type} (coin : Codec E) (bits : Nat) (digest : Codec D)
    (width : Nat) (S : Constraints) : (maskedSessionPhase coin bits digest width S).Stable := by
  simp only [maskedSessionPhase,Format.maskedReply_eq,twicePhase,maskedRepetitionPhase,frontPhase_stable,hiddenOpeningPhase,
    innerPhase,lastPhase,lanesPhase,foldPhase,closePhase,samplePhase,Phase.rounds,Phase.Stable,
    stable_said,stable_wide,stable_queries,Format.paths_eq,Format.fixedList,Format.fields_eq,Format.number,stable_maskedOpenings,stable_fixed,
    stable_pair,stable_list,and_true,true_and,and_self,implies_true]
  have n := stable_fixed coin bits
  exact stable_pair (stable_list (stable_said n)) (stable_pair (stable_wide n)
    (stable_pair (stable_list (stable_wide n)) (stable_pair (stable_said n) (stable_list (stable_fixed digest width)))))

end

namespace Phase

theorem length_readers {R C : Type} (p : Phase R C) :
    p.readers.length = sendCount p.turns := by
  induction p with
  | send | draw => rfl
  | append p q hp hq => rw [readers,List.length_append,turns_append,sendCount_append,hp,hq]
  | via p _ _ _ _ _ _ ih => exact ih
  | each n p ih =>
    rw [readers,turns_each]
    induction n with
    | zero => rfl
    | succ n h =>
      rw [List.replicate_succ,List.replicate_succ,List.flatten_cons,List.flatten_cons,
        List.length_append,sendCount_append,ih,h]
  | list xs p ih =>
    rw [readers,turns_list]
    induction xs with
    | nil => rfl
    | cons x xs h =>
      rw [List.flatMap_cons,List.flatMap_cons,List.length_append,sendCount_append,ih x,h]

def Closed (read : Message → Option Message) (m : Message) : Prop :=
  ∀ tail, read (m ++ tail) = some tail

/-- A successful parse of precisely this message suffices. The encoder
and its image play no role. -/
theorem Stable.extend {R C : Type} {p : Phase R C} (h : p.Stable) :
    ∀ f ∈ p.readers, ∀ m t, f m = some t → ∀ tail, f (m ++ tail) = some (t ++ tail) := by
  induction p with
  | send f =>
    intro g hg m rest ok tail
    simp only [readers,List.mem_singleton] at hg
    subst g
    obtain ⟨⟨x,t⟩,hx,e⟩ := Option.map_eq_some_iff.mp ok
    change t = rest at e
    subst rest
    change Format.Stable f.read at h
    exact congrArg (Option.map Prod.snd) (h m x t hx tail)
  | draw => simp [readers]
  | append p q hp hq =>
    intro f hf
    rcases List.mem_append.mp hf with a | a
    · exact hp h.1 f a
    · exact hq h.2 f a
  | via p _ _ _ _ _ _ ih => exact ih h
  | each n p ih =>
    intro f hf
    obtain ⟨fs,mem,a⟩ := List.mem_flatten.mp hf
    rw [(List.mem_replicate.mp mem).2] at a
    exact ih h f a
  | list xs p ih =>
    intro f hf
    obtain ⟨x,hx,a⟩ := List.mem_flatMap.mp hf
    exact ih x (h x hx) f a

theorem Stable.closed {R C : Type} {p : Phase R C} (h : p.Stable) :
    ∀ f ∈ p.readers, ∀ m, f m = some [] → Closed f m :=
  fun f hf m ok tail => h.extend f hf m [] ok tail

theorem Stable.closed_prefix {R C : Type} {p : Phase R C} (h : p.Stable)
    {fs later : List (Message → Option Message)} {ms : List Message}
    (split : p.readers = fs ++ later) (ok : List.Forall₂ (fun f m => f m = some []) fs ms) :
    List.Forall₂ Closed fs ms := by
  have all : ∀ f ∈ fs, ∀ m, f m = some [] → Closed f m := by
    intro f hf
    exact h.closed f (by rw [split]; exact List.mem_append_left _ hf)
  clear split
  induction ok with
  | nil => exact .nil
  | cons a _ ih => exact .cons (all _ (by simp) _ a) (ih fun f hf => all f (List.mem_cons_of_mem _ hf))


theorem readers_messages {R C : Type} (p : Phase R C) (b : p.Backs True) (r : R) (s : p.Shaped r) :
    List.Forall₂ Closed p.readers (p.messages r) := by
  induction p with
  | send f =>
    refine .cons (fun tail => ?_) .nil
    have h : f.read (f.write r ++ tail) = some (r,tail) := b trivial r tail
    exact congrArg (Option.map Prod.snd) h
  | draw => exact .nil
  | append p q hp hq => exact List.rel_append (hp b.1 _ s.1) (hq b.2 _ s.2)
  | via p _ _ _ _ _ _ h => exact h b _ s.1
  | each n p h =>
    change ∀ i, p.Shaped (r i) at s
    simp only [readers,messages]
    induction n with
    | zero => exact .nil
    | succ n ih =>
      rw [List.replicate_succ,List.ofFn_succ,List.flatten_cons,List.flatten_cons]
      exact List.rel_append (h b _ (s 0)) (ih b (fun i => r i.succ) (fun i => s i.succ))
  | list xs p h =>
    simp only [readers,messages,Shaped,Backs] at *
    induction xs generalizing r with
    | nil => exact .nil
    | cons x xs ih =>
      cases r with
      | nil => simp at s
      | cons y ys =>
        simp only [List.zip_cons_cons,List.flatMap_cons]
        refine List.rel_append (h x (b x (by simp)) y (s.2 (x,y) (by simp))) ?_
        exact ih (fun a ha => b a (by simp [ha])) ys
          ⟨Nat.succ.inj s.1,fun z hz => s.2 z (by simp [hz])⟩

/-- Each reader consumes exactly its own reply, regardless of following
replies. An additional suffix after the final reply is rejected. -/
theorem splitFrames_eq {fs : List (Message → Option Message)} {ms : List Message}
    (closed : List.Forall₂ Closed fs ms) (rest : Message) :
    splitFrames fs (ms.flatten ++ rest) = if rest = [] then some ms else none := by
  induction closed with
  | nil => cases rest <;> rfl
  | cons h _ ih =>
    simp only [List.flatten_cons, List.append_assoc, splitFrames, h _, Bind.bind, Option.bind_some,
      List.length_append, Nat.add_sub_cancel, List.take_left, ih]
    split <;> rfl

theorem readStream_eq {R C : Type} (p : Phase R C) (b : p.Backs True)
    (r : R) (s : p.Shaped r) (rest : Message) :
    p.readStream ((p.messages r).flatten ++ rest) = if rest = [] then some r else none := by
  rw [readStream, splitFrames_eq (p.readers_messages b r s)]
  split
  · exact (p.replied b r s).all
  · rfl

private theorem splitFrames_prefix {fs : List (Message → Option Message)}
    (stable : ∀ f ∈ fs, ∀ m t, f m = some t → ∀ tail, f (m ++ tail) = some (t ++ tail))
    {xs tail : Message} (extra : tail ≠ []) (ok : splitFrames fs xs ≠ none) :
    splitFrames fs (xs ++ tail) = none := by
  induction fs generalizing xs with
  | nil =>
    cases xs with
    | nil => cases tail <;> simp_all [splitFrames]
    | cons => exact False.elim (ok rfl)
  | cons f fs ih =>
    cases hx : f xs with
    | none => simp [splitFrames,hx] at ok
    | some t =>
      have next : splitFrames fs t ≠ none := by
        intro fail
        simp [splitFrames,hx,fail] at ok
      have stop := ih (fun g hg => stable g (List.mem_cons_of_mem _ hg)) next
      simp [splitFrames,stable f (by simp) xs t hx tail,stop]

/-- No two successful streams are proper prefixes of one another.
This applies even to noncanonical inputs from an arbitrary peer. -/
theorem Stable.prefix_free {R C : Type} {p : Phase R C} (h : p.Stable)
    {xs tail : Message} (extra : tail ≠ []) (ok : p.readStream xs ≠ none) :
    p.readStream (xs ++ tail) = none := by
  have parsed : splitFrames p.readers xs ≠ none := by
    intro fail
    exact ok (by rw [readStream,fail]; rfl)
  rw [readStream,splitFrames_prefix h.extend extra parsed]
  rfl

theorem Stable.truncated {R C : Type} {p : Phase R C} (h : p.Stable)
    {xs : Message} (ok : p.readStream xs ≠ none) {n : Nat} (short : n < xs.length) :
    p.readStream (xs.take n) = none := by
  by_contra early
  have extra : xs.drop n ≠ [] := by simp [List.drop_eq_nil_iff, Nat.not_le.mpr short]
  exact ok (by simpa only [List.take_append_drop] using h.prefix_free extra early)

end Phase

namespace Network

/-- Split the bit stream with the actual response formats. The outer
reader still checks the resulting messages with the phase's ordinary parser. -/
def readBits : List (Message → Option Message) → Nat → Message → Option Message
  | [],_,_ => none
  | f :: _,0,xs => (f xs).map fun tail => xs.take (xs.length - tail.length)
  | f :: fs,i+1,xs => (f xs).bind (readBits fs i)

theorem readBits_prefix {fs : List (Message → Option Message)} {ms : List Message}
    (h : List.Forall₂ Phase.Closed fs ms) (later : List (Message → Option Message)) (i : Nat) (hi : i < ms.length) (extra : Message) :
    readBits (fs ++ later) i ((ms.take (i+1)).flatten ++ extra) = ms[i]? := by
  induction h generalizing i with
  | nil => simp at hi
  | cons first rest ih =>
    cases i with
    | zero => simp [readBits,first _]
    | succ i =>
      simp only [List.cons_append,List.take_succ_cons,List.flatten_cons,List.append_assoc,readBits,first _,
        Option.bind_some,List.getElem?_cons_succ]
      exact ih i (Nat.lt_of_succ_lt_succ hi)

/-- If the next format cannot parse the rest of the stream, no
amount of re-reading the preceding messages can complete that turn. -/
theorem readBits_none {fs : List (Message → Option Message)} {ms : List Message}
    (h : List.Forall₂ Phase.Closed fs ms) (next : Message → Option Message)
    (later : List (Message → Option Message)) (bits : Message) (fail : next bits = none) :
    readBits (fs ++ next :: later) ms.length (ms.flatten ++ bits) = none := by
  induction h with
  | nil => simp [readBits,fail]
  | cons first rest ih =>
    simp only [List.cons_append,List.length_cons,List.flatten_cons,List.append_assoc,readBits,
      first _,Option.bind_some]
    exact ih

private theorem encode_packets {V : Type} (reply : Message → List V) (encode : List V → Message)
    (append : ∀ x y, encode (x ++ y) = encode x ++ encode y) (empty : encode [] = []) :
    ∀ xs : List Message, (∀ m ∈ xs, encode (reply m) = m) →
    encode (xs.flatMap reply) = xs.flatten := by
  intro xs
  induction xs with
  | nil => exact fun _ => empty
  | cons x xs ih =>
    intro h
    rw [List.flatMap_cons,append,h x (by simp),ih (fun m e => h m (List.mem_cons_of_mem _ e)),List.flatten_cons]

variable {L : Type} [DecidableEq L] (p v : L) (ne : p ≠ v)
include ne

/-- Keep an endpoint delivery atomic. Its encoding is used solely by
the reader. Only replies in this run have to round-trip. -/
theorem packets_closed {V : Type} (reply challenge : Message → List V) (encode : List V → Message)
    (append : ∀ x y, encode (x ++ y) = encode x ++ encode y) (empty : encode [] = [])
    {ts : List Move} {ms ds : List Message} {fs : List (Message → Option Message)}
    (readers later : List (Message → Option Message)) (split : readers = fs ++ later)
    (hm : ms.length = sendCount ts) (hd : ds.length = drawCount ts)
    (closed : List.Forall₂ Phase.Closed fs ms) (back : ∀ m ∈ ms, encode (reply m) = m) :
    Framed p ts ms ds (List.flatMap challenge)
      (fun i ys => readBits readers i (encode (ys.map Prod.snd))) (packets p v reply challenge ts ms ds) := by
  refine packets_framed p v ne reply challenge _ _ _ _ hm hd ?_
  intro i hi more
  have h := encode_packets reply encode append empty (ms.take (i+1)) (fun m e => back m (List.mem_of_mem_take e))
  simp only [List.map_append,List.map_map,Function.comp_def,append]
  simpa [h,split] using readBits_prefix closed later i hi (encode (more.map Prod.snd))

/-- The log consists of values. Encoding them to find message
boundaries does not introduce intermediate delivery steps. -/
theorem Records.encoded {V R C : Type} {sends : Prop} {A : L → Type}
    {net rest : ∀ l, Endpoint L V (A l)} {senders : List L} {allow : Delivery L V → Bool}
    (reply challenge : Message → List V) (encode : List V → Message)
    (append : ∀ x y, encode (x ++ y) = encode x ++ encode y) (empty : encode [] = [])
    (phase : Phase R C) (b : phase.Backs sends) (c : C) (fit : phase.Fits c)
    {ms : List Message} (hm : ms.length = sendCount phase.turns)
    (closed : List.Forall₂ Phase.Closed phase.readers ms) (back : ∀ m ∈ ms, encode (reply m) = m)
    (ran : executePrefix net senders allow =
      (Network.packets p v reply challenge phase.turns ms (phase.draws c),rest)) :
    Records (A := A) p phase.turns (List.flatMap challenge)
      (fun i ys => readBits phase.readers i (encode (ys.map Prod.snd))) phase.reply (net p) (phase.draws c)
      (phase.reply.all ms) :=
  ⟨net,rest,senders,allow,_,_,_,rfl,ran,
    packets_closed p v ne reply challenge encode append empty phase.readers [] (List.append_nil _).symm
      hm (phase.length_draws c fit) closed back,
    hm,widths_at (phase.widths b c fit),.inl ⟨rfl,phase.length_draws c fit,rfl⟩⟩

/-- The raw messages may be noncanonical. Test each one with its own
reader and use the ordinary parser for the final result. -/
theorem Records.parsed {V R C : Type} {sends : Prop} {A : L → Type}
    {net rest : ∀ l, Endpoint L V (A l)} {senders : List L} {allow : Delivery L V → Bool}
    (reply challenge : Message → List V) (encode : List V → Message)
    (append : ∀ x y, encode (x ++ y) = encode x ++ encode y) (empty : encode [] = [])
    (phase : Phase R C) (b : phase.Backs sends) (stable : phase.Stable) (c : C) (fit : phase.Fits c)
    {ms : List Message} (ok : List.Forall₂ (fun f m => f m = some []) phase.readers ms)
    (back : ∀ m ∈ ms, encode (reply m) = m)
    (ran : executePrefix net senders allow =
      (packets p v reply challenge phase.turns ms (phase.draws c),rest)) :
    Records (A := A) p phase.turns (List.flatMap challenge)
      (fun i ys => readBits phase.readers i (encode (ys.map Prod.snd))) phase.reply (net p) (phase.draws c)
      (phase.reply.all ms) :=
  Records.encoded p v ne reply challenge encode append empty phase b c fit
    (ok.length_eq.symm.trans phase.length_readers) (stable.closed_prefix (List.append_nil _).symm ok) back ran

/-- Any well-shaped response, sent bit by bit. This uses no honesty
hypothesis on the endpoint. The reader depends only on the phase. -/
theorem Records.phase {R C : Type} {A : L → Type} {net rest : ∀ l, Endpoint L Bool (A l)}
    {senders : List L} {allow : Delivery L Bool → Bool}
    (phase : Phase R C) (b : phase.Backs True) (r : R) (s : phase.Shaped r) (c : C) (fit : phase.Fits c)
    (ran : executePrefix net senders allow =
      (packets p v id id phase.turns (phase.messages r) (phase.draws c),rest)) :
    Records (A := A) p phase.turns (List.flatMap id)
      (fun i ys => readBits phase.readers i (ys.map Prod.snd)) phase.reply (net p) (phase.draws c) (some r) := by
    rw [← (phase.replied b r s).all]
    exact Records.encoded p v ne id id id (fun _ _ => rfl) rfl phase b c fit (phase.length_messages r s) (phase.readers_messages b r s) (fun _ _ => rfl) ran

/-- A log can end partway through a reply. Include both the delivered
fragment and every value still available without a new challenge.
Temporary pauses while a complete reply is ready cannot count as failures. -/
theorem Records.unreadable {V R C : Type} {sends : Prop} {A : L → Type}
    {net rest : ∀ l, Endpoint L V (A l)} {senders : List L} {allow : Delivery L V → Bool}
    (reply challenge : Message → List V) (encode : List V → Message)
    (append : ∀ x y, encode (x ++ y) = encode x ++ encode y) (empty : encode [] = [])
    (phase : Phase R C) (b : phase.Backs sends) (c : C) (fit : phase.Fits c)
    (pre post : List Move) (turn : phase.turns = pre ++ .send :: post)
    (fs : List (Message → Option Message)) (next : Message → Option Message)
    (later : List (Message → Option Message)) (split : phase.readers = fs ++ next :: later)
    {ms : List Message} (hm : ms.length = sendCount pre)
    (closed : List.Forall₂ Phase.Closed fs ms) (back : ∀ m ∈ ms, encode (reply m) = m)
    (fragment : List (Delivery L V)) (quiet : receivedBy p fragment = [])
    (ran : executePrefix net senders allow =
      (packets p v reply challenge pre ms ((phase.draws c).take (drawCount pre)) ++ fragment,rest))
    (fail : next (encode ((sentBy p fragment ++ repliesTo (rest p) []).map Prod.snd)) = none) :
    Records (A := A) p phase.turns (List.flatMap challenge)
      (fun i ys => readBits phase.readers i (encode (ys.map Prod.snd))) phase.reply (net p) (phase.draws c) none := by
  have le : drawCount pre ≤ (phase.draws c).length := by
    rw [phase.length_draws c fit,turn,drawCount_append]
    omega
  have count : ((phase.draws c).take (drawCount pre)).length = drawCount pre := by simp [le]
  obtain ⟨ins,out⟩ := packets_io p v ne reply challenge pre ms _ hm count
  have frame := packets_closed p v ne reply challenge encode append empty phase.readers (next :: later)
    split hm count closed back
  refine ⟨net,rest,senders,allow,_,ms,pre,rfl,ran,?_,hm,?_,.inr ⟨post,turn,le,?_,?_,rfl⟩⟩
  · intro a d eq
    have ha : drawCount a ≤ drawCount pre := by rw [eq,drawCount_append]; omega
    obtain ⟨t,u,h,seen,parsed⟩ := frame a d eq
    refine ⟨t,u ++ fragment,by rw [h,List.append_assoc],?_,parsed⟩
    simpa only [List.take_take,Nat.min_eq_left ha] using seen
  · intro a d n e
    apply widths_at (phase.widths b c fit) a (d ++ .send :: post) n
    simp [turn,e]
  · unfold receivedBy at ins quiet ⊢
    rw [List.filterMap_append,quiet,List.append_nil,ins]
  · dsimp only
    unfold sentBy at out ⊢
    rw [List.filterMap_append,out,List.append_assoc,← hm,split,List.map_append,List.map_map,append]
    have h := encode_packets reply encode append empty ms back
    simpa [sentBy,Function.comp_def,h] using readBits_none closed next later _ fail

end Network
end Constructions.FlockTyped
