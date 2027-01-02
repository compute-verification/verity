module

public import security.Proofs.Endpoint.Input
public import Proofs.Constructions.FlockTyped.SessionChecks
public import Mathlib.Data.List.Forall2

public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Endpoint Rounds

theorem Frame.consumed {ts : List Frame.Check} {ms : List Message}
    (ok : Frame.consume ts ms = some []) :
    List.Forall₂ (fun t m => Frame.runCheck (t m.length) (Frame.delivered m.length m) = true) ts ms := by
  induction ts generalizing ms with
  | nil =>
    rw [consume,Option.some.injEq] at ok
    exact ok.symm ▸ .nil
  | cons t ts ih =>
    cases ms with
    | nil => cases ok
    | cons m ms =>
      rw [consume] at ok
      split at ok
      · exact .cons (by assumption) (ih ok)
      · contradiction

theorem Replies.Checks.consumed {A : Type} {r : Replies A} {ts : List Frame.Check}
    (h : r.Checks ts) {ms : List Message} {x : A} (ok : r.all ms = some x) :
    Frame.consume ts ms = some [] := by
  have e := h.all ms
  rw [ok,Option.isSome_some,true_eq_decide_iff] at e
  exact e

/-- An accepted frame fits any larger buffer and has no accepted
proper prefix in that buffer. -/
def Frame.Delimits (check : Frame.Check) : Prop :=
  ∀ m : Message, Frame.runCheck (check m.length) (Frame.delivered m.length m) = true →
    ∀ limit, m.length ≤ limit → ∀ i, i ≤ m.length →
      (Frame.runCheck (check limit) (Frame.delivered limit (m.take i)) = true ↔ i = m.length)

theorem Format.Framing.delimits {T : Type} {f : Format T} (h : f.Framing)
    (stable : Stable f.read) : Frame.Delimits h.test := by
  intro m pass limit fit i le
  have valid : (m.take i).length ≤ limit := Nat.le_trans (List.length_take_le ..) (Nat.le_trans le fit)
  rw [Frame.runCheck_eq,h.correct _ _ (Nat.le_refl _),Suffix.decode (f := f) (fun _ => rfl),
    decide_eq_true_eq] at pass
  rw [Frame.runCheck_eq,h.correct _ _ valid,Suffix.decode (f := f) (fun _ => rfl),decide_eq_true_eq]
  refine first_complete (read := fun p => (f.read p).map Prod.snd) ?_ pass i le
  intro p hp tail
  obtain ⟨⟨y,t⟩,hy,e⟩ := Option.map_eq_some_iff.mp hp
  change t = [] at e
  subst t
  exact congrArg (Option.map Prod.snd) (stable _ _ _ hy tail)

namespace Frame

variable {L : Type} {a b : L} {ts : List Frame.Check} {ms : List Message}

private theorem frame_complete
    (ends : ∀ t ∈ ts, Frame.Delimits t)
    (ok : Frame.consume ts ms = some []) {limit : Nat}
    {reader : Endpoint L Bool (Option Message)} {m : Message}
    (mem : (reader,m) ∈ (ts.map (Frame.receiveChecked b limit)).zip ms) :
    ∃ test, reader = receiveUntil b test limit [] ∧
      (m.length ≤ limit → ∀ i, i ≤ m.length → (test (m.take i) = true ↔ i = m.length)) := by
  rw [List.zip_map_left] at mem
  obtain ⟨⟨t,z⟩,pair,eq⟩ := List.mem_map.mp mem
  obtain ⟨rfl,rfl⟩ := Prod.mk.inj eq
  refine ⟨_,rfl,fun fit => ?_⟩
  exact ends t (List.of_mem_zip pair).1 z ((List.forall₂_iff_zip.mp (consumed ok)).2 pair) limit fit

variable [DecidableEq L]

/-- The bit verifier reads exactly the supplied messages if its request
expects that many replies and the individual frames fit the buffer. -/
theorem read_consumed (ne : a ≠ b)
    (ends : ∀ t ∈ ts, Frame.Delimits t)
    (req : Endpoint L Message Bool) {ms : List Message}
    (total : fromInputs b req ms = some true)
    (ok : Frame.consume ts ms = some []) (limit : Nat) (xs : Message) :
    fromInputs b (req.readFrames (fun _ reader => reader)
      (ts.map (Frame.receiveChecked b limit))) xs = some (some ms) ↔
        xs = ms.flatten ∧ ∀ m ∈ ms, m.length ≤ limit := by
  have frames := Frame.consumed ok
  refine fromInputs_readFrames b req (fun _ r => r) (fun m => m.length ≤ limit)
    _ xs ms total (by rw [List.length_map,frames.length_eq]; exact Nat.le_refl _) ?_
  intro reader m mem u
  obtain ⟨test,rfl,first⟩ := frame_complete ends ok mem
  rw [fromInputs_receiveUntil ne,and_iff_left_of_imp first]

/-- A peer that produces the requested frame on every live prefix delivers
the complete list. All widths and completion tests come from the format. -/
theorem bitReplies_honest (ne : a ≠ b) (limit : Nat)
    (ends : ∀ t ∈ ts, Frame.Delimits t)
    (p q req : Endpoint L Message Bool) (reply : Nat → Message → Option Message)
    (actual : p.fragment = req.fragment) (layout : SameLayout q p)
    (total : fromInputs b req ms = some true)
    (ok : Frame.consume ts ms = some [])
    (fits : ∀ m ∈ ms, m.length ≤ limit)
    (answers : ∀ rs : List Message, rs.length < ms.length →
      reply rs.length ((p.repliesTo rs).flatMap Prod.snd) = ms[rs.length]?) :
    (runAgainst a b (p.readFrames (fun _ r => r) (ts.map (Frame.receiveChecked b limit)))
      (answerTo a reply q 0 [])).bind Prod.fst = some ms := by
  rw [layout.answerTo_eq,← answerTo_fragment _ _ p,← readFrames_fragment,actual,
    answerTo_fragment,readFrames_fragment]
  refine readFrames_answerTo a b (fun _ r => r) ne req _ ms reply
    total (by rw [List.length_map,(Frame.consumed ok).length_eq]; exact Nat.le_refl _) ?_ ?_
  · intro reader m mem r
    obtain ⟨test,rfl,first⟩ := frame_complete ends ok mem
    have fit := fits _ (List.of_mem_zip mem).2
    exact (receiveUntil_iff ne _ _ _ _ _).mpr ⟨rfl,fit,first fit⟩
  · intro rs _ lt
    rw [← repliesTo_fragment,← actual,repliesTo_fragment]
    exact answers rs lt

end Frame

namespace Deployed
open Format in
theorem session_delimits (S : Constraints) :
    (∀ t ∈ (plainFraming S).tests, Frame.Delimits t) ∧
      (∀ t ∈ (maskedFraming S).tests, Frame.Delimits t) := by
  dsimp +instances only [plainFraming,plainRepFrames,maskedFraming,maskedRepFrames,hiddenFrames,levelFrames,frontFrames,foldFrames,
    id,inferInstance,Format.Framed.map,Format.Framed.pair,Format.Framed.many,Format.Framed.one,Format.Framed.indexed]
  have n : Stable (number numberCodec 128).read := stable_fixed numberCodec 128
  have cap : Stable (fixedList digestCodec 512).read := by
    rw [fixedList,fields_eq]; exact stable_list (stable_fixed digestCodec 512)
  have word : Stable ((number numberCodec 128).fields 128 (width_number numberCodec 128)).read := by
    rw [fields_eq]; exact stable_list n
  have last : Stable (maskedReply numberCodec 128 digestCodec 512).read := by
    rw [maskedReply_eq,paths_eq]
    exact stable_maskedOpenings n (stable_queries digestCodec 512) (stable_list cap)
  have hidden := stable_pair (stable_list (stable_said n)) (stable_pair (stable_wide n)
    (stable_pair (stable_list (stable_wide n)) (stable_pair (stable_said n) cap)))
  simp only [List.forall_mem_append,List.forall_mem_singleton,List.forall_mem_flatten,List.forall_mem_replicate,
    List.forall_mem_flatMap,Framing.delimits,last,hidden,stable_queries,cap,word,n,stable_said n,
    stable_fixed digestCodec 512,stable_pair (stable_wide n) (stable_wide n),
    stable_pair (stable_vector n 64) (stable_vector n 64),stable_vector n,stable_pair n n,
    stable_pair n (stable_said n),stable_pair (stable_list (stable_said n)) cap,
    stable_pair (stable_list (stable_said n)) word,or_true,and_self,implies_true]

end Deployed
end Constructions.FlockTyped
