import security.Properties.Computation
import security.Proofs.Unroll

namespace Verity.Program
open Rounds (Party Inputs)
variable {I : Inputs}

/-- Even knowing only the concatenation, the first reply and the
    remaining bits are unique. This includes empty replies and aborts. -/
theorem frame_unique {a b : Option Rounds.Message} {s t : List Bool}
    (h : frame a ++ s = frame b ++ t) : a = b ∧ s = t := by
  cases a with
  | none => cases b <;> simp [frame] at * <;> assumption
  | some xs =>
    cases b with
    | none => simp [frame] at h
    | some ys =>
      induction xs generalizing ys with
      | nil => cases ys <;> simp [frame] at * <;> assumption
      | cons x xs ih =>
        cases ys with
        | nil => simp [frame] at h
        | cons y ys =>
          simp only [frame,List.flatMap_cons,List.cons_append,List.nil_append,
            List.cons.injEq,true_and] at h
          have rest := ih (ys := ys) (by simpa [frame] using h.2)
          exact ⟨by rw [h.1,Option.some.inj rest.1], rest.2⟩

/-- An earlier decision is unchanged by any later messages or aborts. -/
theorem replay_before {Op : Nat → Type} {n : Nat} (eval : ∀ {k}, Op k → Bits k → Bool)
    (P : Program Op n) (initial : Fin n → Initial × Bool) (fresh : Nat → List Fresh)
    (a : Rounds.Protocol I) (p : Party) (cut : Nat) (m later : Rounds.History)
    (bound : cut ≤ m.size) :
    replay eval P initial fresh a p (m ++ later) (some cut) =
      replay eval P initial fresh a p m (some cut) := by
  have same : (turns a p (m ++ later)).take cut = (turns a p m).take cut := by
    simp only [turns, ← List.map_take]
    apply List.map_congr_left
    intro i hi
    have lt : i < m.size := by simp at hi; omega
    simp only [Array.toList_append,List.take_append_of_le_length
      (show i ≤ m.toList.length by simp;omega),Array.getElem?_append_left lt]
  have big : cut ≤ (m ++ later).size := by simp; omega
  simp only [replay,Option.getD,big,bound,decide_true,same]

variable {Op : Nat → Type} {n : Nat}
    {eval : ∀ {k}, Op k → Bits k → Bool}
    {P : Program Op n} {initial : Fin n → Initial × Bool} {fresh : Nat → List Fresh}
    {a : Rounds.Protocol I} {p : Party} {input : Nat → Rounds.Provider I Id}
    {m : Rounds.History} {cut : Nat}
    {h : Σ k, History Op k}

theorem Realizes.path (ok : Realizes eval P initial fresh a p input m cut h) :
    (∃ q : State eval, run (start eval P initial) (events ((turns a p m).take cut) fresh) = some q ∧
      (⟨_,q.history⟩ : Σ k, History Op k) = h) ∧
    h.2.sent = ((turns a p m).take cut).flatMap Turn.outgoing := by
  have played := ok.1
  dsimp only [replay,Option.getD,Option.isNone] at played
  split at played <;> try contradiction
  simp only [Option.filter] at played
  split at played
  · split at played
    · rename_i actual good
      cases Option.some.inj played
      exact ⟨execute_path eval P initial _ actual,eq_of_beq good⟩
    · contradiction
  · contradiction

theorem Realizes.outputs (ok : Realizes eval P initial fresh a p input m cut h) :
    List.ofFn (h.2.circuit.evaluate eval h.2.inputs ∘ h.2.circuit.output) =
      ((turns a p m).take cut).flatMap Turn.outgoing := by
  obtain ⟨⟨q,_,rfl⟩,same⟩ := ok.path
  exact (execution q).trans same

/-- Replaying two decisions of the same protocol can only extend the
    earlier circuit. Its gates, values and sends survive unchanged. -/
theorem Realizes.grows {stop : Nat} {later : Σ k, History Op k}
    (l : Realizes eval P initial fresh a p input m cut h)
    (r : Realizes eval P initial fresh a p input m stop later) (order : cut ≤ stop) :
    h.2.Extends later.2 := by
  obtain ⟨⟨_,first,rfl⟩,_⟩ := l.path
  obtain ⟨⟨_,last,rfl⟩,_⟩ := r.path
  have earlier := List.take_prefix cut ((turns a p m).take stop)
  rw [List.take_take,Nat.min_eq_left order] at earlier
  obtain ⟨rest,hrest⟩ := earlier
  rw [← hrest, events, List.zipIdx_append, List.flatMap_append, resume] at last
  unfold events at first
  rw [first] at last
  exact preserves last

/-- Compare two transcripts of the same program. All transmissions up
    to a shared local input prefix agree, regardless of future traffic. -/
theorem Realizes.before {other : Rounds.History} {cut' : Nat} {later : Σ k, History Op k}
    {input' : Nat → Rounds.Provider I Id} {fresh' : Nat → List Fresh}
    (l : Realizes eval P initial fresh a p input m cut h)
    (r : Realizes eval P initial fresh' a p input' other cut' later)
    (past : List Event)
    (left : past <+: events ((turns a p m).take cut) fresh)
    (right : past <+: events ((turns a p other).take cut') fresh') :
    (((turns a p m).take cut).flatMap Turn.outgoing).take (sends past) =
    (((turns a p other).take cut').flatMap Turn.outgoing).take (sends past) := by
  obtain ⟨u,hu⟩ := left
  obtain ⟨v,hv⟩ := right
  obtain ⟨⟨_,a1,rfl⟩,b1⟩ := l.path
  obtain ⟨⟨_,a2,rfl⟩,b2⟩ := r.path
  rw [← hu] at a1
  rw [← hv] at a2
  obtain ⟨mid,h,_,_⟩ := causal_prefix a1 a2
  dsimp only at b1 b2
  rw [← b1,← b2,Program.before h a1,Program.before h a2]

end Verity.Program
