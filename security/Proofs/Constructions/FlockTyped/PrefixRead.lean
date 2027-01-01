module

public import constructions.FlockTyped.MaskedConversation

/-! A successful read is final, even on bits that no honest encoder emits.
The only property used of a codec is that it sees a fixed-width slice. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Format
open Verity Rounds

variable {X Y : Type}

/-- The circuit decides whether all bits were consumed. Typed decoding
can independently reject invalid encodings within the delivered fields. -/
theorem framed_decode (f : Format X) {r : Message → Option Message}
    (p : ∀ n, Circuit.Program Circuit.BoolGate (Frame.buffer n) (Frame.cursor n))
    (hp : ∀ n, Frame.Advances (p n) r) (h : Tracks f r)
    (m : Message) {n : Nat} (fit : m.length ≤ n) :
    (framed f p hp h).codec.decode m =
      if (Frame.complete (p n)).run @Circuit.BoolGate.eval id (Frame.delivered n m) 0
      then (f.read m).map Prod.fst else none := by
  rw [framed_eq, (hp n).complete m fit]
  unfold codec
  cases ok : f.read m with
  | none => simp [ok]
  | some pair =>
    obtain ⟨x,t⟩ := pair
    rw [h _ _ _ ok]
    cases t <;> simp [ok]

theorem queries_decode (c : Codec X) (w : Nat) (m : Message) {n : Nat} (fit : m.length ≤ n) :
    (queries c w).codec.decode m =
      if (Frame.complete (Frame.queries w n)).run @Circuit.BoolGate.eval id (Frame.delivered n m) 0
      then ((list (queried (paths c w))).read m).map Prod.fst else none := by
  unfold queries
  exact framed_decode _ _ _ _ m fit

theorem maskedReply_decode (coin : Codec X) (bits : Nat) (digest : Codec Y) (w : Nat)
    (m : Message) {n : Nat} (fit : m.length ≤ n) :
    (maskedReply coin bits digest w).codec.decode m =
      if (Frame.complete (Frame.maskedReply bits w n)).run @Circuit.BoolGate.eval id (Frame.delivered n m) 0
      then ((maskedOpenings (.number coin bits) (.queries digest w) (.paths digest w)).read m).map Prod.fst
      else none := by
  unfold maskedReply
  exact framed_decode _ _ _ _ m fit

def Stable (read : Message → Option (X × Message)) : Prop :=
  ∀ m x rest, read m = some (x,rest) → ∀ tail, read (m ++ tail) = some (x,rest ++ tail)

theorem Stable.bind {r : Message → Option (X × Message)} {s : X → Message → Option (Y × Message)}
    (h : Stable r) (k : ∀ x, Stable (s x)) :
    Stable (fun m => (r m).bind fun (x,t) => s x t) := by
  intro m y rest ok tail
  obtain ⟨⟨x,t⟩,hx,hy⟩ := Option.bind_eq_some_iff.mp ok
  dsimp only
  rw [h _ _ _ hx, Option.bind_some]
  exact k x t y rest hy tail

theorem Stable.map {r : Message → Option (X × Message)} (h : Stable r) (f : X → Y) :
    Stable (fun m => (r m).map fun (x,t) => (f x,t)) := by
  intro m y rest ok tail
  obtain ⟨⟨x,t⟩,hx,e⟩ := Option.map_eq_some_iff.mp ok
  cases e
  dsimp only
  rw [h _ _ _ hx]
  rfl

theorem stable_fixed (c : Codec X) (w : Nat) : Stable (fixed c w).read := by
  intro m x rest ok tail
  simp only [fixed_read] at ok ⊢
  split at ok
  · rename_i le
    obtain ⟨_,hx,e⟩ := Option.map_eq_some_iff.mp ok
    cases e
    rw [ite_eq_left (by simp; omega),List.take_append_of_le_length le,List.drop_append_of_le_length le,hx]
    rfl
  · contradiction

theorem stable_pair {f : Format X} {g : Format Y} (h : Stable f.read) (k : Stable g.read) :
    Stable (f.pair g).read :=
  by
    intro m z rest ok tail
    simp only [pair] at ok ⊢
    obtain ⟨⟨x,t⟩,hx,hy⟩ := Option.bind_eq_some_iff.mp ok
    change (g.read t).map (fun (y,u) => ((x,y),u)) = some (z,rest) at hy
    obtain ⟨⟨y,u⟩,hu,e⟩ := Option.map_eq_some_iff.mp hy
    cases e
    simp only [h _ _ _ hx tail,Option.bind_some,k _ _ _ hu tail,Option.map_some]

theorem stable_map {f : Format X} (h : Stable f.read) (to : X → Y) (back : Y → X) :
    Stable (f.map to back).read := h.map to

theorem stable_vector {f : Format X} (h : Stable f.read) (n : Nat) : Stable (f.vector n).read := by
  change Stable (readVector f n)
  induction n with
  | zero => intro m x t e tail; simp [readVector] at e; simp [readVector,e.1,e.2]
  | succ n ih =>
    simp only [readVector]
    exact h.bind (s := fun x t => (readVector f n t).map fun (v,u) => (prepend x v,u))
      fun x => ih.map (prepend x)

theorem stable_count {f : Format X} (h : Stable f.read) (n : Nat) : Stable (readCount f n) := by
  induction n with
  | zero => intro m x t e tail; simp [readCount] at e; simp [readCount,e.1,e.2]
  | succ n ih =>
    simp only [readCount]
    exact h.bind (s := fun x t => (readCount f n t).map fun (v,u) => (x :: v,u))
      fun x => ih.map (x :: ·)

theorem stable_length : Stable readLength := by
  intro m
  induction m with
  | nil => simp [readLength]
  | cons b m ih =>
    cases b
    · simp [readLength]
    · intro n t ok tail
      simp only [readLength] at ok
      obtain ⟨⟨a,u⟩,ha,e⟩ := Option.map_eq_some_iff.mp ok
      cases e
      simp [readLength,ih _ _ ha tail]

theorem stable_list {f : Format X} (h : Stable f.read) : Stable f.list.read := by
  simp only [Format.list, frame_read]
  exact stable_length.bind (s := readCount f) (stable_count h)

theorem stable_bit : Stable bit.read := stable_fixed Codec.bit 1

end Constructions.FlockTyped.Format

namespace Constructions.FlockTyped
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

theorem stable_bits : Stable bits.read := by
  rw [bits_eq]
  exact stable_list stable_bit

theorem stable_queried {D : Type} {f : Format (List (List D))} (h : Stable f.read) : Stable (queried f).read := by
  unfold queried
  rw [rows_eq, words_eq, salts_eq]
  apply stable_map
  exact stable_pair (stable_list (stable_list (stable_vector stable_bit 128)))
    (stable_pair (stable_list stable_bits) h)

theorem stable_queries {D : Type} (digest : Codec D) (width : Nat) :
    Stable (queries digest width).read := by
  simp only [queries_eq,paths_eq,fixedList,fields_eq]
  exact stable_list (stable_queried (stable_list (stable_list (stable_fixed digest width))))

theorem stable_wide {E : Type} {f : Format E} (h : Stable f.read) : Stable f.wide.read := by
  apply stable_map
  exact stable_pair h h

theorem stable_said {E : Type} {f : Format E} (h : Stable f.read) : Stable f.said.read :=
  stable_pair (stable_wide h) (stable_wide h)

theorem stable_maskedOpenings {E D : Type} {f : Format E} {d : Format (List (List D))}
    {table : Format (List (Queried D))} (h : Stable f.read) (q : Stable table.read)
    (k : Stable d.read) : Stable (maskedOpenings f table d).read := by
  unfold maskedOpenings
  rw [salts_eq]
  apply stable_map
  exact stable_pair q (stable_pair h (stable_pair stable_bits
    (stable_pair (stable_list (stable_pair h h))
      (stable_pair (stable_list stable_bits) k))))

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

end Constructions.FlockTyped
