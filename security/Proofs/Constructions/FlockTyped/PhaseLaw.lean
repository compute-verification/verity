import Proofs.Constructions.FlockTyped.FormatLaw
import Proofs.Constructions.FlockTyped.PhaseLists
import Proofs.Constructions.FlockTyped.TurnsLaw

/-! **A phase's messages and draws are read back**, proved once for each way a phase is made: the prover's message, the
verifier's draw, one phase after another, a phase n times over, and a phase under other fields (`Phase.InOrder`,
`Phase.ReadsBack`). A phase built from them has both by the same steps. -/
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Rounds

/-! ## Counts and widths of the moves -/

/-- The moves' draws. -/
def drawCount (ts : List Move) : Nat := ts.countP Move.isDraw

/-- The moves' messages. -/
def sendCount (ts : List Move) : Nat := ts.countP fun t => !t.isDraw

theorem drawCount_append (a b : List Move) : drawCount (a ++ b) = drawCount a + drawCount b := List.countP_append ..

theorem sendCount_append (a b : List Move) : sendCount (a ++ b) = sendCount a + sendCount b := List.countP_append ..

/-- The widths of the moves' draws, in order. -/
def drawWidths : List Move → List Nat
  | [] => []
  | .send :: ts => drawWidths ts
  | .draw b :: ts => b :: drawWidths ts

theorem drawWidths_append : ∀ a b : List Move, drawWidths (a ++ b) = drawWidths a ++ drawWidths b
  | [], _ => rfl
  | .send :: a, b => drawWidths_append a b
  | .draw x :: a, b => congrArg (x :: ·) (drawWidths_append a b)

/-! ## Readers, one after another -/

section reads
variable {B X Y : Type}

theorem reads_pure (x : X) : Reads (pure x : StateT (List B) Option X) [] x := fun _ => rfl

/-- One reader, then another. -/
theorem reads_pairM {r : StateT (List B) Option X} {q : StateT (List B) Option Y} {m n : List B} {x : X} {y : Y}
    (a : Reads r m x) (b : Reads q n y) : Reads (do let x ← r; let y ← q; pure (x, y)) (m ++ n) (x, y) := fun rest => by
  simp [a _, b _]

theorem reads_vectorM {r : StateT (List B) Option X} {w : X → List B} {ok : X → Prop}
    (each : ∀ x, ok x → Reads r (w x) x) : ∀ (n : Nat) (v : Fin n → X), (∀ i, ok (v i)) →
      Reads (vectorM r n) (List.ofFn fun i => w (v i)).flatten v
  | 0, v, _ => fun rest => by
    have : v = Fin.elim0 := funext fun i => i.elim0
    subst this
    rfl
  | n + 1, v, h => fun rest => by
    have tail := reads_vectorM each n (fun i => v i.succ) (fun i => h i.succ) rest
    have first := each (v 0) (h 0) ((List.ofFn fun i => w (v i.succ)).flatten ++ rest)
    have e : Fin.cases (motive := fun _ => X) (v 0) (fun i => v i.succ) = v :=
      funext fun i => by cases i using Fin.cases <;> rfl
    simp only [vectorM, StateT.run_bind, List.ofFn_succ, List.flatten_cons, List.append_assoc, first, tail,
      StateT.run_pure, Option.bind_eq_bind, Option.bind_some, e]
    rfl

/-- A reader of the messages that reads x from the front of ms ++ rest and leaves rest. -/
abbrev Replied {X : Type} (r : Replies X) (ms : List Message) (x : X) : Prop := Reads r ms x

theorem replied_next {f : Format X} {x : X} (a : Reads (Draws.next f) (f.write x) x) :
    Replied (Replies.next f) [f.write x] x := fun rest => by
  have a' := a []
  simp only [Draws.next, StateT.run, List.append_nil] at a'
  simp [Replies.next, StateT.run, Format.codec, a']

end reads

/-! ## Mixed values: the draws of one up to a move, the other's after it -/

/-- Draws written by w, of a length the same for all values that fit, whose mix at any draw, one's draws before it and
the other's from it, is the draws of a value that fits. -/
def Mixes {X : Type} (w : X → List Message) (fit : X → Prop) : Prop :=
  (∀ x x', fit x → fit x' → (w x).length = (w x').length) ∧
    ∀ x z, fit x → fit z → ∀ j, ∃ y, fit y ∧ w y = (w x).take j ++ (w z).drop j

section mixes
variable {X Y Z : Type}

theorem mixes_single (g : X → Message) (fit : X → Prop) : Mixes (fun x => [g x]) fit :=
  ⟨fun _ _ _ _ => rfl, fun x z fx fz j => by
    cases j with
    | zero => exact ⟨z, fz, by simp⟩
    | succ j => exact ⟨x, fx, by simp⟩⟩

theorem mixes_prod {w₁ : X → List Message} {w₂ : Y → List Message} {f₁ : X → Prop} {f₂ : Y → Prop}
    (m₁ : Mixes w₁ f₁) (m₂ : Mixes w₂ f₂) : Mixes (fun p : X × Y => w₁ p.1 ++ w₂ p.2) fun p => f₁ p.1 ∧ f₂ p.2 :=
  ⟨fun p p' h h' => by simp [m₁.1 _ _ h.1 h'.1, m₂.1 _ _ h.2 h'.2], fun p q hp hq j => by
    obtain ⟨y₁, fy₁, e₁⟩ := m₁.2 p.1 q.1 hp.1 hq.1 j
    obtain ⟨y₂, fy₂, e₂⟩ := m₂.2 p.2 q.2 hp.2 hq.2 (j - (w₁ p.1).length)
    refine ⟨(y₁, y₂), ⟨fy₁, fy₂⟩, ?_⟩
    have L := m₁.1 _ _ hp.1 hq.1
    simp only [e₁, e₂, List.take_append, List.drop_append, ← L]
    by_cases hj : j ≤ (w₁ p.1).length
    · simp [Nat.sub_eq_zero_of_le hj]
    · rw [List.drop_of_length_le (show (w₁ q.1).length ≤ j by omega),
        List.take_of_length_le (show (w₁ p.1).length ≤ j by omega)]
      simp⟩

/-- Mixing carried to another type, whose fitting values' draws are those of fitting values. -/
theorem mixes_of {w : X → List Message} {fit : X → Prop} (m : Mixes w fit) (w' : Z → List Message) (fit' : Z → Prop)
    (back : ∀ z, fit' z → ∃ x, fit x ∧ w' z = w x) (forth : ∀ x, fit x → ∃ z, fit' z ∧ w' z = w x) :
    Mixes w' fit' :=
  ⟨fun z z' h h' => by
    obtain ⟨x, fx, e⟩ := back z h
    obtain ⟨x', fx', e'⟩ := back z' h'
    rw [e, e']; exact m.1 x x' fx fx', fun z z' h h' j => by
    obtain ⟨x, fx, e⟩ := back z h
    obtain ⟨x', fx', e'⟩ := back z' h'
    obtain ⟨y, fy, ey⟩ := m.2 x x' fx fx' j
    obtain ⟨v, fv, ev⟩ := forth y fy
    exact ⟨v, fv, by rw [ev, ey, e, e']⟩⟩

theorem mixes_each {w : X → List Message} {fit : X → Prop} (m : Mixes w fit) : ∀ n,
    Mixes (fun v : Fin n → X => (List.ofFn fun i => w (v i)).flatten) fun v => ∀ i, fit (v i)
  | 0 => ⟨fun _ _ _ _ => rfl, fun x _ h _ _ => ⟨x, h, by simp⟩⟩
  | n + 1 => mixes_of (mixes_prod m (mixes_each m n)) _ _
      (fun v h => ⟨(v 0, fun i => v i.succ), ⟨h 0, fun i => h i.succ⟩, by simp [List.ofFn_succ]⟩)
      (fun p h => ⟨Fin.cons p.1 p.2, fun i => by cases i using Fin.cases <;> simp [h.1, h.2], by simp [List.ofFn_succ]⟩)

end mixes

/-! ## The laws of a phase -/

namespace Phase
variable {R C R' C' : Type}

/-- **A phase in order**, whatever its formats: as many messages as sends, read one a send; as many draws as its moves
draw; and the draws of two coins mix. -/
structure InOrder (p : Phase R C) : Prop where
  sent : ∀ r, p.shaped r → (p.messages r).length = sendCount p.turns
  drawn : ∀ c, p.fits c → (p.draws c).length = drawCount p.turns
  takes : Takes p.reply (sendCount p.turns)
  mixes : Mixes p.draws p.fits

/-- **A phase read back**: its messages and its draws, in front of anything, and each draw of its move's width. -/
structure ReadsBack (p : Phase R C) : Prop where
  reply : ∀ r, p.shaped r → Replied p.reply (p.messages r) r
  coins : ∀ c, p.fits c → Reads p.coins (p.draws c).flatten c
  widths : ∀ c, p.fits c → (p.draws c).map List.length = drawWidths p.turns

theorem InOrder.send (f : Format R) : (send f).InOrder :=
  ⟨fun _ _ => rfl, fun _ _ => rfl, takes_next f, fun _ _ _ _ => rfl, fun x _ _ _ _ => ⟨x, trivial, by simp [Phase.send]⟩⟩

theorem InOrder.draw (bits : Nat) (f : Format C) : (draw bits f).InOrder :=
  ⟨fun _ _ => rfl, fun _ _ => rfl, takes_pure _, mixes_single _ _⟩

theorem InOrder.append {p : Phase R C} {q : Phase R' C'} (a : p.InOrder) (b : q.InOrder) : (p.append q).InOrder where
  sent r h := by simp only [Phase.append, List.length_append, sendCount_append, a.sent _ h.1, b.sent _ h.2]
  drawn c h := by simp only [Phase.append, List.length_append, drawCount_append, a.drawn _ h.1, b.drawn _ h.2]
  takes := by
    rw [show sendCount (p.append q).turns = sendCount p.turns + (sendCount q.turns + 0) from sendCount_append ..]
    exact takes_bind a.takes fun _ => takes_bind b.takes fun _ => takes_pure _
  mixes := mixes_prod a.mixes b.mixes

theorem InOrder.each {p : Phase R C} (a : p.InOrder) (n : Nat) : (p.each n).InOrder where
  sent r h := by
    simp [Phase.each, sendCount, List.length_flatten, List.map_ofFn, Function.comp_def, a.sent _ (h _), List.countP_flatten,
      List.sum_ofFn]
  drawn c h := by
    simp [Phase.each, drawCount, List.length_flatten, List.map_ofFn, Function.comp_def, a.drawn _ (h _), List.countP_flatten,
      List.sum_ofFn]
  takes := by
    rw [show sendCount (p.each n).turns = n * sendCount p.turns by simp [Phase.each, sendCount, List.countP_flatten]]
    exact takes_vectorM a.takes n
  mixes := mixes_each a.mixes n

/-- Under other fields, where they hold no more than the pairs. -/
theorem InOrder.via {p : Phase R C} (a : p.InOrder) (r : R → R') (r' : R' → R) {c : C → C'} {c' : C' → C}
    (same : ∀ x, c' (c x) = x) : (p.via r r' c c').InOrder where
  sent x h := a.sent _ h.1
  drawn x h := a.drawn _ h.1
  takes := takes_bind a.takes fun _ => takes_pure _
  mixes := mixes_of a.mixes _ _ (fun x h => ⟨c' x, h.1, rfl⟩) fun x h =>
    ⟨c x, ⟨by rwa [same], by rw [same]⟩, by simp only [Phase.via, same]⟩

theorem InOrder.rounds (n : Nat) (f : Format R) (bits : Nat) (g : Format C) : (rounds n f bits g).InOrder :=
  (((InOrder.send f).append (.draw bits g)).via _ _ fun _ => rfl).each n

theorem ReadsBack.send {f : Format R} (back : ∀ r, Reads (Draws.next f) (f.write r) r) : (send f).ReadsBack :=
  ⟨fun r _ => replied_next (back r), fun _ _ => reads_pure _, fun _ _ => rfl⟩

theorem ReadsBack.draw {bits : Nat} {f : Format C} (back : ∀ c, Reads (Draws.next f) (f.write c) c)
    (long : ∀ c, (f.write c).length = bits) : (draw bits f).ReadsBack :=
  ⟨fun _ _ => reads_pure _, fun c _ => by simpa [Phase.draw] using back c, fun c _ => by simp [Phase.draw, long, drawWidths]⟩

theorem ReadsBack.append {p : Phase R C} {q : Phase R' C'} (a : p.ReadsBack) (b : q.ReadsBack) :
    (p.append q).ReadsBack where
  reply r h := reads_pairM (a.reply _ h.1) (b.reply _ h.2)
  coins c h := by
    simp only [Phase.append, List.flatten_append]
    exact reads_pairM (a.coins _ h.1) (b.coins _ h.2)
  widths c h := by simp only [Phase.append, List.map_append, drawWidths_append, a.widths _ h.1, b.widths _ h.2]

theorem ReadsBack.each {p : Phase R C} (a : p.ReadsBack) (n : Nat) : (p.each n).ReadsBack where
  reply r h := reads_vectorM a.reply n r h
  coins c h := by
    have := reads_vectorM (w := fun c => (p.draws c).flatten) a.coins n c h
    simpa [Phase.each, List.flatten_flatten, List.map_ofFn, Function.comp_def] using this
  widths c h := by
    have w : ∀ n, drawWidths (List.replicate n p.turns).flatten = (List.replicate n (drawWidths p.turns)).flatten := by
      intro n
      induction n with
      | zero => rfl
      | succ n ih => simp only [List.replicate_succ, List.flatten_cons, drawWidths_append, ih]
    simp only [Phase.each, List.map_flatten, List.map_ofFn, Function.comp_def, a.widths _ (h _), w, List.ofFn_const]

theorem ReadsBack.via {p : Phase R C} (a : p.ReadsBack) (r : R → R') (r' : R' → R) (c : C → C') (c' : C' → C) :
    (p.via r r' c c').ReadsBack where
  reply x h rest := by
    have := a.reply _ h.1 rest
    simp only [Phase.via, StateT.run_bind, this, Option.bind_eq_bind, Option.bind_some, h.2]; rfl
  coins x h rest := by
    have := a.coins _ h.1 rest
    simp only [Phase.via, StateT.run_bind, this, Option.bind_eq_bind, Option.bind_some, h.2]; rfl
  widths x h := a.widths _ h.1

theorem ReadsBack.rounds (n : Nat) {f : Format R} {bits : Nat} {g : Format C}
    (backR : ∀ r, Reads (Draws.next f) (f.write r) r) (backC : ∀ c, Reads (Draws.next g) (g.write c) c)
    (long : ∀ c, (g.write c).length = bits) : (rounds n f bits g).ReadsBack :=
  (((ReadsBack.send backR).append (.draw backC long)).via _ _ _ _).each n

/-! What a phase's reader read, of any messages. -/

theorem via_reads {p : Phase R C} {r : R → R'} {r' : R' → R} {c : C → C'} {c' : C' → C} {ms rest : List Message} {x : R'}
    (h : (p.via r r' c c').reply ms = some (x, rest)) : ∃ y, r y = x ∧ p.reply ms = some (y, rest) := by
  obtain ⟨y, ms', e, h⟩ := bind_reads h
  obtain ⟨rfl, rfl⟩ := pure_reads h
  exact ⟨y, rfl, e⟩

theorem append_reads {p : Phase R C} {q : Phase R' C'} {ms rest : List Message} {x : R × R'}
    (h : (p.append q).reply ms = some (x, rest)) :
    ∃ ms', p.reply ms = some (x.1, ms') ∧ q.reply ms' = some (x.2, rest) := by
  obtain ⟨y, ms', e, h⟩ := bind_reads h
  obtain ⟨z, ms'', e', h⟩ := bind_reads h
  obtain ⟨rfl, rfl⟩ := pure_reads h
  exact ⟨ms', e, e'⟩

theorem rounds_reply (n : Nat) (f : Format R) (bits : Nat) (g : Format C) :
    (rounds n f bits g).reply = vectorM (Replies.next f) n := by
  simp [Phase.rounds, Phase.each, Phase.via, Phase.append, Phase.send, Phase.draw]

@[phase] theorem flatten_ofFn_single {X : Type} {n : Nat} (f : Fin n → X) :
    (List.ofFn fun i => [f i]).flatten = List.ofFn f := by
  induction n with
  | zero => rfl
  | succ n ih => simp only [List.ofFn_succ, List.flatten_cons, ih, List.singleton_append]

@[phase] theorem flatten_rounds (n bits : Nat) :
    (List.replicate n [Move.send, .draw bits]).flatten = FlockTyped.rounds n bits := rfl

attribute [phase] Phase.append Phase.via Phase.each Phase.send Phase.draw Phase.rounds List.cons_append List.nil_append
  List.append_assoc

end Phase

end Constructions.FlockTyped
