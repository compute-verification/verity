module

public import Proofs.Constructions.FlockTyped.FormatLaw
public import Proofs.Constructions.FlockTyped.PhaseLists
public import Proofs.Constructions.FlockTyped.TurnsLaw

/-! **A phase's laws**, each proved once for every phase, by the ways a phase is made: as many messages and draws as its
turns say; the draws of two coins mix; and the readers read back what is written, where the formats do (`Phase.Backs`).
-/

@[expose] public section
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

theorem reads_via {r : StateT (List B) Option X} {m : List B} {x : X} {f : X → Y} {y : Y} (a : Reads r m x)
    (e : f x = y) :
    Reads (do pure (f (← r))) m y := fun rest => by
  simp [a _, e]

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
    simp only [vectorM, StateT.run_bind, List.ofFn_succ, List.flatten_cons, List.append_assoc, first, tail,
      StateT.run_pure, Option.bind_eq_bind, Option.bind_some, prepend_succ]
    rfl

/-- A list, value by value: its x-th by `r x`, from what `w x` wrote. -/
theorem reads_mapM_zip {A : Type} {r : A → StateT (List B) Option X} {w : A → X → List B} {ok : A → X → Prop} :
    ∀ (as : List A) (xs : List X), (∀ a ∈ as, ∀ x, ok a x → Reads (r a) (w a x) x) → xs.length = as.length →
      (∀ y ∈ as.zip xs, ok y.1 y.2) → Reads (as.mapM r) ((as.zip xs).flatMap fun y => w y.1 y.2) xs
  | [], [], _, _, _ => by simpa using reads_pure _
  | a :: as, x :: xs, each, l, h => fun rest => by
    simp only [List.zip_cons_cons, List.forall_mem_cons] at each h
    have first := each.1 x h.1 (((as.zip xs).flatMap fun y => w y.1 y.2) ++ rest)
    have tail := reads_mapM_zip as xs each.2 (by simpa using l) h.2 rest
    simp only [List.mapM_cons, List.zip_cons_cons, List.flatMap_cons, StateT.run_bind, List.append_assoc, first, tail,
      StateT.run_pure, Option.bind_eq_bind, Option.bind_some]
    rfl
  | [], _ :: _, _, l, _ | _ :: _, [], _, l, _ => by simp at l

/-- A reader of the messages that reads x from the front of ms ++ rest and leaves rest. -/
abbrev Replied {X : Type} (r : Replies X) (ms : List Message) (x : X) : Prop := Reads r ms x

theorem replied_next {f : Format X} {x : X} (a : Reads (Draws.next f) (f.write x) x) :
    Replied (Replies.next f) [f.write x] x := fun rest => by
  have a' := a []
  simp only [Draws.next, StateT.run, List.append_nil] at a'
  simp [Replies.next, StateT.run, Format.codec, a']

theorem Replied.all {r : Replies X} {ms : List Message} {x : X} (a : Replied r ms x) : r.all ms = some x := by
  have h := a []
  rw [List.append_nil] at h
  unfold Replies.all
  rw [show r ms = some (x, []) from h]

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

theorem mixes_list {A : Type} {w : A → X → List Message} {fit : A → X → Prop} (m : ∀ a, Mixes (w a) (fit a)) :
    ∀ as : List A, Mixes (fun xs : List X => (as.zip xs).flatMap fun y => w y.1 y.2)
      fun xs => xs.length = as.length ∧ ∀ y ∈ as.zip xs, fit y.1 y.2
  | [] => ⟨fun _ _ _ _ => rfl, fun x _ h _ _ => ⟨x, h, by simp⟩⟩
  | a :: as => mixes_of (mixes_prod (m a) (mixes_list m as)) _ _
      (fun
        | [], h => by simp at h
        | x :: xs, h => ⟨(x, xs), by simpa using ⟨h.2 (a, x) (by simp), by simpa using h.1, fun b y hy => h.2 (b, y) (by simp [hy])⟩,
            by simp⟩)
      (fun p h => ⟨p.1 :: p.2, by simpa using ⟨h.2.1, h.1, fun b y hy => h.2.2 (b, y) hy⟩, by simp⟩)

end mixes

/-! ## The laws of a phase -/

namespace Phase
variable {R C : Type}

@[phase] theorem flatten_ofFn_single {X : Type*} {n : Nat} (f : Fin n → X) :
    (List.ofFn fun i => [f i]).flatten = List.ofFn f := by
  induction n with
  | zero => rfl
  | succ n ih => simp only [List.ofFn_succ, List.flatten_cons, ih, List.singleton_append]

@[phase] theorem flatten_rounds (n bits : Nat) :
    (List.replicate n [Move.send, .draw bits]).flatten = FlockTyped.rounds n bits := rfl

theorem onto_eq (p : Phase R C) : ∀ ts, p.onto ts = p.turns ++ ts := by
  induction p with
  | send | draw => exact fun _ => rfl
  | append p q hp hq => intro ts; simp only [turns, onto]; rw [hp, hp (q.onto []), hq, List.append_assoc]; rfl
  | each | list => exact fun _ => by simp [turns, onto]
  | via _ _ _ _ _ _ _ h => exact h

theorem turns_send (f : Format R) : (send f).turns = [.send] := rfl

theorem turns_draw (bits : Nat) (f : Format C) : (draw bits f).turns = [.draw bits] := rfl

theorem turns_via {R' C' : Type} (p : Phase R C) (r : R → R') (r' : R' → R) (c : C → C') (c' : C' → C) (e e') :
    (via p r r' c c' e e').turns = p.turns := rfl

theorem turns_append {R' C' : Type} (p : Phase R C) (q : Phase R' C') : (append p q).turns = p.turns ++ q.turns :=
  p.onto_eq _

theorem turns_each (n : Nat) (p : Phase R C) : (each n p).turns = (List.replicate n p.turns).flatten :=
  List.append_nil _

theorem turns_list {X : Type} (xs : List X) (p : X → Phase R C) : (list xs p).turns = xs.flatMap fun x => (p x).turns :=
  List.append_nil _

/-- As many messages as `count` says of the turns, at a list of phases. -/
theorem length_zip {X Y : Type} {turns : X → List Move} {w : X → Y → List Message} {ok : X → Y → Prop}
    (count : List Move → Nat) (none : count [] = 0) (add : ∀ a b, count (a ++ b) = count a + count b)
    (each : ∀ x y, ok x y → (w x y).length = count (turns x)) : ∀ (xs : List X) (ys : List Y),
      (ys.length = xs.length ∧ ∀ y ∈ xs.zip ys, ok y.1 y.2) →
      ((xs.zip ys).flatMap fun y => w y.1 y.2).length = count (xs.flatMap turns ++ [])
  | [], _, _ => none.symm
  | x :: xs, y :: ys, h => by
    simp only [List.zip_cons_cons, List.forall_mem_cons, List.length_cons, Nat.add_right_cancel_iff] at h
    rw [List.zip_cons_cons, List.flatMap_cons, List.flatMap_cons, List.length_append, List.append_assoc, add,
      each x y h.2.1, length_zip count none add each xs ys ⟨h.1, h.2.2⟩]
  | _ :: _, [], h => by simp at h

/-- As many messages as sends. -/
theorem length_messages (p : Phase R C) (r : R) (s : p.Shaped r) : (p.messages r).length = sendCount p.turns := by
  induction p with
  | send | draw => rfl
  | append p q hp hq => simp [messages, turns_append, sendCount_append, hp _ s.1, hq _ s.2]
  | each n p h =>
    simp [messages, turns_each, sendCount, List.length_flatten, List.countP_flatten, Function.comp_def, fun i => h _ (s i)]
  | list xs p h => exact length_zip (fun ts => sendCount ts) rfl sendCount_append h xs r s
  | via _ _ _ _ _ _ _ h => exact h _ s.1

/-- As many draws as its turns draw. -/
theorem length_draws (p : Phase R C) (c : C) (f : p.Fits c) : (p.draws c).length = drawCount p.turns := by
  induction p with
  | send | draw => rfl
  | append p q hp hq => simp [draws, turns_append, drawCount_append, hp _ f.1, hq _ f.2]
  | each n p h =>
    simp [draws, turns_each, drawCount, List.length_flatten, List.countP_flatten, Function.comp_def, fun i => h _ (f i)]
  | list xs p h => exact length_zip (fun ts => drawCount ts) rfl drawCount_append h xs c f
  | via _ _ _ _ _ _ _ h => exact h _ f.1

/-- One message read a send. -/
theorem takes (p : Phase R C) : Takes p.reply (sendCount p.turns) := by
  induction p with
  | send f => exact takes_next f
  | draw => exact takes_pure _
  | append p q hp hq =>
    rw [turns_append, sendCount_append]
    exact takes_bind hp fun _ => takes_bind (b := 0) hq fun _ => takes_pure _
  | each n p h => simpa [reply, turns_each, sendCount, List.countP_flatten] using takes_vectorM h n
  | list xs p h =>
    rw [turns_list, reply]
    induction xs with
    | nil => rw [List.mapM_nil]; exact takes_pure _
    | cons x xs ih =>
      rw [List.mapM_cons, List.flatMap_cons, sendCount_append]
      exact takes_bind (h x) fun _ => takes_bind (b := 0) ih fun _ => takes_pure _
  | via _ _ _ _ _ _ _ h => exact takes_bind (b := 0) h fun _ => takes_pure _

/-- The draws of two coins mix. -/
theorem mixes (p : Phase R C) : Mixes p.draws p.Fits := by
  induction p with
  | send => exact ⟨fun _ _ _ _ => rfl, fun x _ _ _ _ => ⟨x, trivial, by simp [draws]⟩⟩
  | draw => exact mixes_single _ _
  | append p q hp hq => exact mixes_prod hp hq
  | each n p h => exact mixes_each h n
  | list xs p h => exact mixes_list h xs
  | via p _ _ c c' _ same h =>
    exact mixes_of h _ _ (fun x f => ⟨c' x, f.1, rfl⟩) fun x f =>
      ⟨c x, ⟨by rwa [same], by rw [same]⟩, by simp only [draws, same]⟩

/-- Its draws' formats read back what they write, each its turn's bits; and its messages' too, where `sends`. -/
def Backs (sends : Prop) {R C : Type} : Phase R C → Prop
  | .send f => sends → ∀ r, Reads (Draws.next f) (f.write r) r
  | .draw bits f => ∀ c, Reads (Draws.next f) (f.write c) c ∧ (f.write c).length = bits
  | .append p q => p.Backs sends ∧ q.Backs sends
  | .each _ p | .via p .. => p.Backs sends
  | .list xs p => ∀ x ∈ xs, (p x).Backs sends

/-- **The response read back from its messages**, in front of anything. -/
theorem replied (p : Phase R C) (b : p.Backs True) (r : R) (s : p.Shaped r) : Replied p.reply (p.messages r) r := by
  induction p with
  | send => exact replied_next (b trivial r)
  | draw => exact reads_pure _
  | append p q hp hq => exact reads_pairM (hp b.1 _ s.1) (hq b.2 _ s.2)
  | each n p h => exact reads_vectorM (h b) n r s
  | list xs p h => exact reads_mapM_zip xs r (fun x m => h x (b x m)) s.1 s.2
  | via p _ _ _ _ _ _ h => exact reads_via (h b _ s.1) s.2

/-- **The coins read back from their draws**, in front of anything. -/
theorem drawn {sends : Prop} (p : Phase R C) (b : p.Backs sends) (c : C) (f : p.Fits c) : Reads p.coins (p.draws c).flatten c := by
  induction p with
  | send => exact reads_pure _
  | draw => simpa [coins, draws] using (b c).1
  | append p q hp hq => simpa [coins, draws] using reads_pairM (hp b.1 _ f.1) (hq b.2 _ f.2)
  | each n p h =>
    simpa [coins, draws, List.flatten_flatten, List.map_ofFn, Function.comp_def] using
      reads_vectorM (w := fun c => (p.draws c).flatten) (h b) n c f
  | list xs p h =>
    simpa [coins, draws, List.flatMap_def, List.flatten_flatten, Function.comp_def] using
      reads_mapM_zip (w := fun x c => ((p x).draws c).flatten) xs c (fun x m => h x (b x m)) f.1 f.2
  | via p _ _ _ _ _ _ h => exact reads_via (h b _ f.1) f.2

/-- Each draw is of its turn's width. -/
theorem widths {sends : Prop} (p : Phase R C) (b : p.Backs sends) (c : C) (f : p.Fits c) : (p.draws c).map List.length = drawWidths p.turns := by
  induction p with
  | send => rfl
  | draw => simp [draws, turns, onto, drawWidths, (b c).2]
  | append p q hp hq => simp [draws, turns_append, drawWidths_append, hp b.1 _ f.1, hq b.2 _ f.2]
  | each n p h =>
    simp only [draws, turns_each, List.map_flatten, List.map_ofFn, Function.comp_def, fun i => h b _ (f i), List.ofFn_const]
    clear f
    induction n with
    | zero => rfl
    | succ n ih => simp only [List.replicate_succ, List.flatten_cons, drawWidths_append, ih b fun i => c i.succ]
  | list xs p h =>
    rw [turns_list, draws]
    induction xs generalizing c with
    | nil => rfl
    | cons x xs ih =>
      cases c with
      | nil => simp [Fits] at f
      | cons a c =>
        simp only [Fits, List.zip_cons_cons, List.forall_mem_cons, List.length_cons, Nat.add_right_cancel_iff] at f
        rw [List.zip_cons_cons, List.flatMap_cons, List.flatMap_cons, List.map_append, drawWidths_append,
          h x (b x (by simp)) a f.2.1, ih (fun x m => b x (by simp [m])) c ⟨f.1, f.2.2⟩]
  | via _ _ _ _ _ _ _ h => exact h b _ f.1

/-- What one phase, then another, reads: each its own, the second from what the first leaves. -/
theorem reply_append {R' C' : Type} {p : Phase R C} {q : Phase R' C'} {ms rest : List Message} {x : R × R'}
    (h : (append p q).reply ms = some (x, rest)) :
    ∃ ms', p.reply ms = some (x.1, ms') ∧ q.reply ms' = some (x.2, rest) := by
  obtain ⟨r, ms', e, h⟩ := bind_reads h
  obtain ⟨r', ms'', e', h⟩ := bind_reads h
  obtain ⟨rfl, rfl⟩ := pure_reads h
  exact ⟨ms', e, e'⟩

theorem reply_via {R' C' : Type} {p : Phase R C} {r : R → R'} {r' : R' → R} {c : C → C'} {c' : C' → C} {e e'}
    {ms rest : List Message} {x : R'} (h : (via p r r' c c' e e').reply ms = some (x, rest)) :
    p.reply ms = some (r' x, rest) := by
  obtain ⟨y, ms', h', h⟩ := bind_reads h
  obtain ⟨rfl, rfl⟩ := pure_reads h
  rwa [e]

attribute [phase] zerocheckPhase lincheckPhase ringSwitchPhase frontPhase rounds turns onto messages draws Backs
  Shaped Fits List.cons_append List.nil_append List.append_nil List.append_assoc

end Phase

end Constructions.FlockTyped
