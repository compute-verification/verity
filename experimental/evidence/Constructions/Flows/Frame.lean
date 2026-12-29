import evidence.Constructions.Flows.Loops
import evidence.Constructions.Flows.Talk

/-! What a graph leaves alone. A graph whose outputs are its own wires is a
    fragment, followed by another with `Dataflow.comp`. `source` reads off it
    which wires it did not bind, and those keep their value. -/
set_option autoImplicit false
namespace Verity.Local
variable {K : Type} {ty : K → Type} {I O S R E D : Type}

/-- The input an output is wired to, or none when a step or a loop computes it. -/
def Flow.source {Op : Nat → Type _} {W : Nat → Type → Type} {I O : Type} : Dataflow (Instruction Op W) I O → O → Option I
  | .ret refs, o => some (refs o)
  | .letOp _ _ rest, o => (source rest o).bind Sum.getLeft?
  | .cond _ _ _ rest, o => (source rest o).bind Sum.getLeft?
  | .loop _ _ rest, o => (source rest o).bind Sum.getLeft?

/-- **The frame.** An output wired to an input has the input's value. -/
theorem Flow.frame {truth : Val ty → Option Bool} {p : Flow ty I O} {x : I → Val ty} {y : O → Val ty}
    (run : Flow.eval truth p x = .ok y) {o : O} {i : I} (kept : Flow.source p o = some i) : y o = x i := by
  have left : ∀ {A B : Type} {o : Option (A ⊕ B)} {a : A}, o.bind Sum.getLeft? = some a → o = some (.inl a) := by
    intro A B o a h
    rcases o with _ | (_ | _) <;> simp_all [Sum.getLeft?]
  have after : ∀ {ε α β : Type} {m : Except ε α} {f : α → Except ε β} {b : β}, m >>= f = .ok b → ∃ a, f a = .ok b := by
    intro ε α β m f b h
    cases m with
    | error => cases h
    | ok a => exact ⟨a,h⟩
  unfold Flow.eval at run
  induction p with
  | ret refs => cases run; cases kept; rfl
  | letOp _ _ _ ih | cond _ _ _ _ _ _ ih | loop _ _ _ _ ih =>
    obtain ⟨v,run⟩ := after run
    exact ih run (left kept)

section Source
variable {Op : Nat → Type _} {W : Nat → Type → Type} {A B : Type}

theorem source_rewire (p : Dataflow (Instruction Op W) A O) (f : A → B) (o : O) : Flow.source (p.rewire f) o = (Flow.source p o).map f := by
  have left : ∀ {A B k : Type} (f : A → B) (r : Option (A ⊕ k)),
      (r.map (Sum.map f id)).bind Sum.getLeft? = (r.bind Sum.getLeft?).map f := by
    intro A B k f r
    rcases r with _ | (_ | _) <;> rfl
  induction p generalizing B with
  | ret => rfl
  | letOp _ _ _ ih | cond _ _ _ _ _ _ ih | loop _ _ _ _ ih => simp only [Dataflow.rewire,Flow.source,ih,left]

theorem source_comp (p : Dataflow (Instruction Op W) A B) (q : Dataflow (Instruction Op W) B O) (o : O) :
    Flow.source (q.comp p) o = (Flow.source q o).bind (Flow.source p) := by
  induction p with
  | ret => simp [Dataflow.comp,source_rewire,Flow.source,Option.map_eq_bind,Function.comp_def]
  | _ => simp_all [Dataflow.comp,Flow.source,Option.bind_assoc]

theorem source_comp_withInput (p : Dataflow (Instruction Op W) A B) (q : Dataflow (Instruction Op W) (A ⊕ B) O) (o : O) :
    Flow.source (q.comp p.withInput) o = (Flow.source q o).bind (Sum.elim some (Flow.source p)) := by
  rw [Dataflow.comp_withInput]
  induction p generalizing O with
  | ret => simp only [Dataflow.Internal.splice,source_rewire,Flow.source,Option.map_eq_bind]; congr 1; funext i; cases i <;> rfl
  | letOp _ _ _ ih | cond _ _ _ _ _ _ ih | loop _ _ _ _ ih =>
    simp only [Dataflow.Internal.splice,Flow.source,source_rewire,Option.bind_assoc,Option.bind_map,ih]
    congr 1; funext i; cases i <;> rfl

theorem source_ret (refs : O → I) (o : O) : Flow.source (.ret refs : Flow ty I O) o = some (refs o) := rfl

variable [DecidableEq I]

theorem source_bind {n : Nat} (w : I) (s : Step ty n) (args : Vector I n) (rest : Flow ty I O) (o : O) :
    Flow.source (Flow.bind w s args rest) o = (Flow.source rest o).bind fun i => if i = w then none else some i := by
  simp only [Flow.bind,Flow.source,source_rewire,Option.bind_map]
  congr 1; funext i; simp only [Function.comp_apply]; split <;> rfl

omit [DecidableEq I] in
theorem source_sub {R J : Type} (p : Flow ty J R) (reads : J → I) (out : I → Option R) (rest : Flow ty I O) (o : O) :
    Flow.source (Flow.sub p reads out rest) o = (Flow.source rest o).bind fun i =>
      match out i with | some r => (Flow.source p r).map reads | none => some i := by
  simp only [Flow.sub,source_comp_withInput,source_rewire,Option.bind_map]
  congr 1; funext i; simp only [Function.comp_apply]
  cases out i with
  | none => rfl
  | some r => exact source_rewire p reads r

theorem source_rounds {n : Nat} {J : Type} (body : Fin n → Flow ty J S) (reads : J → S ⊕ I) (carry : S → I)
    (back : I → Option S) (rest : Flow ty I O) (o : O) :
    Flow.source (Flow.rounds body reads carry back rest) o = (Flow.source rest o).bind fun i =>
      match back i with | some _ => none | none => some i := by
  simp only [Flow.rounds,Flow.loop,Flow.source,source_rewire,Option.bind_map]
  congr 1; funext i; simp only [Function.comp_apply]; cases back i <;> rfl
end Source

/-- Show that a fragment keeps a wire, from the definitions it is made of. -/
macro "kept" " [" args:Lean.Parser.Tactic.simpLemma,* "]" : tactic =>
  `(tactic| simp only [source_comp,source_ret,source_bind,source_sub,source_rounds,Flow.bind2,Flow.fold,onto,id,
    Option.bind_some,Option.bind_none,reduceCtorEq,↓reduceIte,$args,*])

/-- Both refuse with one reason, or both end and `post` relates what they leave. -/
def Agree (post : R → E → Prop) : Except String R → Except String E → Prop
  | .ok r, .ok y => post r y
  | .error e, .error e' => e = e'
  | _, _ => False

theorem Agree.bind {post : R → E → Prop} {m : Except String D} {f : D → Except String R} {g : D → Except String E}
    (h : ∀ d, m = .ok d → Agree post (f d) (g d)) : Agree post (m >>= f) (m >>= g) := by
  cases m with
  | error => exact rfl
  | ok d => exact h d rfl

theorem Agree.mono {post post' : R → E → Prop} {m : Except String R} {n : Except String E} (h : Agree post m n)
    (weaker : ∀ r y, post r y → post' r y) : Agree post' m n := by
  cases m <;> cases n <;> first | exact h | exact weaker _ _ h

/-- The last of the steps leaves the result. -/
theorem Agree.last {post : R → E → Prop} {m : Except String R} {g : R → Except String E}
    (h : ∀ r, m = .ok r → Agree post (.ok r) (g r)) : Agree post m (m >>= g) := by
  cases m with
  | error => exact rfl
  | ok d => exact h d rfl

theorem Agree.eq {f : R → E} {m : Except String R} {n : Except String E} (h : Agree (fun r y => y = f r) m n) :
    n = f <$> m := by
  cases m <;> cases n
  · exact congrArg Except.error (Eq.symm h)
  · exact h.elim
  · exact h.elim
  · exact congrArg Except.ok h

variable {truth : Val ty → Option Bool} {x : I → Val ty}

/-- **A fragment, then the rest.** Of the wires the rest starts from, `post`
    says what the fragment computed and the frame that the others are as before. -/
theorem Agree.comp {p : Flow ty I I} {rest : Flow ty I O} {act : Except String D} {k : D → Except String R}
    {post : D → (I → Val ty) → Prop} {post' : R → (O → Val ty) → Prop} (run : Agree post act (Flow.eval truth p x))
    (same : ∀ d y, act = .ok d → post d y → (∀ w, Flow.source p w = some w → y w = x w) →
      Agree post' (k d) (Flow.eval truth rest y)) :
    Agree post' (act >>= k) (Flow.eval truth (rest.comp p) x) := by
  have parts : Flow.eval truth (rest.comp p) x = Flow.eval truth p x >>= Flow.eval truth rest := Dataflow.foldActions_comp ..
  rw [parts]
  cases act <;> cases h : Flow.eval truth p x <;> rw [h] at run
  · exact run
  · exact run.elim
  · exact run.elim
  · exact same _ _ rfl run fun w kept => Flow.frame h kept

/-- Rounds as a fragment: they leave the last state on the carry's wires. -/
theorem Agree.rounds {σ : Type} [DecidableEq I] {n : Nat} {wires : σ → S → Val ty} {step : Nat → σ → Except String σ}
    {body : Fin n → Flow ty I S} {carry : S → I} {back : I → Option S} {s : σ} (start : ∀ c, x (carry c) = wires s c)
    (each : ∀ i s, Flow.eval truth (body i) (Sum.elim (wires s) x ∘ fed back) = wires <$> step i.val s)
    (home : ∀ c, back (carry c) = some c) :
    Agree (fun s y => ∀ c, y (carry c) = wires s c) (steps step n s)
      (Flow.eval truth (Flow.rounds body (fed back) carry back (.ret id)) x) := by
  rw [Flow.eval_rounds truth wires step body _ carry back _ x s (funext start) each]
  exact .last fun s _ c => by simp [home]

end Verity.Local
