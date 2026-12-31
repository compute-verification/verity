module

public import evidence.Constructions.Flows.Loops

/-! What a graph leaves alone. A graph whose outputs are its own wires is a
    fragment, followed by another with `≫`. `source` reads off it
    which wires it did not bind, and those keep their value. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Local
open Dataflow (Program)
open scoped Dataflow.Program
variable {K : Type} {ty : K → Type} {I O S R E D : Type}

/-- Follow an output through straight-line wiring, stopping at primitives, branches and scans. -/
def Flow.source {Op : Nat → Type _} {W : Nat → Type → Type} {I O : Type} : Program (Instruction Op W) Empty I O → O → Option I
  | .ret refs, o => some (refs o)
  | .prim _, _ | .branch .., _ | .scan .., _ => none
  | .let p args rest, o => (source rest o).bind (Sum.elim some fun b => (source p b).map args)
  | .annotate tag _, _ => nomatch tag

/-- **The frame.** An output wired to an input has the input's value. -/
theorem Flow.frame {truth : Val ty → Option Bool} {p : Flow ty I O} {x : I → Val ty} {y : O → Val ty}
    (run : Flow.eval truth p x = .ok y) {o : O} {i : I} (kept : Flow.source p o = some i) : y o = x i := by
  unfold Flow.eval at run
  induction p with
  | ret refs => cases run; cases kept; rfl
  | prim | branch | scan => contradiction
  | annotate tag _ _ => nomatch tag
  | «let» p args rest hp ih =>
    obtain ⟨v,ran,run⟩ := bind_eq_ok.mp run
    rw [Flow.source] at kept
    cases hr : Flow.source rest o with
    | none => simp [hr] at kept
    | some r =>
      cases r with
      | inl j => simp [hr] at kept; subst i; exact ih run hr
      | inr b =>
        simp [hr] at kept
        obtain ⟨a,h,rfl⟩ := kept
        exact (ih run hr).trans (hp ran h)

section Source
variable {Op : Nat → Type _} {W : Nat → Type → Type} {A B : Type}

theorem source_rewire (p : Program (Instruction Op W) Empty A O) (f : A → B) (o : O) : Flow.source (p.rewire f) o = (Flow.source p o).map f := rfl

theorem source_comp (p : Program (Instruction Op W) Empty A B) (q : Program (Instruction Op W) Empty B O) (o : O) :
    Flow.source (p ≫ q) o = (Flow.source q o).bind (Flow.source p) := by
  simp only [Program.seq,Flow.source,Option.bind_some,Sum.elim_inr]
  cases Flow.source q o with
  | none => rfl
  | some b => simp

theorem source_comp_withInput (p : Program (Instruction Op W) Empty A B) (q : Program (Instruction Op W) Empty (A ⊕ B) O) (o : O) :
    Flow.source (p.withInput ≫ q) o = (Flow.source q o).bind (Sum.elim some (Flow.source p)) := by
  rw [source_comp]
  congr 1
  funext i
  cases i <;> simp [Program.withInput,Flow.source]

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
  simp only [Flow.sub,Flow.source,source_rewire,Option.bind_map]
  congr 1; funext i; simp only [Function.comp_apply]
  cases out i with
  | none => rfl
  | some r => rfl

/-- A carry can itself be wired to an input, for example when there are
    zero rounds. Resolve those wires through the expanded body. -/
theorem source_rounds {n : Nat} {J : Type} (body : Fin n → Flow ty J S) (reads : J → S ⊕ I) (carry : S → I)
    (back : I → Option S) (rest : Flow ty I O) (o : O) :
    Flow.source (Flow.rounds body reads carry back rest) o = (Flow.source rest o).bind fun i =>
      match back i with
      | some c =>
        (Flow.source (Program.scanIndexed (Y := Empty) fun j : Fin n =>
          (body j).rewire reads ≫ .ret (Sum.elim id Empty.elim)) (.inl c)).map
            (Sum.elim carry Prod.snd)
      | none => some i := by
  rw [Flow.rounds,Flow.loop,source_sub]
  congr 1
  funext i
  cases back i <;> rfl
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
    Agree post' (act >>= k) (Flow.eval truth (p ≫ rest) x) := by
  rw [Flow.eval_seq]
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
