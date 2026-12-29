import evidence.Constructions.Flock.Prover.Open

/-! The prover's opening graph evaluates to its program, for every size. A
    fragment's lemma says what it leaves on the wires it computes; the frame
    (`Agree.pipe`) says the others are as they were. -/
set_option autoImplicit false
namespace Verity.Flock.Argument.Prover
open _root_.Flock
open _root_.Flock.Transcript
open Verity.Local
open Verifier (lvl remaining)

variable {C : Type} (ch : Channel C) (ms : MerkleScheme) (x : OpenWire → Val (Kind.type C)) (s : Sent × C)

theorem lane_eval (last : Bool) (r : (Front × Sent) × C) :
    Flow.eval truth (laneFlow ch last) (Sum.elim (fronted r) x ∘ fed frontLeaves) =
      fronted <$> go (lane ch last r.1.1) (after_ r) := by
  evaluate [laneFlow,drawFlow,sendFlow,Flow.eval_bind2,fed,frontLeaves,fronted,Sum.elim_inl,lane,go_bind,go_pure]
  refine bind_congr fun d => bind_congr fun _ => congrArg Except.ok ?_
  funext w
  cases w <;> rfl

theorem lanes_agree (n : Nat) (last : Nat → Bool) (r : (Front × Sent) × C) (start : ∀ w, x (frontCarry w) = fronted r w) :
    Agree (fun r y => ∀ w, y (frontCarry w) = fronted r w) (go (lanes ch n last r.1.1) (after_ r))
      (Flow.eval truth (lanesFlow ch n last) x) := by
  rw [lanes,go_steps]
  exact .rounds start (fun j r => lane_eval ch x (last j) r) (by intro w; cases w <;> rfl)

theorem samples_agree (n dim : Nat) (g : Array F128) (hg : x .table = ⟨.elements,g⟩) (r : (Front × Sent) × C)
    (start : ∀ w, x (frontCarry w) = fronted r w) :
    Agree (fun r y => ∀ w, y (frontCarry w) = fronted r w)
      (go (steps (fun _ => sampled ch g dim) n r.1.1) (after_ r)) (Flow.eval truth (samplesFlow ch n dim) x) := by
  rw [go_steps]
  refine .rounds start (fun _ r => ?_) (by intro w; cases w <;> rfl)
  evaluate [sampleFlow,joinFlow,drawFlow,sendFlow,tellFlow,Flow.eval_bind2,fed,frontLeaves,fronted,Sum.elim_inl,Sum.elim_inr,hg,
    sampled,join,go_bind,go_pure]
  refine bind_congr fun _ => bind_congr fun _ => bind_congr fun _ => bind_congr fun _ => bind_congr fun _ =>
    congrArg Except.ok ?_
  funext w
  cases w <;> rfl

theorem ask_agree (lv : Level) (cm : Committed) (hc : x .held = ⟨.committed,cm⟩) (hs : x .live = ⟨.live,s⟩) :
    Agree (fun r y => y .opened = ⟨.openings,r.1.1.1⟩ ∧ y .rowWeight = ⟨.elements,r.1.1.2⟩ ∧ y .live = ⟨.live,after_ r⟩)
      (go (asked ch ms lv cm) s) (Flow.eval truth (askFlow ch ms lv) x) := by
  evaluate [askFlow,drawFlow,tellFlow,Flow.eval_bind2,Flow.eval_sub,hs,asked,go_bind,go_pure]
  refine .bind fun _ _ => .bind fun coins _ => .bind fun _ _ => .bind fun alpha _ => ?_
  rw [open_eval ms _ _ cm (positions lv coins.1.1) _ (by exact hc) (by rfl)]
  evaluate [onto,ok_bind]
  exact ⟨rfl,rfl,rfl⟩

theorem commit_agree (lv : Level) (a : Nat) (w : Array F256) (salts : Array (Array ByteArray)) (hw : x .word = ⟨.words,w⟩)
    (hs : x .salts = ⟨.layers,salts⟩) (hl : x .live = ⟨.live,s⟩) :
    Agree (fun r y => y .table = ⟨.elements,tableOf w⟩ ∧ y .next = ⟨.committed,commitTo ms lv salts[a]! (tableOf w)⟩ ∧
        y .live = ⟨.live,after_ r⟩)
      (go (sendCap (commitTo ms lv salts[a]! (tableOf w)).cap) s) (Flow.eval truth (commitFlow ms lv a) x) := by
  evaluate [commitFlow,Flow.eval_sub,hw]
  rw [code_eval lv (tableOf w) _ (by rfl)]
  evaluate [Flow.eval_sub,onto,hs,ok_bind]
  rw [tree_eval ms _ _ (codeword lv (tableOf w)) salts[a]! _ (by rfl) (by rfl)]
  evaluate [sendFlow,onto,hl,ok_bind]
  exact .last fun _ _ => ⟨rfl,rfl,rfl⟩

theorem keep_agree (g v : Array F128) (next : Committed) (o : LevelProof) (r : (Standing × Sent) × C)
    (hg : x .table = ⟨.elements,g⟩) (hv : x .rowWeight = ⟨.elements,v⟩) (hn : x .next = ⟨.committed,next⟩)
    (ho : x .opened = ⟨.openings,o⟩) (hx : ∀ w, w ≠ .held → x (levelCarry w) = standing r w) :
    Agree (fun r y => ∀ w, y (levelCarry w) = standing r w)
      (go (do
        let f ← join ch g (lifted (embedded v)) r.1.1.front
        return ⟨f,next,r.1.1.caps.push next.cap,r.1.1.proofs.push o⟩) (after_ r)) (Flow.eval truth (keepFlow ch) x) := by
  have weight := hx .weight (by decide)
  have live := hx .live (by decide)
  have caps := hx .caps (by decide)
  have proofs := hx .proofs (by decide)
  simp only [levelCarry,standing] at weight live caps proofs
  evaluate [keepFlow,joinFlow,drawFlow,sendFlow,tellFlow,Flow.eval_bind2,hg,hv,hn,ho,weight,live,caps,proofs,join,go_bind,go_pure]
  refine .bind fun _ _ => .bind fun _ _ => .bind fun _ _ => fun w => ?_
  cases w
  · exact hx .word (by decide)
  all_goals rfl

theorem commit_keeps (lv : Level) (a : Nat) {w : OpenWire} (out : w ∉ [.table,.codeRows,.salt,.next,.live]) :
    Flow.source (commitFlow (C := C) ms lv a) w = some w := by
  cases w <;> first | exact absurd (by decide) out | kept [commitFlow,sendFlow]

theorem ask_keeps (lv : Level) {w : OpenWire} (out : w ∉ [.opened,.rowWeight,.live,.coin,.positions,.alpha]) :
    Flow.source (askFlow ch ms lv) w = some w := by
  cases w <;> first | exact absurd (by decide) out | kept [askFlow,tellFlow,drawFlow]

theorem samples_keeps (n dim : Nat) {w : OpenWire} (out : w ∉ [.word,.weight,.live]) :
    Flow.source (samplesFlow ch n dim) w = some w := by
  cases w <;> first | exact absurd (by decide) out | kept [samplesFlow,frontLeaves]

theorem lanes_keeps (n : Nat) (last : Nat → Bool) {w : OpenWire} (out : w ∉ [.word,.weight,.live]) :
    Flow.source (lanesFlow ch n last) w = some w := by
  cases w <;> first | exact absurd (by decide) out | kept [lanesFlow,frontLeaves]

theorem rise_keeps (sch : _root_.Flock.Schedule) (a : Nat) {w : OpenWire} (kept : w ∈ [.salts,.cap]) :
    Flow.source (riseFlow ch ms sch a) w = some w := by
  cases w <;> first | exact absurd kept (by decide) |
    kept [riseFlow,commitFlow,samplesFlow,askFlow,keepFlow,joinFlow,drawFlow,tellFlow,sendFlow,frontLeaves]

theorem word_agree (r : (Front × Sent) × C) (hw : x .word = ⟨.words,r.1.1.word⟩) (hl : x .live = ⟨.live,after_ r⟩) :
    Agree (fun d y => y .yr = ⟨.elements,halves r.1.1.word⟩ ∧ y .live = ⟨.live,after_ d⟩)
      (go (put ((halves r.1.1.word).forM absorbF)) (after_ r)) (Flow.eval truth wordFlow x) := by
  evaluate [wordFlow,sendFlow,hw,hl]
  exact .last fun _ _ => ⟨rfl,rfl⟩

theorem word_keeps {w : OpenWire} (out : w ∉ [.yr,.live]) : Flow.source (wordFlow (C := C)) w = some w := by
  cases w <;> first | exact absurd (by decide) out | kept [wordFlow,sendFlow]

theorem rise_agree (sch : _root_.Flock.Schedule) (salts : Array (Array ByteArray)) (a : Nat) (r : (Standing × Sent) × C)
    (hs : x .salts = ⟨.layers,salts⟩) (hx : ∀ w, x (levelCarry w) = standing r w) :
    Agree (fun r y => ∀ w, y (levelCarry w) = standing r w) (go (rise ch ms sch salts a r.1.1) (after_ r))
      (Flow.eval truth (riseFlow ch ms sch a) x) := by
  simp only [rise,go_bind,go_pure]
  refine (commit_agree ms x _ _ (a + 1) _ salts (hx .word) hs (hx .live)).pipe fun d₁ y₁ _ ⟨t₁,n₁,l₁⟩ k₁ => ?_
  replace k₁ := fun w out => k₁ w (commit_keeps ms _ _ out)
  refine (samples_agree ch y₁ 2 (remaining sch a) _ t₁ ((r.1.1.front,d₁.1.2),d₁.2) (fun w => by
    cases w; exact (k₁ .word (by decide)).trans (hx .word); exact (k₁ .weight (by decide)).trans (hx .weight); exact l₁)).pipe
    fun d₂ y₂ _ f₂ k₂ => ?_
  replace k₂ := fun w out => k₂ w (samples_keeps ch _ _ out)
  refine (ask_agree ch ms y₂ _ _ r.1.1.held (((k₂ .held (by decide)).trans (k₁ .held (by decide))).trans (hx .held))
    (f₂ .live)).pipe fun d₃ y₃ _ ⟨o₃,w₃,l₃⟩ k₃ => ?_
  replace k₃ := fun w out => k₃ w (ask_keeps ch ms _ out)
  have last := keep_agree ch y₃ (tableOf r.1.1.front.word) d₃.1.1.2 _ d₃.1.1.1 (((⟨d₂.1.1,r.1.1.held,r.1.1.caps,r.1.1.proofs⟩ : Standing),d₃.1.2),d₃.2)
    (((k₃ .table (by decide)).trans (k₂ .table (by decide))).trans t₁) w₃
    (((k₃ .next (by decide)).trans (k₂ .next (by decide))).trans n₁) o₃ fun w h => ?_
  · simp only [go_bind,go_pure] at last
    exact last
  cases w
  · exact (k₃ .word (by decide)).trans (f₂ .word)
  · exact (k₃ .weight (by decide)).trans (f₂ .weight)
  · exact l₃
  · exact absurd rfl h
  · exact (((k₃ .caps (by decide)).trans (k₂ .caps (by decide))).trans (k₁ .caps (by decide))).trans (hx .caps)
  · exact (((k₃ .proofs (by decide)).trans (k₂ .proofs (by decide))).trans (k₁ .proofs (by decide))).trans (hx .proofs)

/-- **One level of the prover is its program**, at every size. -/
theorem level_eval (sch : _root_.Flock.Schedule) (salts : Array (Array ByteArray)) (i : Nat) (hs : x .salts = ⟨.layers,salts⟩)
    (r : (Standing × Sent) × C) :
    Flow.eval truth (levelFlow ch ms sch i) (Sum.elim (standing r) x ∘ fed levelLeaves) =
      standing <$> go (level ch ms sch salts i r.1.1) (after_ r) := by
  refine Agree.eq ?_
  simp only [level,go_bind]
  refine (lanes_agree ch _ 4 _ ((r.1.1.front,r.1.2),r.2) (by intro w; cases w <;> rfl)).pipe fun d y _ f k => ?_
  replace k := fun w out => k w (lanes_keeps ch _ _ out)
  rw [← bind_pure (go _ _)]
  refine (rise_agree ch ms y sch salts (i + 1) (({ r.1.1 with front := d.1.1 },d.1.2),d.2)
    ((k .salts (by decide)).trans hs) fun
      | .word => f .word | .weight => f .weight | .live => f .live
      | .held => k .held (by decide) | .caps => k .caps (by decide) | .proofs => k .proofs (by decide)).pipe
    fun d z _ h _ => funext h

theorem levels_agree (sch : _root_.Flock.Schedule) (salts : Array (Array ByteArray)) (n : Nat)
    (hs : x .salts = ⟨.layers,salts⟩) (r : (Standing × Sent) × C) (hx : ∀ w, x (levelCarry w) = standing r w) :
    Agree (fun r y => ∀ w, y (levelCarry w) = standing r w) (go (steps (level ch ms sch salts) n r.1.1) (after_ r))
      (Flow.eval truth (levelsFlow ch ms sch n) x) := by
  rw [go_steps]
  exact .rounds hx (fun i r => level_eval ch ms x sch salts i hs r) (by intro w; cases w <;> rfl)

theorem begin_agree (sch : _root_.Flock.Schedule) (T : F128) (cm : Committed) (g basis : Array F128)
    (hT : x .statement = ⟨.element,T⟩) (hh : x .held = ⟨.committed,cm⟩) (hg : x .table = ⟨.elements,g⟩)
    (hb : x .basis = ⟨.elements,basis⟩) (hl : x .live = ⟨.live,s⟩) :
    Agree (fun r y => (∀ w, y (levelCarry w) = standing (((⟨r.1.1,cm,#[],#[]⟩ : Standing),r.1.2),r.2) w) ∧ y .cap = ⟨.files,cm.cap⟩)
      (go (begin_ ch sch T cm.cap g basis) s) (Flow.eval truth (beginFlow ch sch) x) := by
  evaluate [beginFlow,drawFlow,sendFlow,tellFlow,Flow.eval_bind2,hT,hh,hg,hb,hl,begin_,go_bind,go_pure]
  refine .bind fun _ _ => .bind fun _ _ => .bind fun _ _ => .bind fun _ _ => .bind fun _ _ => .bind fun _ _ =>
    .bind fun _ _ => .bind fun _ _ => ⟨fun w => ?_,rfl⟩
  cases w
  case held => exact hh
  all_goals rfl

/-- What the opening leaves on its two wires. -/
def opened (r : (LigeritoProof × Sent) × C) : Opened → Val (Kind.type C)
  | .proof => ⟨.opening,r.1.1⟩
  | .live => ⟨.live,after_ r⟩

/-- **The prover's opening graph is its program**, at every schedule. -/
theorem opening_eval (sch : _root_.Flock.Schedule) (salts : Array (Array ByteArray)) (T : F128) (cm : Committed)
    (g basis : Array F128) (hT : x .statement = ⟨.element,T⟩) (hh : x .held = ⟨.committed,cm⟩)
    (hg : x .table = ⟨.elements,g⟩) (hb : x .basis = ⟨.elements,basis⟩) (hs : x .salts = ⟨.layers,salts⟩)
    (hl : x .live = ⟨.live,s⟩) :
    Flow.eval truth (openingFlow ch ms sch) x = opened <$> go (opening ch ms sch salts T cm g basis) s := by
  refine Agree.eq ?_
  simp only [opening,openFrom,lastLevel,go_bind]
  refine (begin_agree ch x s sch T cm g basis hT hh hg hb hl).pipe fun d₀ y₀ _ ⟨f₀,c₀⟩ k₀ => ?_
  have s₀ := (k₀ .salts (by kept [beginFlow,drawFlow,sendFlow,tellFlow])).trans hs
  refine (lanes_agree ch y₀ sch.k0 _ d₀ fun | .word => f₀ .word | .weight => f₀ .weight | .live => f₀ .live).pipe
    fun d₁ y₁ _ f₁ k₁ => ?_
  replace k₁ := fun w out => k₁ w (lanes_keeps ch _ _ out)
  refine (rise_agree ch ms y₁ sch salts 0 (((⟨d₁.1.1,cm,#[],#[]⟩ : Standing),d₁.1.2),d₁.2)
    ((k₁ .salts (by decide)).trans s₀) fun
      | .word => f₁ .word | .weight => f₁ .weight | .live => f₁ .live
      | .held => (k₁ .held (by decide)).trans (f₀ .held) | .caps => (k₁ .caps (by decide)).trans (f₀ .caps)
      | .proofs => (k₁ .proofs (by decide)).trans (f₀ .proofs)).pipe fun d₂ y₂ _ f₂ k₂ => ?_
  replace k₂ := fun w out => k₂ w (rise_keeps ch ms _ _ out)
  refine (levels_agree ch ms y₂ sch salts _ (((k₂ .salts (by decide)).trans (k₁ .salts (by decide))).trans s₀) d₂ f₂).pipe
    fun d₃ y₃ _ f₃ k₃ => ?_
  have c₃ := (((k₃ .cap (by kept [levelsFlow,levelLeaves])).trans (k₂ .cap (by decide))).trans (k₁ .cap (by decide))).trans c₀
  simp only [bind_assoc]
  refine (lanes_agree ch y₃ 4 _ ((d₃.1.1.front,d₃.1.2),d₃.2) fun | .word => f₃ .word | .weight => f₃ .weight | .live => f₃ .live).pipe
    fun d₄ y₄ _ f₄ k₄ => ?_
  replace k₄ := fun w out => k₄ w (lanes_keeps ch _ _ out)
  refine (word_agree y₄ d₄ (f₄ .word) (f₄ .live)).pipe fun d₅ y₅ _ ⟨yr₅,l₅⟩ k₅ => ?_
  replace k₅ := fun w out => k₅ w (word_keeps out)
  refine (ask_agree ch ms y₅ _ _ d₃.1.1.held (((k₅ .held (by decide)).trans (k₄ .held (by decide))).trans (f₃ .held)) l₅).pipe
    fun d₆ y₆ _ ⟨o₆,_,l₆⟩ k₆ => ?_
  replace k₆ := fun w out => k₆ w (ask_keeps ch ms _ out)
  have back : ∀ w ∈ [OpenWire.cap,.caps,.proofs], y₆ w = y₃ w := fun w h => by
    refine ((k₆ w ?_).trans (k₅ w ?_)).trans (k₄ w ?_) <;> revert w <;> decide
  have caps := (back .caps (by decide)).trans (f₃ .caps)
  have proofs := (back .proofs (by decide)).trans (f₃ .proofs)
  simp only [standing] at caps proofs
  evaluate [proofFlow,drawFlow,tellFlow,Flow.eval_bind2,l₆,o₆,(k₆ .yr (by decide)).trans yr₅,(back .cap (by decide)).trans c₃,
    caps,proofs,go_pure]
  refine .bind fun _ _ => .bind fun _ _ => ?_
  funext w
  cases w <;> rfl

end Verity.Flock.Argument.Prover
