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
  evaluate [laneFlow,foldLaneFlow,drawFlow,sendFlow,Flow.eval_bind2,fed,frontLeaves,fronted,Sum.elim_inl,lane,foldLane,go_bind,go_pure]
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

theorem _root_.Verity.Local.Agree.mono {R E : Type} {post post' : R → E → Prop} {m : Except String R} {n : Except String E}
    (h : Agree post m n) (weaker : ∀ r y, post r y → post' r y) : Agree post' m n := by
  cases m <;> cases n <;> first | exact h | exact weaker _ _ h

theorem begin_agree (sch : _root_.Flock.Schedule) (cover : Cover) (T : F128) (cm : Committed) (g basis : Array F128)
    (hT : x .statement = ⟨.element,T⟩) (hh : x .held = ⟨.committed,cm⟩) (hg : x .table = ⟨.elements,g⟩)
    (hb : x .basis = ⟨.elements,basis⟩) (hl : x .live = ⟨.live,s⟩) :
    Agree (fun r y => (∀ w, y (frontCarry w) = fronted ((r.1.1.1,r.1.2),r.2) w) ∧ y .value = ⟨.element,r.1.1.2.2⟩ ∧
        ∃ b : Array F128, y .b = ⟨.elements,b⟩ ∧ r.1.1.2.1 = b.getD 0 0)
      (go (begin_ ch sch cover T cm.cap g basis) s) (Flow.eval truth (beginFlow ch sch cover) x) := by
  evaluate [beginFlow,drawFlow,sendFlow,tellFlow,Flow.eval_bind2,hT,hh,hg,hb,hl,begin_,go_bind,go_pure]
  refine .bind fun _ _ => .bind fun _ _ => .bind fun _ _ => .bind fun _ _ => .bind fun _ _ => .bind fun _ _ =>
    .bind fun _ _ => .bind fun _ _ => .bind fun _ _ => ⟨fun w => ?_,rfl,_,rfl,rfl⟩
  cases w <;> rfl

theorem begin_keeps (sch : _root_.Flock.Schedule) (cover : Cover) {w : OpenWire} (kept : w ∈ [.salts,.held,.statement]) :
    Flow.source (beginFlow ch sch cover) w = some w := by
  cases w <;> first | exact absurd kept (by decide) | kept [beginFlow,drawFlow,sendFlow,tellFlow]

theorem goOn_keeps (sch : _root_.Flock.Schedule) {w : OpenWire} (kept : w ∈ [.hidden,.laneRecord]) :
    Flow.source (goOnFlow ch ms sch) w = some w := by
  cases w <;> first | exact absurd kept (by decide) |
    kept [goOnFlow,holdFlow,riseFlow,commitFlow,samplesFlow,askFlow,keepFlow,joinFlow,levelsFlow,levelLeaves,lanesFlow,wordFlow,
      proofFlow,drawFlow,tellFlow,sendFlow,frontLeaves]

/-- **The opening goes on from any front**, at every schedule. -/
theorem goOn_agree (sch : _root_.Flock.Schedule) (salts : Array (Array ByteArray)) (cm : Committed) (r : (Front × Sent) × C)
    (hh : x .held = ⟨.committed,cm⟩) (hs : x .salts = ⟨.layers,salts⟩) (hx : ∀ w, x (frontCarry w) = fronted r w) :
    Agree (fun d y => y .proof = ⟨.opening,d.1.1⟩ ∧ y .live = ⟨.live,after_ d⟩)
      (go (openFrom ch ms sch salts cm r.1.1) (after_ r)) (Flow.eval truth (goOnFlow ch ms sch) x) := by
  simp only [openFrom,lastLevel,go_bind]
  have first : ∀ m : V ((LigeritoProof × Sent) × C), ((pure () : V Unit) >>= fun _ => m) = m := fun _ => rfl
  rw [← first (go _ _ >>= _)]
  refine Agree.pipe (post := fun _ y => (∀ w, y (levelCarry w) = standing (((⟨r.1.1,cm,#[],#[]⟩ : Standing),r.1.2),r.2) w) ∧
      y .cap = ⟨.files,cm.cap⟩) ?_ fun _ y₁ _ ⟨f₁,c₁⟩ k₁ => ?_
  · evaluate [holdFlow,hh]
    refine ⟨fun w => ?_,rfl⟩
    cases w <;> first | rfl | exact hx .word | exact hx .weight | exact hx .live | exact hh
  have s₁ := (k₁ .salts (by kept [holdFlow])).trans hs
  refine (rise_agree ch ms y₁ sch salts 0 (((⟨r.1.1,cm,#[],#[]⟩ : Standing),r.1.2),r.2) s₁ f₁).pipe fun d₂ y₂ _ f₂ k₂ => ?_
  replace k₂ := fun w out => k₂ w (rise_keeps ch ms _ _ out)
  refine (levels_agree ch ms y₂ sch salts _ ((k₂ .salts (by decide)).trans s₁) d₂ f₂).pipe fun d₃ y₃ _ f₃ k₃ => ?_
  have c₃ := ((k₃ .cap (by kept [levelsFlow,levelLeaves])).trans (k₂ .cap (by decide))).trans c₁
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
  exact .bind fun _ _ => .bind fun _ _ => ⟨rfl,rfl⟩

/-- **An opening is its program from any start** that leaves its front on
    the front's wires, and the commitment and the salts where they were. -/
theorem openingFrom_eval {O D : Type} (sch : _root_.Flock.Schedule) (salts : Array (Array ByteArray)) (cm : Committed)
    (start : Flow (Kind.type C) OpenWire OpenWire) (out : O → OpenWire) (act : V D) (front : D → (Front × Sent) × C)
    (more : D → (OpenWire → Val (Kind.type C)) → Prop) (left : D → (LigeritoProof × Sent) × C → O → Val (Kind.type C))
    (hh : x .held = ⟨.committed,cm⟩) (hs : x .salts = ⟨.layers,salts⟩)
    (keeps : ∀ w ∈ [OpenWire.salts,.held], Flow.source start w = some w)
    (run : Agree (fun d y => (∀ w, y (frontCarry w) = fronted (front d) w) ∧ more d y) act (Flow.eval truth start x))
    (ends : ∀ d r y z, more d y → z .proof = ⟨.opening,r.1.1⟩ → z .live = ⟨.live,after_ r⟩ →
      (∀ w ∈ [OpenWire.hidden,.laneRecord], z w = y w) → z ∘ out = left d r) :
    Flow.eval truth (openingFlowFrom ch ms sch start out) x = (do
      let d ← act
      left d <$> go (openFrom ch ms sch salts cm (front d).1.1) (after_ (front d))) := by
  rw [← id_map (act >>= _)]
  refine Agree.eq (run.pipe fun d y _ ⟨f,h⟩ k => ?_)
  rw [map_eq_pure_bind]
  refine (goOn_agree ch ms y sch salts cm (front d) ((k .held (keeps _ (by decide))).trans hh)
    ((k .salts (keeps _ (by decide))).trans hs) f).pipe fun r z _ ⟨p,l⟩ k' => ?_
  exact ends d r y z h p l fun w mem => k' w (goOn_keeps ch ms sch mem)

/-- What the opening leaves on its two wires. -/
def opened (r : (LigeritoProof × Sent) × C) : Opened → Val (Kind.type C)
  | .proof => ⟨.opening,r.1.1⟩
  | .live => ⟨.live,after_ r⟩

/-- **Plain level 0's start** leaves the front its lane rounds do. -/
theorem plainStart_agree (sch : _root_.Flock.Schedule) (T : F128) (cm : Committed) (g basis : Array F128)
    (hT : x .statement = ⟨.element,T⟩) (hh : x .held = ⟨.committed,cm⟩) (hg : x .table = ⟨.elements,g⟩)
    (hb : x .basis = ⟨.elements,basis⟩) (hl : x .live = ⟨.live,s⟩) :
    Agree (fun d y => (∀ w, y (frontCarry w) = fronted d w) ∧ True)
      (go (begin_ ch sch {} T cm.cap g basis >>= fun r => lanes ch sch.k0 (fun j => j + 1 == sch.k0) r.1) s)
      (Flow.eval truth (plainStart ch sch) x) := by
  rw [go_bind]
  exact (begin_agree ch x s sch {} T cm g basis hT hh hg hb hl).pipe fun d y _ h _ =>
    (lanes_agree ch y sch.k0 _ ((d.1.1.1,d.1.2),d.2) h.1).mono fun _ _ h => ⟨h,trivial⟩

/-- **The prover's opening graph is its program**, at every schedule. -/
theorem opening_eval (sch : _root_.Flock.Schedule) (salts : Array (Array ByteArray)) (T : F128) (cm : Committed)
    (g basis : Array F128) (hT : x .statement = ⟨.element,T⟩) (hh : x .held = ⟨.committed,cm⟩)
    (hg : x .table = ⟨.elements,g⟩) (hb : x .basis = ⟨.elements,basis⟩) (hs : x .salts = ⟨.layers,salts⟩)
    (hl : x .live = ⟨.live,s⟩) :
    Flow.eval truth (openingFlow ch ms sch) x = opened <$> go (opening ch ms sch salts T cm g basis) s := by
  rw [opening,← bind_assoc,go_bind,map_bind]
  refine openingFrom_eval ch ms x sch salts cm (plainStart ch sch) openedWire _ (fun d => d) (fun _ _ => True)
    (fun _ => opened) hh hs (fun w mem => ?_) (plainStart_agree ch x s sch T cm g basis hT hh hg hb hl)
    fun d r y z _ p l _ => ?_
  · rw [plainStart,source_pipe,lanes_keeps ch _ _ (by revert w; decide),Option.bind_some,
      begin_keeps ch sch _ (by revert w; decide)]
  · funext w
    cases w
    · exact p
    · exact l

end Verity.Flock.Argument.Prover
