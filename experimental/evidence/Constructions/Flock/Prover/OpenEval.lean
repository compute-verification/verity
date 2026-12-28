import evidence.Constructions.Flock.Prover.Open

/-! The prover's opening graphs evaluate to its pure steps, for every size. -/
set_option autoImplicit false
set_option linter.unusedSimpArgs false
namespace Verity.Flock.Argument.Prover
open _root_.Flock
open _root_.Flock.Transcript
open Verity.Local
open Verifier (lvl remaining)

variable (ms : MerkleScheme) (tape : Tape)

theorem lane_eval (last : Bool) (f : Front) (x : OpenWire → Val OpenKind.type) (ht : x .tape = ⟨.tape,tape⟩) :
    Flow.eval truth (laneFlow last) (Sum.elim (fronted f) x ∘ frontReads) = .ok (fronted (lane tape last f)) := by
  evaluate [laneFlow,drawFlow,sendFlow,frontReads,fronted,Sum.elim_inl,Sum.elim_inr,ht]
  refine congrArg Except.ok ?_
  funext w
  cases w <;> rfl

theorem lanes_eval {O : Type} (n : Nat) (last : Nat → Bool) (rest : Flow OpenKind.type OpenWire O) (f : Front)
    (x : OpenWire → Val OpenKind.type) (ht : x .tape = ⟨.tape,tape⟩) (start : x ∘ frontCarry = fronted f) :
    Flow.eval truth (lanesFlow n last rest) x =
      Flow.eval truth rest fun i => match frontLeaves i with
        | some c => fronted (lanes tape n last f) c
        | none => x i := by
  unfold lanesFlow
  rw [Flow.eval_rounds truth fronted (fun j f => pure (lane tape (last j) f)) _ _ _ _ _ _ f start
    (fun j f => lane_eval tape _ f x ht),steps_pure,pure_bind]
  congr 1
  funext i
  cases i <;> rfl

theorem sample_eval (dim : Nat) (g : Array F128) (f : Front) (x : OpenWire → Val OpenKind.type) (ht : x .tape = ⟨.tape,tape⟩)
    (hg : x .table = ⟨.elements,g⟩) :
    Flow.eval truth (sampleFlow dim) (Sum.elim (fronted f) x ∘ frontReads) = .ok (fronted (sampled tape g dim f)) := by
  evaluate [sampleFlow,drawFlow,sendFlow,nonceFlow,frontReads,fronted,Sum.elim_inl,Sum.elim_inr,ht,hg]
  refine congrArg Except.ok ?_
  funext w
  cases w <;> rfl

theorem samples_eval {O : Type} (n dim : Nat) (g : Array F128) (rest : Flow OpenKind.type OpenWire O) (f : Front)
    (x : OpenWire → Val OpenKind.type) (ht : x .tape = ⟨.tape,tape⟩) (hg : x .table = ⟨.elements,g⟩)
    (start : x ∘ frontCarry = fronted f) :
    Flow.eval truth (Flow.rounds (n := n) (fun _ => sampleFlow dim) frontReads frontCarry frontLeaves rest) x =
      Flow.eval truth rest fun i => match frontLeaves i with
        | some c => fronted ((List.range' 0 n).foldl (fun f _ => sampled tape g dim f) f) c
        | none => x i := by
  rw [Flow.eval_rounds truth fronted (fun _ f => pure (sampled tape g dim f)) _ _ _ _ _ _ f start
    (fun _ f => sample_eval tape dim g f x ht hg),steps_pure,pure_bind]
  congr 1
  funext i
  cases i <;> rfl

/-- y is x but on the wires listed. -/
def Kept (y x : OpenWire → Val OpenKind.type) (ws : List OpenWire) : Prop := ∀ w, w ∉ ws → y w = x w

theorem Kept.trans {z y x : OpenWire → Val OpenKind.type} {a b c : List OpenWire} (h₁ : Kept z y a) (h₂ : Kept y x b)
    (sub : ∀ w, w ∈ a ∨ w ∈ b → w ∈ c) : Kept z x c :=
  fun w h => (h₁ w fun m => h (sub w (.inl m))).trans (h₂ w fun m => h (sub w (.inr m)))

theorem Kept.get {y x : OpenWire → Val OpenKind.type} {ws : List OpenWire} (h : Kept y x ws) (w : OpenWire)
    (out : decide (w ∈ ws) = false := by rfl) : y w = x w := h w (by simpa using out)

theorem ask_eval {O : Type} (lv : Level) (rest : Flow OpenKind.type OpenWire O) (cm : Committed) (s : Sent)
    (x : OpenWire → Val OpenKind.type) (ht : x .tape = ⟨.tape,tape⟩) (hc : x .held = ⟨.committed,cm⟩)
    (hs : x .sent = ⟨.sent,s⟩) (k : V (O → Val OpenKind.type))
    (same : ∀ y, y .opened = ⟨.openings,(asked ms tape lv cm s).opened⟩ →
      y .rowWeight = ⟨.elements,(asked ms tape lv cm s).weight⟩ → y .sent = ⟨.sent,(asked ms tape lv cm s).sent⟩ →
      Kept y x [.opened,.rowWeight,.sent,.drawn,.coin,.positions,.alpha] → Flow.eval truth rest y = k) :
    Flow.eval truth (askFlow ms lv rest) x = k := by
  evaluate [askFlow,drawFlow,nonceFlow,Flow.eval_sub,hs,ht]
  rw [open_eval ms _ _ cm (positions lv (Sent.draw tape 2 lv.q s.queryNonce).1) _ (by simp [openReads,hc]) (by simp [openReads])]
  evaluate [openOut]
  refine same _ (by simp [bound,asked]) (by simp [bound,asked]) (by simp [bound,asked]) fun w h => ?_
  cases w <;> simp_all [bound]

theorem join_eval {O : Type} (rest : Flow OpenKind.type OpenWire O) (g v : Array F128) (f : Front)
    (x : OpenWire → Val OpenKind.type) (ht : x .tape = ⟨.tape,tape⟩) (hg : x .table = ⟨.elements,g⟩)
    (hv : x .rowWeight = ⟨.elements,v⟩) (hw : x .weight = ⟨.words,f.weight⟩) (hs : x .sent = ⟨.sent,f.sent⟩)
    (k : V (O → Val OpenKind.type))
    (same : ∀ y, y .weight = ⟨.words,(joined tape g v f).weight⟩ → y .sent = ⟨.sent,(joined tape g v f).sent⟩ →
      Kept y x [.weight,.sent,.more,.message,.drawn,.b] → Flow.eval truth rest y = k) :
    Flow.eval truth (joinFlow rest) x = k := by
  evaluate [joinFlow,drawFlow,sendFlow,nonceFlow,ht,hg,hv,hw,hs]
  refine same _ (by simp [bound,joined]) (by simp [bound,joined]) fun w h => ?_
  cases w <;> simp_all [bound]

theorem commit_eval {O : Type} (sch : _root_.Flock.Schedule) (salts : Array (Array ByteArray)) (a : Nat)
    (rest : Flow OpenKind.type OpenWire O) (s : Standing) (x : OpenWire → Val OpenKind.type)
    (hw : x .word = ⟨.words,s.front.word⟩) (hs : x .salts = ⟨.layers,salts⟩) (hn : x .sent = ⟨.sent,s.front.sent⟩)
    (k : V (O → Val OpenKind.type))
    (same : ∀ y, y .table = ⟨.elements,tableOf s.front.word⟩ → y .next = ⟨.committed,nextOf ms sch salts a s⟩ →
      y .sent = ⟨.sent,s.front.sent.cap (nextOf ms sch salts a s).cap⟩ →
      Kept y x [.table,.codeRows,.salt,.next,.sent] → Flow.eval truth rest y = k) :
    Flow.eval truth (commitFlow ms sch a rest) x = k := by
  unfold commitFlow
  evaluate [Flow.eval_sub,hw]
  rw [code_eval _ (tableOf s.front.word) _ (by simp [codeReadsO])]
  evaluate [codeOut,Flow.eval_sub,hs,ok_bind]
  rw [tree_eval ms _ _ (codeword (lvl sch (a + 1)) (tableOf s.front.word)) salts[a + 1]! _
    (by simp [treeReadsO]) (by simp [treeReadsO])]
  evaluate [treeOut,hn,ok_bind]
  refine same _ (by simp [bound,treeOut,codeOut]) (by simp [bound,treeOut,nextOf]) (by simp [bound,nextOf])
    fun w h => ?_
  cases w <;> simp_all [bound,treeOut,codeOut]

theorem samples_kept {O : Type} (n dim : Nat) (g : Array F128) (rest : Flow OpenKind.type OpenWire O) (f : Front)
    (x : OpenWire → Val OpenKind.type) (ht : x .tape = ⟨.tape,tape⟩) (hg : x .table = ⟨.elements,g⟩)
    (start : x ∘ frontCarry = fronted f) (k : V (O → Val OpenKind.type))
    (same : ∀ y, (∀ w, y (frontCarry w) = fronted ((List.range' 0 n).foldl (fun f _ => sampled tape g dim f) f) w) →
      Kept y x [.word,.weight,.sent] → Flow.eval truth rest y = k) :
    Flow.eval truth (Flow.rounds (n := n) (fun _ => sampleFlow dim) frontReads frontCarry frontLeaves rest) x = k := by
  rw [samples_eval tape n dim g rest f x ht hg start]
  refine same _ (fun w => by cases w <;> rfl) fun w h => ?_
  cases w <;> simp_all [frontLeaves]

theorem record_eval {O : Type} (rest : Flow OpenKind.type OpenWire O) (caps : Array (Array ByteArray))
    (proofs : Array LevelProof) (next : Committed) (o : LevelProof) (x : OpenWire → Val OpenKind.type)
    (hc : x .caps = ⟨.layers,caps⟩) (hp : x .proofs = ⟨.proofs,proofs⟩) (hn : x .next = ⟨.committed,next⟩)
    (ho : x .opened = ⟨.openings,o⟩) (k : V (O → Val OpenKind.type))
    (same : ∀ y, y .caps = ⟨.layers,caps.push next.cap⟩ → y .proofs = ⟨.proofs,proofs.push o⟩ →
      y .held = ⟨.committed,next⟩ → Kept y x [.caps,.proofs,.held] → Flow.eval truth rest y = k) :
    Flow.eval truth (recordFlow rest) x = k := by
  evaluate [recordFlow,hc,hp,hn,ho]
  refine same _ (by simp [bound]) (by simp [bound]) (by simp [bound]) fun w h => ?_
  cases w <;> simp_all [bound]

/-- The wires a level's rise binds. -/
def riseBinds : List OpenWire :=
  [.table,.codeRows,.salt,.next,.sent,.word,.weight,.opened,.rowWeight,.drawn,.coin,.positions,.alpha,.more,.message,.b,
    .caps,.proofs,.held]

theorem rise_eval {O : Type} (sch : _root_.Flock.Schedule) (salts : Array (Array ByteArray)) (a : Nat)
    (rest : Flow OpenKind.type OpenWire O) (s : Standing) (x : OpenWire → Val OpenKind.type) (ht : x .tape = ⟨.tape,tape⟩)
    (hs : x .salts = ⟨.layers,salts⟩) (hl : ∀ w, x (levelCarry w) = standing s w) (k : V (O → Val OpenKind.type))
    (same : ∀ y, (∀ w, y (levelCarry w) = standing (rise ms sch tape salts a s) w) → Kept y x riseBinds →
      Flow.eval truth rest y = k) :
    Flow.eval truth (riseFlow ms sch a rest) x = k := by
  refine commit_eval ms sch salts a _ s x (hl .word) hs (hl .sent) _ fun y₁ t₁ n₁ s₁ k₁ => ?_
  refine samples_kept tape 2 (remaining sch a) (tableOf s.front.word) _
    { s.front with sent := s.front.sent.cap (nextOf ms sch salts a s).cap } y₁ ((k₁.get .tape).trans ht) t₁
    (by funext w; cases w; exact (k₁.get .word).trans (hl .word); exact (k₁.get .weight).trans (hl .weight); exact s₁)
    _ fun y₂ f₂ k₂ => ?_
  refine ask_eval ms tape (lvl sch a) _ s.held (sampledOf ms sch tape salts a s).sent y₂
    (((k₂.get .tape).trans (k₁.get .tape)).trans ht) (((k₂.get .held).trans (k₁.get .held)).trans (hl .held)) (f₂ .sent)
    _ fun y₃ o₃ r₃ n₃ k₃ => ?_
  refine join_eval tape _ (tableOf s.front.word) (askedOf ms sch tape salts a s).weight
    { sampledOf ms sch tape salts a s with sent := (askedOf ms sch tape salts a s).sent } y₃
    (((k₃.get .tape).trans (k₂.get .tape)).trans ((k₁.get .tape).trans ht)) (((k₃.get .table).trans (k₂.get .table)).trans t₁)
    r₃ ((k₃.get .weight).trans (f₂ .weight)) n₃ _ fun y₄ w₄ n₄ k₄ => ?_
  refine record_eval _ s.caps s.proofs (nextOf ms sch salts a s) (askedOf ms sch tape salts a s).opened y₄
    ((((k₄.get .caps).trans (k₃.get .caps)).trans (k₂.get .caps)).trans ((k₁.get .caps).trans (hl .caps)))
    ((((k₄.get .proofs).trans (k₃.get .proofs)).trans (k₂.get .proofs)).trans ((k₁.get .proofs).trans (hl .proofs)))
    ((((k₄.get .next).trans (k₃.get .next)).trans (k₂.get .next)).trans n₁)
    ((k₄.get .opened).trans o₃) _ fun y₅ c₅ p₅ h₅ k₅ => ?_
  have sub : ∀ (a b : List OpenWire), (∀ w, w ∈ a → w ∈ riseBinds) → (∀ w, w ∈ b → w ∈ riseBinds) →
      ∀ w, w ∈ a ∨ w ∈ b → w ∈ riseBinds := fun _ _ ha hb w h => h.elim (ha w) (hb w)
  have inside : ∀ (l : List OpenWire), l.all (fun w => decide (w ∈ riseBinds)) = true → ∀ w, w ∈ l → w ∈ riseBinds :=
    fun l h w m => by simpa using List.all_eq_true.mp h w m
  have all : ∀ w, w ∈ riseBinds → w ∈ riseBinds := fun _ h => h
  refine same y₅ (fun w => ?_) ((((k₅.trans k₄ (sub _ _ (inside _ rfl) (inside _ rfl))).trans k₃
    (sub _ _ all (inside _ rfl))).trans k₂ (sub _ _ all (inside _ rfl))).trans k₁ (sub _ _ all (inside _ rfl)))
  cases w
  · exact ((k₅.get .word).trans ((k₄.get .word).trans ((k₃.get .word).trans (f₂ .word)))).trans rfl
  · exact (k₅.get .weight).trans w₄
  · exact (k₅.get .sent).trans n₄
  · exact h₅
  · exact c₅
  · exact p₅

/-- **One level of the prover is its pure step**, at every size. -/
theorem level_eval (sch : _root_.Flock.Schedule) (salts : Array (Array ByteArray)) (i : Nat) (s : Standing)
    (x : OpenWire → Val OpenKind.type) (ht : x .tape = ⟨.tape,tape⟩) (hs : x .salts = ⟨.layers,salts⟩) :
    Flow.eval truth (levelFlow ms sch i) (Sum.elim (standing s) x ∘ levelReads) =
      .ok (standing (level ms sch tape salts i s)) := by
  unfold levelFlow
  rw [lanes_eval tape 4 _ _ s.front _ (by simpa [levelReads] using ht) (by funext w; cases w <;> rfl)]
  refine rise_eval ms tape sch salts (i + 1) _ { s with front := lanes tape 4 (fun j => j + 1 == 4) s.front } _
    (by simpa [frontLeaves,levelReads] using ht) (by simpa [frontLeaves,levelReads] using hs)
    (fun w => by cases w <;> rfl) _ fun y h _ => ?_
  simp only [Flow.eval_ret]
  refine congrArg Except.ok ?_
  funext w
  exact h w

theorem levels_eval {O : Type} (sch : _root_.Flock.Schedule) (salts : Array (Array ByteArray)) (n : Nat)
    (rest : Flow OpenKind.type OpenWire O) (s : Standing) (x : OpenWire → Val OpenKind.type) (ht : x .tape = ⟨.tape,tape⟩)
    (hs : x .salts = ⟨.layers,salts⟩) (start : x ∘ levelCarry = standing s) :
    Flow.eval truth (Flow.rounds (n := n) (fun i => levelFlow ms sch i.val) levelReads levelCarry levelLeaves rest) x =
      Flow.eval truth rest fun i => match levelLeaves i with
        | some c => standing ((List.range' 0 n).foldl (fun s i => level ms sch tape salts i s) s) c
        | none => x i := by
  rw [Flow.eval_rounds truth standing (fun i s => pure (level ms sch tape salts i s)) _ _ _ _ _ _ s start
    (fun i s => level_eval ms tape sch salts _ s x ht hs),steps_pure,pure_bind]
  congr 1
  funext i
  cases i <;> rfl

theorem last_eval {O : Type} (lv : Level) (rest : Flow OpenKind.type OpenWire O) (s : Standing) (x : OpenWire → Val OpenKind.type)
    (ht : x .tape = ⟨.tape,tape⟩) (hh : x .held = ⟨.committed,s.held⟩) (start : x ∘ frontCarry = fronted s.front)
    (k : V (O → Val OpenKind.type))
    (same : ∀ y, y .final = ⟨.final,(lastLevel ms lv tape s).1⟩ → y .sent = ⟨.sent,(lastLevel ms lv tape s).2⟩ →
      Kept y x [.word,.weight,.sent,.yr,.opened,.rowWeight,.drawn,.coin,.positions,.alpha,.b,.final] →
      Flow.eval truth rest y = k) :
    Flow.eval truth (lastFlow ms lv rest) x = k := by
  unfold lastFlow
  rw [lanes_eval tape 4 _ _ s.front _ ht start]
  evaluate [frontLeaves,fronted]
  refine ask_eval ms tape lv _ s.held ((halves (lanes tape 4 (fun _ => false) s.front).word).foldl
    (fun s x => s.put (absorbF x)) (lanes tape 4 (fun _ => false) s.front).sent) _ (by simp [bound,frontLeaves,ht])
    (by simp [bound,frontLeaves,hh]) (by simp [bound]) _ fun y o r n k₁ => ?_
  evaluate [nonceFlow,drawFlow,n,(k₁.get .tape).trans (by simp [bound,frontLeaves,ht] : _ = (⟨.tape,tape⟩ : Val OpenKind.type)),
    (k₁.get .yr).trans (by simp [bound] : _ = (⟨.elements,halves (lanes tape 4 (fun _ => false) s.front).word⟩ : Val OpenKind.type)),o]
  refine same _ (by simp [bound,lastLevel]) (by simp [bound,lastLevel]) fun w h => ?_
  cases w <;> simp at h <;> simp only [bound,reduceCtorEq,↓reduceIte] <;> rw [k₁ _ (by simp)] <;> try simp [frontLeaves,bound]

/-- **The prover's opening graph is its pure opening**, at every schedule. -/
theorem opening_eval (sch : _root_.Flock.Schedule) (salts : Array (Array ByteArray)) (T : F128) (cm : Committed)
    (g basis : Array F128) (t : Transcript) (x : OpenWire → Val OpenKind.type) (ht : x .tape = ⟨.tape,tape⟩)
    (hn : x .sent = ⟨.sent,{ transcript := t }⟩) (hT : x .statement = ⟨.element,T⟩) (hh : x .held = ⟨.committed,cm⟩)
    (hg : x .table = ⟨.elements,g⟩) (hb : x .basis = ⟨.elements,basis⟩) (hs : x .salts = ⟨.layers,salts⟩) :
    Flow.eval truth (openingFlow ms sch) x = .ok fun
      | .proof => ⟨.opening,(opening ms sch tape salts T cm g basis t).1⟩
      | .sent => ⟨.sent,(lastLevel ms (lvl sch (sch.levels.size - 1)) tape
          (climbed ms sch tape salts cm (begin_ tape sch.n T cm.cap g basis t))).2⟩ := by
  unfold openingFlow
  evaluate [drawFlow,nonceFlow,sendFlow,ht,hn,hT,hh,hg,hb]
  rw [lanes_eval tape sch.k0 _ _ (begin_ tape sch.n T cm.cap g basis t) _ (by simp [bound,ht])
    (by funext w; cases w <;> simp [bound,frontCarry,fronted,begin_])]
  evaluate [frontLeaves,hh]
  refine rise_eval ms tape sch salts 0 _ ⟨lanes tape sch.k0 (fun j => j + 1 == sch.k0) (begin_ tape sch.n T cm.cap g basis t),
    cm,#[],#[]⟩ _ (by simp [bound,ht]) (by simp [bound,hs]) (fun w => by cases w <;> simp [bound,levelCarry,standing,fronted,hh])
    _ fun y h k₁ => ?_
  rw [levels_eval ms tape sch salts _ _ _ y ((k₁.get .tape).trans (by simp [bound,ht]))
    ((k₁.get .salts).trans (by simp [bound,hs])) (by funext w; exact h w)]
  refine last_eval ms tape _ _ (climbed ms sch tape salts cm (begin_ tape sch.n T cm.cap g basis t)) _
    (by simp [levelLeaves]; exact (k₁.get .tape).trans (by simp [bound,ht]))
    (by simp [levelLeaves,standing,climbed]) (by funext w; cases w <;> simp [levelLeaves,frontCarry,standing,fronted,climbed])
    _ fun z f₂ n₂ k₂ => ?_
  have zc : z .cap = ⟨.files,cm.cap⟩ := by
    rw [k₂.get .cap]
    simp [levelLeaves]
    rw [k₁.get .cap]
    simp [bound]
  have zcs : z .caps = ⟨.layers,(climbed ms sch tape salts cm (begin_ tape sch.n T cm.cap g basis t)).caps⟩ := by
    rw [k₂.get .caps]
    simp [levelLeaves,standing,climbed]
  have zps : z .proofs = ⟨.proofs,(climbed ms sch tape salts cm (begin_ tape sch.n T cm.cap g basis t)).proofs⟩ := by
    rw [k₂.get .proofs]
    simp [levelLeaves,standing,climbed]
  evaluate [zc,zcs,zps,f₂,n₂]
  refine congrArg Except.ok ?_
  funext w
  cases w <;> simp [opening,proofOf,n₂]

end Verity.Flock.Argument.Prover
