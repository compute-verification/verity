module

public import security.Proofs.Protocols.Replies
public import security.Proofs.Protocols.Routing
public import security.Proofs.Protocols.Scope
public import security.Proofs.Protocols.Adaptive
public import security.Proofs.Protocols.Leakage

@[expose] public section
set_option backward.privateInPublic true
set_option backward.privateInPublic.warn false

set_option autoImplicit false
namespace Rounds.Recursion.Slots
open Normalized Verity.Security.Leakage
variable {I : Inputs} {p v : Party} {n : Nat} {C X R : Type}
    {ss : Layout I p v} {a : Protocol.Concealed I p v n} {commit : Commit}
    {randomness : List Message} {audit : Auditor} {supply : Supply I} {k : Nat}
    {h : Channel} {xs w : List Message} {real : Schedule.Tape → Prefix a}

theorem fixed_shape (ss : Layout I p v) (ws : List Nat) :
    ∃ t, ∀ policy : Policy (List Nat × Nat) C, play policy (shape ss ws) = t := by
  induction ss generalizing ws with
  | nil => exact ⟨([],ws),fun _ => rfl⟩
  | cons s ss ih =>
    cases s with
    | reply width => exact ih (ws ++ [width])
    | challenge slot =>
      obtain ⟨t,eq⟩ := ih []
      refine ⟨((ws,slot.2) :: t.1,t.2),?_⟩
      intro policy
      simp only [shape,play,eq]

/-- For every protocol, including both arms of conditionals and all
    scan copies. No claim here that the private requests will be answered. -/
theorem fixed_normalize (g : Protocol I (Fin n) Unit (.publicCoin p v))
    (rs : List R) (supported : X → Prop) :
    ScriptPrivate (fun _ _ => shape (C := Option Message) (Normalize.schedule g).slots []) rs supported := by
  obtain ⟨t,eq⟩ := fixed_shape (C := Option Message) (Normalize.schedule g).slots []
  exact of_fixed ⟨t,fun _ _ _ _ _ => eq _⟩

theorem bound (ss : Layout I p v) : depth ss + skips ss = ss.length := by
  induction ss with
  | nil => rfl
  | cons s ss ih =>
    unfold depth skips at *
    cases s <;> simp [Slot.challenge?] at * <;> omega

/-- A public bound on the active exchange itself. Projection can only
    discard slots. This holds even on incomplete transcripts. -/
theorem projection_bound (b : Normalized I p v n) (xs : List Message) :
    (b.project xs).length ≤ b.slots.length := by
  unfold Normalized.project Normalize.project
  apply Nat.le_trans (List.length_filterMap_le _ _)
  simp

/-- For statistical hiding, closure of the test class is automatic.
    It suffices to hide at the reply widths occurring in the layout. -/
theorem statistical {δ : Nat} (audit : Auditor) (h : Channel) (k : Nat)
    (hide : ∀ w ∈ widths ss, ∀ j, ∀ m : Message, m.length = w →
      Verity.Security.Close (fun _ => True) δ
        (randomness.map (commit j m)) (randomness.map (commit j (List.replicate w false)))) :
    Schedule.Hiding commit randomness δ (fun _ => True) (fun _ => True) (depth ss)
      (schedule audit ss k h) := by
  induction ss generalizing k h with
  | nil => exact True.intro
  | cons s ss ih =>
    cases s with
    | reply w req active f =>
      have len : depth (.reply w req active f :: ss) = depth ss + 1 := by simp [depth,Slot.challenge?]
      rw [len,schedule,Schedule.Hiding]
      simp only [widths,List.filterMap_cons,List.forall_mem_cons] at hide
      exact ⟨hide.1 k,by intros; trivial,fun c => ih _ _ hide.2⟩
    | challenge slot active =>
      have len : depth (.challenge slot active :: ss) = depth ss := by simp [depth,Slot.challenge?]
      rw [len,schedule]
      split
      · rw [Schedule.Hiding]; trivial
      · exact ih _ _ hide

private theorem append_batch (ws : List Nat) (width : Nat) (finish : Nat → Channel → Schedule) :
    sendBatch (ws ++ [width]) k h finish =
      sendBatch ws k h (fun j prev => .send j width fun c => finish (j+1) (prev.send c)) := by
  induction ws generalizing k h with
  | nil => rfl
  | cons w ws ih => simp only [List.cons_append,sendBatch,ih]

/-- Running the abstract trace renderer gives exactly the public strategy
    used in the single-commitment hybrids, even when an answer is missing. -/
theorem render_shape (ss : Layout I p v) (ws : List Nat) (policy : Policy (List Nat × Nat) C)
    (audit : Auditor) (k : Nat) (h : Channel) :
    let t := play policy (shape ss ws)
    t.1.length = skips ss ∧
      batches audit t.2 t.1 k h = sendBatch ws k h (schedule audit ss) := by
  induction ss generalizing ws policy k h with
  | nil => exact ⟨rfl,rfl⟩
  | cons s ss ih =>
    cases s with
    | reply w =>
      have step := ih (ws ++ [w]) policy k h
      dsimp only [shape] at step ⊢
      refine ⟨by simpa [skips,Slot.challenge?] using step.1,?_⟩
      rw [step.2,append_batch]
      rfl
    | challenge slot =>
      let p' := fun es => policy ((ws,slot.2) :: es)
      dsimp only [shape,play]
      refine ⟨by simpa [skips,Slot.challenge?] using congrArg Nat.succ (ih [] p' k h).1,?_⟩
      rw [batches]
      congr 1
      funext j prev
      rw [schedule]
      split
      · rw [(ih [] p' j prev).1]
      · rename_i m _
        exact (ih [] p' j (prev.answer m)).2

theorem legal {α : Type} {width : Nat} {req : I p α}
    {active : List Message → Bool} {f : α → List Message → Option Message} {m : Message}
    (eq : answer supply k width req active f xs = some m) :
    m.length = width ∧ (Slot.reply (v := v) width req active f).canonical xs m = true := by
  unfold answer at eq
  split at eq
  · rename_i on
    obtain ⟨_,_,step⟩ := Option.bind_eq_some_iff.mp eq
    obtain ⟨b,_,size⟩ := Option.bind_eq_some_iff.mp step
    unfold Message.sized at size
    split at size
    · rename_i len
      cases size
      simp [Slot.canonical,len,on]
    · contradiction
  · cases eq
    simp [Slot.canonical]

/-- Derive the causal send-by-send coupling from the original private
    requests, public slot layout and a deterministic delivery check. -/
theorem follows (total : Total supply ss k xs)
    (route : Routed a commit randomness audit supply ss k h xs w real) :
    Schedule.Follows commit randomness (depth ss) (schedule audit ss k h)
      (fun rs => prefixView a (real rs)) := by
  induction ss generalizing k h xs w real with
  | nil =>
    rw [schedule,Schedule.Follows]
    intro rs mem
    obtain rfl := List.mem_singleton.mp mem
    exact route.1
  | cons s ss ih =>
    cases s with
    | reply width req active f =>
      obtain ⟨m,eq,next⟩ := total
      rw [Routed,eq] at route
      have len : depth (.reply width req active f :: ss) = depth ss + 1 := by
        simp [depth,Slot.challenge?]
      rw [len,schedule,Schedule.Follows]
      exact ⟨m,(legal (v := v) eq).1,fun r hr => ih next (route r hr)⟩
    | challenge slot active =>
      have len : depth (.challenge slot active :: ss) = depth ss := by simp [depth,Slot.challenge?]
      rw [len,schedule]
      rw [Routed] at route
      cases eq : audit h.log h.pending with
      | none =>
        rw [eq] at route
        rw [Schedule.Follows]
        exact route
      | some m =>
        rw [eq] at route
        exact ih (total m) route

/-- Real prefix to ideal trace, with the actual auditor supplied as the
    interface's auxiliary input. The inner provider here is fixed, hence
    the singleton inner tape. The interface seed supplies all blinding randomness. -/
theorem prefix_ideal {inputs : List Message} (total : Total supply ss 0 inputs)
    (route : Routed a commit randomness audit supply ss 0 (initial inputs) inputs [] real)
    {single : (Message → Bool) → Prop} {early : (PrefixView → Bool) → Prop} {δ : Nat}
    (hides : Schedule.Hiding commit randomness δ single early (depth ss)
      (schedule audit ss 0 (initial inputs))) :
    Verity.Security.Close early (Schedule.loss randomness δ (depth ss))
      ((Schedule.tapes randomness (depth ss)).map fun rs => prefixView a (real rs))
      (ideal (fun (_ _ : Unit) => shape ss []) [()] (publicInterface commit inputs)
        (Schedule.tapes randomness (depth ss)) audit ()) := by
  have eq := (render_shape ss [] (fun _ => (none : Option Message)) audit 0 (initial inputs)).2
  simp only [sendBatch] at eq
  simp only [ideal,traces,List.map_singleton,publicInterface,eq,← List.map_eq_flatMap]
  exact Schedule.hidden (follows total route) hides

private abbrev restoreSlots (commit : Commit) (ss : Layout I p v) :=
  restore (fun slot : Slot I p v => slot.challenge?.isSome) (fun _ => true) commit ss

private theorem recover (route : Routed a commit randomness audit supply ss k h xs w real)
    {rs : Schedule.Tape} (mem : rs ∈ Schedule.tapes randomness (depth ss))
    {s : List Message} (pub : (prefixView a (real rs)).2 = some s) (i : Nat) :
    ∃ rest openings, s = h.statement ++ rest ∧
      witness a (real rs) = some (w ++ openings) ∧
      (sized ss rest = true → ∃ ms, restoreSlots commit ss i k rest openings = some ms ∧
        Generated supply ss k xs ms) := by
  induction ss generalizing k h xs w real rs i with
  | nil =>
    obtain rfl := List.mem_singleton.mp mem
    rw [route.1] at pub
    cases pub
    exact ⟨[],[],by simp,by simpa using route.2,fun _ => ⟨[],rfl,rfl⟩⟩
  | cons slot ss ih =>
    cases slot with
    | reply width req active f =>
      have len : depth (.reply width req active f :: ss) = depth ss + 1 := by
        simp [depth,Slot.challenge?]
      rw [len] at mem
      rw [Routed] at route
      split at route
      · rw [route rs mem] at pub
        contradiction
      rename_i m eq
      rw [Schedule.tapes] at mem
      obtain ⟨r,hr,tail⟩ := List.mem_flatMap.mp mem
      obtain ⟨rs,hr',rfl⟩ := List.mem_map.mp tail
      obtain ⟨ds,ws,dsEq,wsEq,inv⟩ := ih (route r hr) hr' pub (i+1)
      refine ⟨commit k m r :: ds,m :: r :: ws,?_,?_,?_⟩
      · simpa [Channel.send] using dsEq
      · simpa using wsEq
      · intro ok
        obtain ⟨ms,opened,good⟩ := inv ok
        refine ⟨m :: ms,?_,eq,good⟩
        simp [restoreSlots,restore,Slot.challenge?] at opened ⊢
        exact opened
    | challenge slot active =>
      have len : depth (.challenge slot active :: ss) = depth ss := by simp [depth,Slot.challenge?]
      rw [len] at mem
      rw [Routed] at route
      split at route
      · rw [route rs mem] at pub
        contradiction
      · rename_i m _
        obtain ⟨ds,ws,dsEq,wsEq,inv⟩ := ih route mem pub (i+1)
        refine ⟨m :: ds,ws,by simpa [Channel.answer] using dsEq,wsEq,?_⟩
        intro ok
        rw [sized,Bool.and_eq_true,beq_iff_eq] at ok
        obtain ⟨ms,opened,good⟩ := inv ok.2
        refine ⟨m :: ms,?_,ok.1,good⟩
        simp [restoreSlots,restore,Slot.challenge?] at opened ⊢
        exact opened

theorem canonical {ms : List Message} (good : Generated supply ss k xs ms) :
    Normalized.canonicalSlots xs.length ss (xs ++ ms) = true := by
  induction ss generalizing k xs ms with
  | nil =>
    obtain rfl := good
    simp [Normalized.canonicalSlots]
  | cons slot ss ih =>
    cases ms with
    | nil => cases slot <;> contradiction
    | cons m ms =>
      have step : slot.canonical xs m = true ∧
          ∃ j, Generated supply ss j (xs ++ [m]) ms := by
        cases slot with
        | reply =>
          rw [Generated] at good
          exact ⟨(legal good.1).2,_,good.2⟩
        | challenge =>
          rw [Generated] at good
          exact ⟨by simp [Slot.canonical,good.1],_,good.2⟩
      obtain ⟨j,tail⟩ := step.2
      have next := ih tail
      simp [Normalized.canonicalSlots] at next
      simp [Normalized.canonicalSlots,List.zipIdx_cons,step.1]
      exact ⟨by omega,next.2⟩

/-- Public inputs come from the fixed experiment. On a complete statement
    with correctly sized challenges, recover an honest canonical transcript
    and its exact private opening from the delivered wires. -/
theorem opens {b : Normalized I p v n} {inputs : List Message} (len : inputs.length = n)
    (route : Routed a commit randomness audit supply b.slots 0 (initial inputs) inputs [] real)
    {rs : Schedule.Tape} (mem : rs ∈ Schedule.tapes randomness (depth b.slots))
    {s : List Message} (pub : (prefixView a (real rs)).2 = some s)
    (ok : sized b.slots (s.drop n) = true) :
    ∃ w ms, witness a (real rs) = some w ∧
      b.openTranscript commit s w = some (inputs ++ ms) ∧
      b.canonical (inputs ++ ms) = true ∧ Generated supply b.slots 0 inputs ms := by
  obtain ⟨ds,ws,rfl,priv,inv⟩ := recover route mem pub n
  simp [initial,←len] at ok
  obtain ⟨ms,openEq,good⟩ := inv ok
  refine ⟨ws,ms,priv,?_,?_,good⟩
  · unfold restoreSlots at openEq
    simp only [← len] at openEq
    simp [Normalized.openTranscript,initial,←len,guard,openEq]
  · unfold Normalized.canonical
    simpa only [len] using canonical good


open Verity.Security

/-- Concealment alone hides the actual prefix. This needs neither source
    acceptance nor an outer proof. -/
theorem private_conceal {b : Normalized I p v n} {key : Nat → I p Message}
    {blind : Nat → Message → Provider I Id}
    {single : (Message → Bool) → Prop} {early : (PrefixView → Bool) → Prop} {δ : Nat}
    (built : b.conceal key commit = .ok a) (audit : Auditor) (inputs : Fin n → Message)
    (put : ∀ j r, blind j r (key j) = some r)
    (total : Total supply b.slots 0 (List.ofFn inputs))
    (hide : Schedule.Hiding commit randomness δ single early (depth b.slots)
      (schedule audit b.slots 0 (initial (List.ofFn inputs)))) :
    let rs := Schedule.tapes randomness (depth b.slots)
    Close early (Schedule.loss randomness δ (depth b.slots))
      (rs.map fun r => prefixView a
        (run v a.body audit (prefixSupply supply blind r) (start inputs)))
      (rs.map (Schedule.sample commit (schedule audit b.slots 0 (initial (List.ofFn inputs))))) :=
  Schedule.hidden (follows total (routed built audit inputs (feeds put supply _))) hide

/-- On a complete, well-formed history, honest source acceptance gives
    a true outer statement. This needs no hiding or totality. -/
theorem ready_conceal {source : Protocol I (Fin n) Unit (.publicCoin p v)} {key : Nat → I p Message}
    (built : (Normalize.schedule source).conceal key commit = .ok a) (inputs : Fin n → Message)
    (route : Routed a commit randomness audit supply (Normalize.schedule source).slots 0
      (initial (List.ofFn inputs)) (List.ofFn inputs) [] real)
    (perfect : ∀ ms, Generated supply (Normalize.schedule source).slots 0 (List.ofFn inputs) ms →
      (Normalize.replay source inputs).run ((Normalize.schedule source).project (List.ofFn inputs ++ ms)) =
        some ((fun _ => [true]),[]))
    {rs : Schedule.Tape} (mem : rs ∈ Schedule.tapes randomness (depth (Normalize.schedule source).slots))
    {s : List Message} (pub : (prefixView a (real rs)).2 = some s)
    (ok : sized (Normalize.schedule source).slots (s.drop n) = true) :
    ready a (real rs) := by
  obtain ⟨w,ms,priv,opened,canon,legal⟩ :=
    opens (b := Normalize.schedule source) (List.length_ofFn (f := inputs)) route mem pub ok
  refine ready_of_replay built pub priv opened canon ?_
  have eq : (fun i : Fin n => (List.ofFn inputs ++ ms)[i.val]?.getD []) = inputs := by
    funext i
    simp [List.getElem?_append_left,i.isLt]
  rw [eq]
  exact perfect ms legal

/-- Specialization to the slot compiler. The only source obligations are
    total replies (including on malformed histories) and perfect
    replay on Generated transcripts. The latter quantifies over arbitrary
    well-sized challenge strings, including unused ones. -/
theorem private_normalize {A T : Type} {source : Protocol I (Fin n) Unit (.publicCoin p v)}
    {key : Nat → I p Message} {outer : Protocol.Outer I} {g : Protocol I (Fin n) Unit}
    (concealed : (Normalize.schedule source).conceal key commit = .ok a)
    (built : a.recurse outer = .ok g)
    (auditor : A → Auditor) (supported : X → Prop) (inputs : Fin n → Message)
    (randomness : List Message) (ts : List T) (provider : X → Supply I)
    (blind : Nat → Message → Provider I Id) (put : ∀ j r, blind j r (key j) = some r)
    (late : X → Schedule.Tape → T → Supply I)
    (reject : A → View → List Message → View)
    (zkSim : A → View → List Message → T → View)
    (single : (Message → Bool) → Prop) (early : (PrefixView → Bool) → Prop)
    (tests : (View → Bool) → Prop) (efficient : List View → Prop) (δ ε : Nat) :
    let slots := (Normalize.schedule source).slots
    let first := fun x => prefixSupply (provider x) blind
    let joint := fun x r t => combined slots (first x r) (late x r t)
    let args := List.ofFn inputs
    let rs := Schedule.tapes randomness (depth slots)
    let tree := fun i => schedule (auditor i) slots 0 (initial args)
    let valid := fun s : List Message => sized slots (s.drop n)
    let before := fun i x r => run v a.body (auditor i) (first x r) (start inputs)
    let after := fun i x r t => (run v (outer a.publicSize a.privateSize a.check)
      (auditor i) (joint x r t) (before i x r)).2.2
    let blockedTurns := verifierTurns v (outer a.publicSize a.privateSize a.check).actions
    let sim := resume valid blockedTurns reject zkSim
    (∀ i, Schedule.Hiding commit randomness δ single early (depth slots) (tree i)) →
    (∀ x, supported x → ∀ ms, Generated (provider x) slots 0 args ms →
      (Normalize.replay source inputs).run ((Normalize.schedule source).project (args ++ ms)) =
        some ((fun _ => [true]),[])) →
    (∀ x, supported x → Total (provider x) slots 0 args) →
    (∀ i, efficient ((rs.map (Schedule.sample commit (tree i))).flatMap fun h => ts.map (sim i h))) →
    (∀ i test, tests test → ∀ t ∈ ts, early (fun h => test (sim i h t))) →
    (∀ i x, supported x → ∀ r ∈ rs, ∀ s, (prefixView a (before i x r)).2 = some s →
      valid s = true → ready a (before i x r) →
      Close tests ε (ts.map (after i x r)) (ts.map (zkSim i (before i x r).2.2 s))) →
    (∀ i x, supported x → ∀ r ∈ rs, ∀ s, (prefixView a (before i x r)).2 = some s →
      valid s = false → ∀ t ∈ ts, after i x r t = reject i (before i x r).2.2 s) →
    Private (Dist := List) (fun i x => views v g (auditor i) inputs rs ts (joint x))
      supported efficient (Close tests (rs.length * ε + ts.length * Schedule.loss randomness δ (depth slots))) := by
  intro slots first joint args rs tree valid before after blockedTurns sim hide perfect total small closed zk bad
  have continuation : ∀ i x, supported x → ∀ r ∈ rs,
      Close tests ε (ts.map (after i x r)) (ts.map (sim i (prefixView a (before i x r)))) := by
    intro i x hx r hr
    refine resume_close (h := prefixView a (before i x r)) ?_ (bad i x hx r hr)
      (fun missing t _ => outer_skips built (auditor i) (joint x r t) (before i x r) missing)
    intro s pub ok
    exact zk i x hx r hr s pub ok (ready_conceal concealed inputs
      (routed concealed (auditor i) inputs (feeds put (provider x) _)) (perfect x hx) hr pub ok)
  exact private_recurse built auditor supported inputs rs ts first joint tests early efficient
    (Schedule.loss randomness δ (depth slots)) ε (fun i => rs.map (Schedule.sample commit (tree i)))
    sim small closed
    (fun i x _ r _ t _ => stable concealed (auditor i) inputs (fun _ hj => combined_first hj))
    (fun i x hx => private_conceal concealed (auditor i) inputs put (total x hx) (hide i))
    (fun i x hx r hr _ => continuation i x hx r hr)
    (fun i x hx r hr _ => continuation i x hx r hr)

end Rounds.Recursion.Slots
