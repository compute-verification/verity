module

public import security.Proofs.Protocols.Slots
public import security.Proofs.Protocols.Scripts

/-! Exact leakage of the concealed compiler, including partial honest
    replies. Fix the answers first. The first undelivered batch determines
    every skip, but the failing slot inside that batch stays private. -/

@[expose] public section
set_option backward.privateInPublic true
set_option backward.privateInPublic.warn false
set_option autoImplicit false
namespace Rounds.Recursion.Slots
open Normalized (Slot)
open Schedule Verity.Security Verity.Security.Leakage
variable {I : Inputs} {p v : Party} {n k : Nat} {X R : Type}
    {ss : Layout I p v} {a : Protocol.Concealed I p v n} {commit : Commit}
    {randomness : List Message} {cs : Nat → Option Message} {supply : Supply I}
    {h : Channel} {xs ws : List Message} {real : Tape → Prefix a}

private theorem le_skips {j d : Nat} (eq : stopAt supply cs ss j k xs = some d) :
    d ≤ skips ss := by
  induction ss generalizing j k xs with
  | nil => contradiction
  | cons slot ss ih =>
    cases slot <;> rw [stopAt] at eq <;> split at eq
    all_goals
      first | cases eq; simp [skips,Slot.challenge?]
            | have lt := ih eq; simp [skips,Slot.challenge?] at *; omega

/-- The auditor can read the stopping point from the channel and the
    presence of the public statement. Hiding is irrelevant to this direction. -/
theorem read_stop (route : Routed a commit randomness (script cs) supply ss k h xs ws real)
    (clean : h.log.countP isSkip = 0) {rs : Tape} (mem : rs ∈ tapes randomness (depth ss)) :
    stoppingPoint (prefixView a (real rs)) = stopAt supply cs ss h.log.length k xs := by
  induction ss generalizing k xs h ws real rs with
  | nil =>
    obtain rfl := List.mem_singleton.mp mem
    rw [route.1]
    rfl
  | cons slot ss ih =>
    cases slot with
    | reply width req active f =>
      rw [show depth (.reply width req active f :: ss) = depth ss+1 by
        simp [depth,Slot.challenge?]] at mem
      rw [stopAt]
      rw [Routed] at route
      split at route
      · rename_i eq
        rw [route rs mem]
        simp [stoppingPoint,List.countP_replicate,isSkip] at clean ⊢
        exact clean
      · rename_i m eq
        rw [tapes] at mem
        obtain ⟨r,hr,tail⟩ := List.mem_flatMap.mp mem
        obtain ⟨rs,hr',rfl⟩ := List.mem_map.mp tail
        exact ih (route r hr) clean hr'
    | challenge slot active =>
      rw [show depth (.challenge slot active :: ss) = depth ss by simp [depth,Slot.challenge?]] at mem
      rw [stopAt]
      rw [Routed] at route
      simp only [script] at route
      split at route
      · rename_i eq
        rw [route rs mem]
        simp [stoppingPoint,Channel.refuse,List.countP_replicate,isSkip] at clean ⊢
        exact clean
      · rename_i m eq
        exact ih route (by simpa [Channel.answer,isSkip] using clean) mem

-- Simulate every commitment in a batch, even when the real prover ran
-- out of inputs. No part of a failed batch ever reaches the verifier.
private def renderStop (commit : Commit) (dummy : Nat → Nat → Message) (cs : Nat → Option Message) (stop : Option Nat) :
    Layout I p v → Nat → Channel → Tape → PrefixView
  | [], _, h, _ => (h.log,if stop.isSome then none else some h.statement)
  | .reply width .. :: ss, k, h, rs =>
    renderStop commit dummy cs stop ss (k+1)
      (h.send (commit k (dummy k width) (rs.headD []))) rs.tail
  | .challenge .. :: ss, k, h, rs =>
    if stop = some (skips ss+1) then (List.replicate (skips ss+1) .skip ++ h.log,none)
    else match cs h.log.length with
      | none => h.refuse (skips ss)
      | some m => renderStop commit dummy cs stop ss k (h.answer m) rs

variable {dummy : Nat → Nat → Message}

private theorem lost (ss : Layout I p v) (k : Nat) (h : Channel) (rs : Tape) :
    renderStop commit dummy cs (some (skips ss)) ss k h rs =
      (List.replicate (skips ss) .skip ++ h.log,none) := by
  induction ss generalizing k h rs with
  | nil => rfl
  | cons slot ss ih =>
    cases slot with
    | reply w req active f =>
      rw [show skips (.reply w req active f :: ss) = skips ss by simp [skips,Slot.challenge?],
        renderStop,ih]
      rfl
    | challenge slot active =>
      rw [show skips (.challenge slot active :: ss) = skips ss+1 by simp [skips,Slot.challenge?],
        renderStop]; simp

private theorem per_draw {A B : Type} (l : List A) (f g : A → List B)
    (h : ∀ a ∈ l, (f a).Perm (g a)) : (l.flatMap f).Perm (l.flatMap g) := by
  induction l with
  | nil => exact .nil
  | cons a l ih =>
    rw [List.forall_mem_cons] at h
    exact h.1.append (ih h.2)

/-- The simulator uses only the stopping point. It receives neither the reply
    functions nor the identity of the slot that failed in the first undelivered batch. -/
private theorem simulate_stop (route : Routed a commit randomness (script cs) supply ss k h xs ws real)
    (cover : Covered (fun j w m =>
      (randomness.map (commit j m)).Perm (randomness.map (commit j (dummy j w))))
      supply cs ss h.log.length k xs) :
    ((tapes randomness (depth ss)).map (fun r => prefixView a (real r))).Perm
      ((tapes randomness (depth ss)).map
        (renderStop commit dummy cs (stopAt supply cs ss h.log.length k xs) ss k h)) := by
  induction ss generalizing k h xs ws real with
  | nil =>
    simp only [depth,List.countP_nil,tapes,List.map_singleton,route.1]
    exact .refl _
  | cons slot ss ih =>
    cases slot with
    | reply w req active f =>
      rw [show depth (.reply w req active f :: ss) = depth ss+1 by simp [depth,Slot.challenge?]]
      rw [stopAt]
      rw [Routed] at route
      split at route
      · apply List.Perm.of_eq
        apply List.map_congr_left
        intro r hr
        rw [route r hr,renderStop,lost]
        rfl
      · rename_i m eq
        obtain ⟨mask,tailCovered⟩ := cover m eq
        by_cases discarded : stopAt supply cs ss h.log.length (k+1) (xs ++ [m]) = some (skips ss)
        · rw [tapes,List.map_flatMap,List.map_flatMap]
          simp only [List.map_map,Function.comp_def]
          apply per_draw
          intro r hr
          have same := ih (route r hr) tailCovered
          simp only [Channel.send,discarded] at same ⊢
          refine same.trans (List.Perm.of_eq ?_)
          apply List.map_congr_left
          intro t _
          rw [lost,renderStop,lost]
          rfl
        let tail := fun c => (tapes randomness (depth ss)).map
          (renderStop commit dummy cs (stopAt supply cs ss h.log.length (k+1) (xs ++ [m]))
            ss (k+1) (h.send c))
        have head := (mask discarded).flatMap_right tail
        rw [List.flatMap_map,List.flatMap_map] at head
        rw [tapes,List.map_flatMap,List.map_flatMap]
        simp only [List.map_map,Function.comp_def]
        refine List.Perm.trans ?_ head
        apply per_draw
        intro r hr
        exact ih (route r hr) tailCovered
    | challenge slot active =>
      rw [show depth (.challenge slot active :: ss) = depth ss by simp [depth,Slot.challenge?]]
      have ne : stopAt supply cs (.challenge slot active :: ss) h.log.length k xs ≠
          some (skips ss+1) := by
        rw [stopAt]
        split
        · simp
        · intro eq
          have := le_skips eq
          omega
      simp only [renderStop,ne,↓reduceIte]
      rw [stopAt]
      rw [Routed] at route
      unfold script at route
      split at route
      · rename_i eq
        simp only [eq]
        exact List.Perm.of_eq (List.map_congr_left route)
      · rename_i m eq
        simp only [eq]
        exact ih route (cover m eq)

private theorem available (randomness : List Message) (ok : randomness ≠ []) (d : Nat) :
    tapes randomness d ≠ [] := by
  obtain ⟨r,hr⟩ := List.exists_mem_of_ne_nil randomness ok
  induction d with
  | zero => simp [tapes]
  | succ d ih =>
    obtain ⟨rs,mem⟩ := List.exists_mem_of_ne_nil _ ih
    exact List.ne_nil_of_mem (show r :: rs ∈ tapes randomness (d+1) from
      List.mem_flatMap.mpr ⟨r,hr,List.mem_map.mpr ⟨rs,mem,rfl⟩⟩)

/-- The tape R includes any private randomness of the inner strategy.
    Independent of that tape, draw one mask per reply (including padding).
    The test on the right uses only the source layout and honest provider. -/
theorem stopping_on_iff {b : Normalized I p v n} {key : Nat → I p Message}
    (built : b.conceal key commit = .ok a) (inputs : Fin n → Message)
    (rs : List R) (randomness : List Message) (ok : randomness ≠ []) (supported : X → Prop)
    (provider : X → R → Supply I) (first : X → R → Tape → Supply I)
    (feed : ∀ x, supported x → ∀ r ∈ rs, Feeds (provider x r) key 0 (depth b.slots) (first x r))
    (cs : Nat → Option Message) (dummy : Nat → Nat → Message)
    (cover : ∀ x, supported x → ∀ r ∈ rs,
      Covered (fun j w m =>
        (randomness.map (commit j m)).Perm (randomness.map (commit j (dummy j w))))
        (provider x r) cs b.slots 0 0 (List.ofFn inputs)) :
    let draws := rs.flatMap fun r => (tapes randomness (depth b.slots)).map fun t => (r,t)
    Invariant supported (fun x => draws.map fun rt =>
      prefixView a (run v a.body (script cs) (first x rt.1 rt.2) (start inputs))) ↔
    Invariant supported (fun x => rs.map fun r =>
      stopAt (provider x r) cs b.slots 0 0 (List.ofFn inputs)) := by
  intro draws
  let args := List.ofFn inputs
  let masks := tapes randomness (depth b.slots)
  let pre := fun x r t => prefixView a (run v a.body (script cs) (first x r t) (start inputs))
  let fake := fun stop => masks.map (renderStop commit dummy cs stop b.slots 0 (initial args))
  have wire := fun x hx r hr => routed (randomness := randomness) built (script cs) inputs (feed x hx r hr)
  simp only [draws,List.map_flatMap,List.map_map,Function.comp_def]
  exact continuation_iff supported rs masks (available randomness ok _)
    (fun x r => stopAt (provider x r) cs b.slots 0 0 args) pre fake stoppingPoint
    (fun x hx r hr => simulate_stop (wire x hx r hr) (cover x hx r hr))
    (fun x hx r hr _ mem => read_stop (wire x hx r hr) rfl mem)

private theorem cover_all {j : Nat}
    (hide : ∀ w ∈ widths ss, ∀ i, ∀ m : Message, m.length = w →
      (randomness.map (commit i m)).Perm (randomness.map (commit i (List.replicate w false)))) :
    Covered (fun i w m =>
      (randomness.map (commit i m)).Perm (randomness.map (commit i (List.replicate w false))))
      supply cs ss j k xs := by
  induction ss generalizing k j xs with
  | nil => trivial
  | cons slot ss ih =>
    cases slot with
    | challenge => exact fun _ _ => ih hide
    | reply w req active f =>
      change ∀ w' ∈ w :: widths ss, _ at hide
      rw [List.forall_mem_cons] at hide
      exact fun m eq => ⟨fun _ => hide.1 _ m (legal (v := v) eq).1,ih hide.2⟩

/-- The tape R includes any private randomness of the inner strategy.
    Independent of that tape, draw one mask per reply (including padding).
    The test on the right uses only the source layout and honest provider. -/
theorem stopping_iff {b : Normalized I p v n} {key : Nat → I p Message}
    (built : b.conceal key commit = .ok a) (inputs : Fin n → Message)
    (rs : List R) (randomness : List Message) (ok : randomness ≠ []) (supported : X → Prop)
    (provider : X → R → Supply I) (first : X → R → Tape → Supply I)
    (feed : ∀ x, supported x → ∀ r ∈ rs, Feeds (provider x r) key 0 (depth b.slots) (first x r))
    (hide : ∀ w ∈ widths b.slots, ∀ j, ∀ m : Message, m.length = w →
      (randomness.map (commit j m)).Perm (randomness.map (commit j (List.replicate w false))))
    (cs : Nat → Option Message) :
    let draws := rs.flatMap fun r => (tapes randomness (depth b.slots)).map fun t => (r,t)
    Invariant supported (fun x => draws.map fun rt =>
      prefixView a (run v a.body (script cs) (first x rt.1 rt.2) (start inputs))) ↔
    Invariant supported (fun x => rs.map fun r =>
      stopAt (provider x r) cs b.slots 0 0 (List.ofFn inputs)) := by
  exact stopping_on_iff built inputs rs randomness ok supported provider first feed cs
    (fun _ w => List.replicate w false) (fun _ _ _ _ => cover_all hide)

/-- Total responses make stopping entirely public, even on bad strings. -/
theorem total_stop {other : Supply I} {ys : List Message}
    (left : Total supply ss k xs) (right : Total other ss k ys)
    (cs : Nat → Option Message) (j : Nat) :
    stopAt supply cs ss j k xs = stopAt other cs ss j k ys := by
  induction ss generalizing j k xs ys with
  | nil => rfl
  | cons slot ss ih =>
    cases slot with
    | reply =>
      obtain ⟨_,l,lt⟩ := left
      obtain ⟨_,r,rt⟩ := right
      rw [stopAt,stopAt,l,r]
      exact ih lt rt j
    | challenge =>
      rw [stopAt,stopAt]
      split
      · rfl
      · rename_i m _
        exact ih (left m) (right m) (j+1)

/-- Exact characterization for normalize → conceal → recurse. The outer
    continuation can use the whole public prefix. Only the stopping
    point needs to be readable from the final log, even on failures. The only secret-dependent
    test remaining is on the inner protocol, before any commitments. -/
theorem private_stopping_on_iff {T : Type} {source : Protocol (Port I p v) (Fin n) Unit}
    {key : Nat → I p Message} {outer : Protocol.Outer I} {g : Protocol (Local I) (Fin n) Unit}
    (concealed : (Normalize.schedule source).conceal key commit = .ok a) (built : a.recurse outer = .ok g)
    (inputs : Fin n → Message) (rs : List R) (randomness : List Message) (ts : List T)
    (masks : randomness ≠ []) (outerRandomness : ts ≠ []) (supported : X → Prop)
    (provider : X → R → Supply I)
    (blind : Nat → Message → Provider I Id) (put : ∀ j r, blind j r (key j) = some r)
    (late : X → R × Tape → T → Supply I)
    (efficient : List View → Prop) (reference : X) (ok : supported reference)
    (resume : (Nat → Option Message) → PrefixView → List View)
    (dummy : (Nat → Option Message) → Nat → Nat → Message)
    (read : (Nat → Option Message) → View → Option Nat) :
    let ss := (Normalize.schedule source).slots
    let first := fun x r => prefixSupply (provider x r) blind
    let joint := fun x (rt : R × Tape) t => combined ss (first x rt.1 rt.2) (late x rt t)
    let draws := rs.flatMap fun r => (tapes randomness (depth ss)).map fun t => (r,t)
    let real := fun audit x => views v g audit inputs draws ts (joint x)
    let pre := fun cs x (rt : R × Tape) => run v a.body (script cs) (first x rt.1 rt.2) (start inputs)
    let post := fun cs x rt t => (run v (outer a.publicSize a.privateSize a.check)
      (script cs) (joint x rt t) (pre cs x rt)).2.2
    (∀ cs x, supported x → ∀ r ∈ rs,
      Covered (fun j w m =>
        (randomness.map (commit j m)).Perm (randomness.map (commit j (dummy cs j w))))
        (provider x r) cs ss 0 0 (List.ofFn inputs)) →
    (∀ cs x, supported x → ∀ rt ∈ draws,
      (ts.map (post cs x rt)).Perm (resume cs (prefixView a (pre cs x rt)))) →
    (∀ cs x, supported x → ∀ rt ∈ draws, ∀ t ∈ ts,
      read cs (post cs x rt t) = stoppingPoint (prefixView a (pre cs x rt))) →
    (Private (Dist := List) real supported efficient (Close (fun _ => True) 0) ↔
      (∀ cs, Invariant supported (fun x => rs.map fun r =>
        stopAt (provider x r) cs ss 0 0 (List.ofFn inputs))) ∧ Sampleable real efficient reference) := by
  intro ss first joint draws real pre post hide finish visible
  have feed := fun x (_ : supported x) r (_ : r ∈ rs) => feeds put (provider x r) (depth ss)
  have stops := fun cs => stopping_on_iff concealed inputs rs randomness masks supported
    provider first feed cs (dummy cs) (hide cs)
  refine (private_prefix_iff built inputs draws ts outerRandomness
    (fun x rt => first x rt.1 rt.2) joint supported efficient reference ok (prefixView a)
    resume stoppingPoint read (fun cs x _ rt _ t _ =>
      stable concealed (script cs) inputs (fun j hj => combined_first hj))
      finish visible ?_).trans (and_congr (forall_congr' stops) Iff.rfl)
  intro cs inv
  apply (stops cs).mpr
  simp only [draws,List.map_flatMap,List.map_map,Function.comp_def] at inv
  refine reflect_invariant supported rs (tapes randomness (depth ss))
    (available randomness masks _) _
    (fun x r t => stoppingPoint (prefixView a (pre cs x (r,t)))) id ?_ inv
  intro x hx r hr t ht
  exact read_stop (routed concealed (script cs) inputs (feed x hx r hr)) rfl ht

/-- Exact characterization for normalize → conceal → recurse. The outer
    continuation can use the whole public prefix. Only the stopping
    point needs to be readable from the final log, even on failures. The only secret-dependent
    test remaining is on the inner protocol, before any commitments. -/
theorem private_stopping_iff {T : Type} {source : Protocol (Port I p v) (Fin n) Unit}
    {key : Nat → I p Message} {outer : Protocol.Outer I} {g : Protocol (Local I) (Fin n) Unit}
    (concealed : (Normalize.schedule source).conceal key commit = .ok a) (built : a.recurse outer = .ok g)
    (inputs : Fin n → Message) (rs : List R) (randomness : List Message) (ts : List T)
    (masks : randomness ≠ []) (outerRandomness : ts ≠ []) (supported : X → Prop)
    (provider : X → R → Supply I)
    (blind : Nat → Message → Provider I Id) (put : ∀ j r, blind j r (key j) = some r)
    (late : X → R × Tape → T → Supply I)
    (efficient : List View → Prop) (reference : X) (ok : supported reference)
    (resume : (Nat → Option Message) → PrefixView → List View)
    (read : (Nat → Option Message) → View → Option Nat) :
    let ss := (Normalize.schedule source).slots
    let first := fun x r => prefixSupply (provider x r) blind
    let joint := fun x (rt : R × Tape) t => combined ss (first x rt.1 rt.2) (late x rt t)
    let draws := rs.flatMap fun r => (tapes randomness (depth ss)).map fun t => (r,t)
    let real := fun audit x => views v g audit inputs draws ts (joint x)
    let pre := fun cs x (rt : R × Tape) => run v a.body (script cs) (first x rt.1 rt.2) (start inputs)
    let post := fun cs x rt t => (run v (outer a.publicSize a.privateSize a.check)
      (script cs) (joint x rt t) (pre cs x rt)).2.2
    (∀ w ∈ widths ss, ∀ j, ∀ m : Message, m.length = w →
      (randomness.map (commit j m)).Perm (randomness.map (commit j (List.replicate w false)))) →
    (∀ cs x, supported x → ∀ rt ∈ draws,
      (ts.map (post cs x rt)).Perm (resume cs (prefixView a (pre cs x rt)))) →
    (∀ cs x, supported x → ∀ rt ∈ draws, ∀ t ∈ ts,
      read cs (post cs x rt t) = stoppingPoint (prefixView a (pre cs x rt))) →
    (Private (Dist := List) real supported efficient (Close (fun _ => True) 0) ↔
      (∀ cs, Invariant supported (fun x => rs.map fun r =>
        stopAt (provider x r) cs ss 0 0 (List.ofFn inputs))) ∧ Sampleable real efficient reference) := by
  intro ss first joint draws real pre post hide finish visible
  exact private_stopping_on_iff concealed built inputs rs randomness ts masks outerRandomness
    supported provider blind put late efficient reference ok resume
    (fun _ _ w => List.replicate w false) read
    (fun _ _ _ _ _ => cover_all hide) finish visible

end Rounds.Recursion.Slots
