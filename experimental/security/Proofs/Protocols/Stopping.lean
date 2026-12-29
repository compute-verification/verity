import security.Proofs.Protocols.Slots
import security.Proofs.Protocols.Scripts

/-! Exact leakage of the concealed compiler, including partial honest
    replies. Fix the answers first. The first undelivered batch determines
    every skip, but the failing slot inside that batch stays private. -/
set_option autoImplicit false
namespace Rounds.Recursion.Slots
open Normalized Schedule Verity.Security Verity.Security.Leakage
variable {I : Inputs} {p v : Party} {n k : Nat} {X R : Type}
    {ss : Layout I p v} {a : Graph.Concealed I p v n} {commit : Commit}
    {coins : List Message} {cs : Nat → Option Message} {supply : Supply I}
    {h : Channel} {xs ws : List Message} {real : Tape → Prefix a}

private theorem le_skips {j d : Nat} (eq : stopAt supply cs ss j k xs = some d) :
    d ≤ skips ss := by
  induction ss generalizing j k xs with
  | nil => contradiction
  | cons slot ss ih =>
    cases slot <;> rw [stopAt] at eq <;> split at eq
    all_goals
      first | cases eq; simp [skips,Slot.coins]
            | have lt := ih eq; simp [skips,Slot.coins] at *; omega

/-- The auditor can read the stopping point from the channel and the
    presence of the public statement. Hiding is irrelevant to this direction. -/
theorem read_stop (route : Routed a commit coins (script cs) supply ss k h xs ws real)
    (clean : h.log.countP isSkip = 0) {rs : Tape} (mem : rs ∈ tapes coins (depth ss)) :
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
        simp [depth,Slot.coins]] at mem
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
      rw [show depth (.challenge slot active :: ss) = depth ss by simp [depth,Slot.coins]] at mem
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
private def renderStop (commit : Commit) (cs : Nat → Option Message) (stop : Option Nat) :
    Layout I p v → Nat → Channel → Tape → PrefixView
  | [], _, h, _ => (h.log,if stop.isSome then none else some h.statement)
  | .reply width .. :: ss, k, h, rs =>
    renderStop commit cs stop ss (k+1)
      (h.send (commit k (List.replicate width false) (rs.headD []))) rs.tail
  | .challenge .. :: ss, k, h, rs =>
    if stop = some (skips ss+1) then (List.replicate (skips ss+1) .skip ++ h.log,none)
    else match cs h.log.length with
      | none => h.refuse (skips ss)
      | some m => renderStop commit cs stop ss k (h.answer m) rs

private theorem lost (ss : Layout I p v) (k : Nat) (h : Channel) (rs : Tape) :
    renderStop commit cs (some (skips ss)) ss k h rs =
      (List.replicate (skips ss) .skip ++ h.log,none) := by
  induction ss generalizing k h rs with
  | nil => rfl
  | cons slot ss ih =>
    cases slot with
    | reply w req active f =>
      rw [show skips (.reply w req active f :: ss) = skips ss by simp [skips,Slot.coins],
        renderStop,ih]
      rfl
    | challenge slot active =>
      rw [show skips (.challenge slot active :: ss) = skips ss+1 by simp [skips,Slot.coins],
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
private theorem simulate_stop (route : Routed a commit coins (script cs) supply ss k h xs ws real)
    (hide : ∀ w ∈ widths ss, ∀ j, ∀ m : Message, m.length = w →
      (coins.map (commit j m)).Perm (coins.map (commit j (List.replicate w false)))) :
    ((tapes coins (depth ss)).map (fun r => prefixView a (real r))).Perm
      ((tapes coins (depth ss)).map
        (renderStop commit cs (stopAt supply cs ss h.log.length k xs) ss k h)) := by
  induction ss generalizing k h xs ws real with
  | nil =>
    simp only [depth,List.countP_nil,tapes,List.map_singleton,route.1]
    exact .refl _
  | cons slot ss ih =>
    cases slot with
    | reply w req active f =>
      rw [show depth (.reply w req active f :: ss) = depth ss+1 by simp [depth,Slot.coins]]
      rw [stopAt]
      rw [Routed] at route
      split at route
      · apply List.Perm.of_eq
        apply List.map_congr_left
        intro r hr
        rw [route r hr,renderStop,lost]
        rfl
      · rename_i m eq
        change ∀ w' ∈ w :: widths ss, _ at hide
        rw [List.forall_mem_cons] at hide
        let tail := fun c => (tapes coins (depth ss)).map
          (renderStop commit cs (stopAt supply cs ss h.log.length (k+1) (xs ++ [m]))
            ss (k+1) (h.send c))
        have head := (hide.1 k m (legal (v := v) eq).1).flatMap_right tail
        rw [List.flatMap_map,List.flatMap_map] at head
        rw [tapes,List.map_flatMap,List.map_flatMap]
        simp only [List.map_map,Function.comp_def]
        refine List.Perm.trans ?_ head
        apply per_draw
        intro r hr
        exact ih (route r hr) hide.2
    | challenge slot active =>
      rw [show depth (.challenge slot active :: ss) = depth ss by simp [depth,Slot.coins]]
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
        exact ih route hide

private theorem available (coins : List Message) (ok : coins ≠ []) (d : Nat) :
    tapes coins d ≠ [] := by
  obtain ⟨r,hr⟩ := List.exists_mem_of_ne_nil coins ok
  induction d with
  | zero => simp [tapes]
  | succ d ih =>
    obtain ⟨rs,mem⟩ := List.exists_mem_of_ne_nil _ ih
    exact List.ne_nil_of_mem (show r :: rs ∈ tapes coins (d+1) from
      List.mem_flatMap.mpr ⟨r,hr,List.mem_map.mpr ⟨rs,mem,rfl⟩⟩)

/-- The tape R includes any private randomness of the inner strategy.
    Independent of that tape, draw one mask per reply (including padding).
    The test on the right uses only the source layout and honest provider. -/
theorem stopping_iff {b : Normalized I p v n} {key : Nat → I p Message}
    (built : b.conceal key commit = .ok a) (inputs : Fin n → Message)
    (rs : List R) (coins : List Message) (ok : coins ≠ []) (supported : X → Prop)
    (provider : X → R → Supply I) (first : X → R → Tape → Supply I)
    (feed : ∀ x, supported x → ∀ r ∈ rs, Feeds (provider x r) key 0 (depth b.slots) (first x r))
    (hide : ∀ w ∈ widths b.slots, ∀ j, ∀ m : Message, m.length = w →
      (coins.map (commit j m)).Perm (coins.map (commit j (List.replicate w false))))
    (cs : Nat → Option Message) :
    let draws := rs.flatMap fun r => (tapes coins (depth b.slots)).map fun t => (r,t)
    Invariant supported (fun x => draws.map fun rt =>
      prefixView a (run v a.body (script cs) (first x rt.1 rt.2) (start inputs))) ↔
    Invariant supported (fun x => rs.map fun r =>
      stopAt (provider x r) cs b.slots 0 0 (List.ofFn inputs)) := by
  intro draws
  let args := List.ofFn inputs
  let masks := tapes coins (depth b.slots)
  let pre := fun x r t => prefixView a (run v a.body (script cs) (first x r t) (start inputs))
  let fake := fun stop => masks.map (renderStop commit cs stop b.slots 0 (initial args))
  have wire := fun x hx r hr => routed (coins := coins) built (script cs) inputs (feed x hx r hr)
  simp only [draws,List.map_flatMap,List.map_map,Function.comp_def]
  exact continuation_iff supported rs masks (available coins ok _)
    (fun x r => stopAt (provider x r) cs b.slots 0 0 args) pre fake stoppingPoint
    (fun x hx r hr => simulate_stop (wire x hx r hr) hide)
    (fun x hx r hr _ mem => read_stop (wire x hx r hr) rfl mem)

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
    hypotheses say that the prefix is readable and suffices to simulate
    the rest in distribution, even on failures. The only secret-dependent
    test remaining is on the inner protocol, before any commitments. -/
theorem private_stopping_iff {T : Type} {source : Interaction I p v (Fin n) Unit}
    {key : Nat → I p Message} {outer : Graph.Outer I} {g : Graph I n}
    (concealed : (normalize source).conceal key commit = .ok a) (built : a.recurse outer = .ok g)
    (inputs : Fin n → Message) (rs : List R) (coins : List Message) (ts : List T)
    (masks : coins ≠ []) (outerCoins : ts ≠ []) (supported : X → Prop)
    (provider : X → R → Supply I) (first : X → R → Tape → Supply I)
    (joint : X → R × Tape → T → Supply I)
    (efficient : List View → Prop) (reference : X) (ok : supported reference)
    (resume : (Nat → Option Message) → PrefixView → List View)
    (read : (Nat → Option Message) → View → PrefixView) :
    let ss := (normalize source).slots
    let draws := rs.flatMap fun r => (tapes coins (depth ss)).map fun t => (r,t)
    let real := fun audit x => views v g audit inputs draws ts (joint x)
    let pre := fun cs x (rt : R × Tape) => run v a.body (script cs) (first x rt.1 rt.2) (start inputs)
    let post := fun cs x rt t => (run v (outer a.publicSize a.privateSize a.check)
      (script cs) (joint x rt t) (pre cs x rt)).2.2
    (∀ x, supported x → ∀ r ∈ rs, Feeds (provider x r) key 0 (depth ss) (first x r)) →
    (∀ w ∈ widths ss, ∀ j, ∀ m : Message, m.length = w →
      (coins.map (commit j m)).Perm (coins.map (commit j (List.replicate w false)))) →
    (∀ x, supported x → ∀ rt ∈ draws, ∀ t ∈ ts, ∀ j, j < 3 * depth ss →
      @joint x rt t j = @first x rt.1 rt.2 j) →
    (∀ cs x, supported x → ∀ rt ∈ draws,
      (ts.map (post cs x rt)).Perm (resume cs (prefixView a (pre cs x rt)))) →
    (∀ cs x, supported x → ∀ rt ∈ draws, ∀ t ∈ ts,
      read cs (post cs x rt t) = prefixView a (pre cs x rt)) →
    (Private (Dist := List) real supported efficient (Close (fun _ => True) 0) ↔
      (∀ cs, Invariant supported (fun x => rs.map fun r =>
        stopAt (provider x r) cs ss 0 0 (List.ofFn inputs))) ∧ Sampleable real efficient reference) := by
  intro ss draws real pre post feed hide agree finish visible
  refine (private_prefix_iff built inputs draws ts outerCoins
    (fun x rt => first x rt.1 rt.2) joint supported efficient reference ok (prefixView a)
    resume read (fun cs x hx rt hr t ht =>
      stable concealed (script cs) inputs (agree x hx rt hr t ht)) finish visible).trans ?_
  exact and_congr (forall_congr' (stopping_iff concealed inputs rs coins masks supported
    provider first feed hide)) Iff.rfl

end Rounds.Recursion.Slots
