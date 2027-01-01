module

public import Proofs.Constructions.FlockTyped.FormatSize
public import Proofs.Constructions.FlockTyped.PhaseLaw

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Phase
open Verity Rounds

variable {R C X Y : Type}

def Exact : {R C : Type} → Phase R C → Prop
  | _, _, .send f => f.Exact
  | _, _, .draw .. => True
  | _, _, .append p q => p.Exact ∧ q.Exact
  | _, _, .each _ p | _, _, .via p .. => p.Exact
  | _, _, .list xs p => ∀ x ∈ xs, (p x).Exact

private def Sized (p : Replies X) (w : X → List Message) : Prop :=
  ∀ ms x t, p.run ms = some (x,t) →
    ms.map List.length = (w x).map List.length ++ t.map List.length

private theorem both {p : Replies X} {q : Replies Y}
    {u : X → List Message} {v : Y → List Message} (a : Sized p u) (b : Sized q v)
    (join : X → Y → R) (w : R → List Message)
    (eq : ∀ x y, w (join x y) = u x ++ v y) :
    Sized (do pure (join (← p) (← q))) w := by
  intro ms r t h
  simp only [StateT.run_bind,StateT.run_pure,Option.bind_eq_bind] at h
  obtain ⟨⟨x,l⟩,hx,h⟩ := Option.bind_eq_some_iff.mp h
  obtain ⟨⟨y,m⟩,hy,h⟩ := Option.bind_eq_some_iff.mp h
  cases h
  rw [eq,List.map_append,List.append_assoc,a _ _ _ hx,b _ _ _ hy]

private theorem sized (p : Phase R C) (e : p.Exact) : Sized p.reply p.messages := by
  induction p with
  | send f =>
    intro ms x t h
    cases ms with
    | nil => contradiction
    | cons m ms =>
      change (f.codec.decode m).map (·,ms) = some _ at h
      obtain ⟨y,hy,h⟩ := Option.map_eq_some_iff.mp h
      cases h
      simp only [Format.codec] at hy
      split at hy
      · rename_i z hz
        cases hy
        have sz := e m _ [] hz
        simpa [messages] using congrArg (fun n => n :: t.map List.length) sz
      · contradiction
  | draw =>
    intro ms x t h
    cases h
    rfl
  | append p q a b => exact both (a e.1) (b e.2) Prod.mk _ (fun _ _ => rfl)
  | via p r r' _ _ left _ ih =>
    intro ms x t h
    simp only [reply,StateT.run_bind,StateT.run_pure,Option.bind_eq_bind] at h
    obtain ⟨⟨y,m⟩,hy,h⟩ := Option.bind_eq_some_iff.mp h
    cases h
    rw [messages,left]
    exact ih e _ _ _ hy
  | each n p a =>
    induction n with
    | zero =>
      intro ms x t h
      cases h
      simp [messages]
    | succ n ih =>
      rw [reply,vectorM]
      exact both (a e) (ih e) prepend _ (by
        intro x y
        simp only [messages,List.ofFn_succ,List.flatten_cons]
        rfl)
  | list xs p a =>
    induction xs with
    | nil =>
      intro ms x t h
      simp only [reply,List.mapM_nil,StateT.run_pure] at h
      obtain ⟨rfl,rfl⟩ := h
      simp [messages]
    | cons x xs ih =>
      rw [reply,List.mapM_cons]
      exact both (a x (e x (by simp))) (ih (fun y hy => e y (by simp [hy]))) List.cons _
        (by intro y ys; simp only [messages,List.zip_cons_cons,List.flatMap_cons])

theorem reply_sizes (p : Phase R C) (e : p.Exact) {ms : List Message} {r : R}
    (h : p.reply.all ms = some r) :
    ms.map List.length = (p.messages r).map List.length := by
  unfold Replies.all at h
  split at h
  · rename_i x hx
    cases h
    simpa using sized p e ms _ [] hx
  · contradiction

end Constructions.FlockTyped.Phase
