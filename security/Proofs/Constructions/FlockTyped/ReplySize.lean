module

public import Proofs.Constructions.FlockTyped.FormatSize
public import Proofs.Constructions.FlockTyped.PhaseDelivery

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

private def Sized (fs : List (Message → Option Message)) (p : Replies X) (w : X → List Message) : Prop :=
  ∀ ms x t, p.run ms = some (x,t) →
    ∃ pre, ms = pre ++ t ∧ pre.map List.length = (w x).map List.length ∧
      List.Forall₂ (fun f m => f m = some []) fs pre

private theorem both {fs gs : List (Message → Option Message)}
    {p : Replies X} {q : Replies Y}
    {u : X → List Message} {v : Y → List Message} (a : Sized fs p u) (b : Sized gs q v)
    (join : X → Y → R) (w : R → List Message)
    (eq : ∀ x y, w (join x y) = u x ++ v y) :
    Sized (fs ++ gs) (do pure (join (← p) (← q))) w := by
  intro ms r t h
  simp only [StateT.run_bind,StateT.run_pure,Option.bind_eq_bind] at h
  obtain ⟨⟨x,l⟩,hx,h⟩ := Option.bind_eq_some_iff.mp h
  obtain ⟨⟨y,m⟩,hy,h⟩ := Option.bind_eq_some_iff.mp h
  cases h
  obtain ⟨as,ha,sa,fa⟩ := a _ _ _ hx
  obtain ⟨bs,hb,sb,fb⟩ := b _ _ _ hy
  dsimp only at hb
  refine ⟨as ++ bs,by rw [ha,hb,List.append_assoc],?_,List.rel_append fa fb⟩
  rw [eq,List.map_append,List.map_append,sa,sb]

private theorem sized (p : Phase R C) (e : p.Exact) : Sized p.readers p.reply p.messages := by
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
        refine ⟨[m],rfl,by simpa [messages] using sz,.cons ?_ .nil⟩
        simp only [hz,Option.map_some]
      · contradiction
  | draw =>
    intro ms x t h
    cases h
    exact ⟨[],rfl,rfl,.nil⟩
  | append p q a b => exact both (a e.1) (b e.2) Prod.mk _ (fun _ _ => rfl)
  | via p r r' _ _ left _ ih =>
    intro ms x t h
    simp only [reply,StateT.run_bind,StateT.run_pure,Option.bind_eq_bind] at h
    obtain ⟨⟨y,m⟩,hy,h⟩ := Option.bind_eq_some_iff.mp h
    cases h
    rw [messages,left,readers]
    exact ih e _ _ _ hy
  | each n p a =>
    induction n with
    | zero =>
      intro ms x t h
      cases h
      exact ⟨[],rfl,by simp [messages],by simp [readers]⟩
    | succ n ih =>
      rw [reply,vectorM,readers,List.replicate_succ,List.flatten_cons]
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
      exact ⟨[],rfl,by simp [messages],by simp [readers]⟩
    | cons x xs ih =>
      rw [reply,List.mapM_cons,readers,List.flatMap_cons]
      exact both (a x (e x (by simp))) (ih (fun y hy => e y (by simp [hy]))) List.cons _
        (by intro y ys; simp only [messages,List.zip_cons_cons,List.flatMap_cons])

theorem reply_frames (p : Phase R C) (e : p.Exact) {ms : List Message} {r : R}
    (h : p.reply.all ms = some r) :
    ms.map List.length = (p.messages r).map List.length ∧
    List.Forall₂ (fun f m => f m = some []) p.readers ms := by
  unfold Replies.all at h
  split at h
  · rename_i x hx
    cases h
    obtain ⟨pre,hpre,s,z⟩ := sized p e ms _ [] hx
    rw [hpre,List.append_nil]
    exact ⟨s,z⟩
  · contradiction

theorem reply_sizes (p : Phase R C) (e : p.Exact) {ms : List Message} {r : R}
    (h : p.reply.all ms = some r) :
    ms.map List.length = (p.messages r).map List.length := (p.reply_frames e h).1

end Constructions.FlockTyped.Phase
