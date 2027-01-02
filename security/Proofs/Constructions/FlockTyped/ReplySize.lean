module

public import Proofs.Constructions.FlockTyped.FormatSize
public import constructions.FlockTyped.Replies

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Format
open Verity Rounds

variable {X Y I : Type} {f : Format X Message} {g : Format Y Message}

/-- The parser preserves each individual frame width. It may accept
multiple representations of the same value. -/
def PreservesWidths (f : Format X Message) : Prop :=
  ∀ ms x t, f.parse ms = some (x,t) →
    ms.map List.length = (f.write x).map List.length ++ t.map List.length

theorem PreservesWidths.pair (a : f.PreservesWidths) (b : g.PreservesWidths) :
    (f.pair g).PreservesWidths := by
  intro ms p t h
  obtain ⟨⟨x,u⟩,hx,h⟩ := Option.bind_eq_some_iff.mp h
  obtain ⟨⟨y,v⟩,hy,e⟩ := Option.map_eq_some_iff.mp h
  cases e
  rw [write_pair,List.map_append,List.append_assoc,a _ _ _ hx,b _ _ _ hy]

theorem PreservesWidths.map (a : f.PreservesWidths) (to : X → Y) (back : Y → X)
    (left : ∀ x, back (to x) = x) : (f.map to back).PreservesWidths := by
  intro ms y t h
  obtain ⟨⟨x,u⟩,hx,e⟩ := Option.map_eq_some_iff.mp h
  cases e
  rw [write_map,left,a _ _ _ hx]

theorem Exact.frame {x : Format X} (h : x.Exact) : x.frame.PreservesWidths := by
  intro ms a t read
  cases ms with
  | nil => contradiction
  | cons m ms =>
    obtain ⟨y,hy,e⟩ := Option.map_eq_some_iff.mp read
    cases e
    simp only [codec] at hy
    split at hy
    · rename_i z hz
      cases hy
      simp [Format.frame,h m _ [] hz]
    · contradiction

theorem Exact.frames {x : Format X} (h : x.Exact) (n : Nat) : (x.frames n).PreservesWidths := by
  induction n with
  | zero =>
    intro ms v t read
    cases read
    simp [Format.frames]
  | succ n ih =>
    intro ms v t read
    rw [parse_frames,vectorM] at read
    simp only [StateT.bind,StateT.pure,Bind.bind,Pure.pure] at read
    obtain ⟨⟨a,u⟩,ha,read⟩ := Option.bind_eq_some_iff.mp read
    obtain ⟨⟨w,z⟩,hw,e⟩ := Option.bind_eq_some_iff.mp read
    cases e
    rw [h.frame _ _ _ ha,ih _ _ _ hw]
    simp only [Format.frame,Format.frames,List.ofFn_succ,List.map_cons,List.map_nil]
    rfl

theorem PreservesWidths.indexed {p : I → Format X Message} (h : ∀ i, (p i).PreservesWidths)
    (is : List I) : (Format.indexed is p).PreservesWidths := by
  induction is with
  | nil =>
    intro ms xs t read
    rw [parse_indexed,List.mapM_nil] at read
    cases read
    rfl
  | cons i is ih =>
    intro ms xs t read
    rw [parse_indexed,List.mapM_cons] at read
    simp only [StateT.bind,StateT.pure,Bind.bind,Pure.pure] at read
    obtain ⟨⟨x,u⟩,hx,read⟩ := Option.bind_eq_some_iff.mp read
    obtain ⟨⟨ys,v⟩,hy,e⟩ := Option.bind_eq_some_iff.mp read
    cases e
    rw [h i _ _ _ hx,ih _ _ _ hy]
    simp only [Format.indexed,List.zip_cons_cons,List.flatMap_cons,List.map_append,List.append_assoc]

theorem PreservesWidths.all (a : f.PreservesWidths) {ms : List Message} {x : X}
    (read : Replies.all f.parse ms = some x) : ms.map List.length = (f.write x).map List.length := by
  unfold Replies.all at read
  split at read
  · rename_i y hy
    cases read
    simpa using a _ _ [] hy
  · contradiction

end Constructions.FlockTyped.Format
