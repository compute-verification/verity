module

public import Proofs.Constructions.FlockTyped.FormatLaw

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Format
open Verity Rounds

variable {X Y : Type} {f : Format X} {g : Format Y}

/-- A successful parse consumes exactly the size of the value it returns.
This allows multiple encodings of a value, provided their lengths agree. -/
def Exact (f : Format X) : Prop :=
  ∀ m x rest, f.read m = some (x,rest) → m.length = (f.write x).length + rest.length

theorem exact_fixed (c : Codec X) (w : Nat) (width : ∀ x, (c.encode x).length = w) :
    (fixed c w).Exact := by
  intro m x t h
  rw [fixed_read] at h
  split at h
  · obtain ⟨_,_,e⟩ := Option.map_eq_some_iff.mp h
    cases e
    simp only [fixed,width,List.length_drop]
    omega
  · contradiction

theorem Exact.pair (a : f.Exact) (b : g.Exact) : (f.pair g).Exact := by
  intro m p t h
  obtain ⟨⟨x,u⟩,hx,h⟩ := Option.bind_eq_some_iff.mp h
  obtain ⟨⟨y,v⟩,hy,e⟩ := Option.map_eq_some_iff.mp h
  cases e
  simp only [Format.pair,List.length_append,a _ _ _ hx,b _ _ _ hy,Nat.add_assoc]

theorem Exact.map (a : f.Exact) (to : X → Y) (back : Y → X) (left : ∀ x, back (to x) = x) :
    (f.map to back).Exact := by
  intro m p t h
  obtain ⟨⟨x,u⟩,hx,e⟩ := Option.map_eq_some_iff.mp h
  cases e
  simpa only [Format.map,Function.comp_apply,left] using a _ _ _ hx

theorem Exact.vector (a : f.Exact) (n : Nat) : (f.vector n).Exact := by
  induction n with
  | zero =>
    intro m v t h
    cases h
    exact (Nat.zero_add _).symm
  | succ n ih =>
    intro m v t h
    change readVector f (n+1) m = some _ at h
    rw [readVector] at h
    obtain ⟨⟨x,u⟩,hx,h⟩ := Option.bind_eq_some_iff.mp h
    obtain ⟨⟨y,z⟩,hy,e⟩ := Option.map_eq_some_iff.mp h
    cases e
    rw [a _ _ _ hx,ih _ _ _ hy,← Nat.add_assoc]
    change _ = (writeVector f (n+1) _).length + _
    rw [writeVector,List.length_append]
    rfl

private theorem count_size (a : f.Exact) (n : Nat) (m : Message) (xs : List X) (t : Message)
    (h : readCount f n m = some (xs,t)) :
    xs.length = n ∧ m.length = (xs.map f.write).flatten.length + t.length := by
  induction n generalizing m xs with
  | zero => cases h; exact ⟨rfl,(Nat.zero_add _).symm⟩
  | succ n ih =>
    rw [readCount] at h
    obtain ⟨⟨x,u⟩,hx,h⟩ := Option.bind_eq_some_iff.mp h
    obtain ⟨⟨ys,z⟩,hy,e⟩ := Option.map_eq_some_iff.mp h
    cases e
    obtain ⟨len,size⟩ := ih _ _ hy
    simp only [List.length_cons,len,List.map_cons,List.flatten_cons,List.length_append,a _ _ _ hx,
      size,Nat.add_assoc,and_self]

private theorem prefix_size (m : Message) (n : Nat) (t : Message)
    (h : readLength m = some (n,t)) : m.length = n + 1 + t.length := by
  induction m generalizing n with
  | nil => contradiction
  | cons x m ih =>
    cases x
    · cases h; simp [Nat.add_comm]
    · rw [readLength] at h
      obtain ⟨⟨k,u⟩,hk,e⟩ := Option.map_eq_some_iff.mp h
      cases e
      rw [List.length_cons,ih _ hk]
      omega

theorem Exact.list (a : f.Exact) : f.list.Exact := by
  intro m xs t h
  obtain ⟨⟨n,u⟩,hn,h⟩ := Option.bind_eq_some_iff.mp h
  rw [frame_read] at hn
  obtain ⟨len,size⟩ := count_size a n u xs t h
  simp only [Format.list,List.length_append,List.length_replicate,List.length_cons,len,prefix_size _ _ _ hn,size]
  omega

end Constructions.FlockTyped.Format
