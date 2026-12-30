module

public import security.Proofs.Transfer.Imports

/-! A block with two incoming bits can introduce at most one new bit
    from a family in which every pair realizes all four patterns.
    This counts first appearances across noncontiguous gates. -/

@[expose] public section
set_option backward.privateInPublic true
set_option backward.privateInPublic.warn false
set_option autoImplicit false
namespace Verity.Transfer
open Verity Program

namespace TwoBits
variable {W : Type} {E : W → Prop}

/-- The polarity of a wire does not matter. -/
def carries (E : W → Prop) (bit target : W → Bool) :=
  ∀ x y, E x → E y → bit x = bit y → target x = target y

private def pick (i : Bool) (p : Bool × Bool) : Bool := if i then p.1 else p.2

local instance instDecidableForallOfDecidablePredProdBool_security (P : Bool × Bool → Prop) [DecidablePred P] : Decidable (∀ p, P p) :=
  decidable_of_iff (∀ a b, P (a,b)) ⟨fun f p => f p.1 p.2,fun f a b => f (a,b)⟩

/- Every permutation of two bits has a coordinate that is an input
    or a negated input. -/
set_option maxRecDepth 4000 in
set_option maxHeartbeats 900000 in
private theorem permutation : ∀ a b c d : Bool × Bool,
    a ≠ b → a ≠ c → a ≠ d → b ≠ c → b ≠ d → c ≠ d →
    (∀ z, z = a ∨ z = b ∨ z = c ∨ z = d) ∧
    ∃ i j v : Bool,
      (pick i a ^^ v) = pick j (false,false) ∧
      (pick i b ^^ v) = pick j (false,true) ∧
      (pick i c ^^ v) = pick j (true,false) ∧
      (pick i d ^^ v) = pick j (true,true) := by decide

private theorem shared {A B p q : W → Bool}
    (all : ∀ a b, ∃ w, E w ∧ A w = a ∧ B w = b)
    (read : ∀ x y, E x → E y → p x = p y → q x = q y → (A x,B x) = (A y,B y)) :
    carries E p A ∨ carries E p B ∨ carries E q A ∨ carries E q B := by
  let code (w) := (p w,q w)
  let out (w) := (A w,B w)
  have decode (x y) (hx : E x) (hy : E y) (e : code x = code y) : out x = out y :=
    read _ _ hx hy (congrArg Prod.fst e) (congrArg Prod.snd e)
  obtain ⟨a,ha,u,v⟩ := all false false
  obtain ⟨b,hb,r,s⟩ := all false true
  obtain ⟨c,hc,t,l⟩ := all true false
  obtain ⟨d,hd,m,n⟩ := all true true
  have ne (x y) (hx : E x) (hy : E y) (e : out x ≠ out y) : code x ≠ code y :=
    fun same => e (decode x y hx hy same)
  obtain ⟨full,i,j,z,e,f,g,h⟩ := permutation (code a) (code b) (code c) (code d)
    (ne a b ha hb (by simp [out,v,s])) (ne a c ha hc (by simp [out,u,t]))
    (ne a d ha hd (by simp [out,u,m])) (ne b c hb hc (by simp [out,r,t]))
    (ne b d hb hd (by simp [out,r,m])) (ne c d hc hd (by simp [out,l,n]))
  have same (w) (hw : E w) : (pick i (code w) ^^ z) = pick j (out w) := by
    rcases full (code w) with eq|eq|eq|eq
    · rw [eq,decode w a hw ha eq]; simpa only [out,u,v] using e
    · rw [eq,decode w b hw hb eq]; simpa only [out,r,s] using f
    · rw [eq,decode w c hw hc eq]; simpa only [out,t,l] using g
    · rw [eq,decode w d hw hd eq]; simpa only [out,m,n] using h
  have eq : carries E (fun w => pick i (code w)) (fun w => pick j (out w)) := by
    intro x y hx hy same'
    change pick j (out x) = pick j (out y)
    change pick i (code x) = pick i (code y) at same'
    rw [← same _ hx,← same _ hy,same']
  cases i <;> cases j
  · exact .inr (.inr (.inr eq))
  · exact .inr (.inr (.inl eq))
  · exact .inr (.inl eq)
  exact .inl eq


private theorem both {imports l : List (W → Bool)} {A bit : W → Bool}
    (varies : ∀ b, ∃ w, E w ∧ A w = b) (few : imports.length ≤ 2)
    (part : l.Sublist imports) (new : ∀ f ∈ l, ¬carries E f A)
    (has : carries E bit A) (read : ∀ x y, (∀ f ∈ l, f x = f y) → bit x = bit y) :
    2 ≤ imports.length ∧ l = imports := by
  have min : 2 ≤ l.length := by
    rcases l with _|⟨p,_|⟨q,l⟩⟩
    · obtain ⟨x,hx,h⟩ := varies false
      obtain ⟨y,hy,g⟩ := varies true
      have := has _ _ hx hy (read x y (by simp))
      simp [h,g] at this
    · exact False.elim (new p (by simp)
        (fun x y hx hy eq => has _ _ hx hy (read _ _ (by simpa using eq))))
    · simp
  exact ⟨Nat.le_trans min part.length_le,part.eq_of_length_le (Nat.le_trans few min)⟩

end TwoBits

open TwoBits

/-- Each pair of target coordinates must attain all four patterns.
    Neither orientation of any target may already be an input. -/
theorem Low.two_imports {W I J O : Type} {E : W → Prop} {T : W → J → Bool}
    {c k g K : Nat} {X : W → I → Bool} {Y : W → O → Bool}
    (cheap : Low c k X Y g K) (few : k ≤ 2)
    (ids : List J) (nd : ids.Nodup)
    (given : ∀ j ∈ ids, ∃ p, carries E (fun w => Y w p) (fun w => T w j))
    (new : ∀ j ∈ ids, ∀ p, ¬carries E (fun w => X w p) (fun w => T w j))
    (varies : ∀ j ∈ ids, ∀ b, ∃ w, E w ∧ T w j = b)
    (full : ∀ i ∈ ids, ∀ j ∈ ids, i ≠ j →
      ∀ a b, ∃ w, E w ∧ T w i = a ∧ T w j = b) :
    2 * ids.length ≤ K := by
  apply cheap.first_imports ids nd (fun j f => carries E f (fun w => T w j)) given new
  intro js uniq sub l lim fresh
  have short := Nat.le_trans lim few
  rcases js with _ | ⟨i,tail⟩
  · simp
  have hi := sub (List.mem_cons_self ..)
  obtain ⟨s,hs,fs,A,ha,a⟩ := fresh i (by simp)
  obtain ⟨size,rfl⟩ := TwoBits.both (varies i hi) short hs fs ha a
  rcases tail with _|⟨j,tail⟩
  · simpa using size
  have hj := sub (List.mem_cons_of_mem i (List.mem_cons_self ..))
  have ne : i ≠ j := fun eq => (List.nodup_cons.mp uniq).1 (by simp [eq])
  obtain ⟨u,hu,fu,B,hb,b⟩ := fresh j (by simp)
  have eq := (TwoBits.both (varies j hj) short hu fu hb b).2
  subst u
  rcases s with _|⟨p,_|⟨q,_|⟨r,l⟩⟩⟩ <;> simp only [List.length_cons,List.length_nil] at size short
  · omega
  · omega
  · exfalso
    have both := TwoBits.shared (p := p) (q := q) (full i hi j hj ne) (by
      intro x y hx hy same one
      have match' : ∀ f ∈ [p,q], f x = f y := by simp [same,one]
      exact Prod.ext (ha _ _ hx hy (a x y match')) (hb _ _ hx hy (b x y match')))
    rcases both with h|h|h|h
    · exact fs p (by simp) h
    · exact fu p (by simp) h
    · exact fs q (by simp) h
    exact fu q (by simp) h
  omega

end Verity.Transfer
