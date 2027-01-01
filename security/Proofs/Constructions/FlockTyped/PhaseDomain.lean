module

public import Proofs.Constructions.FlockTyped.DrawsBack

/-! Successful parsers enforce the structural constraints of the formats.
Round trips give the reverse inclusions for completed messages. -/
public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Rounds MonadAttach LawfulMonadAttach

namespace Phase
section
variable {M : Type → Type} [Monad M] [LawfulMonad M] [MonadAttach M] [LawfulMonadAttach M]
    {A B : Type} {u : M A} {v : M B} {P : A → Prop} {Q : B → Prop}

private theorem pair_domain
    (left : ∀ x, CanReturn u x → P x) (right : ∀ y, CanReturn v y → Q y)
    (z : A × B) (h : CanReturn (do pure (← u, ← v)) z) : P z.1 ∧ Q z.2 := by
  obtain ⟨a,ha,h⟩ := canReturn_bind_imp' h
  obtain ⟨b,hb,h⟩ := canReturn_bind_imp' h
  rw [← eq_of_canReturn_pure h]
  exact ⟨left a ha,right b hb⟩

private theorem via_domain {f : A → B} {g : B → A} (back : ∀ x, g (f x) = x)
    (src : ∀ a, CanReturn u a → P a)
    (b : B) (h : CanReturn (do pure (f (← u))) b) : P (g b) ∧ f (g b) = b := by
  obtain ⟨a,ha,h⟩ := canReturn_bind_imp' h
  rw [← eq_of_canReturn_pure h,back]
  exact ⟨src a ha,rfl⟩

private theorem vector_domain (src : ∀ a, CanReturn u a → P a)
    (n : Nat) (xs : Fin n → A) (h : CanReturn (vectorM u n) xs) : ∀ i, P (xs i) := by
  induction n with
  | zero => exact fun i => Fin.elim0 i
  | succ n ih =>
    rw [vectorM] at h
    obtain ⟨a,ha,h⟩ := canReturn_bind_imp' h
    obtain ⟨as,hs,h⟩ := canReturn_bind_imp' h
    rw [← eq_of_canReturn_pure h]
    intro i
    cases i using Fin.cases
    · exact src a ha
    · exact ih as hs _

private theorem list_domain {f : A → M B} {ok : A → B → Prop}
    (src : ∀ a b, CanReturn (f a) b → ok a b)
    (xs : List A) (ys : List B) (h : CanReturn (xs.mapM f) ys) :
    ys.length = xs.length ∧ ∀ y ∈ xs.zip ys, ok y.1 y.2 := by
  induction xs generalizing ys with
  | nil =>
    rw [List.mapM_nil] at h
    rw [← eq_of_canReturn_pure h]
    exact ⟨rfl,by simp⟩
  | cons a xs ih =>
    rw [List.mapM_cons] at h
    obtain ⟨b,hb,h⟩ := canReturn_bind_imp' h
    obtain ⟨bs,hbs,h⟩ := canReturn_bind_imp' h
    rw [← eq_of_canReturn_pure h]
    simp only [List.length_cons,List.zip_cons_cons,List.forall_mem_cons]
    exact ⟨congrArg Nat.succ (ih bs hbs).1,src a b hb,(ih bs hbs).2⟩

end
variable {R C : Type}

/-- Parsing alone enforces structural constraints on both sides. No
round-trip hypothesis or honest encoding is required. -/
theorem domains (p : Phase R C) :
    (∀ r, CanReturn p.reply r → p.Shaped r) ∧ (∀ c, CanReturn p.coins c → p.Fits c) := by
  induction p with
  | send | draw => exact ⟨fun _ _ => trivial,fun _ _ => trivial⟩
  | append p q ih jh => exact ⟨pair_domain ih.1 jh.1,pair_domain ih.2 jh.2⟩
  | each n p ih => exact ⟨vector_domain ih.1 n,vector_domain ih.2 n⟩
  | list xs p ih =>
    exact ⟨list_domain (fun x => (ih x).1) xs,list_domain (fun x => (ih x).2) xs⟩
  | via _ _ _ _ _ r c ih => exact ⟨via_domain r ih.1,via_domain c ih.2⟩

theorem reply_shaped (p : Phase R C) {ms : List Message} {r : R}
    (read : p.reply.all ms = some r) : p.Shaped r := by
  unfold Replies.all at read
  split at read
  · rename_i _ e
    cases Option.some.inj read
    exact p.domains.1 _ ⟨ms,[],e⟩
  · contradiction

theorem coins_fit (p : Phase R C) {m : Message} {c : C}
    (read : p.coins.all m = some c) : p.Fits c := by
  unfold Draws.all at read
  split at read
  · rename_i _ e
    cases Option.some.inj read
    exact p.domains.2 _ ⟨m,[],e⟩
  · contradiction

theorem reply_range (p : Phase R C) (back : p.Backs True) (r : R) :
    (∃ ms, p.reply.all ms = some r) ↔ p.Shaped r :=
  ⟨fun ⟨_,h⟩ => p.reply_shaped h,fun h => ⟨_,(p.replied back r h).all⟩⟩

theorem coins_range (p : Phase R C) {sends : Prop} (back : p.Backs sends) (c : C) :
    (∃ m, p.coins.all m = some c) ↔ p.Fits c :=
  ⟨fun ⟨_,h⟩ => p.coins_fit h,fun h => ⟨_,(p.drawn back c h).all⟩⟩

theorem fits_default (p : Phase R C) (m : Message) {c : C} (ok : p.Fits c) :
    p.Fits ((p.coins.all m).getD c) := by
  cases e : p.coins.all m with
  | none => exact ok
  | some a => exact p.coins_fit e

end Phase

/-- Exactly the responses representable by the public schedule. This
constrains the structure of the two openings, independently of their validity. -/
theorem Format.session_range {E D : Type} {coin : Codec E} {bits : Nat} {digest : Codec D} {db : Nat}
    (codecs : Codecs coin bits digest db) (S : Constraints) (r : SessionResponse D E E S) :
    (∃ ms, Replies.all (Format.session coin bits digest db S).parse ms = some r) ↔
      r.first.opening.Shaped S.m ∧ r.second.opening.Shaped S.m := by
  constructor
  · rintro ⟨ms,h⟩
    rw [← Replies.session_eq] at h
    exact (sessionPhase_shaped coin bits digest db S r).mp
      (Phase.reply_shaped (sessionPhase coin bits digest db S) h)
  · rintro ⟨a,b⟩
    exact ⟨_,Replied.all (Format.session_reads codecs S r a b)⟩

end Constructions.FlockTyped
