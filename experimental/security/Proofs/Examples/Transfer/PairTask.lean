import security.Proofs.Transfer.Imports
import security.Proofs.Transfer.DenseProducts

/-! Producing many pairwise NANDs with two incoming bits per block.
    The communication bound holds even with unlimited total computation.
    All the operands may be reused by the checked computation. -/
set_option autoImplicit false
namespace Verity.Transfer.PairTask
open Verity Program InputComplexity Classical
variable {V J W : Type} {ws : List (V → Bool)} {s : List V}
  {F : (V → Bool) → Prop} {d Δ : Nat}

def values (left right : J → V) (w : V → Bool) (i : J) := !(w (left i) && w (right i))

private theorem too_many {T : W → List Bool} {n : Nat} {E : W → Prop}
    (l : List (List Bool)) (unique : l.Nodup) (big : n < l.length)
    (attain : ∀ p ∈ l, ∃ w, E w ∧ T w = p) :
    ¬ Accounting.possibilities E T n := by
  rintro ⟨codes,le,sub⟩
  apply Nat.not_le_of_gt big
  apply Nat.le_trans _ le
  apply unique.length_le_of_subset
  intro p hp
  obtain ⟨w,hw,rfl⟩ := attain p hp
  exact sub w hw

/-- For one, two or three distinct coordinates, it suffices to realize
    the two extremes and a single zero at any requested position. -/
private theorem distinguish {T : W → J → Bool} {E : W → Prop}
    (l : List J) (nd : l.Nodup)
    (flat : ∀ b, ∃ w, E w ∧ l.map (T w) = l.map (fun _ => b))
    (single : ∀ i, ∃ w, E w ∧ l.map (T w) = l.map (fun j => decide (j ≠ i)))
    {n : Nat} (size : l.length = n+1) (lim : n ≤ 2) :
    ¬ Accounting.possibilities E (fun w => l.map (T w)) (2^n) := by
  obtain ⟨a,ha,hi⟩ := flat true
  obtain ⟨b,hb,lo⟩ := flat false
  rcases l with _|⟨i,_|⟨j,_|⟨k,_|⟨z,l⟩⟩⟩⟩
  · simp at size
  · have : n = 0 := by simpa using size.symm
    subst n
    apply too_many [[true],[false]] (by decide) (by decide)
    intro p hp
    simp only [List.mem_cons,List.not_mem_nil,or_false] at hp
    rcases hp with rfl|rfl
    · exact ⟨a,ha,hi⟩
    exact ⟨b,hb,lo⟩
  · have : n = 1 := by simpa using size.symm
    subst n
    apply too_many [[true,true],[false,false],[false,true]] (by decide) (by decide)
    intro p hp
    simp only [List.mem_cons,List.not_mem_nil,or_false] at hp
    rcases hp with rfl|rfl|rfl
    · exact ⟨a,ha,hi⟩
    · exact ⟨b,hb,lo⟩
    obtain ⟨w,ok,h⟩ := single i
    simp at nd
    exact ⟨w,ok,by simpa [Ne.symm nd] using h⟩
  · have : n = 2 := by simpa using size.symm
    subst n
    apply too_many [[true,true,true],[false,false,false],[false,true,true],
      [true,false,true],[true,true,false]] (by decide) (by decide)
    simp at nd
    obtain ⟨⟨ij,ik⟩,jk⟩ := nd
    intro p hp
    simp only [List.mem_cons,List.not_mem_nil,or_false] at hp
    rcases hp with rfl|rfl|rfl|rfl|rfl
    · exact ⟨a,ha,hi⟩
    · exact ⟨b,hb,lo⟩
    · obtain ⟨w,ok,h⟩ := single i
      exact ⟨w,ok,by simpa [Ne.symm ij,Ne.symm ik] using h⟩
    · obtain ⟨w,ok,h⟩ := single j
      exact ⟨w,ok,by simpa [ij,Ne.symm jk] using h⟩
    obtain ⟨w,ok,h⟩ := single k
    exact ⟨w,ok,by simpa [ik,jk] using h⟩
  · simp only [List.length_cons] at size
    omega

variable (left right : J → V)
  (distinct : ∀ i j, (left j = left i ∨ left j = right i) →
    (right j = left i ∨ right j = right i) → j = i)

include distinct in
theorem imports {c k g K : Nat} {Y : (V → Bool) → J → Bool}
    (l : List J) (nd : l.Nodup) (live : ∀ i ∈ l, left i ∉ s ∧ right i ∉ s)
    (fixed : ∀ v ∈ s, ∀ w z, F w → F z → w v = z v)
    (rich : Rich (fun w (i : {i // i ∉ s}) => w i.val) 6 F)
    (few : k ≤ 2) (cheap : Low c k id Y g K)
    (ok : ∀ w, F w → Y w = values left right w) : l.length ≤ K := by
  apply cheap.imports_of_range (E := F) (T := values left right) l nd
    (fun i _ => ⟨i,fun w hw => congrFun (ok _ hw) i⟩)
  · intro i hi p
    have free := (live i hi).1
    by_cases gone : p ∈ s
    · have here (b : Bool) : ∃ w, F w ∧ values left right w i = !b := by
        obtain ⟨w,h,u⟩ := rich.realize (u := id) [left i,right i]
          (by simp [free,(live i hi).2]) (by simp) (fun _ => b)
        simp only [id_eq] at u
        exact ⟨w,h,by simp [values,u _ (by simp : left i ∈ [left i,right i]),
          u _ (by simp : right i ∈ [left i,right i])]⟩
      obtain ⟨w,h,a⟩ := here true
      obtain ⟨z,f,b⟩ := here false
      have eq := fixed p gone w z h f
      by_cases same : w p = false
      · exact ⟨z,f,by simp [b,← eq,same]⟩
      exact ⟨w,h,by simp [a,same]⟩
    obtain ⟨w,h,u⟩ := rich.realize (u := id) [left i,p] (by simp [free,gone]) (by simp)
      (fun _ => false)
    have a : w (left i) = false := u _ (by simp)
    have b : w p = false := u _ (by simp)
    exact ⟨w,h,by simp [values,a,b]⟩
  intro n bound js uniq sub len
  have realize (r : V → Bool) :
      ∃ w, F w ∧ js.map (values left right w) = js.map (values left right r) := by
    let vs := js.map left ++ js.map right
    have free (v) (h : v ∈ vs) : v ∉ s := by
      rcases List.mem_append.mp h with a|b
      · obtain ⟨i,mem,rfl⟩ := List.mem_map.mp a
        exact (live _ (sub mem)).1
      obtain ⟨i,mem,rfl⟩ := List.mem_map.mp b
      exact (live _ (sub mem)).2
    obtain ⟨w,h,v⟩ := rich.realize (u := id) vs free (by simp [vs]; omega) r
    refine ⟨w,h,List.map_congr_left ?_⟩
    intro i hi
    have a : w (left i) = r (left i) := v _ (List.mem_append_left _ (List.mem_map_of_mem hi))
    have b : w (right i) = r (right i) := v _ (List.mem_append_right _ (List.mem_map_of_mem hi))
    simp [values,a,b]
  apply distinguish js uniq _ _ len (by omega)
  · intro b
    obtain ⟨w,h,v⟩ := realize (fun _ => !b)
    exact ⟨w,h,by simpa [values] using v⟩
  intro i
  obtain ⟨w,h,v⟩ := realize (fun a => decide (a = left i ∨ a = right i))
  refine ⟨w,h,v.trans (List.map_congr_left ?_)⟩
  intro j _
  by_cases e : j = i
  · simp [values,e]
  have no : ¬((left j = left i ∨ left j = right i) ∧
      (right j = left i ∨ right j = right i)) := fun h => e (distinct _ _ h.1 h.2)
  simp [values,e] at no ⊢
  grind

include distinct in
/-- No upper bound on b.cTot or b.cLoc is required. -/
theorem hard {b : Cost} {num den : Nat}
    (incident : V → List J) (degree : ∀ v, (incident v).length ≤ Δ)
    (covers : ∀ j v, left j = v ∨ right j = v → j ∈ incident v)
    (ids : List J) (nd : ids.Nodup) (unif : Uniform ws)
    (tail : den * 63^(d+1) ≤ num * 64^(d+1))
    (localCap : b.kLoc ≤ 2) (total : b.kTot + 6*d*Δ < ids.length) :
    Task.Hard ws (Within id · b) (fun w y => y = values left right w) num den := by
  rintro Y ⟨g,K,_,le,cheap⟩
  apply Nat.le_of_not_gt
  intro high
  obtain ⟨s,F,len,sub,fixed,rich⟩ := rich_at (d := d) (k := 6) unif.patterns tail high
  obtain ⟨l,uniq,_,count,live⟩ := Parents.remove_incident ids nd s incident degree
  have stays (i) (h : i ∈ l) : left i ∉ s ∧ right i ∉ s :=
    ⟨fun m => live i h _ m (covers i _ (.inl rfl)),fun m => live i h _ m (covers i _ (.inr rfl))⟩
  have need := imports left right distinct l uniq stays fixed rich localCap cheap sub
  have := Nat.mul_le_mul_right Δ len
  omega

end Verity.Transfer.PairTask
