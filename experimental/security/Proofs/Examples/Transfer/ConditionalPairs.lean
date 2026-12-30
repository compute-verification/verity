module

public import security.Proofs.Examples.Transfer.PairTask
public import security.Proofs.Transfer.Sources

/-! How many additional gates are needed for pairwise NANDs when
    auxiliary functions are available? An auxiliary bit can depend on
    any two operands, provided they absent one endpoint of each counted
    pair. The proof works on a large family of draws. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Transfer.PairTask
open Verity Program Classical
variable {V J I : Type} {ws : List (V → Bool)} {s : List V}
  {F : (V → Bool) → Prop} {d maxDegree : Nat}

private theorem separate (fixed : ∀ v ∈ s, ∀ w z, F w → F z → w v = z v)
    (rich : Rich (fun w (i : {i // i ∉ s}) => w i.val) 4 F)
    (a b : V) (ha : a ∉ s) (hb : b ∉ s)
    (l : List V) (size : l.length ≤ 2) (absent : ¬(a ∈ l ∧ b ∈ l))
    (Y : (V → Bool) → Bool)
    (locality : ∀ w z, (∀ v ∈ l, w v = z v) → Y w = Y z)
    (eq : ∀ w, F w → (!(w a && w b)) = Y w) : False := by
  obtain ⟨w,hw,bits⟩ := rich.realize (u := id) [a,b] (by simp [ha,hb]) (by simp) (fun _ => true)
  have wa : w a = true := bits a (by simp)
  have wb : w b = true := bits b (by simp)
  let live := l.filter (fun v => decide (v ∉ s))
  have alive : ∀ v ∈ a::b::live, v ∉ s := by
    simp [live,ha,hb]
  have short : (a::b::live).length ≤ 4 := by
    have : live.length ≤ l.length := List.length_filter_le _ _
    simp only [List.length_cons]
    omega
  obtain ⟨z,hz,other⟩ := rich.realize (u := id) _ alive short (fun v => if v ∈ l then w v else false)
  have yz : Y w = Y z := by
    apply locality
    intro v hv
    by_cases bad : v ∈ s
    · exact fixed v bad w z hw hz
    simpa [hv] using (other v (by simp [live,hv,bad])).symm
  have za : z a = if a ∈ l then w a else false := other a (by simp)
  have zb : z b = if b ∈ l then w b else false := other b (by simp)
  have h := ((eq w hw).trans yz).trans (eq z hz).symm
  by_cases p : a ∈ l
  · have q : b ∉ l := fun hb => absent ⟨p,hb⟩
    simp [za,zb,wa,wb,p,q] at h
  simp [za,wa,wb,p] at h

/-- Pay once per pair whose two inputs are never jointly present
    in the support of a single supplied bit. -/
theorem conditional_sources (left right : J → V) (X : (V → Bool) → I → Bool)
    (distinct : ∀ i j, (left j = left i ∨ left j = right i) →
      (right j = left i ∨ right j = right i) → j = i)
    (incident : V → List J) (degree : ∀ v, (incident v).length ≤ maxDegree)
    (covers : ∀ j v, left j = v ∨ right j = v → j ∈ incident v)
    (ids : List J) (nd : ids.Nodup)
    (raw : ∀ i ∈ ids, ∀ p, ∃ l : List V, l.length ≤ 2 ∧ ¬(left i ∈ l ∧ right i ∈ l) ∧
      ∀ w z, (∀ v ∈ l, w v = z v) → X w p = X z p)
    {num den : Nat} (law : PatternBound ws id (4*(d+1)) 1)
    (tail : den * 15^(d+1) ≤ num * 16^(d+1)) :
    SourceBound ws X (values left right) (ids.length-4*d*maxDegree) num den := by
  intro E C feed pin ok few
  apply Nat.le_of_not_gt
  intro high
  obtain ⟨s,F,len,sub,fixed,rich⟩ := rich_at (d := d) (k := 4) law tail high
  obtain ⟨l,uniq,keep,count,live⟩ := Parents.remove_incident ids nd s incident degree
  have stays (i) (h : i ∈ l) : left i ∉ s ∧ right i ∉ s :=
    ⟨fun m => live i h _ m (covers i _ (.inl rfl)),fun m => live i h _ m (covers i _ (.inr rfl))⟩
  have need : l.length ≤ (used C pin).length := by
    apply count_sources (C := C) (feed := feed) (X := X) ok sub l uniq
    · intro i hi j _ eq
      apply byContradiction
      intro ne
      have absent : ¬(left i ∈ [left j,right j] ∧ right i ∈ [left j,right j]) :=
        fun h => ne (distinct _ _ (by simpa using h.1) (by simpa using h.2))
      apply separate fixed rich _ _ (stays i hi).1 (stays i hi).2 _ (by simp) absent
        (fun w => values left right w j) _ eq
      intro w z same
      simp [values,same _ (by simp : left j ∈ [left j,right j]),
        same _ (by simp : right j ∈ [left j,right j])]
    intro i hi p eq
    obtain ⟨l,n,absent,locality⟩ := raw i (keep hi) p
    exact separate fixed rich _ _ (stays i hi).1 (stays i hi).2 l n absent
      (fun w => X w p) locality eq
  have := Nat.mul_le_mul_right maxDegree len
  omega

end Verity.Transfer.PairTask
