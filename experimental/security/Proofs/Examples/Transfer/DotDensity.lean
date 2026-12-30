module

public import security.Proofs.Transfer.DenseProducts
public import security.Proofs.Examples.Transfer.Salted
public import security.Proofs.Examples.Transfer.DotTests

/-! Frequent agreement on masked length-two dot products. Reuse rows
    across columns. Holding one raw bit fixed still leaves enough freedom
    to clear both terms of any two cells. -/

@[expose] public section
set_option backward.privateInPublic true
set_option backward.privateInPublic.warn false
set_option autoImplicit false
namespace Verity.Transfer.Five
open Verity Program FullHash Salted Classical
open DotCheckpoints (Isolates Clears first last)
variable {t m n d num den : Nat} {J : Type}

abbrev Cell (t m : Nat) := Fin t × Fin m
abbrev V (t m : Nat) := Fin t × Salt m

def l (j : Cell t m) (b : Bool) : V t m := (j.1,.inl b)
def r (j : Cell t m) (b : Bool) : V t m := (j.1,.inr (j.2,b))

variable (row : Row t n)
def u (w : Draw t m n) (v : V t m) := shift row w.1 w.2 v.1 v.2
def term (w : Draw t m n) (j : Cell t m) (b : Bool) :=
  u row w (l j b) && u row w (r j b)

variable {F : Draw t m n → Prop} {s : List (V t m)}
  (cell : J → Cell t m)
  (live : ∀ j a, ((cell j).1,a) ∉ s)
  (rich : Rich (fun w (v : {v // v ∉ s}) => u row w v.val) 10 F)

include live rich in
theorem isolate (inj : Function.Injective cell) :
    Isolates (fun w j => term row w (cell j)) F := by
  intro i js len a b
  let ps := [l (cell i) false,l (cell i) true,r (cell i) false,r (cell i) true] ++
    js.map (fun j => r (cell j) false) ++ js.map (fun j => r (cell j) true)
  have ok : ∀ v ∈ ps, v ∉ s := by
    intro v hv
    simp only [ps,List.mem_append,List.mem_cons,List.not_mem_nil,List.mem_map] at hv
    rcases hv with (((rfl|rfl|rfl|rfl|no)|⟨j,_,rfl⟩)|⟨j,_,rfl⟩)
    all_goals first | contradiction | exact live _ _
  let pattern (v : V t m) := match v.2 with
    | .inl _ => true
    | .inr (p,k) => if (v.1,p) = cell i then (if k then b else a) else false
  obtain ⟨w,yes,val⟩ := rich.realize (u := u row) ps ok
    (by simp only [ps,List.length_append,List.length_map,List.length_cons,List.length_nil]; omega)
    pattern
  have left (k) : u row w (l (cell i) k) = true := val _ (by cases k <;> simp [ps])
  have right (k) : u row w (r (cell i) k) = if k then b else a := by
    rw [val _ (by cases k <;> simp [ps])]
    simp [pattern,r]
  refine ⟨w,yes,by simp [term,left,right],by simp [term,left,right],?_⟩
  intro j hj ne k
  have mem : r (cell j) k ∈ ps := by
    cases k
    · exact List.mem_append_left _ (List.mem_append_right _ (List.mem_map_of_mem hj))
    · exact List.mem_append_right _ (List.mem_map_of_mem hj)
  have diff : cell j ≠ cell i := fun e => ne (inj e)
  simp only [term,val _ mem]
  simp [pattern,r,diff]

include live rich in
theorem clears {x : Bits n} (same : ∀ w, F w → w.1 = x)
    (fixed : ∀ v ∈ s, ∀ w z, F w → F z → u row w v = u row z v) :
    Clears X (fun w j => term row w (cell j)) F := by
  intro i j k w hw
  have dep : ∃ v, ∀ z, F z → u row z v = u row w v → X z k = X w k := by
    rcases k with a|⟨t,b|p⟩
    · exact ⟨l (cell i) false,fun z hz _ => by simp [X,inputs,same z hz,same w hw]⟩
    · refine ⟨(t,.inl b),fun z hz eq => ?_⟩
      simp [u,shift,same z hz,same w hw] at eq
      exact eq
    · exact ⟨(t,.inr p),fun _ _ eq => eq⟩
  obtain ⟨v,keep⟩ := dep
  let pick (j) (b : Bool) := match v.2 with
    | .inl _ => r (cell j) b
    | .inr _ => l (cell j) b
  let ps := [pick i false,pick i true,pick j false,pick j true]
  have ok : ∀ a ∈ ps, a ∉ s := by
    intro a ha
    simp only [ps,List.mem_cons,List.not_mem_nil] at ha
    rcases ha with rfl|rfl|rfl|rfl|no
    all_goals first | contradiction | (unfold pick; split <;> exact live _ _)
  have other : v ∉ ps := by
    obtain ⟨i,a|p⟩ := v <;> simp [ps,pick,l,r]
  obtain ⟨z,hz,hv,val⟩ := rich.preserve (u := u row) fixed ps ok (by change 4 < 10; decide)
    v other w hw (fun _ => false)
  have zero (j) (k) (mem : pick j k ∈ ps) : term row z (cell j) k = false := by
    have h := val _ mem
    unfold pick at h
    split at h <;> simp [term,h]
  exact ⟨z,hz,keep z hz hv,fun k => zero i k (by cases k <;> simp [ps]),
    fun k => zero j k (by cases k <;> simp [ps])⟩

private noncomputable def toggle (v : V t m) (r : Tape t m) : Tape t m :=
  fun i k => if (i,k) = v then !(r i k) else r i k

private theorem change (v : V t m) (w : Draw t m n) (i : V t m) :
    u row (w.1,toggle v w.2) i = if i = v then !(u row w i) else u row w i := by
  rcases i with ⟨k,a|p⟩
  · by_cases h : (k,Sum.inl a) = v <;> simp [u,shift,toggle,h]
  · by_cases h : (k,Sum.inr p) = v <;> simp [u,shift,toggle,h]

/-- A large matching family contains enough local tests at all but
    10*d tiles, without any independence assumption on the successes. -/
theorem tests {xs : List (Bits n)} {rs : List (Tape t m)} {M : Draw t m n → Prop}
    (coins : Uniform rs) (tail : den * 1023^(d+1) ≤ num * 1024^(d+1))
    (large : num * (pairs xs rs).length < den * hits (pairs xs rs) M) :
    ∃ (js : List (Cell t m)) (F : Draw t m n → Prop),
      js.Nodup ∧ (t-10*d)*m ≤ js.length ∧ (∀ w, F w → M w) ∧
      Isolates (fun w (j : {j // j ∈ js}) => term row w j.val) F ∧
      Clears X (fun w (j : {j // j ∈ js}) => term row w j.val) F := by
  obtain ⟨x,high⟩ := large_fiber (Nat.pow_pos (by decide : 0 < 1024)) tail large
  let flip (v : V t m) (w : Draw t m n) : Draw t m n := (w.1,toggle v w.2)
  have law (v : V t m) : ((rs.map (Prod.mk x)).map (flip v)).Perm (rs.map (Prod.mk x)) := by
    have perm := coins.perm (toggle v) (fun r =>
      funext fun i => funext fun k => by by_cases e : (i,k) = v <;> simp [toggle,e])
    simpa [flip,Function.comp_def] using perm.map (Prod.mk x)
  obtain ⟨s,F,count,sub,fixed,rich⟩ :=
    dense_slice (u := u row) (k := 10) (d := d) flip law (by
      intro v w i
      by_cases e : i = v <;> simpa [flip,e] using change row v w i) high
  obtain ⟨tiles,nd,_,len,good⟩ := Parents.remove_incident (maxDegree := 1)
    (List.finRange t) (List.nodup_finRange _) s (fun v => [v.1]) (by simp)
  rw [List.length_finRange] at len
  let js := pairs tiles (List.finRange m)
  have live' (j : {j // j ∈ js}) (a : Salt m) : (j.val.1,a) ∉ s := by
    intro h
    exact good j.val.1 (pairs_mem.mp j.property).1 _ h (List.mem_singleton_self _)
  refine ⟨js,F,pairs_unique nd (List.nodup_finRange _),?_,fun w h => (sub w h).1,
    isolate row Subtype.val live' rich (fun _ _ => Subtype.ext),
    clears row Subtype.val live' rich (x := x) (fun w h => (sub w h).2) fixed⟩
  simp only [js,pairs_length,List.length_finRange]
  exact Nat.mul_le_mul_right m (by omega)

end Verity.Transfer.Five
