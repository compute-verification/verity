module

public import security.Proofs.Transfer.Completion
public import security.Proofs.Examples.Transfer.ImplicationLoss

/-! Two shortest completions of the same task, both with zero loss.
    They give very different joint bounds for a second task on the same
    inputs. The entire experiment uses ordinary Boolean functions. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Transfer.Completions
open Verity Program FullHash Classical
open OneCold (R T)

variable {m : Nat}
abbrev Key (m : Nat) := Fin m × Bool
abbrev Input (m : Nat) := Bool ⊕ Key m

def X : R m → Input m → Bool := withConstants id

/-- Check a ∨ ¬b. The extra checked bit is ¬a or ¬(a ∧ b). -/
def middle (useBoth : Bool) (w : R m) (i : Fin m) :=
  nand (w (i,false)) (w (i,useBoth))

def check (useBoth : Bool) := Complexity.joint (@T m) (middle useBoth)

theorem fits_both (useBoth : Bool) :
    (@X m) ⟶[BitOp.eval,fun _ => True,2*m] check useBoth := by
  let p (b) (i : Fin m) : Input m := .inr (i,b)
  have layer := Complexity.compose_direct BitOp.eval _ (parallel X (p false) (p useBoth))
    (parallel _ Sum.inl (Sum.inr ∘ (p true)))
  have len : width (Fin m) = m := List.length_finRange
  rw [len] at layer
  rw [Nat.two_mul]
  have eq : (fun w : R m => appendNand (appendNand X (p false) (p useBoth))
      Sum.inl (Sum.inr ∘ (p true)) w ∘ Sum.map id Sum.inl) = check useBoth := by
    funext w i
    rcases i with i | i
    · change nand (nand (w (i,false)) (w (i,useBoth))) (w (i,true)) =
        (w (i,false) || !w (i,true))
      cases useBoth <;> cases w (i,false) <;> cases w (i,true) <;> rfl
    · rfl
  rw [← eq]
  exact select layer _

/-- The base function alone needs two gates per pair. The proof for
    implications already grants additional inputs, which we ignore. -/
theorem base_lower {g : Nat} (n : 2 ≤ m)
    (work : (@X m) ⟶[BitOp.eval,fun _ => True,g] T) : 2*m ≤ g := by
  obtain ⟨C,size,f,p,ok⟩ := work
  let more : Input m → OneCold.Port m := Sum.elim (Sum.inl ∘ Sum.inr) Sum.inr
  apply OneCold.exact_cost n
  refine ⟨C,size,more ∘ f,p,?_⟩
  intro w _
  have eq : OneCold.X w ∘ more = X w.2 := by funext i; cases i <;> rfl
  change C.evaluate BitOp.eval ((OneCold.X w ∘ more) ∘ f) ∘ p = T w.2
  rw [eq,ok w.2 trivial]

/-- Work with the three functions in the same coordinate system. -/
def value (j : Fin 3) (a b : Bool) : Bool :=
  if j = 0 then a || !b else if j = 1 then !a else nand a b

private theorem separate : ∀ j k : Fin 3, (∀ a b : Bool, value j a b = value k a b) → j = k :=
  by decide
private theorem low : ∀ j : Fin 3, ∃ a b : Bool, value j a b = false := by decide
private theorem high : ∀ j : Fin 3, value j false false = true := by decide

def all (w : R m) (p : Fin m × Fin 3) := value p.2 (w (p.1,false)) (w (p.1,true))

variable {C : CircuitDescription BitOp} {f : C.Gate → Input m}
  {E : R m → Prop} {s : List (Key m)}

private theorem count {J : Type} (js : List J) (nd : js.Nodup)
    (idx : J → Fin m × Fin 3) (inj : Function.Injective idx)
    (pin : J → C.Gate)
    (ok : ∀ w, E w → trace C f X w ∘ pin = all w ∘ idx)
    (rich : Rich (fun w : R m => fun v : {v // v ∉ s} => w v.val) 4 E)
    (fixed : ∀ v ∈ s, ∀ w z, E w → E z → w v = z v)
    (live : ∀ i ∈ js, ∀ b, ((idx i).1,b) ∉ s) :
    js.length ≤ (used C pin).length := by
  have set (i j : J) (hi : i ∈ js) (hj : j ∈ js) (a b c d : Bool)
      (valid : (idx i).1 = (idx j).1 → a = c ∧ b = d) :
      ∃ w, E w ∧ all w (idx i) = value (idx i).2 a b ∧
        all w (idx j) = value (idx j).2 c d := by
    let r (v : Key m) := if v.1 = (idx i).1 then (if v.2 then b else a)
      else (if v.2 then d else c)
    obtain ⟨w,hw,bits⟩ := rich.realize (u := id) (s := s)
      [((idx i).1,false),((idx i).1,true),((idx j).1,false),((idx j).1,true)]
      (by simp [live i hi,live j hj]) (by simp) r
    simp only [List.forall_mem_cons,id_eq] at bits
    refine ⟨w,hw,by simp [all,bits.1,bits.2.1,r],?_⟩
    by_cases h : (idx j).1 = (idx i).1
    · obtain ⟨rfl,rfl⟩ := valid h.symm
      simp [all,h,bits.1,bits.2.1,r]
    simp [all,bits.2.2.1,bits.2.2.2.1,r,h]
  refine count_sources (T := fun w => all w ∘ idx) ok (fun w h => h) js nd ?_ ?_
  · intro i hi j hj eq
    apply inj
    by_cases h : (idx i).1 = (idx j).1
    · refine Prod.ext h (separate _ _ ?_)
      intro a b
      obtain ⟨w,hw,p,q⟩ := set i j hi hj a b a b (by simp)
      exact p.symm.trans ((eq w hw).trans q)
    obtain ⟨a,b,l⟩ := low (idx i).2
    obtain ⟨w,hw,p,q⟩ := set i j hi hj a b false false (by simp [h])
    exact False.elim (Bool.false_ne_true (l.symm.trans
      (p.symm.trans ((eq w hw).trans (q.trans (high _))))))
  intro i hi p eq
  have changes : ∃ w z, E w ∧ E z ∧ all w (idx i) ≠ all z (idx i) := by
    obtain ⟨a,b,l⟩ := low (idx i).2
    obtain ⟨w,hw,c,_⟩ := set i i hi hi a b a b (by simp)
    obtain ⟨z,hz,d,_⟩ := set i i hi hi false false false false (by simp)
    exact ⟨w,z,hw,hz,by rw [c,d,l,high]; decide⟩
  obtain ⟨w,z,hw,hz,h⟩ := changes
  rcases p with b|v
  · exact h ((eq w hw).trans (eq z hz).symm)
  by_cases frozen : v ∈ s
  · exact h ((eq w hw).trans ((fixed v frozen _ _ hw hz).trans (eq z hz).symm))
  obtain ⟨y,hy,bits⟩ := rich.realize (u := id) (s := s)
    [((idx i).1,false),((idx i).1,true),v] (by simp [live i hi,frozen]) (by simp)
    (fun _ => false)
  have a : y ((idx i).1,false) = false := bits _ (by simp)
  have b : y ((idx i).1,true) = false := bits _ (by simp)
  have c : all y (idx i) = y v := eq y hy
  rw [all,a,b,high] at c
  exact Bool.false_ne_true ((bits v (by simp)).symm.trans c.symm)

private theorem needed (useBoth : Bool) (p : Fin m ⊕ Fin m → C.Gate)
    (ok : ∀ w, trace C f X w ∘ p = check useBoth w) :
    2*m ≤ (used C p).length := by
  let idx (z : Fin m ⊕ Fin m) : Fin m × Fin 3 :=
    Sum.elim (fun i => (i,0)) (fun i => (i,if useBoth then 2 else 1)) z
  let js : List (Fin m ⊕ Fin m) :=
    (List.finRange m).map Sum.inl ++ (List.finRange m).map Sum.inr
  have nd : js.Nodup := by
    simp [js,List.nodup_append]
    exact ⟨(List.nodup_finRange _).map _ (fun _ _ ne h => ne (Sum.inl.inj h)),
      (List.nodup_finRange _).map _ (fun _ _ ne h => ne (Sum.inr.inj h))⟩
  have inj : Function.Injective idx := by
    rintro (i|i) (j|j) <;> cases useBoth <;> simp [idx]
  have match' : ∀ w, True → trace C f X w ∘ p = all w ∘ idx := by
    intro w _
    rw [ok]
    funext i
    rcases i with i|i
    · rfl
    cases useBoth <;> simp [idx,all,value,check,Complexity.joint,middle,nand]
  have rich : Rich (fun w : R m => fun v : {v : Key m // v ∉ ([] : List (Key m))} =>
      w v.val) 4 (fun _ => True) := by
    intro _ _ r
    exact ⟨fun i => r ⟨i,by simp⟩,trivial,fun _ _ => rfl⟩
  have bound := count js nd idx inj p match' rich (by simp) (by simp)
  simpa [js,Nat.two_mul] using bound

theorem zero (useBoth : Bool) : LimitedReuse (@X m) (check useBoth) 0 := by
  obtain ⟨D,size,feed,p,ok⟩ := fits_both (m := m) useBoth
  have lower := needed (f := feed) useBoth p (fun w => ok w trivial)
  apply limited_of_trace D feed p (fun w => ok w trivial)
  obtain ⟨A,cost,ff,o,good⟩ := splice D feed p X (check useBoth) _ ok id
  exact ⟨A,by omega,ff,o,good⟩

/-- Both completions add the minimum possible number of bits. -/
theorem base_loss (n : 2 ≤ m) {Δ : Nat} : LimitedReuse (@X m) T Δ ↔ m ≤ Δ := by
  have run := fits_both (m := m) false
  have first : (@X m) ⟶[BitOp.eval,fun _ => True,2*m] T := select run Sum.inl
  rw [limited_iff first]
  constructor
  · intro p
    have := base_lower n (p m (Complexity.raw BitOp.eval _ X T _))
    omega
  intro le k bits
  obtain ⟨D,cost,rest⟩ := ((zero false).drop run).price first bits
  exact ⟨D,by omega,rest⟩

/-- With NAND as the checked intermediate, all private NANDs are
    present. This circuit is correct on every input. -/
theorem together :
    (@X m) ⟶[BitOp.eval,fun _ => True,2*m]
      Complexity.joint (check true) (middle true) := by
  have e : (fun w : R m => check true w ∘ Sum.elim id Sum.inr) =
      Complexity.joint (check true) (middle true) := by
    funext w i
    cases i <;> rfl
  rw [← e]
  exact select (fits_both true) _

/-- For the other completion, three distinct computed bits per pair
    are necessary, losing at most 12d gates on a family of mass
    greater than (15/16)^(d+1). -/
theorem joint_bound {ws : List (R m)} (coins : Uniform ws) {d : Nat}
    (pins : Fin m ⊕ Fin m → C.Gate) (out : Fin m → C.Gate)
    (room : C.computedGates.length + 12*d < 3*m) :
    Task.Joint ws id (fun w => trace C f X w ∘ pins = check false w)
      (fun w => trace C f X w ∘ out) (fun w y => y = middle true w)
      (15^(d+1)) (16^(d+1)) := by
  let E w := (trace C f X w ∘ pins = check false w) ∧ (trace C f X w ∘ out = middle true w)
  apply Nat.le_of_not_gt
  intro bad
  obtain ⟨s,F,size,sub,fixed,rich⟩ := rich_slice (E := E) (k := 4) (d := d) coins.patterns bad
  obtain ⟨l,nd,_,len,live⟩ := Parents.remove_incident (maxDegree := 1) (List.finRange m)
    (List.nodup_finRange _) s (fun v => [v.1]) (by simp)
  let read (j : Fin m × Fin 3) :=
    if j.2 = 0 then pins (.inl j.1) else if j.2 = 1 then pins (.inr j.1) else out j.1
  have agree (w) (hw : F w) : trace C f X w ∘ read = all w ∘ id := by
    obtain ⟨a,b⟩ := sub w hw
    funext ⟨i,j⟩
    have hj : j = 0 ∨ j = 1 ∨ j = 2 := by omega
    rcases hj with rfl|rfl|rfl
    · exact congrFun a (.inl i)
    · have eq : trace C f X w (pins (.inr i)) = middle false w i := congrFun a (.inr i)
      simpa [read,all,value] using (eq.trans (show middle false w i = !(w (i,false)) by
        simp [middle,nand]))
    · exact congrFun b i
  have bound := count (pairs l (List.finRange 3)) (pairs_unique nd (List.nodup_finRange _))
    id (fun _ _ => id) read agree rich fixed (by
      intro p hp a h
      exact live p.1 (pairs_mem.mp hp).1 _ h (by simp))
  have upper : (used C read).length ≤ C.computedGates.length := List.length_filter_le _ _
  rw [pairs_length,List.length_finRange] at bound
  rw [List.length_finRange,Nat.mul_one] at len
  omega

theorem three :
    (@X m) ⟶[BitOp.eval,fun _ => True,3*m]
      Complexity.joint (check false) (middle true) := by
  have nd : (@X m) ⟶[BitOp.eval,fun _ => True,m] middle true := by
    have h := select (parallel (@X m) (fun i => .inr (i,false)) (fun i => .inr (i,true)))
      Sum.inl
    rw [show width (Fin m) = m from List.length_finRange] at h
    exact h
  rw [show 3*m = 2*m+m by omega]
  exact Complexity.together _ _ (fits_both false) nd

set_option exponentiation.threshold 1024 in
/-- With 2^20 pairs and even 49% additional gates, the other
    completion cannot yield all the private bits except rarely. -/
theorem separation {ws : List (R (2^20))} (coins : Uniform ws)
    (feed : C.Gate → Input (2^20)) (pins : Fin (2^20) ⊕ Fin (2^20) → C.Gate)
    (out : Fin (2^20) → C.Gate)
    (room : 100*C.computedGates.length ≤ 149*(2*2^20)) :
    Task.Joint ws id (fun w => trace C feed X w ∘ pins = check false w)
      (fun w => trace C feed X w ∘ out) (fun w y => y = middle true w)
      1 (2^64) := by
  have bound := joint_bound (d := 11*64-1) (f := feed) coins pins out (by omega)
  have half : 2^64 * 15^(11*64-1+1) ≤ 16^(11*64-1+1) := by
    rw [show 11*64-1+1 = 11*64 by decide]
    have general (n : Nat) : 2^n * 15^(11*n) ≤ 16^(11*n) := by
      rw [Nat.pow_mul 15,Nat.pow_mul 16,← Nat.mul_pow]
      exact Nat.pow_le_pow_left (by decide) _
    exact general 64
  unfold Task.Joint Security.Sound at bound ⊢
  apply Nat.le_of_mul_le_mul_left (c := 15^(11*64-1+1)) _ (Nat.pow_pos (by decide))
  rw [← Nat.mul_assoc,Nat.mul_comm _ (2^64),Nat.one_mul]
  exact Nat.le_trans (Nat.mul_le_mul_right _ half) bound

end Verity.Transfer.Completions
