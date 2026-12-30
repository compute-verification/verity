module

public import security.Proofs.Examples.Transfer.HiddenProduct
public import security.Proofs.Transfer.SmallFunctions
public import security.Proofs.Transfer.Rates
public import security.Proofs.Transfer.Blocked

/-! Check the negated products at the corresponding honest cost of
    one NAND per position. At high acceptance on even one task input,
    the circuit can depend on few task wires, uniformly on every draw. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Transfer.OneCold
open Verity Program Classical FullHash SPOT
variable {m k s t h e : Nat} {rs : List (R m)}
  {C : CircuitDescription BitOp} {feed : C.Gate → Port m}

theorem honest_negated : (@X m) ⟶[BitOp.eval,fun _ => True,m] (negated ∘ Prod.snd) := by
  have first := parallel (@X m) (fun i => .inr (i,false)) (fun i => .inr (i,true))
  have len : width (Fin m) = m := List.length_finRange
  rw [len] at first
  exact select first Sum.inl

abbrev sample (rs : List (R m)) (k : Nat) := pairs rs (draws (List.finRange m) k)

def checks (out : W m → Fin m → Bool) (x : Fin m) (z : R m × List (Fin m)) :=
  ∀ i ∈ z.2, out (x,z.1) i = negated z.1 i

set_option maxRecDepth 4096 in
private theorem varied (coins : Uniform rs) (x : Fin m) (pos : 0 < h)
    (pin : Fin m → C.Gate)
    (large : rs.length < 2^h*hits rs (fun r => (List.finRange m).countP
      (fun i => decide (trace C feed X (x,r) (pin i) ≠ negated r i)) ≤ e)) :
    m ≤ (varying C feed (fun r => X (x,r))).length + 88*h + 64*e := by
  let args (i : Fin m) := [(i,false),(i,true)]
  let incident (p : Fin m × Bool) := [p.1]
  have locality (i) (a b : R m) (eq : ∀ v ∈ args i, a v = b v) :
      negated a i = negated b i := by
    rw [negated,eq _ (by simp [args]),eq (i,true) (by simp [args])]
    rfl
  have fresh (i : Fin m) (v : Fin m × Bool) : ∃ a b : R m,
      a v = b v ∧ negated a i ≠ negated b i := by
    refine ⟨fun _ => true,fun p => decide (p = v),by simp,?_⟩
    rcases v with ⟨j,b⟩
    cases b <;> simp [negated,nand]
  have diff (i j : Fin m) (ne : i ≠ j) (p : Bool) :
      ∃ a : R m, negated a i ≠ (negated a j ^^ p) := by
    cases p with
    | false => exact ⟨fun t => decide (t.1 = i),by simp [negated,nand,Ne.symm ne]⟩
    | true => exact ⟨fun _ => true,by simp [negated,nand]⟩
  have raw (p : Port m) : ∃ v, ∀ a b : R m, id a v = id b v → X (x,a) p = X (x,b) p := by
    cases p with
    | inl => exact ⟨(x,false),fun _ _ _ => rfl⟩
    | inr v => exact ⟨v,fun _ _ h => h⟩
  have tail : 2^h * 480^(22*h) ≤ 496^(22*h) := by
    rw [Nat.pow_mul,Nat.pow_mul,← Nat.mul_pow]
    exact Nat.pow_le_pow_left (by decide) _
  have d : 22*h-1+1 = 22*h := by omega
  let R' (r : R m) := (List.finRange m).countP
    (fun i => decide (trace C feed X (x,r) (pin i) ≠ negated r i)) ≤ e
  have high : 480^(22*h-1+1)*(1*rs.length) < 496^(22*h-1+1)*hits rs R' := by
    rw [d,Nat.one_mul]
    apply Nat.lt_of_lt_of_le (Nat.mul_lt_mul_of_pos_left large (Nat.pow_pos (by decide)))
    rw [← Nat.mul_assoc,Nat.mul_comm _ (2^h)]
    exact Nat.mul_le_mul_right _ tail
  have : Nonempty (Port m) := ⟨.inl (.inr true)⟩
  have many := varying.small_functions (k := 2) (maxDegree := 1) (rate := 32) (e := e)
    (d := 22*h-1) (C := C) (feed := feed) (X := fun r => X (x,r))
    negated _ (List.nodup_finRange m) args (by simp [args]) (by decide)
    (fun i => ⟨(i,false),by simp [args]⟩) locality fresh diff incident (by simp [incident])
    (by intro i v hv; simp [args] at hv; rcases hv with rfl|rfl <;> simp [incident])
    raw coins.patterns pin high
  rw [List.length_finRange] at many
  omega

/-- Explicit bound for k inspections with replacement. All task bits
    seen by gates lie in one set of size at most 2s + (176+256t)h.
    The set is independent of the challenge, sample and task input. -/
theorem sampled_support (coins : Uniform rs) (x : Fin m)
    (le : h ≤ k) (pos : 0 < h) (factor : m ≤ k*t)
    (pin : Fin m → C.Gate) (cap : C.computedGates.length ≤ m+s)
    (high : 2*(sample rs k).length < 2^h * hits (sample rs k)
      (checks (fun w => trace C feed X w ∘ pin) x)) :
    ∃ vs : List (Fin m), vs.length ≤ 2*s + (176+256*t)*h ∧
      ∀ i ∈ C.computedGates, ∀ p ∈ C.sources i, C.computed p = false →
        ∀ v, feed p = .inl (.inl v) → v ∈ vs := by
  let wrong (r : R m) i := decide (trace C feed X (x,r) (pin i) ≠ negated r i)
  have freq := many_accurate (ws := rs) (List.finRange m) le pos
    (by simpa using factor : (List.finRange m).length ≤ k*t) wrong
    (by simp only [wrong,ne_eq,decide_eq_true_eq,not_not]; exact high)
  have many := varied (feed := feed) (e := 2*t*h) coins x pos pin freq
  have room : C.computedGates.length ≤ (varying C feed (fun r => X (x,r))).length +
      (s+88*h+64*(2*t*h)) := by omega
  obtain ⟨vs,bound,all⟩ := FixedGates.support (src := feed) (data := u) (coins := id) x room
  refine ⟨vs,?_,all⟩
  rw [Nat.add_mul 176]
  simp only [Nat.mul_assoc] at bound ⊢
  omega

/-- The sample can change which private wires are read. The gate
    count is m+s and t can be the ceiling of m/k. -/
theorem nand_scaling (coins : Uniform rs) (cap : C.computedGates.length ≤ m+s)
    (positive : 0 < k) (factor : m ≤ k*t) (feed : C.Gate → Port m)
    (pin : Fin m → C.Gate) (read : List (Fin m) → Cell m 2 → C.Gate) :
    Task.Joint (pairs (List.finRange m) (sample rs k)) Prod.fst
      (fun p => checks (fun w => trace C feed X w ∘ pin) p.1 p.2)
      (fun p => trace C feed X (p.1,p.2.1) ∘ read p.2.2)
      Q (2*s+355+512*t) m := by
  let zs := sample rs k
  let E (p : Fin m × R m × List (Fin m)) := checks (fun w => trace C feed X w ∘ pin) p.1 p.2
  let out (p : Fin m × R m × List (Fin m)) := trace C feed X (p.1,p.2.1) ∘ read p.2.2
  let win p := E p ∧ Q p.1 (out p)
  have pow (d : Nat) : d+1 ≤ 2^d := by
    induction d with
    | zero => decide
    | succ n ih => rw [Nat.pow_succ]; omega
  have bound (n d : Nat) (size : d+1+n = k)
      (maxRow : ∀ x, 2^d*hits zs (fun z => E (x,z)) ≤ zs.length) :
      hits (pairs (List.finRange m) zs) win ≤ (2*s+355+512*t)*zs.length := by
    induction n generalizing d with
    | zero =>
      have low := bound_rows (List.finRange m) zs win (fun _ => True) (2^d) zs.length (by
        intro x _
        rw [ite_true]
        exact Nat.le_trans (Nat.mul_le_mul_left _ (hits.mono _ (fun _ h => h.1))) (maxRow x))
      simp only [hits,decide_true,List.countP_true,List.length_finRange] at low
      apply Nat.le_of_mul_le_mul_left (c := 2^d) _ (Nat.pow_pos (by decide))
      rw [← Nat.mul_assoc]
      refine Nat.le_trans low (Nat.mul_le_mul_right _ (Nat.le_trans factor ?_))
      exact Nat.mul_le_mul (by have := pow d; omega) (by omega)
    | succ n ih =>
      by_cases next : ∀ x, 2^(d+1)*hits zs (fun z => E (x,z)) ≤ zs.length
      · exact ih (d+1) (by omega) next
      obtain ⟨x,hx⟩ := Classical.not_forall.mp next
      have large : 2*zs.length < 2^(d+2)*hits zs (fun z => E (x,z)) := by
        rw [Nat.pow_succ',Nat.mul_assoc]
        exact Nat.mul_lt_mul_of_pos_left (Nat.lt_of_not_ge hx) (by decide)
      obtain ⟨bad,len,cover⟩ := sampled_support (k := k) (h := d+2) (feed := feed) coins x
        (by omega) (by omega) factor pin cap large
      have price : bad.length*1 ≤ 2^d*(2*s+352+512*t) := by
        have le : d+2 ≤ 2*2^d := by have := pow d; omega
        have h := Nat.le_trans len (Nat.add_le_add
          (show 2*s ≤ 2^d*(2*s) from by
            simpa using Nat.mul_le_mul_right (2*s) (show 1 ≤ 2^d from Nat.pow_pos (by decide)))
          (Nat.mul_le_mul_left _ le))
        rw [Nat.mul_one]
        apply Nat.le_trans h
        rw [Nat.add_assoc (2*s),Nat.mul_add (2^d) (2*s),← Nat.mul_assoc (176+_),
          show (176+256*t)*2 = 352+512*t by omega,Nat.mul_comm (352+_)]
        exact Nat.le_refl _
      rw [show 2*s+355+512*t = (2*s+352+512*t)+3 by omega]
      refine positions (E := E) (Nat.pow_pos (by decide)) (fun i => by simpa using maxRow i)
        bad price out ?_
      intro z
      refine (FixedGates.literals (C := C) (u := u) (coins := id) feed z.1
        (fun y => E (y,z) ∧ y ∉ bad) ?_).select (read z.2)
      intro y a hy ha
      apply FixedGates.determined
      intro i hi
      have clean (b : Fin m) (outside : b ∉ bad) : ¬FixedGates.blocked C feed u b i := by
        rintro ⟨p,edge,raw,v,port,off⟩
        have eq : v = b := by simpa [u] using off
        exact outside (eq ▸ cover i hi p edge raw v port)
      simp only [clean y hy.2,clean a ha.2]
  have h := bound (k-1) 0 (by omega) (fun _ => by
    rw [Nat.pow_zero,Nat.one_mul]; exact List.countP_le_length)
  change m*hits (pairs (List.finRange m) zs) win ≤ _
  rw [pairs_length,List.length_finRange,Nat.mul_left_comm (2*s+355+512*t)]
  exact Nat.mul_le_mul_left _ h

end Verity.Transfer.OneCold
