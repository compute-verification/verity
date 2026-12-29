module

public import security.Proofs.Examples.Transfer.DotDensity

/-! The same salted dot products as in Salted.lean. Compare checking
    all six NANDs with checking five. The latter costs more in the bound
    because it must account for uses of an unobserved XOR input. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Transfer.Five
open Verity Program FullHash Salted
open DotCheckpoints (first last six_gates)
open InputComplexity
variable {t m n d num den : Nat} {C : CircuitDescription BitOp}
    {xs : List (Bits n)} {rs : List (Tape t m)}
    (row : Row t n)

abbrev Target (t m : Nat) := Cell t m × Fin 4 ⊕ Cell t m

def checked (w : Draw t m n) := Complexity.joint (first (term row)) (last (term row)) w

def pick : Target t m → Index t m
  | .inl (j,k) => (j.1,j.2,k.castLE (by decide))
  | .inr j => (j.1,j.2,5)

theorem select_five (w : Draw t m n) : T row w ∘ pick = checked row w := by
  funext j
  rcases j with ⟨⟨i,j⟩,k⟩|⟨i,j⟩
  · have h : ∀ a b c d : Bool, ∀ k : Fin 4, six a b c d (k.castLE (by decide)) =
        DotCheckpoints.slot (a && c) (b && d) k := by decide
    unfold T required tile
    exact h _ _ _ _ k
  · unfold T required tile
    exact dot _ _ _ _

/-- Both the gate lower bound and the comparison for arbitrary private
    outputs concern the same implementation on the same family. -/
theorem transfer {M : Draw t m n → Prop} {feed : C.Gate → Port t m n}
    (coins : Uniform rs) (tail : den * 1023^(d+1) ≤ num * 1024^(d+1))
    (agree : Matches M (trace C feed X) (checked row) (fun _ => True) (fun _ => True))
    (large : num * (pairs xs rs).length < den * hits (pairs xs rs) M) :
    6*((t-10*d)*m) ≤ C.computedGates.length ∧
    ∀ {s q : Nat} {b : Cost}, 0 < xs.length →
      C.computedGates.length ≤ 6*((t-10*d)*m)+s →
      1 ≤ b.cLoc → 2 ≤ b.kLoc →
      2*t+(4*s+q) ≤ b.cTot → 2*(2*t)+2*(4*s+q) ≤ b.kTot →
      ∀ read : Fin q → C.Gate,
        InformationalSimplicity (pairs xs rs) Prod.fst xs raw b M
          (fun w => trace C feed X w ∘ read) := by
  obtain ⟨js,F,nd,len,sub,iso,clr⟩ := tests row coins tail large
  obtain ⟨pin,ok⟩ := pins (C := C) (feed := feed) (X := X) agree
  let J := {j // j ∈ js}
  let terms (w : Draw t m n) (j : J) := term row w j.val
  let front (j : J × Fin 4) := pin (.inl (j.1.val,j.2))
  let out (j : J) := pin (.inr j.val)
  have uniq : js.attach.Nodup := by
    apply List.Pairwise.of_map (S := (· ≠ ·)) Subtype.val (fun _ _ ne eq => ne (congrArg _ eq))
    change js.attach.unattach.Nodup
    rwa [List.unattach_attach]
  obtain ⟨lower,project⟩ := six_gates X terms iso clr sub (C := C) feed front out
    (fun w hw => funext fun j => congrFun (ok w hw) (.inl (j.1.val,j.2)))
    (fun w hw => funext fun j => congrFun (ok w hw) (.inr j.val))
    js.attach uniq (List.mem_attach js)
  rw [List.length_attach] at lower project
  refine ⟨by omega,?_⟩
  intro s q b data cap hc hk work bits read
  let keep : (Port t m n ⊕ J × Fin 4) ⊕ J → Port t m n ⊕ Index t m
    | .inl (.inl i) => .inl i
    | .inl (.inr j) => .inr (pick (.inl (j.1.val,j.2)))
    | .inr j => .inr (pick (.inr j.val))
  have simple := (Salted.simple row coins data hc hk).select keep
  have eq : (fun w : Draw t m n => Complexity.joint X (T row) w ∘ keep) =
      Complexity.joint (Complexity.joint X (first terms)) (last terms) := by
    funext w i
    rcases i with (i|j)|j
    · rfl
    · exact congrFun (select_five row w) (.inl (j.1.val,j.2))
    · exact congrFun (select_five row w) (.inr j.val)
  rw [eq] at simple
  apply simple.map
  intro draw available
  obtain ⟨g,K,wu,kv,low⟩ := available.everywhere
  change g ≤ 2*t at wu
  change K ≤ 2*(2*t) at kv
  obtain ⟨Y,r,sz,cost,same⟩ := project (s := s) (by omega) hc hk read draw
    (M ∘ draw) (fun _ h => h) low
  exact ⟨Y,⟨_,_,by omega,by omega,cost⟩,same⟩

theorem hard (coins : Uniform rs) (tail : den * 1023^(d+1) ≤ num * 1024^(d+1)) :
    ComputationalHardness (pairs xs rs) X (checked row) (6*((t-10*d)*m)) num den := by
  rintro M a ⟨C,sz,feed,pin,ok⟩ small
  apply Nat.le_of_not_lt
  intro big
  have lo := (transfer row (C := C) (feed := feed) (M := M) coins tail
    (fun i _ => ⟨pin i,trivial,fun w hw => congrFun (ok w hw) i⟩) big).1
  omega

end Verity.Transfer.Five
