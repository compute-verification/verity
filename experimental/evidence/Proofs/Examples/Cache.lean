module

public import evidence.Proofs.Accounting.Memory

@[expose] public section
set_option backward.privateInPublic true
set_option backward.privateInPublic.warn false

/- A cut selected after learning a probe address can look legal in
   every individual run. The choices do not describe one common past. -/
set_option autoImplicit false
namespace Verity.Example.Cache
open Store Accounting

private def store : CircuitDescription (fun _ => Unit) where
  size := 64
  gate _ := .input
  outputCount := 0
  output := Fin.elim0

private def placed : Placement store Bool where
  device _ := true
  tick _ := 0
  forward := fun _ => Nat.le_refl _

private def index (i j : Fin 8) : store.Gate :=
  ⟨8*i.val + j.val,by change 8*i.val + j.val < 64; omega⟩

private def trace (d : Data) (g : store.Gate) :=
  have h : g.val < 64 := g.isLt
  d ⟨g.val / 8,by omega⟩ ⟨g.val % 8,by omega⟩

private def cache (i : Fin 8) : Pebbling placed where
  held t := if t = 1 then List.ofFn (fun j => (true,index i j)) else []
  moves _ := []

theorem legal (i : Fin 8) : (cache i).Legal := by
  constructor
  · rfl
  · simp [cache]
  · intro t x g kept
    cases t with
    | zero =>
      simp only [cache,ite_true] at kept
      obtain ⟨j,hj⟩ := List.mem_ofFn.mp kept
      obtain ⟨rfl,rfl⟩ := Prod.mk.inj hj
      exact .inl (.inr ⟨rfl,rfl⟩)
    | succ => simp [cache] at kept
  · intro h g use
    change g ∈ ([] : List store.Gate) at use
    contradiction

private theorem fits (i : Fin 8) :
    (cache i).Fits (fun _ => 8) (fun _ _ => 0) := by
  constructor
  · intro t x
    apply Nat.le_trans (List.length_filter_le _ _)
    simp only [cache]
    split <;> simp
  · simp [Pebbling.link,cache]

private theorem stored (i : Fin 8) (d : Data) :
    (cache i).stored (· = true) 1 (trace d) = List.ofFn (d i) := by
  have h (j : Fin 8) : trace d (index i j) = d i j := by
    simp only [trace,index]
    congr 1 <;> apply Fin.ext <;> dsimp only <;> omega
  simp only [Pebbling.stored,Pebbling.resident,cache,ite_true]
  rw [List.filter_eq_self.mpr (by
        intro x hx
        obtain ⟨j,rfl⟩ := List.mem_ofFn.mp hx
        simp),List.map_ofFn,List.map_ofFn]
  exact congrArg List.ofFn (funext h)

private def step (_ : Fin 8) (_ : Fin 1) (kept _ : List Bool) (_ : Unit) := (([] : List Bool),kept)
private def out (d : Data) (i : Fin 8) (_ : Fin 1) := List.ofFn (d i)
private def reply (_ : Fin 8) (values : Fin 1 → List Bool) : Bits 8 :=
  fun j => (values 0)[j.val]?.getD false

private theorem follows (d : Data) (i : Fin 8) :
    (cache i).follows (· = true) 1 (trace d) (fun _ => ()) (out d i) (step i) := by
  intro t
  obtain rfl : t = 0 := Subsingleton.elim ..
  change ((cache i).stored (· = true) 2 (trace d),List.ofFn (d i)) =
    (([] : List Bool),(cache i).stored (· = true) 1 (trace d))
  rw [stored]
  rfl

theorem each_read (d : Data) (i : Fin 8) :
    ∃ t, checkRead (audit d) t 0 (encodeAddress i) (reply i (out d i)) = true := by
  refine ⟨⟨fun _ => 1,0,0,0⟩,?_⟩
  have eq : reply i (out d i) = d i := by
    funext j
    unfold reply out
    rw [List.getElem?_eq_getElem (by simpa only [List.length_ofFn] using j.isLt)]
    simp only [List.getElem_ofFn,Option.getD_some]
  rw [eq]
  unfold checkRead
  rw [address_encodeAddress]
  change (true && (List.finRange 8).all (fun j => d i j == d i j)) = true
  simp

/-- All the other hypotheses of read_budget hold. Eight cached bits,
    with no new information, cannot explain eight independent bytes. -/
theorem no_common_past :
    ¬ ∀ d i, (cache i).stored (· = true) 1 (trace d) =
      (cache 0).stored (· = true) 1 (trace d) := by
  intro past
  have cut : Mediated (· = true) (fun _ _ : Bool => 0) false true :=
    ⟨by decide,rfl,fun _ _ _ _ h => by contradiction⟩
  have cap := read_budget (place := fun _ _ => placed) 1 (fun _ => cache)
    (fun d _ => trace d) (fun _ => fits) cut past (fun _ _ _ => ())
    (K := 1) ⟨[fun _ _ => ()],by decide,fun _ _ => List.mem_singleton.mpr rfl⟩
    out step follows reply each_read
  exact (by decide : ¬ 2^64 ≤ (2^(8+1)-1)*1*((2^(0+1)-1)^1)^8) cap

/-- Even a receiver with the entire store at tick zero cannot choose
    this cache by one rule before the address is released at tick one. -/
theorem address_too_late :
    ¬ ∃ rule : Fin 1 → List Bool → List Bool → Data → List Bool × Unit,
      ∀ d i, (cache i).follows (· = true) 0 (trace d) (fun _ => d) (fun _ => ()) rule := by
  rintro ⟨rule,run⟩
  apply no_common_past
  intro d i
  have same := by_tick (p := fun _ : Fin 8 => placed) (· = true) 0 cache
    (fun _ => trace d) (fun _ _ => d) (fun _ _ => ()) rule
    (E := fun _ => True) (fun j _ => run d j) (u := i) (v := 0)
    trivial trivial (k := 1) (by decide) rfl (fun _ _ => rfl) (fun _ _ => rfl)
  exact same.1

end Verity.Example.Cache
