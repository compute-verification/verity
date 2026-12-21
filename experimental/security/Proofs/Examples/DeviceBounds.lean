import security.Proofs.Examples.Memory

/- The counters below use observation times. For a claim about a placed circuit,
   relate them to the start and stop cuts in Accounting.Blocks first. -/
namespace Verity.Memory

/-- Cumulative reads on one device. Each window needs independent
    physical evidence for its lower bound. Count from seed release
    through receipt arrival, including any grace period actually used. -/
theorem disjointReads (reads : Nat → Nat) (windows : List (Clocks × Nat))
    (mono : ∀ i j, i ≤ j → reads i ≤ reads j)
    (separate : windows.Pairwise fun a b => a.1.rootReceived ≤ b.1.released)
    (bound : ∀ w ∈ windows, reads w.1.released + w.2 ≤ reads w.1.rootReceived) :
    reads ((windows.map (·.1.released)).headD 0) + (windows.map Prod.snd).sum ≤
      reads ((windows.map (·.1.rootReceived)).getLastD 0) := by
  induction windows with
  | nil => exact Nat.le_refl _
  | cons a rest ih =>
    have first := bound a List.mem_cons_self
    cases rest with
    | nil => simpa using first
    | cons b tail =>
      obtain ⟨before,ordered⟩ := List.pairwise_cons.mp separate
      have gap := mono _ _ (before b List.mem_cons_self)
      have later := ih ordered (fun w hw => bound w (List.mem_cons_of_mem _ hw))
      simp only [List.map_cons,List.headD_cons,List.sum_cons,List.getLastD_cons] at later ⊢
      omega

/-- Each snapshot is a time and a lower bound. The same resident bits
    can satisfy many snapshots, so only the peak is guaranteed. -/
theorem peakSpace (kept : Nat → Nat) (snapshots : List (Nat × Nat))
    (bound : ∀ s ∈ snapshots, s.2 ≤ kept s.1) :
    (snapshots.map Prod.snd).foldr max 0 ≤ (snapshots.map (kept ∘ Prod.fst)).foldr max 0 := by
  induction snapshots with
  | nil => exact Nat.le_refl _
  | cons a rest ih =>
    have first := bound a List.mem_cons_self
    have later := ih (fun s hs => bound s (List.mem_cons_of_mem _ hs))
    simp only [List.map_cons,List.foldr_cons,Function.comp_apply]
    omega

example : ∃ kept : Nat → Nat, 8 ≤ kept 0 ∧ 8 ≤ kept 1 ∧ (∀ t, kept t < 8 + 8) :=
  ⟨fun _ => 8, by decide, by decide, fun _ => (by decide : 8 < 8 + 8)⟩

/- The second seed arrives at the first boundary. Both checks pass,
    but a single read in the grace period can satisfy both lower bounds. -/
#guard
  let a := clocks true
  let b : Clocks := ⟨a.elapsed,a.boundary,2*a.boundary,2*a.boundary⟩
  let valid (t : Clocks) (s q : Bits 1) :=
    checkPass data t s (receipts data s) q (reveal data q)
  let reads := fun t => if t > a.boundary then 1 else 0
  valid a (fun _ => true) (fun _ => true) &&
  valid b (fun _ => false) (fun _ => false) &&
  reads a.released + 1 ≤ reads a.rootReceived &&
  reads b.released + 1 ≤ reads b.rootReceived &&
  reads b.rootReceived < 2

end Verity.Memory
