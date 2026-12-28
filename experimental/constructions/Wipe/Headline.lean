import constructions.Wipe.Join
import constructions.Wipe.Erasure

/-! The headline: over runs of Core's graph, the share in which the wipe is accepted and the server
    keeps as many bits of its prior content as an accept publishes. A COUNT. -/
set_option autoImplicit false
namespace Constructions.Wipe
open Verity Rounds Rounds.Execution

variable {Z K : Type} (V : Server Z K)

/-- The reads that all land among g of N labels, g the labels a ratio r leaves out, are a share at
    most 2^-129 of the reads, when the ratio samples. -/
theorem sampled_share {r k N : Nat} (pos : 0 < r) (ok : samples r k = true) :
    (N - (N + r - 1) / r)^k * 2^129 ≤ N^k := by
  have ok : (r-1)^k * 2^129 ≤ r^k := of_decide_eq_true ok
  have cover : N ≤ (N + r - 1) / r * r := by
    have := Nat.div_add_mod (N + r - 1) r
    have := Nat.mod_lt (N + r - 1) pos
    rw [Nat.mul_comm] ; omega
  have step : (N - (N + r - 1) / r) * r ≤ N * (r-1) := by
    rw [Nat.sub_mul,Nat.mul_sub,Nat.mul_one]; omega
  refine Nat.le_of_mul_le_mul_right ?_ (Nat.pow_pos pos (n := k))
  calc (N - (N + r - 1) / r)^k * 2^129 * r^k = ((N - (N + r - 1) / r) * r)^k * 2^129 := by rw [Nat.mul_pow]; ac_rfl
    _ ≤ (N * (r-1))^k * 2^129 := Nat.mul_le_mul_right _ (Nat.pow_le_pow_left step k)
    _ = N^k * ((r-1)^k * 2^129) := by rw [Nat.mul_pow]; ac_rfl
    _ ≤ N^k * r^k := Nat.mul_le_mul_left _ ok

private theorem gather (a b c d e X : Nat) :
    2^a * (X * (2^b * (2^c * 2^d))) * 2^e = X * 2^(a + (b + (c + d)) + e) := by
  rw [Nat.pow_add 2 _ e,Nat.pow_add 2 a,Nat.pow_add 2 b,Nat.pow_add 2 c]; ac_rfl

/-- **The erasure share.** COUNT over the executions (z, c, L), each uniform. Let an accept with the
    count e publish f certified bits. A server that holds its declared memory and e bits sent out
    when the fill ends, and had one of at least 2^f prior contents, answers every read with its label
    and recovers its prior content in a share at most 2^-128 of them. -/
theorem erasure_share (P : Params) (e f : Nat) (publishes : published P (some e) = ⟨true, f⟩)
    (zs : List Z) (unique : zs.Nodup) (large : 2^f ≤ zs.length) (kept : List K)
    (holds : ∀ z L, V.fill z L ∈ kept) (room : kept.length ≤ 2^(memoryBits P + e)) :
    hits (runs zs P.labels P.reads P.bits) (fun w => V.Accepted w.1.1 w.2 w.1.2 ∧ V.Keeps w.1.1 w.2 w.1.2) * 2^128 ≤
      (runs zs P.labels P.reads P.bits).length := by
  obtain ⟨pos,reads,sampled,rfl⟩ : 0 < P.ratio ∧ 0 < P.reads ∧ samples P.ratio P.reads = true ∧ f = threshold P + e := by
    unfold published at publishes
    split at publishes
    · rename_i eq
      cases eq
      split at publishes
      · rename_i all
        simp only [Bool.and_eq_true,decide_eq_true_eq] at all
        exact ⟨all.1.1,all.1.2,all.2,by injection publishes with _ h; exact h.symm⟩
      · injection publishes with h; cases h
    · injection publishes with h; cases h
  rcases Nat.eq_zero_or_pos P.labels with none | labels
  · have : runs zs P.labels P.reads P.bits = [] := List.eq_nil_of_length_eq_zero (by
      rw [length_runs,none,Nat.zero_pow reads]; simp)
    rw [this]; simp [hits]
  have count := erasure_count V zs unique kept holds P.labels P.reads P.bits (P.labels - (P.labels + P.ratio - 1) / P.ratio)
  have share := sampled_share (N := P.labels) pos sampled
  have ceil : 1 ≤ (P.labels + P.ratio - 1) / P.ratio ∧ (P.labels + P.ratio - 1) / P.ratio ≤ P.labels := by
    refine ⟨(Nat.le_div_iff_mul_le pos).mpr (by omega),(Nat.div_le_iff_le_mul_add_pred pos).mpr ?_⟩
    have := Nat.mul_le_mul_left P.ratio labels
    have : (P.labels - 1) * (P.ratio - 1) + P.labels + P.ratio = P.ratio * P.labels + 1 := by
      obtain ⟨a,ea⟩ : ∃ a, P.labels = a+1 := ⟨P.labels - 1,by omega⟩
      obtain ⟨c,ec⟩ : ∃ c, P.ratio = c+1 := ⟨P.ratio - 1,by omega⟩
      rw [ea,ec]; simp only [Nat.add_sub_cancel]; grind
    omega
  have left : P.labels - (P.labels - (P.labels + P.ratio - 1) / P.ratio + 1) = (P.labels + P.ratio - 1) / P.ratio - 1 := by
    omega
  rw [left] at count
  have large : 2^(P.bits * ((P.labels + P.ratio - 1) / P.ratio - 1) + P.labels + Nat.log2 P.reads + 130 + P.outside + e) ≤
      zs.length := large
  generalize (P.labels + P.ratio - 1) / P.ratio = m at count share large
  rw [length_runs]
  have first : zs.length * ((2^P.bits)^P.labels * (P.labels - m)^P.reads) * 2^129 ≤
      zs.length * (P.labels^P.reads * (2^P.bits)^P.labels) := by
    calc _ = zs.length * ((2^P.bits)^P.labels * ((P.labels - m)^P.reads * 2^129)) := by ac_rfl
      _ ≤ zs.length * ((2^P.bits)^P.labels * P.labels^P.reads) :=
          Nat.mul_le_mul_left _ (Nat.mul_le_mul_left _ share)
      _ = _ := by ac_rfl
  have second : P.reads * (P.labels^P.reads * (2^P.labels * (kept.length * (2^P.bits)^(m-1)))) * 2^129 ≤
      zs.length * (P.labels^P.reads * (2^P.bits)^P.labels) := by
    calc _ ≤ 2^(Nat.log2 P.reads + 1) * (P.labels^P.reads * (2^P.labels * (2^(memoryBits P + e) * (2^P.bits)^(m-1)))) * 2^129 :=
          Nat.mul_le_mul_right _ (Nat.mul_le_mul (Nat.le_of_lt Nat.lt_log2_self)
            (Nat.mul_le_mul_left _ (Nat.mul_le_mul_left _ (Nat.mul_le_mul_right _ room))))
      _ = 2^(P.bits * (m-1) + P.labels + Nat.log2 P.reads + 130 + P.outside + e) *
            (P.labels^P.reads * (2^P.bits)^P.labels) := by
          rw [← Nat.pow_mul,← Nat.pow_mul]
          have exponent : P.bits * (m-1) + P.labels + Nat.log2 P.reads + 130 + P.outside + e + P.bits * P.labels =
              Nat.log2 P.reads + 1 + (P.labels + (memoryBits P + e + P.bits * (m-1))) + 129 := by
            rw [memoryBits,Nat.mul_comm P.labels]; omega
          rw [gather,← exponent,Nat.pow_add 2 _ (P.bits * P.labels)]; ac_rfl
      _ ≤ _ := Nat.mul_le_mul_right _ large
  have both := Nat.mul_le_mul_right (2^129) count
  rw [Nat.add_mul] at both
  rw [show (2:Nat)^129 = 2 * 2^128 from Nat.pow_succ'] at both first second
  generalize (2:Nat)^128 = u at both first second ⊢
  have double : ∀ x, x * (2 * u) = 2 * (x * u) := fun x => Nat.mul_left_comm ..
  rw [double] at first second
  rw [double,double,double] at both
  omega

/-- The scheme with its label function and its reads' derivation replaced by a table and k reads: the
    two primitives idealized. -/
def Scheme.ideal (S : Scheme) (bits : Nat) (c : List Nat) (L : List Message) : Scheme :=
  {S with label := fun _ i => L.getD i (word bits 0), index := fun _ _ j => c.getD j 0}

/-- **The headline: a wipe erases.** COUNT over runs of Core's graph, one for each execution (z, c, L)
    of prior content, reads and table of labels, each uniform; any devices in each (`d`), any
    signature scheme and commitment. Let an accept with the count e publish f certified bits. The
    prover is any server that holds its declared memory and e bits sent out when the fill ends, and
    had one of at least 2^f prior contents. The runs that are accepted, in which the prover relays no
    forgery, and after which it recovers its prior content, are a share at most 2^-128. Idealized: the
    labels' function and the derivation of the reads (`Scheme.ideal`). -/
theorem erasure (S : Scheme) (P : Params) (session : Message) (d : (Z × List Nat) × List Message → Device)
    (e f : Nat) (publishes : published P (some e) = ⟨true, f⟩) (addressed : P.labels ≤ 2^64)
    (zs : List Z) (unique : zs.Nodup) (large : 2^f ≤ zs.length) (kept : List K)
    (holds : ∀ z L, V.fill z L ∈ kept) (room : kept.length ≤ 2^(memoryBits P + e)) :
    hits (runs zs P.labels P.reads P.bits) (fun w =>
      let S := S.ideal P.bits w.1.2 w.2
      verdict S P (V.strategy P w.1.1) PROVER (d w) session = some [true] ∧
        ¬Forged (V.strategy P w.1.1) S P (d w) session ∧ V.Keeps w.1.1 w.2 w.1.2) * 2^128 ≤
      (runs zs P.labels P.reads P.bits).length := by
  refine Nat.le_trans (Nat.mul_le_mul_right _ ?_) (erasure_share V P e f publishes zs unique large kept holds room)
  rw [hits.restrict]
  refine hits.mono _ ?_
  rintro ⟨⟨z,c⟩,L⟩ ⟨mem,ok,honest,keeps⟩
  obtain ⟨-,⟨lc,small⟩,lL,width⟩ := mem_runs mem
  simp only at lc small lL width ok honest keeps ⊢
  refine ⟨?_,keeps⟩
  have acc := (joins V (S.ideal P.bits c L) P (d ((z,c),L)) session z (fun i => ?_) (fun j lt => ?_) ok).resolve_right honest
  · have labels : (List.range P.labels).map ((S.ideal P.bits c L).label (d ((z,c),L)).secret) = L := by
      refine List.ext_getElem (by simp [lL]) fun i h h' => ?_
      simp [Scheme.ideal,h']
    have reads : (List.range P.reads).map ((S.ideal P.bits c L).index (d ((z,c),L)).coins P.labels) = c := by
      refine List.ext_getElem (by simp [lc]) fun i h h' => ?_
      simp [Scheme.ideal,h']
    rwa [labels,reads] at acc
  · change (L.getD i _).length = _
    by_cases lt : i < L.length
    · rw [List.getD_eq_getElem?_getD,List.getElem?_eq_getElem lt]; exact width _ (List.getElem_mem lt)
    · rw [List.getD_eq_getElem?_getD,List.getElem?_eq_none (Nat.le_of_not_lt lt)]; exact length_word ..
  · have := small _ (List.getElem_mem (lc ▸ lt : j < c.length))
    change c.getD j 0 < _
    rw [List.getD_eq_getElem?_getD,List.getElem?_eq_getElem (lc ▸ lt)]
    simp only [Option.getD_some]
    omega

end Constructions.Wipe
