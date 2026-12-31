module

public import constructions.Common.Hm96
public import Proofs.Constructions.Sha512

/-! Correctness of the binary matrix product in the salted leaf. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.Common.Hm96
open Verity.Circuit Word64
open Shape (axis prod)

def registers (a s x y : UInt64) : Carry.Pos → UInt64 :=
  Sum.elim (fun _ => a) (Sum.elim (fun _ => s) (Sum.elim (fun _ => x) (fun _ => y)))

def slide (x y : UInt64) : UInt64 := (x >>> 1) ^^^ ((y &&& 1) <<< 63)

def update (a s x : UInt64) := a ^^^ ((~~~(s &&& 1) + 1) &&& x)

theorem column_eq (a s x y : UInt64) :
    run column (Sum.elim (registers a s x y) Fin.elim0) ∘ Sum.inl =
      registers (update a s x) (s >>> 1) (slide x y) (y >>> 1) := by
  have low : (y &&& 1) >>> 1 = 0 := by
    apply UInt64.toNat_inj.mp
    simp only [UInt64.toNat_shiftRight,UInt64.toNat_and]
    change (y.toNat &&& 1) >>> 1 = 0
    rw [Nat.and_one_is_mod, Nat.shiftRight_eq_div_pow]
    omega
  funext i
  simp only [column,run,Program.run_let,Program.run_ret,Program.inputs_pair,
    Program.inputs_left,Program.inputs_right,Program.inputs_id,Sum.elim_inl,Sum.elim_inr,Function.comp_apply]
  rcases i with i | i | i | i <;> rw [show i = 0 from Subsingleton.elim _ _] <;>
    simp [registers,literal,Program.run_prim,Program.run_ret,Program.run_let,Program.feed,eval,plus,band,
      inv,Word64.xor,shr,rot,Program.binary,Program.run_seq,low,update,slide]
  all_goals rfl

theorem slide_bit (x y : UInt64) (i : Nat) (h : i < 64) :
    (slide x y).toNat.testBit i =
      if i+1 < 64 then x.toNat.testBit (i+1) else y.toNat.testBit 0 := by
  simp only [slide,UInt64.toNat_xor,UInt64.toNat_shiftLeft,UInt64.toNat_shiftRight,UInt64.toNat_and,
    Nat.testBit_xor,Nat.testBit_shiftRight,Nat.testBit_mod_two_pow,Nat.testBit_shiftLeft,Nat.testBit_and]
  by_cases hi : i + 1 < 64
  · simp [hi, show ¬63 ≤ i by omega, Nat.add_comm]
  · have : i = 63 := by omega
    subst i
    simp [Nat.testBit_lt_two_pow x.toNat_lt]

theorem update_bit (a s x : UInt64) (i : Nat) (h : i < 64) :
    (update a s x).toNat.testBit i =
      (a.toNat.testBit i ^^ (x.toNat.testBit i && s.toNat.testBit 0)) := by
  have low : (s &&& 1).toNat = s.toNat % 2 := by
    rw [UInt64.toNat_and, show (1 : UInt64).toNat = 1 from rfl,Nat.and_one_is_mod]
  have hbit : (s &&& 1) = 0 ∨ (s &&& 1) = 1 := by
    simp only [← UInt64.toNat_inj,low]
    change s.toNat % 2 = 0 ∨ s.toNat % 2 = 1
    omega
  rcases hbit with hz|hz
  · have hs : s.toNat.testBit 0 = false := by rw [Nat.testBit_zero, ← low,hz]; rfl
    simp [update,hz,hs]
  · have hs : s.toNat.testBit 0 = true := by rw [Nat.testBit_zero, ← low,hz]; rfl
    have ones : Nat.testBit 18446744073709551615 i = true := by
      change Nat.testBit (2^64-1) i = _
      rw [Nat.testBit_two_pow_sub_one,decide_eq_true h]
    simp [update,hz,hs,UInt64.toNat_xor,Nat.testBit_xor,ones]

/-- One window contains two consecutive limbs of the matrix key. -/
def windowBit (x y : UInt64) (j : Nat) :=
  if j < 64 then x.toNat.testBit j else y.toNat.testBit (j-64)

abbrev Window := UInt64 × UInt64 × UInt64 × UInt64

def advance (w : Window) (_ : Nat) : Window :=
  let (a,s,x,y) := w
  (update a s x,s >>> 1,slide x y,y >>> 1)

/-- After k steps we have added exactly the first k columns, and both
the salt and the 128-bit key window have advanced by k bits. -/
theorem partial_dot (a s x y : UInt64) (k : Nat) (hk : k ≤ 64) :
    let t := (List.range k).foldl advance (a,s,x,y)
    (∀ i < 64, t.1.toNat.testBit i = (List.range k).foldl
      (fun b j => b ^^ (windowBit x y (i+j) && s.toNat.testBit j)) (a.toNat.testBit i)) ∧
    (∀ i, t.2.1.toNat.testBit i = s.toNat.testBit (i+k)) ∧
    (∀ i < 64, t.2.2.1.toNat.testBit i = windowBit x y (i+k)) ∧
    (∀ i, t.2.2.2.toNat.testBit i = y.toNat.testBit (i+k)) := by
  induction k with
  | zero => exact ⟨fun _ _ => rfl,fun _ => rfl,fun i hi => (ite_eq_left hi).symm,fun _ => rfl⟩
  | succ k ih =>
    obtain ⟨out,salt,lo,hi⟩ := ih (by omega)
    simp only [List.range_succ,List.foldl_append,List.foldl_cons,List.foldl_nil,advance]
    refine ⟨?_,?_,?_,?_⟩
    · intro i h
      rw [update_bit _ _ _ _ h,out i h,lo i h,salt,Nat.zero_add]
    · intro i
      rw [UInt64.toNat_shiftRight,Nat.testBit_shiftRight,salt]
      congr 1
      change 1 + i + k = _
      omega
    · intro i h
      rw [slide_bit _ _ i h]
      split
      · rename_i lt
        rw [lo _ lt,show i + 1 + k = i + (k+1) by omega]
      · have eq : i = 63 := by omega
        subst i
        rw [hi,windowBit,ite_eq_right (by omega),show 63 + (k+1) - 64 = 0+k by omega]
    · intro i
      rw [UInt64.toNat_shiftRight,Nat.testBit_shiftRight,hi]
      congr 1
      change 1 + i + k = _
      omega

def carryOf (w : Window) := registers w.1 w.2.1 w.2.2.1 w.2.2.2

theorem scan_columns (w : Window) (n : Nat) :
    run (.scan n column) (Sum.elim (carryOf w) fun (_,j) => Fin.elim0 j) ∘ Sum.inl =
      carryOf ((List.range n).foldl advance w) := by
  have h := Program.run_scan_foldl (eval := @eval) (test := (· != 0)) column
    carryOf (fun (_ : Nat) => Fin.elim0) advance
    (fun ⟨a,s,x,y⟩ _ => column_eq a s x y) (List.range n) w
  change run (.scan (List.range n).length column) (Sum.elim (carryOf w) fun (_,j) => Fin.elim0 j)
    ∘ Sum.inl = _ at h
  exact (congrArg (fun m => run (.scan m column) (Sum.elim (carryOf w) fun (_,j) => Fin.elim0 j)
    ∘ Sum.inl) (List.length_range (n := n)).symm).trans h


theorem first_register (w : Window) : carryOf w (.inl 0) = w.1 := rfl

theorem scan_first (a s x y : UInt64) (n : Nat) :
    run (.scan n column) (Sum.elim (registers a s x y) fun (_,j) => Fin.elim0 j) (.inl (.inl 0)) =
      ((List.range n).foldl advance (a,s,x,y)).1 :=
  (congrFun (scan_columns (a,s,x,y) n) (.inl 0)).trans (first_register _)


theorem read_chunk (a s x y : UInt64) :
    run chunk (registers a s x y) (.inl 0) =
    run (.scan 64 column) (Sum.elim (registers a s x y) fun (_,j) => Fin.elim0 j) (.inl (.inl 0)) := by
  unfold chunk
  generalize Program.scan 64 column = p
  as_aux_lemma =>
    simp only [run,Program.run_let,Program.run_ret,Program.inputs_left,Program.inputs_id]
    erw [Program.run_let,Program.run_ret]
    simp only [Shape.batch,Program.inputs_pair,Program.inputs_left,Program.inputs_right,Program.inputs_id,
      Sum.elim_inl,Sum.elim_inr]
    have nils (f : (prod (axis 64) (axis 0)).Pos → UInt64) : f = fun k => Fin.elim0 k.2 :=
      funext fun i => Fin.elim0 i.2
    rw [nils (fun i => Program.feed (Wiring.ofFn fun (x : Fin 64 × Fin 0) => Fin.elim0 x.2 :
      Wiring Limb (prod (axis 64) (axis 0))) (fun j => registers a s x y (.inl j)) i)]
    rfl

theorem chunk_eq (a s x y : UInt64) :
    run chunk (registers a s x y) (.inl 0) =
      ((List.range 64).foldl advance (a,s,x,y)).1 :=
  (read_chunk a s x y).trans (scan_first a s x y 64)

/-- Each bit of one chunk adds the inner product with 64 consecutive salt bits. -/
theorem chunk_bit (a s x y : UInt64) (i : Nat) (hi : i < 64) :
    (run chunk (registers a s x y) (.inl 0)).toNat.testBit i =
    (List.range 64).foldl (fun b j => b ^^ (windowBit x y (i+j) && s.toNat.testBit j))
      (a.toNat.testBit i) := by
  exact (congrArg (fun z : UInt64 => z.toNat.testBit i) (chunk_eq a s x y)).trans
    ((partial_dot a s x y 64 (Nat.le_refl _)).1 i hi)

def accumulate (p : Code Carry Pair) (parts : (prod (axis 24) Triple).Pos → UInt64) (a : UInt64) (j : Fin 24) :=
  run p (Sum.elim (fun _ => a) (fun k => parts (j,k))) (.inl 0)

theorem run_chunks (p : Code Carry Pair) (parts : (prod (axis 24) Triple).Pos → UInt64) :
    run (.scan 24 p) (Sum.elim (fun _ => 0) fun (j,k) => parts (j,k)) (.inl 0) = (List.finRange 24).foldl (accumulate p parts) 0 := by
  have body (a : UInt64) (j : Fin 24) :
      run p (Sum.elim (fun _ => a) (fun k => parts (j,k))) ∘ Sum.inl =
        fun _ => accumulate p parts a j := by
    funext i
    rw [show i = 0 from Subsingleton.elim _ _]
    rfl
  have h := Program.run_scan_foldl (eval := @eval) (test := (· != 0)) p
    (fun a _ => a) (fun j k => parts (j,k)) (accumulate p parts) body (List.finRange 24) 0
  have cast (m : Nat) (e : m = (List.finRange 24).length) :
      run (.scan m p) (Sum.elim (fun _ => 0) fun (i,k) =>
        parts (Fin.cast (e.trans List.length_finRange) i,k)) (.inl 0) =
      (List.finRange 24).foldl (accumulate p parts) 0 := by
    subst m
    simp only [List.get_eq_getElem,List.getElem_finRange] at h
    exact congrFun h 0
  exact cast 24 List.length_finRange.symm

theorem limb_eq (parts : (prod (axis 24) Triple).Pos → UInt64) :
    run limb parts 0 = (List.finRange 24).foldl (accumulate chunk parts) 0 := by
  refine Eq.trans ?_ (run_chunks chunk parts)
  unfold limb
  generalize Program.scan 24 chunk = p
  as_aux_lemma =>
    unfold run
    erw [Program.run_let,Program.run_let,Program.run_ret]
    simp only [Shape.batch,Program.inputs_pair,Program.inputs_left,
      Program.inputs_right,Program.inputs_id,Sum.elim_inl,Sum.elim_inr]
    refine congrArg (fun z => run p z (.inl 0)) ?_
    funext i
    cases i with
    | inl j => simp [literal,Program.run_let,Program.run_ret,Program.run_prim,Program.feed,eval]
    | inr j => rfl

theorem limb_bit (s x y : Fin 24 → UInt64) (i : Nat) (hi : i < 64) :
    let parts := fun (j,k) => Sum.elim (fun (_ : Fin 1) => s j)
      (Sum.elim (fun (_ : Fin 1) => x j) (fun (_ : Fin 1) => y j)) k
    (run limb parts 0).toNat.testBit i =
      (List.finRange 24).foldl (fun b j => (List.range 64).foldl
        (fun u t => u ^^ (windowBit (x j) (y j) (i+t) && (s j).toNat.testBit t)) b) false := by
  intro parts
  rw [limb_eq]
  have h (a : UInt64) (j : Fin 24) :=
    (chunk_bit a (s j) (x j) (y j) i hi).symm
  have eq := List.foldl_hom (fun a : UInt64 => a.toNat.testBit i)
    (g₁ := accumulate chunk parts) (g₂ := fun b j => (List.range 64).foldl
        (fun u t => u ^^ (windowBit (x j) (y j) (i+t) && (s j).toNat.testBit t)) b)
    (l := List.finRange 24) (init := 0) h
  simpa using eq.symm

/-- One precomputed window per pair of output and salt limbs. -/
def partsAt (key : Fin 32 → UInt64) (salt : Fin 24 → UInt64) (i : Fin 8) :
    (prod (axis 24) Triple).Pos → UInt64 := fun (j,k) =>
  Sum.elim (fun _ => salt j)
    (Sum.elim (fun _ => key ⟨i.val+j.val,by omega⟩)
      (fun _ => key ⟨i.val+j.val+1,by omega⟩)) k

theorem window_eq (key : Fin 32 → UInt64) (salt : Fin 24 → UInt64) (i : Fin 8) :
    (fun j => run windows (Sum.elim salt key) (i,j)) = partsAt key salt i := by
  funext ⟨j,t⟩
  rcases t with x|x|x <;> simp [windows,run,Program.run_ret,Program.feed,partsAt]

theorem mask_eq (key : Fin 32 → UInt64) (salt : Fin 24 → UInt64) :
    run (mask key) salt = run (endian 8)
      (fun i => run limb (partsAt key (run (endian 24) salt) i) 0) := by
  unfold mask
  generalize limb = p
  generalize endian 8 = output
  generalize endian 24 = input
  as_aux_lemma =>
    have h := Sha512.constants_eq (I := Salt) salt 32 key
    unfold run at h
    unfold run
    simp only [Program.run_let,Program.run_ret]
    simp only [Program.inputs_pair,Program.inputs_left,
      Program.inputs_right,Program.inputs_id,Sum.elim_inl,Sum.elim_inr]
    rw [h]
    simp only [Program.feed,Function.comp_def,Wiring.get_ofFn]
    refine congrArg (run output) ?_
    funext i
    rw [Program.run_map p 8 _ i 0]
    exact congrArg (fun x => run p x 0) (window_eq key (run input salt) i)

/-- Bit numbering for little-endian arrays of 64-bit words. -/
def bitAt {n : Nat} (xs : Fin n → UInt64) (i : Nat) : Bool :=
  if h : i / 64 < n then (xs ⟨_,h⟩).toNat.testBit (i % 64) else false

theorem bitAt_add {n : Nat} (xs : Fin n → UInt64) (j : Fin n) (i : Nat) (hi : i < 64) :
    bitAt xs (64*j.val+i) = (xs j).toNat.testBit i := by
  unfold bitAt
  rw [dite_eq_left (by omega),show (64*j.val+i)%64 = i by omega]
  rw [show (⟨(64*j.val+i)/64,by omega⟩ : Fin n) = j from Fin.ext (show (64*j.val+i)/64 = j.val by omega)]

theorem windowBit_add (key : Fin 32 → UInt64) (i : Fin 8) (j : Fin 24) (b t : Nat)
    (hb : b < 64) (ht : t < 64) :
    windowBit (key ⟨i.val+j.val,by omega⟩) (key ⟨i.val+j.val+1,by omega⟩) (b+t) =
      bitAt key (64*i.val+b+(64*j.val+t)) := by
  unfold windowBit
  split
  · rw [show 64*i.val+b+(64*j.val+t) = 64*(i.val+j.val)+(b+t) by omega]
    exact (bitAt_add key ⟨_,by omega⟩ _ (by omega)).symm
  · rw [show 64*i.val+b+(64*j.val+t) = 64*(i.val+j.val+1)+(b+t-64) by omega]
    exact (bitAt_add key ⟨_,by omega⟩ _ (by omega)).symm

/-- Group a binary inner product into words. -/
theorem blocks (f : Bool → Nat → Bool) (n : Nat) :
    (List.finRange n).foldl (fun b j => (List.range 64).foldl
      (fun u t => f u (64*j.val+t)) b) false = (List.range (64*n)).foldl f false := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [Nat.mul_succ,List.range_add,List.finRange_succ_last,List.foldl_append,List.foldl_append]
    simp only [List.foldl_map,List.foldl_cons,List.foldl_nil,Fin.val_castSucc,Fin.val_last]
    rw [ih]

theorem product_bit (key : Fin 32 → UInt64) (salt : Fin 24 → UInt64) (i : Fin 8)
    (b : Nat) (hb : b < 64) :
    (run limb (partsAt key salt i) 0).toNat.testBit b =
    (List.range 1536).foldl
      (fun a j => a ^^ (bitAt key (64*i.val+b+j) && bitAt salt j)) false := by
  refine Eq.trans (limb_bit salt (fun j => key ⟨i.val+j.val,by omega⟩)
    (fun j => key ⟨i.val+j.val+1,by omega⟩) b hb) ?_
  refine Eq.trans ?_ (blocks (fun a j => a ^^ (bitAt key (64*i.val+b+j) && bitAt salt j)) 24)
  refine congrArg (fun step : Bool → Fin 24 → Bool => (List.finRange 24).foldl step false) ?_
  funext a j
  have same : (List.range 64).map (fun t =>
      windowBit (key ⟨i.val+j.val,by omega⟩) (key ⟨i.val+j.val+1,by omega⟩) (b+t) &&
        (salt j).toNat.testBit t) =
    (List.range 64).map (fun t => bitAt key (64*i.val+b+(64*j.val+t)) && bitAt salt (64*j.val+t)) := by
    apply List.map_congr_left
    intro t ht
    rw [windowBit_add key i j b t hb (List.mem_range.mp ht),bitAt_add salt j t (List.mem_range.mp ht)]
  simpa only [List.foldl_map] using congrArg (fun xs => xs.foldl (· ^^ ·) a) same

/-- For every key and salt, output bit i is the binary inner product of
row i of the matrix (i,j) ↦ key[i+j] with the 1536 salt bits. The input
and output conversions isolate the byte order of SHA-512 words. -/
theorem mask_product (key : Fin 32 → UInt64) (salt : Fin 24 → UInt64) :
    let input := run (endian 24) salt
    ∃ out : Fin 8 → UInt64, run (mask key) salt = run (endian 8) out ∧
      ∀ (i : Fin 8) (b : Nat), b < 64 → (out i).toNat.testBit b =
        (List.range 1536).foldl (fun a j =>
          a ^^ (bitAt key (64*i.val+b+j) && bitAt input j)) false := by
  intro input
  exact ⟨fun i => run limb (partsAt key input i) 0, mask_eq key salt,
    fun i b hb => product_bit key input i b hb⟩

def swapWord (x : UInt64) (n : Nat) (m : UInt64) :=
  Flock.Sha512.rotr (x &&& m) (64-n).toUInt64 ^^^ ((x >>> n.toUInt64) &&& m)

theorem swap_eq (n : Nat) (m : UInt64) (x : Fin 1 → UInt64) (i : Fin 1) :
    run (swap n m) x i = swapWord (x 0) n m := by
  simp only [swap,run,Program.run_let,Program.run_ret,Program.inputs_pair,
    Program.inputs_left,Program.inputs_right,Program.inputs_id,Sum.elim_inl,Sum.elim_inr]
  rw [show i = 0 from Subsingleton.elim _ _]
  simp [literal,Program.run_prim,Program.run_ret,Program.run_let,Program.feed,eval,band,
    Word64.xor,shr,rot,Program.binary,Program.run_seq,swapWord,Flock.Sha512.rotr]

def rev (x : UInt64) :=
  Flock.Sha512.rotr (swapWord (swapWord x 8 0x00ff00ff00ff00ff) 16 0x0000ffff0000ffff) 32

theorem endian_eq (n : Nat) (x : Fin n → UInt64) (i : Fin n) :
    run (endian n) x i = rev (x i) := by
  simp only [endian,run,Program.run_seq,Program.run_ret,Program.feed,Function.comp_apply,Wiring.get_ofFn]
  erw [Program.run_map reverseBytes n _ i 0]
  simp only [reverseBytes,Program.run_seq,rot,Program.run_prim,eval,← run.eq_def,swap_eq,Function.comp_apply,Wiring.get_ofFn]
  rfl

theorem rot_bit (x : UInt64) (s : Nat) (hs : s < 64) (i : Nat) (hi : i < 64) :
    (Flock.Sha512.rotr x s.toUInt64).toNat.testBit i =
      x.toNat.testBit ((i+s)%64) := by
  have sn : s.toUInt64.toNat = s := by
    change s % (2^64) = s
    exact Nat.mod_eq_of_lt (by omega)
  have sub : (64-s.toUInt64).toNat = 64-s := by
    rw [UInt64.toNat_sub,sn]
    change (2^64 - s + 64) % 2^64 = _
    omega
  simp only [Flock.Sha512.rotr,UInt64.toNat_or,UInt64.toNat_shiftLeft,UInt64.toNat_shiftRight,
    Nat.testBit_or,Nat.testBit_shiftRight,Nat.testBit_mod_two_pow,Nat.testBit_shiftLeft,sn,sub,
    Nat.mod_eq_of_lt hs,decide_eq_true hi,Bool.true_and]
  by_cases h : s = 0
  · simp [h,Nat.mod_eq_of_lt hi]
  rw [Nat.mod_eq_of_lt (show 64-s < 64 by omega)]
  by_cases h' : i+s < 64
  · simp [show ¬64-s ≤ i by omega,Nat.mod_eq_of_lt (show s+i < 64 by omega),Nat.add_comm]
  · rw [Nat.testBit_lt_two_pow (show x.toNat < 2^(s+i) from
      Nat.lt_of_lt_of_le x.toNat_lt (Nat.pow_le_pow_right (by decide) (by omega)))]
    simp [show 64-s ≤ i by omega,show i-(64-s) = (i+s)%64 by omega]

def swapIndex (n : Nat) (m : UInt64) (i : Nat) :=
  if m.toNat.testBit i then n+i else (i+(64-n))%64

theorem swap_bit (x : UInt64) (n : Nat) (hn : 0 < n) (hn' : n < 64) (m : UInt64)
    (paired : ∀ i : Fin 64, m.toNat.testBit ((i.val+(64-n))%64) = !m.toNat.testBit i.val)
    (i : Nat) (hi : i < 64) :
    (swapWord x n m).toNat.testBit i = x.toNat.testBit (swapIndex n m i) := by
  have sn : n.toUInt64.toNat = n := by
    change n % (2^64) = n
    exact Nat.mod_eq_of_lt (by omega)
  rw [swapWord, UInt64.toNat_xor, Nat.testBit_xor,rot_bit _ _ (by omega) _ hi,
    UInt64.toNat_and,UInt64.toNat_and,Nat.testBit_and,Nat.testBit_and,
    UInt64.toNat_shiftRight,Nat.testBit_shiftRight,sn,Nat.mod_eq_of_lt hn',paired ⟨i,hi⟩]
  cases h : m.toNat.testBit i <;> simp [swapIndex,h]

/-- The bit index of a byte in a word with reversed byte order. -/
def reverseIndex (i : Nat) := 8*(7-i/8)+i%8

theorem rev_bit (x : UInt64) (i : Nat) (hi : i < 64) :
    (rev x).toNat.testBit i = x.toNat.testBit (reverseIndex i) := by
  have mid : ∀ j : Fin 64, swapIndex 16 0x0000ffff0000ffff j.val < 64 := by decide
  have pos : ∀ j : Fin 64, swapIndex 8 0x00ff00ff00ff00ff
      (swapIndex 16 0x0000ffff0000ffff ((j.val+32)%64)) = reverseIndex j.val := by decide
  unfold rev
  erw [rot_bit _ 32 (by decide) i hi,
    swap_bit _ 16 (by decide) (by decide) 0x0000ffff0000ffff (by decide) ((i+32)%64) (by omega),
    swap_bit _ 8 (by decide) (by decide) 0x00ff00ff00ff00ff (by decide) _ (mid ⟨(i+32)%64,by omega⟩),pos ⟨i,hi⟩]

/-- SHA-512 stores byte zero at the high end of word zero.
The matrix counts from the low bit of that byte. -/
def messageBit {n : Nat} (xs : Fin n → UInt64) (i : Nat) : Bool :=
  if h : i / 64 < n then (xs ⟨_,h⟩).toNat.testBit (reverseIndex (i % 64)) else false

theorem messageBit_eq {n : Nat} (xs : Fin n → UInt64) :
    messageBit xs = bitAt (run (endian n) xs) := by
  funext i
  unfold messageBit bitAt
  split
  · rw [endian_eq,rev_bit _ _ (by omega)]
  · rfl

theorem endian_twice {n : Nat} (xs : Fin n → UInt64) :
    run (endian n) (run (endian n) xs) = xs := by
  funext i
  rw [endian_eq,endian_eq]
  apply UInt64.toNat_inj.mp
  apply Nat.eq_of_testBit_eq
  intro b
  by_cases hb : b < 64
  · rw [rev_bit _ b hb,rev_bit _ _ (by unfold reverseIndex; omega)]
    rw [show reverseIndex (reverseIndex b) = b by unfold reverseIndex; omega]
  · have bound (x : UInt64) : x.toNat.testBit b = false :=
      Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le x.toNat_lt (Nat.pow_le_pow_right (by decide) (by omega)))
    rw [bound,bound]

/-- Bit i of the mask is the inner product of row i with the salt, for all
512 rows, all 1536-bit salts and arbitrary keys in little-endian words. -/
theorem mask_bit (key : Fin 32 → UInt64) (salt : Fin 24 → UInt64) (i : Nat) (hi : i < 512) :
    messageBit (run (mask key) salt) i =
      (List.range 1536).foldl (fun a j => a ^^ (bitAt key (i+j) && messageBit salt j)) false := by
  obtain ⟨out,eq,bits⟩ := mask_product key salt
  rw [messageBit_eq,eq,endian_twice,messageBit_eq salt]
  have h := bits ⟨i/64,by omega⟩ (i%64) (by omega)
  simp only [Nat.div_add_mod] at h
  unfold bitAt at *
  rw [dite_eq_left (by omega)]
  exact h

open Sha512

theorem leafWith_run (p : Params) {n : Nat} (first : Code (axis n) Digest) (row : Fin n → UInt64) (s : Fin 24 → UInt64) :
    run (leafWith p first) (Sum.elim row s) =
    let x := run first row
    let b := run (each 8 Word64.xor) (Sum.elim x (run (mask p.key) s))
    let t := Program.feed (Wiring.reshape (Block.sum Salt) (axis 40) (by decide)) (Sum.elim p.saltPrefix s)
    let c := run (hash p.k p.iv 40) t
    run (hash p.k p.iv 32) (Program.feed
      (Wiring.reshape (Block.sum (Digest.sum Digest)) (axis 32) (by decide)) (Sum.elim p.leafPrefix (Sum.elim b c))) := by
  unfold leafWith
  generalize hash p.k p.iv 40 = b
  generalize hash p.k p.iv 32 = c
  generalize mask p.key = m
  unfold run
  simp only [Program.run_let,Program.run_ret]
  simp only [Program.inputs_pair,Program.inputs_left,Program.inputs_right,Program.inputs_id,Sum.elim_inl,Sum.elim_inr]
  simp only [← run.eq_def,constants_eq]

end Constructions.Common.Hm96
