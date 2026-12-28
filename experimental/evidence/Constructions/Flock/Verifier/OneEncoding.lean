import evidence.Constructions.Flock.Session
import evidence.Constructions.Flock.Verifier.ProofLayout

/-! A plain proof file the layout reads is the one encoding of its proof:
    every byte is read, and every length, tag and nonce is fixed or kept.
    So the deployed comparison with that encoding is a test of the last byte. -/
set_option autoImplicit false
namespace Verity.Flock.Argument.Verifier
open _root_.Flock
open _root_.Flock.Reader (M)
open Verity.Local

section Words
theorem le64_bytes (x : UInt64) : le64 x = ⟨#[(x >>> 0).toUInt8,(x >>> 8).toUInt8,(x >>> 16).toUInt8,(x >>> 24).toUInt8,
    (x >>> 32).toUInt8,(x >>> 40).toUInt8,(x >>> 48).toUInt8,(x >>> 56).toUInt8]⟩ := by
  simp [le64,Std.Legacy.Range.forIn_eq_forIn_range',List.range',ByteArray.emptyWithCapacity,Id.run]
  rfl

theorem le32_bytes (x : UInt32) : le32 x = ⟨#[(x >>> 0).toUInt8,(x >>> 8).toUInt8,(x >>> 16).toUInt8,(x >>> 24).toUInt8]⟩ := by
  simp [le32,Std.Legacy.Range.forIn_eq_forIn_range',List.range',ByteArray.emptyWithCapacity,Id.run]
  rfl

/-- Two bytes are equal when their bits are. -/
macro "same_bits" : tactic => `(tactic| (
  apply UInt8.toBitVec_inj.mp
  apply BitVec.eq_of_getLsbD_eq
  intro i below
  have : i = 0 ∨ i = 1 ∨ i = 2 ∨ i = 3 ∨ i = 4 ∨ i = 5 ∨ i = 6 ∨ i = 7 := by omega
  rcases this with h|h|h|h|h|h|h|h <;> subst h <;> simp))

theorem get_extract (b : ByteArray) (o n i : Nat) (h : o + n ≤ b.size) (lt : i < (b.extract o (o+n)).size) :
    (b.extract o (o+n))[i] = b.get! (o+i) := by
  have : o + i < b.size := by rw [ByteArray.size_extract] at lt; omega
  rw [ByteArray.getElem_extract]
  simp [ByteArray.get!,ByteArray.getElem_eq_getElem_data,this]

theorem one_byte (b : ByteArray) (o : Nat) (h : o + 1 ≤ b.size) : (⟨#[b.get! o]⟩ : ByteArray) = b.extract o (o+1) := by
  apply ByteArray.ext_getElem
  · rw [ByteArray.size_extract]; show 1 = _; omega
  · intro i lt lt'
    rw [get_extract _ _ 1 i h lt']
    obtain rfl : i = 0 := Nat.lt_one_iff.mp lt
    rfl

theorem le64_read (b : ByteArray) (o : Nat) (h : o + 8 ≤ b.size) : le64 (u64OfLE b o) = b.extract o (o+8) := by
  have word : u64OfLE b o = (b.get! o).toUInt64 ||| (b.get! (o+1)).toUInt64 <<< 8 ||| (b.get! (o+2)).toUInt64 <<< 16 |||
      (b.get! (o+3)).toUInt64 <<< 24 ||| (b.get! (o+4)).toUInt64 <<< 32 ||| (b.get! (o+5)).toUInt64 <<< 40 |||
      (b.get! (o+6)).toUInt64 <<< 48 ||| (b.get! (o+7)).toUInt64 <<< 56 := by
    simp [u64OfLE,Std.Legacy.Range.forIn_eq_forIn_range',List.range',Id.run]
    rfl
  rw [word,le64_bytes]
  apply ByteArray.ext_getElem
  · rw [ByteArray.size_extract]; show 8 = _; omega
  · intro i lt lt'
    rw [get_extract b o 8 i h lt']
    have : i < 8 := lt
    have : i = 0 ∨ i = 1 ∨ i = 2 ∨ i = 3 ∨ i = 4 ∨ i = 5 ∨ i = 6 ∨ i = 7 := by omega
    rcases this with h|h|h|h|h|h|h|h <;> subst h <;> simp only [ByteArray.getElem_eq_getElem_data] <;>
      simp only [List.getElem_toArray,List.getElem_cons_zero,List.getElem_cons_succ,Nat.add_zero] <;> same_bits

theorem le32_read (b : ByteArray) (o : Nat) (h : o + 4 ≤ b.size) : le32 (u32OfLE b o) = b.extract o (o+4) := by
  have word : u32OfLE b o = (b.get! o).toUInt32 ||| (b.get! (o+1)).toUInt32 <<< 8 ||| (b.get! (o+2)).toUInt32 <<< 16 |||
      (b.get! (o+3)).toUInt32 <<< 24 := by
    simp [u32OfLE,Std.Legacy.Range.forIn_eq_forIn_range',List.range',Id.run]
    rfl
  rw [word,le32_bytes]
  apply ByteArray.ext_getElem
  · rw [ByteArray.size_extract]; show 4 = _; omega
  · intro i lt lt'
    rw [get_extract b o 4 i h lt']
    have : i < 4 := lt
    have : i = 0 ∨ i = 1 ∨ i = 2 ∨ i = 3 := by omega
    rcases this with h|h|h|h <;> subst h <;> simp only [ByteArray.getElem_eq_getElem_data] <;>
      simp only [List.getElem_toArray,List.getElem_cons_zero,List.getElem_cons_succ,Nat.add_zero] <;> same_bits

theorem f128_bytes (lo hi : UInt64) : F128.toBytes ⟨lo,hi⟩ = le64 lo ++ le64 hi := by
  rw [le64_bytes,le64_bytes]
  rfl
end Words

/-- From r to r' the reader took the bytes b. -/
structure Took (r r' : Reader) (b : ByteArray) : Prop where
  data : r'.data = r.data
  forward : r.pos ≤ r'.pos
  inside : r'.pos ≤ r.data.size
  bytes : r.data.extract r.pos r'.pos = b

theorem Took.trans {r s t : Reader} {b c : ByteArray} (h : Took r s b) (g : Took s t c) : Took r t (b ++ c) := by
  refine ⟨g.data.trans h.data,Nat.le_trans h.forward g.forward,h.data ▸ g.inside,?_⟩
  rw [ByteArray.extract_eq_extract_append_extract s.pos h.forward g.forward,h.bytes,← g.bytes,h.data]

/-- A read that succeeds took f of what it returns. -/
def Spells {α : Type} (x : M α) (f : α → ByteArray) : Prop :=
  ∀ r a r', x.run r = .ok (a,r') → r.pos ≤ r.data.size → Took r r' (f a)

section Reads
variable {α β : Type}

theorem read_bind {x : M α} {f : α → M β} {r r' : Reader} {b : β} (h : (x >>= f).run r = .ok (b,r')) :
    ∃ a s, x.run r = .ok (a,s) ∧ (f a).run s = .ok (b,r') := by
  rw [StateT.run_bind] at h
  obtain ⟨⟨a,s⟩,first,h⟩ := bind_ok h
  exact ⟨a,s,first,h⟩

theorem read_pure {a b : α} {r r' : Reader} (h : (pure a : M α).run r = .ok (b,r')) : a = b ∧ r = r' := by
  cases h
  exact ⟨rfl,rfl⟩

theorem took_none {r : Reader} (h : r.pos ≤ r.data.size) : Took r r .empty :=
  ⟨rfl,Nat.le_refl _,h,ByteArray.extract_same⟩

theorem need_ok {n : Nat} {r r' : Reader} {u : Unit} (h : (Reader.need n).run r = .ok (u,r')) :
    r.pos + n ≤ r.data.size ∧ r' = r := by
  unfold Reader.need at h
  obtain ⟨a,s,got,h⟩ := read_bind h
  cases got
  split at h
  · cases h
  · cases h
    exact ⟨by omega,rfl⟩

/-- A primitive read of n bytes. -/
theorem took_next {n : Nat} {r : Reader} (h : r.pos + n ≤ r.data.size) :
    Took r { r with pos := r.pos + n } (r.data.extract r.pos (r.pos+n)) := ⟨rfl,Nat.le_add_right _ _,h,rfl⟩

theorem u64_spells : Spells Reader.u64 le64 := by
  intro r a r' h _
  obtain ⟨_,s,first,rest⟩ := read_bind h
  obtain ⟨fits,rfl⟩ := need_ok first
  cases rest
  rw [le64_read _ _ fits]
  exact took_next fits

theorem u32_spells : Spells Reader.u32 le32 := by
  intro r a r' h _
  obtain ⟨_,s,first,rest⟩ := read_bind h
  obtain ⟨fits,rfl⟩ := need_ok first
  cases rest
  rw [le32_read _ _ fits]
  exact took_next fits

theorem u8_spells : Spells Reader.u8 fun x => ⟨#[x]⟩ := by
  intro r a r' h _
  obtain ⟨_,s,first,rest⟩ := read_bind h
  obtain ⟨fits,rfl⟩ := need_ok first
  cases rest
  show Took s _ ⟨#[s.data.get! s.pos]⟩
  rw [one_byte _ _ fits]
  exact took_next fits

theorem bytes_spells (n : Nat) : Spells (Reader.bytes n) id := by
  intro r a r' h _
  obtain ⟨_,s,first,rest⟩ := read_bind h
  obtain ⟨fits,rfl⟩ := need_ok first
  cases rest
  exact took_next fits

theorem Spells.andThen {x : M α} {f : α → M β} {b : α → ByteArray} {g : β → ByteArray} (h : Spells x b)
    (k : ∀ a r c r', (f a).run r = .ok (c,r') → r.pos ≤ r.data.size → ∃ e, Took r r' e ∧ b a ++ e = g c) :
    Spells (x >>= f) g := by
  intro r c r' e start
  obtain ⟨a,s,first,e⟩ := read_bind e
  have one := h r a s first start
  obtain ⟨e',two,same⟩ := k a s c r' e (one.data ▸ one.inside)
  exact same ▸ one.trans two

/-- A result made from what was read. -/
theorem Spells.make {x : M α} {f : α → β} {b : α → ByteArray} {g : β → ByteArray} (h : Spells x b)
    (same : ∀ a, b a = g (f a)) : Spells (do return f (← x)) g :=
  h.andThen fun a r c r' e start => by
    obtain ⟨rfl,rfl⟩ := read_pure e
    exact ⟨_,took_none start,by rw [← same,ByteArray.append_empty]⟩

theorem Spells.pair {x : M α} {y : M β} {f : α → ByteArray} {g : β → ByteArray} (h : Spells x f) (k : Spells y g) :
    Spells (do let a ← x; let b ← y; return (a,b)) fun p => f p.1 ++ g p.2 :=
  h.andThen fun a r c r' e start => by
    obtain ⟨b,s,second,e⟩ := read_bind e
    obtain ⟨rfl,rfl⟩ := read_pure e
    exact ⟨_,k _ _ _ second start,rfl⟩

theorem f128_spells : Spells Reader.f128 F128.toBytes :=
  u64_spells.andThen fun lo r c r' e start => by
    obtain ⟨hi,s,second,e⟩ := read_bind e
    obtain ⟨rfl,rfl⟩ := read_pure e
    exact ⟨_,u64_spells _ _ _ second start,(f128_bytes lo hi).symm⟩

theorem f256_spells : Spells Reader.f256 Wire.wF256 :=
  f128_spells.andThen fun c0 r c r' e start => by
    obtain ⟨c1,s,second,e⟩ := read_bind e
    obtain ⟨rfl,rfl⟩ := read_pure e
    exact ⟨_,f128_spells _ _ _ second start,rfl⟩

/-- A test after a read. -/
theorem refusal {c : Prop} [Decidable c] {why : String} {r r' : Reader} {u : Unit}
    (h : (if c then throw why else pure () : M Unit).run r = .ok (u,r')) : ¬c ∧ r = r' := by
  split at h
  · cases h
  · exact ⟨by assumption,(read_pure h).2⟩

theorem zero_spells (why : String) : Spells (Read.zero why).run le64 := by
  refine u64_spells.andThen fun n r c r' e start => ?_
  rw [refuse] at e
  obtain ⟨_,s,test,e⟩ := read_bind e
  obtain ⟨_,rfl⟩ := refusal test
  obtain ⟨rfl,rfl⟩ := read_pure e
  exact ⟨_,took_none start,ByteArray.append_empty⟩

/-- A nonce that must be 0 is written as 0. -/
theorem zero_spells_zero (why : String) : Spells (Read.zero why).run fun _ => Wire.wLen 0 := by
  refine u64_spells.andThen fun n r c r' e start => ?_
  rw [refuse] at e
  obtain ⟨_,s,test,e⟩ := read_bind e
  obtain ⟨zero,rfl⟩ := refusal test
  obtain ⟨rfl,rfl⟩ := read_pure e
  obtain rfl : n = 0 := by simpa using zero
  exact ⟨_,took_none start,ByteArray.append_empty⟩

theorem none_spells (what : String) : Spells (none_ what).run fun _ => Wire.wLen 0 := by
  refine u64_spells.andThen fun n r c r' e start => ?_
  obtain ⟨zero,rfl⟩ := refusal e
  obtain rfl : n = 0 := UInt64.toNat_inj.mp (by simpa using zero)
  exact ⟨_,took_none start,ByteArray.append_empty⟩

theorem list_spells {f : α → ByteArray} (item : Nat → M α) (each : ∀ i, Spells (item i) f) (l : List Nat) (xs ys : Array α)
    (r r' : Reader) (h : (l.foldlM (fun s i => oneMore (item i) s) xs).run r = .ok (ys,r')) (start : r.pos ≤ r.data.size) :
    ys.size = xs.size + l.length ∧
      ∃ b, Took r r' b ∧ ∀ c, ys.foldl (fun b x => b ++ f x) c = xs.foldl (fun b x => b ++ f x) c ++ b := by
  induction l generalizing xs r with
  | nil =>
    obtain ⟨rfl,rfl⟩ := read_pure h
    exact ⟨rfl,_,took_none start,fun _ => ByteArray.append_empty.symm⟩
  | cons i l ih =>
    rw [List.foldlM_cons] at h
    obtain ⟨zs,s,first,h⟩ := read_bind h
    obtain ⟨a,s,read,first⟩ := read_bind first
    obtain ⟨rfl,rfl⟩ := read_pure first
    have one := each i r a s read start
    obtain ⟨size,b,two,spelled⟩ := ih _ s h (one.data ▸ one.inside)
    refine ⟨by rw [size,Array.size_push,List.length_cons]; omega,_,one.trans two,fun c => ?_⟩
    rw [spelled c,Array.foldl_push,ByteArray.append_assoc]
end Reads

section Layouts
variable (sh : Shape)

theorem spells_list {a : Item} {f : a.type → ByteArray} (total short : Nat) (what : String) (item : Nat → Layout a)
    (each : ∀ i, Spells (item i).run f) : Spells (Layout.list total short what item).run (Wire.wVec f) := by
  intro r xs r' h start
  obtain ⟨_,s,length,h⟩ := read_bind h
  obtain ⟨n,t,read,length⟩ := read_bind length
  obtain ⟨fits,rfl⟩ := refusal length
  have one := u64_spells r n t read start
  obtain ⟨size,b,two,spelled⟩ := list_spells _ each _ _ _ _ _ h (one.data ▸ one.inside)
  have total : xs.size = n.toNat := by
    have : n.toNat + short = total := by simpa using fits
    simp at size
    omega
  have : Wire.wVec f xs = le64 n ++ b := by
    rw [Wire.wVec,spelled,total]
    simp [Wire.wLen]
  rw [this]
  exact one.trans two

theorem spells_exactly {a : Item} {f : a.type → ByteArray} (n : Nat) (what : String) {x : Layout a}
    (h : Spells x.run f) :
    Spells (exactly n what x).run (Wire.wVec f) := spells_list n 0 what _ fun _ => h

theorem spells_both {a b : Item} {x : Layout a} {y : Layout b} {f : a.type → ByteArray} {g : b.type → ByteArray}
    (h : Spells x.run f) (k : Spells y.run g) : Spells (x ⋆ y).run fun p => f p.1 ++ g p.2 := h.pair k

theorem spells_as {a b : Item} {x : Layout a} {f : a.type → ByteArray} (name : String) (make : a.type → b.type)
    (g : b.type → ByteArray) (h : Spells x.run f) (same : ∀ a, f a = g (make a)) : Spells (Layout.as name make x).run g :=
  h.make same

theorem digest_spells : Spells (digest sh).run id := bytes_spells _

theorem nonces_spells (n : Nat) (each what : String) : Spells (nonces n each what).run (Wire.wVec le64) :=
  spells_exactly n what (zero_spells _)

def lanesBytes : Option UInt64 → ByteArray
  | none => ByteArray.mk #[0]
  | some x => ByteArray.mk #[1] ++ le64 x

theorem lanes_spells (bad : String) : Spells (Layout.option (.tag none bad) .u64).run lanesBytes := by
  intro r x r' h start
  obtain ⟨set,s,tag,h⟩ := read_bind h
  obtain ⟨t,u,byte,tag⟩ := read_bind tag
  have one := u8_spells r t u byte start
  split at tag
  · obtain ⟨rfl,rfl⟩ := read_pure tag
    obtain ⟨rfl,rfl⟩ := read_pure h
    exact one
  · obtain ⟨rfl,rfl⟩ := read_pure tag
    rw [ite_eq_left rfl,map_eq_pure_bind] at h
    obtain ⟨n,w,read,h⟩ := read_bind h
    obtain ⟨rfl,rfl⟩ := read_pure h
    exact one.trans (u64_spells _ _ _ read (one.data ▸ one.inside))
  · cases tag

theorem salts_spells (q : Nat) : Spells (saltsLayout sh q).run (Wire.wSalts sh) := by
  unfold saltsLayout Wire.wSalts
  cases sh.saltLen with
  | none =>
    intro r x r' h start
    obtain ⟨rfl,rfl⟩ := read_pure h
    exact took_none start
  | some n =>
    cases n with
    | zero => exact spells_as _ _ _ (none_spells _) fun _ => rfl
    | succ n => exact spells_exactly _ _ (bytes_spells _)

theorem opened_spells (l : Level) (width : Nat) : Spells (openedLayout sh l width).run (Wire.wLevel sh) :=
  spells_as _ _ _ (spells_both (spells_exactly _ _ (spells_exactly _ _ f128_spells))
    (spells_both (spells_exactly _ _ (digest_spells sh)) (salts_spells sh _))) fun _ => ByteArray.append_assoc.symm

theorem cap_spells (i : Nat) (what : String) : Spells (capLayout sh i what).run (Wire.wVec id) :=
  spells_exactly _ _ (digest_spells sh)

theorem pair_spells {a : Item} {x : Layout a} {f : a.type → ByteArray} (n : Nat) (what : String) (h : Spells x.run f) :
    Spells (exactly n what (x ⋆ x)).run (Wire.wVec fun p => f p.1 ++ f p.2) := spells_exactly n what (spells_both h h)

/-- What a plain file holds before its last byte is the proof's encoding. -/
theorem proof_spells : Spells (proofLayout sh 0).run (Wire.wProof sh) := by
  have params : Spells paramsLayout.run Wire.wParams :=
    spells_as _ _ _ (spells_both u64_spells (spells_both u64_spells (spells_both u64_spells (spells_both u32_spells
      (spells_both (lanes_spells _) u32_spells))))) fun (_,_,_,_,lanes,_) => by
        cases lanes <;> simp [Wire.wParams,lanesBytes,ByteArray.append_assoc]
  have el : Spells f128.run F128.toBytes := f128_spells
  have els : ∀ n what, Spells (exactly n what f128).run (Wire.wVec F128.toBytes) := fun n what => spells_exactly n what el
  have pairs : ∀ n what, Spells (exactly n what (f128 ⋆ f128)).run (Wire.wVec Wire.wPair) := fun n what =>
    spells_exactly n what (spells_both el el)
  have zerocheck : Spells (zerocheckLayout sh).run fun p => Wire.wVec F128.toBytes p.round1ab ++
      Wire.wVec F128.toBytes p.round1c ++ Wire.wVec Wire.wPair p.rounds ++ p.finalA.toBytes ++ p.finalB.toBytes ++
      p.finalC.toBytes ++ Wire.wLen 0 :=
    spells_as _ _ _ (spells_both (els _ _) (spells_both (els _ _) (spells_both (pairs _ _) (spells_both el (spells_both el
      (spells_both el (none_spells _))))))) fun _ => by simp only [ByteArray.append_assoc]
  have lincheck : Spells (lincheckLayout sh).run fun p => Wire.wVec Wire.wPair p.rounds ++ Wire.wVec F128.toBytes p.zPartial ++
      Wire.wLen 0 ++ Wire.wLen 0 :=
    spells_as _ _ _ (spells_both (pairs _ _) (spells_both (els _ _) (spells_both (none_spells _) (none_spells _))))
      fun _ => by simp only [ByteArray.append_assoc]
  have switch : Spells switchLayout.run fun v => Wire.wVec F128.toBytes v ++ Wire.wLen 0 :=
    spells_as _ _ _ (spells_both (els _ _) (zero_spells_zero _)) fun _ => rfl
  have last : ∀ l, Spells (finalLayout sh l).run fun p => Wire.wVec F128.toBytes p.yr ++
      Wire.wVec (Wire.wVec F128.toBytes) p.rows ++ Wire.wVec id p.siblings ++ Wire.wSalts sh p.salts := fun l =>
    spells_as _ _ _ (spells_both (els _ _) (spells_both (spells_exactly _ _ (els _ _))
      (spells_both (spells_exactly _ _ (digest_spells sh)) (salts_spells sh _)))) fun _ => by simp only [ByteArray.append_assoc]
  have ligerito : Spells (ligeritoLayout sh 0).run (Wire.wLigerito sh) :=
    spells_as _ _ _ (spells_both (cap_spells sh _ _) (spells_both (opened_spells sh _ _)
      (spells_both (spells_list _ _ _ _ fun i => cap_spells sh (i+1) _)
      (spells_both (spells_list _ _ _ _ fun i => opened_spells sh _ _) (spells_both (last _) (spells_both (none_spells _)
      (spells_both (spells_exactly _ _ (spells_both f256_spells f256_spells)) (spells_both (nonces_spells _ _ _)
      (spells_both (els _ _) (spells_both (none_spells _) (spells_both (nonces_spells _ _ _) (nonces_spells _ _ _))))))))))))
      fun _ => by simp only [Wire.wLigerito,ByteArray.append_assoc]
  exact spells_as _ _ _ (spells_both (cap_spells sh _ _) (spells_both params (spells_both zerocheck (spells_both lincheck
    (spells_both (spells_exactly _ _ switch) (spells_both (none_spells _) ligerito))))))
    fun _ => by simp only [Wire.wProof,ByteArray.append_assoc]
end Layouts

/-- The end of a plain file: one byte 0 after the layout's last. -/
def plainEnd (file : ByteArray) (p : Proof) (stop : Nat) : V Proof :=
  if stop = file.size then
    throw "zk_level0: the file ends without the `None` tag every deployed prover writes after a plain proof (upstream's form: --upstream-plain)"
  else if file[stop]! ≠ 0 then throw s!"zk_level0: tag {file[stop]!}, want 0: a plain proof carries no hiding messages"
  else if stop + 1 = file.size then pure p
  else throw s!"proof: the file has {file.size} bytes and its encoding ends at byte {stop + 1}"

/-- The deployed decoder is the layout's reader and a test of the last byte. -/
theorem decodeProof_run (sh : Shape) (file : ByteArray) : _root_.Flock.decodeProof sh file = (do
    let (p,r) ← (proofLayout sh 0).run.run ⟨file,0⟩
    plainEnd file p r.pos) := by
  unfold _root_.Flock.decodeProof
  rw [plain_run]
  unfold Reader.runPlain
  dsimp only
  generalize read : (proofLayout sh 0).run.run ⟨file,0⟩ = got
  cases got with
  | error e => rfl
  | ok a =>
    obtain ⟨p,r⟩ := a
    have took := proof_spells sh ⟨file,0⟩ p r read (Nat.zero_le _)
    have inside : r.pos ≤ file.size := took.inside
    have written : Wire.wProof sh p = file.extract 0 r.pos := took.bytes.symm
    simp only [ok_bind,plainEnd]
    by_cases stop : r.pos = file.size
    · have whole : Wire.wProof sh p = file := by rw [written,stop,ByteArray.extract_zero_size]
      have size : (Wire.proofFile sh p).size = file.size + 1 := by
        rw [Wire.proofFile,whole,ByteArray.size_append]; rfl
      simp only [stop,↓reduceIte]
      rw [ite_eq_right fun same => by rw [same] at size; omega]
      simp only [fileMismatch,size,BEq.rfl,↓reduceIte]
      rfl
    · simp only [stop,↓reduceIte]
      by_cases tag : file[r.pos]! ≠ 0
      · simp only [tag,ne_eq,not_false_eq_true,↓reduceIte]
        rfl
      · simp only [tag,↓reduceIte]
        by_cases last : r.pos + 1 = file.size
        · simp only [last,↓reduceIte]
          have zero : file[r.pos]! = 0 := by simpa using tag
          have : Wire.proofFile sh p = file := by
            have end_ : Wire.plainEnd = file.extract r.pos (r.pos+1) := by
              rw [← one_byte _ _ (by omega)]
              have : file.get! r.pos = file[r.pos]! := by
                rw [getElem!_pos file _ (by omega)]
                simp [ByteArray.get!,ByteArray.getElem_eq_getElem_data,show r.pos < file.size by omega]
              rw [this,zero]
              rfl
            rw [Wire.proofFile,written,end_,← ByteArray.extract_eq_extract_append_extract _ (Nat.zero_le _) (Nat.le_add_right _ 1),
              last,ByteArray.extract_zero_size]
          rw [ite_eq_left this]
          rfl
        · simp only [last,↓reduceIte]
          rfl

end Verity.Flock.Argument.Verifier
