module

public import Proofs.Constructions.PoUB.Relation
public import Proofs.Constructions.PoUB.Decode
public import Proofs.Constructions.Binding
public import Proofs.Flock.Bytes
public import Properties.Pous.MemoryAttester

/-!
# PoUB (P2): the close is the attester's, or a forgery or a collision

`ops_of_close`: an accepted log's requests are those of a log the attester closed, or the log holds a `CloseBreak`.
`coin_of_close`: a coin an accepted log releases at a window's close is the attester's, or the log holds a `CloseBreak`: an
LMS forgery, or a SHA-512 collision between what the two closes hash. The close signs the lines' bytes; `Decode.lean` ties
them to the requests the replay reads.
-/

@[expose] public section

set_option autoImplicit false

namespace Verity.Constructions.PoUB

open _root_.Poub _root_.Poub.P2Protocol Properties.Certifier.Bytes Merkle

/-- The closes the memory attester signed: under each key, each close's case head and log. -/
abbrev Closes := ByteArray → List (ByteArray × Array Line)

/-- `P2Close.chainOf` over a list: the head, then each line's bytes. -/
def chainL (l : List ByteArray) : ByteArray :=
  l.foldl (fun h x => Flock.Sha512.hash (h ++ MemoryAttester.field x)) (Flock.Sha512.hash (MemoryAttester.field P2Close.CLOSE_TAG))

/-- What a close over the case `head` with log `log` signs under the key identifier `I` and `session`. -/
def closeMessageOf (I session head : ByteArray) (log : Array Line) : Except String ByteArray :=
  P2Close.closeMessage I session log.size (chainL (head :: log.toList.map (·.bytes)))

/-- The strings `chainL l` hashes: the tag's field, and each step's previous digest and line. -/
def Steps (l : List ByteArray) (y : ByteArray) : Prop :=
  y = MemoryAttester.field P2Close.CLOSE_TAG ∨ ∃ l0 x r, l = l0 ++ x :: r ∧ y = chainL l0 ++ MemoryAttester.field x

/-- The strings a close over `head` and `log` hashes: its chain's steps and its message's pre-image. -/
def closeHashed (I session head : ByteArray) (log : Array Line) (y : ByteArray) : Prop :=
  Steps (head :: log.toList.map (·.bytes)) y ∨
    y = P2Close.rolePreimage I session (P2Close.closeRecord log.size (chainL (head :: log.toList.map (·.bytes))))

/-- **A break of the close, in the run's own data**: its signature verifies by the deployed LMS under a trusted key on a message
the attester signed under no close (a forgery), or under one whose strings collide with this log's under SHA-512. -/
def CloseBreak (p : Params) (c : Commitment) (S : Closes) (e : Evidence) : Prop :=
  let k := e.close
  ∃ m, P2Close.closeMessage (k.publicKey.extract 0 16) p.session k.lines k.chain = .ok m ∧ p.trusted.contains k.publicKey ∧
    MemoryAttester.Properties.LmsVerifies Lms.deployed k.publicKey m k.signature ∧
    ((∀ x ∈ S k.publicKey, closeMessageOf (k.publicKey.extract 0 16) p.session x.1 x.2 ≠ .ok m) ∨
      ∃ x ∈ S k.publicKey, closeMessageOf (k.publicKey.extract 0 16) p.session x.1 x.2 = .ok m ∧
        Collides (closeHashed (k.publicKey.extract 0 16) p.session (headOf p c) e.log)
          (closeHashed (k.publicKey.extract 0 16) p.session x.1 x.2))

/-- **The attester is faithful**: at each outcome, each close it signed is over decoded lines, and a coin a line
of it releases at window `t`'s close is its coin `coins t`. An honest attester meets it with its one log. -/
def Faithful {Ω : Type} (Ch : Ω → Closes) (coins : Ω → Fin 6 → ByteArray) : Prop :=
  ∀ ω pk x, x ∈ Ch ω pk → Decoded x.2 ∧
    ∀ (t : Fin 6) now coin, (∃ l ∈ x.2, l.op = .event (.close t now) (some coin)) → coin = coins ω t

theorem field_size (b : ByteArray) : (MemoryAttester.field b).size = 8 + b.size := by
  rw [MemoryAttester.field, ByteArray.size_append, be64_size]

theorem field_inj {a b : ByteArray} (h : MemoryAttester.field a = MemoryAttester.field b) : a = b := by
  have hs : a.size = b.size := by have := congrArg ByteArray.size h; rw [field_size, field_size] at this; omega
  exact (append_inj h (by rw [be64_size, be64_size])).2

theorem chainL_concat (l : List ByteArray) (x : ByteArray) :
    chainL (l ++ [x]) = Flock.Sha512.hash (chainL l ++ MemoryAttester.field x) := by
  unfold chainL; rw [List.foldl_append]; rfl

theorem chainL_size (l : List ByteArray) : (chainL l).size = 64 := by
  rcases List.eq_nil_or_concat l with rfl | ⟨l0, x, rfl⟩
  · exact hash_size _
  · rw [List.concat_eq_append, chainL_concat]; exact hash_size _

theorem steps_last (l : List ByteArray) (x : ByteArray) : Steps (l ++ [x]) (chainL l ++ MemoryAttester.field x) :=
  .inr ⟨l, x, [], rfl, rfl⟩

theorem steps_snoc {l : List ByteArray} {x y : ByteArray} (h : Steps l y) : Steps (l ++ [x]) y :=
  h.imp_right fun ⟨a, b, r, hl, hy⟩ => ⟨a, b, r ++ [x], by rw [hl]; simp, hy⟩

theorem tag_ne_step (l : List ByteArray) (x : ByteArray) :
    MemoryAttester.field P2Close.CLOSE_TAG ≠ chainL l ++ MemoryAttester.field x := by
  intro h
  have := congrArg ByteArray.size h
  rw [ByteArray.size_append, field_size, field_size, chainL_size,
    show P2Close.CLOSE_TAG.size = 36 by decide] at this
  omega

/-- **The chain binds its lines**: two lists with one chain are one, or their steps collide. -/
theorem chain_bind : ∀ (n : Nat) (l l' : List ByteArray), l.length + l'.length ≤ n → chainL l = chainL l' →
    l = l' ∨ Collides (Steps l) (Steps l') := by
  intro n
  induction n with
  | zero =>
    intro l l' hn _
    left
    rw [List.length_eq_zero_iff.1 (by omega : l.length = 0), List.length_eq_zero_iff.1 (by omega : l'.length = 0)]
  | succ n ih =>
    intro l l' hn h
    rcases List.eq_nil_or_concat l with rfl | ⟨l0, x, rfl⟩ <;>
      rcases List.eq_nil_or_concat l' with rfl | ⟨l0', x', rfl⟩ <;> simp only [List.concat_eq_append] at *
    · exact .inl (by first | rfl | trivial)
    · rw [chainL_concat] at h
      exact (eq_or_collides (X := Steps []) (Y := Steps (l0' ++ [x'])) (x := MemoryAttester.field P2Close.CLOSE_TAG)
        (Or.inl rfl) (steps_last l0' x') h).imp
        (fun e => absurd e (tag_ne_step _ _)) id
    · rw [chainL_concat] at h
      exact (eq_or_collides (X := Steps (l0 ++ [x])) (Y := Steps []) (y := MemoryAttester.field P2Close.CLOSE_TAG)
        (steps_last l0 x) (Or.inl rfl) h).imp
        (fun e => absurd e.symm (tag_ne_step _ _)) id
    · rw [chainL_concat, chainL_concat] at h
      rcases eq_or_collides (steps_last l0 x) (steps_last l0' x') h with e | b
      · obtain ⟨e1, e2⟩ := append_inj e (by rw [chainL_size, chainL_size])
        cases field_inj e2
        rcases ih l0 l0' (by simp at hn; omega) e1 with rfl | b
        · exact .inl rfl
        · exact .inr (b.mono (fun _ => steps_snoc) fun _ => steps_snoc)
      · exact .inr b

/-- What `closeRefusal`'s acceptance gives: a trusted key, the log's count and chain, and a signature that verifies. -/
theorem close_ok {p : Params} {head : ByteArray} {e : Evidence} (h : closeRefusal Lms.deployed p head e = none) :
    p.trusted.contains e.close.publicKey ∧ e.close.lines = e.log.size ∧
      e.close.chain = chainL (head :: e.log.toList.map (·.bytes)) ∧ (e.close.publicKey.extract 0 16).size = 16 ∧
      ∃ m, P2Close.closeMessage (e.close.publicKey.extract 0 16) p.session e.close.lines e.close.chain = .ok m ∧
        MemoryAttester.Properties.LmsVerifies Lms.deployed e.close.publicKey m e.close.signature := by
  unfold closeRefusal at h
  simp only at h
  split at h; · cases h
  split at h; · cases h
  split at h; · cases h
  rename_i h1 h2 h3
  simp only [Bool.not_eq_true', Bool.not_eq_false] at h1
  have h2 : e.close.lines = e.log.size := by simpa using h2
  have h3 : e.close.chain = P2Close.chainOf (#[head] ++ e.log.map (·.bytes)) :=
    have h3 : (e.close.chain == P2Close.chainOf (#[head] ++ e.log.map (·.bytes))) = true := by simpa [bne] using h3
    ByteArray.ext (beq_iff_eq.1 (show (e.close.chain.data == _) = true from h3))
  refine ⟨h1, h2, h3.trans (by rw [P2Close.chainOf, ← Array.foldl_toList]; simp [chainL]), ?_⟩
  split at h
  rotate_left; · cases h
  rename_i hv
  unfold MemoryAttester.lmsVerify at hv
  by_cases hk : e.close.publicKey.size ≠ 16 + Lms.deployed.N
  · simp [hk, pure, Except.pure] at hv
  have hk : e.close.publicKey.size = 16 + Lms.deployed.N := by simpa using hk
  have hI : (e.close.publicKey.extract 0 16).size = 16 := by simp [hk]
  simp only [hk, ne_eq, not_true_eq_false, ite_false, bind, Except.bind] at hv
  cases hσ : Lms.Signature.decode Lms.deployed e.close.signature with
  | error => simp [hσ] at hv
  | ok σ =>
    rw [hσ] at hv
    cases hm : MemoryAttester.memoryAttesterMessage (e.close.publicKey.extract 0 16) p.session
      (P2Close.closeRecord e.log.size e.close.chain) with
    | error => simp [hm] at hv
    | ok m =>
      rw [hm] at hv
      exact ⟨hI, m, by rw [P2Close.closeMessage, h2]; exact hm, σ, hσ, hv⟩

/-- **An accepted log is one its key's signer closed, or the close is broken**: where the close test passes and every log
closed under the close's key is of decoded lines, one of those logs has this log's requests, or there is a `CloseBreak`. -/
theorem ops_of_close {p : Params} {c : Commitment} {e : Evidence} {S : Closes} (hd : Decoded e.log)
    (hS : ∀ x ∈ S e.close.publicKey, Decoded x.2) (hr : closeRefusal Lms.deployed p (headOf p c) e = none)
    (hb : ¬ CloseBreak p c S e) :
    ∃ x ∈ S e.close.publicKey, e.log.toList.map (·.op) = x.2.toList.map (·.op) := by
  classical
  obtain ⟨htr, hlines, hchain, hI, m, hm, hv⟩ := close_ok hr
  have hs : ∃ x ∈ S e.close.publicKey, closeMessageOf (e.close.publicKey.extract 0 16) p.session x.1 x.2 = .ok m :=
    Classical.byContradiction fun hn => hb ⟨m, hm, htr, hv, .inl fun x hx he => hn ⟨x, hx, he⟩⟩
  obtain ⟨⟨h', log'⟩, hx, hm'⟩ := hs
  have hnc := fun hc => hb ⟨m, hm, htr, hv, .inr ⟨_, hx, hm', hc⟩⟩
  rw [closeMessageOf, P2Close.closeMessage, P2Close.memoryAttesterMessage_eq hI] at hm'
  rw [P2Close.closeMessage, P2Close.memoryAttesterMessage_eq hI, hlines, hchain] at hm
  have hpre := (eq_or_collides (X := closeHashed _ p.session (headOf p c) e.log) (Y := closeHashed _ p.session h' log')
    (.inr rfl) (.inr rfl) ((Except.ok.inj hm).trans (Except.ok.inj hm').symm)).resolve_right hnc
  have hrec := field_inj (append_inj hpre (by simp [ByteArray.size_append])).2
  have hch := (append_inj hrec (by simp [ByteArray.size_append, be64_size])).2
  rcases chain_bind _ _ _ le_rfl hch with hl | hc
  rotate_left
  · exact absurd (hc.mono (fun _ => .inl) fun _ => .inl) hnc
  obtain ⟨-, hl⟩ := List.cons.inj hl
  refine ⟨_, hx, List.ext_getElem (by simpa using congrArg List.length hl) fun i h1 h2 => ?_⟩
  have hb' := List.getElem_of_eq hl (by simpa using h1 : i < (e.log.toList.map (·.bytes)).length)
  simp only [List.getElem_map] at hb' ⊢
  obtain ⟨j, hs, hj⟩ := hd _ (Array.mem_toList_iff.1 (List.getElem_mem (by simpa using h1)))
  obtain ⟨j', hs', hj'⟩ := hS _ hx _ (Array.mem_toList_iff.1 (List.getElem_mem (by simpa using h2)))
  exact op_of_bytes hs hs' hj hj' hb'

/-- **A released coin is the attester's, or the close is broken**: where the close test passes and the attester is
faithful under the close's key, every coin the log releases at a close is its coin, or there is a `CloseBreak`. -/
theorem coin_of_close {p : Params} {c : Commitment} {e : Evidence} {S : Closes} {coins : Fin 6 → ByteArray}
    (hd : Decoded e.log)
    (hf : ∀ x ∈ S e.close.publicKey, Decoded x.2 ∧
      ∀ (t : Fin 6) now coin, (∃ l ∈ x.2, l.op = .event (.close t now) (some coin)) → coin = coins t)
    (hr : closeRefusal Lms.deployed p (headOf p c) e = none) (hb : ¬ CloseBreak p c S e) :
    ∀ (t : Fin 6) coin, Released e t coin → coin = coins t := by
  obtain ⟨x, hx, ops⟩ := ops_of_close hd (fun x hx => (hf x hx).1) hr hb
  intro t coin ⟨now, l, hl, hop⟩
  obtain ⟨l', hl', e'⟩ := List.mem_map.1 (ops ▸ List.mem_map_of_mem (f := fun l : Line => l.op) (Array.mem_toList_iff.2 hl))
  exact (hf x hx).2 t now coin ⟨l', Array.mem_toList_iff.1 hl', e'.trans hop⟩

end Verity.Constructions.PoUB
