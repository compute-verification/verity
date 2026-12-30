module

public import evidence.Proofs.Accounting.Enforced

@[expose] public section
set_option backward.privateInPublic true
set_option backward.privateInPublic.warn false

/- Lossless description of this transparent matrix format on the
   enforced set. It works even if the sample and salt vary arbitrarily.
   No inference about an unsampled equation or the cost of a MAC. -/
set_option autoImplicit false
namespace Verity.Matrix
open Accounting

/-- The low half of each frame, read from the physical delivery history. -/
def words (v : Grid) (g : Gate) : Bits 8 :=
  fun b => (v ⟨2*g.val,by omega⟩)[b.val]?.getD false

theorem read_word (d : Declaration) (g : Gate) :
    words (stream d) g = (Rows.decode (w := 8) (r := 8) (root d g)).value := by
  funext i
  simp only [words,slot_eq,List.getElem?_ofFn,dite_eq_left (show i.val < 16 by omega)]
  rfl

private theorem word_eq {d e : Declaration} {g : Gate} (same : recover d g = recover e g) :
    words (stream d) g = words (stream e) g := by
  rw [read_word,read_word]
  funext i
  simpa only [recover,unpack_byte] using congrArg (fun v => v.toBitVec.getLsbD i.val) same

private def skip (s : Request) (j : Fin 2) := pair (s.start + 2) j

private theorem covers (i t : Fin 4) :
    (∃ j, t = pair i j) ∨ ∃ j, t = pair (i+2) j := by revert i t; decide

private def inputsOf (s : Request) (j : Fin 8) :=
  words (stream s.declaration) (j.castAdd 8)

private def missing (s : Request) (j : Fin 2) :=
  let v := words (stream s.declaration)
  (v (raw (skip s j)),v (result (skip s j)))

private def description (s : Request) :=
  ((s.start,s.declaration.salt),inputsOf s,missing s)

/-- The two checked equations recover four output bytes. The other
    four are sent verbatim. Each input is described only once. -/
private theorem recover_words {s z : Request}
    (left : ∀ j, ¬M s.declaration (pair s.start j))
    (right : ∀ j, ¬M z.declaration (pair z.start j))
    (same : description s = description z) :
    words (stream s.declaration) = words (stream z.declaration) := by
  obtain ⟨choices,rest⟩ := Prod.mk.inj same
  obtain ⟨sample,salt⟩ := Prod.mk.inj choices
  obtain ⟨ins,other⟩ := Prod.mk.inj rest
  have outputs (t : Fin 4) :
      let v := words (stream s.declaration)
      let w := words (stream z.declaration)
      (v (raw t),v (result t)) = (w (raw t),w (result t)) := by
    intro v w
    rcases covers s.start t with ⟨j,h⟩ | ⟨j,h⟩
    · have equation (d : Declaration) (ok : ¬M d t) :
          (recover d (raw t),recover d (result t)) =
            Pearl.tile d.salt t (recover d ∘ source t) :=
        of_decide_eq_true ((check_iff d.salt t (recover d)).mpr (Classical.byContradiction ok))
      have u := equation s.declaration (h.symm ▸ left j)
      have v' := equation z.declaration (by rw [h,sample]; exact right j)
      have inputs : recover s.declaration ∘ source t = recover z.declaration ∘ source t := by
        funext i
        have eq := congrFun ins (Pearl.inputs t i)
        unfold inputsOf at eq
        rw [read_word,read_word] at eq
        exact congrArg byte eq
      rw [salt,inputs,← v'] at u
      exact Prod.ext (word_eq (Prod.mk.inj u).1) (word_eq (Prod.mk.inj u).2)
    · have e := congrFun other j
      unfold missing skip at e
      rw [← sample,← h] at e
      exact e
  funext g
  cases g using Fin.addCases (m := 8) (n := 8) with
  | left i => exact congrFun ins i
  | right i =>
    cases i using Fin.addCases (m := 4) (n := 4) with
    | left t => exact (Prod.mk.inj (outputs t)).1
    | right t =>
      rw [show Fin.natAdd 8 (Fin.natAdd 4 t) = result t by ext; simp [result]; omega]
      exact (Prod.mk.inj (outputs t)).2

variable {W : Type} {E : W → Prop} (s : W → Request)

/-- 8 input bytes, 4 unchecked output bytes, 8 salt bits, 2 sample bits. -/
theorem word_bound (ok : ∀ w, E w → ∀ j, ¬M (s w).declaration (pair (s w).start j)) :
    possibilities E (fun w => words (stream (s w).declaration)) (2^106) := by
  have index : possibilities E (fun w => (s w).start) 4 :=
    ⟨List.finRange 4,by simp,fun _ _ => List.mem_finRange _⟩
  have known := index.pair (bits E (fun w => (s w).declaration.salt))
  have ins := patterns E (fun w => inputsOf (s w)) (2^8) (fun _ => bits E _)
  have other := patterns E (fun w => missing (s w)) (2^8 * 2^8)
    (fun _ => (bits E _).pair (bits E _))
  exact (known.pair (ins.pair other)).determines
    (fun u v a b same => recover_words (ok u a) (ok v b) same)

private def allBlinds (d : Declaration) (g : Gate) : Bits 8 :=
  fun i => root d g (Fin.natAdd 8 i)

private def blinds (d : Declaration) :=
  (fun i : Fin 4 => allBlinds d ((i.castAdd 4).castAdd 8),
   fun i : Fin 8 => allBlinds d (Fin.natAdd 8 i))

private theorem restore_blinds {d : Declaration} {data : Store.Data}
    (pin : pinned (register data) d = true) :
    allBlinds d = Fin.addCases (m := 8) (n := 8) (motive := fun _ => Bits 8)
      (Fin.addCases (m := 4) (n := 4) (motive := fun _ => Bits 8)
        (blinds d).1 (fun _ _ => false)) (blinds d).2 := by
  funext g
  cases g using Fin.addCases (m := 8) (n := 8) with
  | right j => simp only [Fin.addCases_right,blinds]
  | left j =>
    cases j using Fin.addCases (m := 4) (n := 4) with
    | left i => simp [blinds]
    | right i =>
      simp only [Fin.addCases_left,Fin.addCases_right]
      funext b
      have eq := eq_of_beq (List.all_eq_true.mp (List.all_eq_true.mp pin i
        (List.mem_finRange _)) (Fin.natAdd 8 b) (List.mem_finRange _))
      simpa only [registeredInput,register,Rows.encode,get_ofFn,Fin.addCases_right,allBlinds] using eq

/-- Only the four registered frames have fixed blinding bytes. -/
theorem stream_bound (data : W → Store.Data)
    (pin : ∀ w, E w → pinned (register (data w)) (s w).declaration = true)
    (values : possibilities E (fun w => words (stream (s w).declaration)) (2^106)) :
    possibilities E (fun w => stream (s w).declaration) (2^202) := by
  have a := patterns E (fun w => (blinds (s w).declaration).1) (2^8) (fun _ => bits E _)
  have b := patterns E (fun w => (blinds (s w).declaration).2) (2^8) (fun _ => bits E _)
  apply (values.pair (a.pair b)).determines
  intro u v hu hv same
  obtain ⟨visible,rest⟩ := Prod.mk.inj same
  have pads : allBlinds (s u).declaration = allBlinds (s v).declaration := by
    rw [restore_blinds (pin u hu),restore_blinds (pin v hv),(Prod.mk.inj rest).1,(Prod.mk.inj rest).2]
  have roots : root (s u).declaration = root (s v).declaration := by
    funext g i
    cases i using Fin.addCases (m := 8) (n := 8) with
    | left j =>
      have h := congrFun visible g
      rw [read_word,read_word] at h
      exact congrFun h j
    | right j => exact congrFun (congrFun pads g) j
  funext t
  unfold stream
  rw [frames,frames,roots]

end Verity.Matrix
