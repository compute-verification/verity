module

public import constructions.FlockTyped.Masked
public import constructions.FlockTyped.OpeningHidden

/-! The pads of one masked repetition: what each covers, in the deployed order; the prover's cover, which adds its pad
to every covered number of its response; and the verifier's reading, which holds each covered number as its form in the
pads. The ring switch's slices and the opening's numbers from the blinded word's claim on are numbers of E, never
covered. Level 0's lanes are the
typed schedule's, so wide-leaf statements at m = 32 to 35 are out of scope. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped

/-- What one pad of a repetition covers, in the deployed order: the zerocheck's rows ab and c, its rounds' two numbers,
    a, b and the repeated c; the lincheck's rounds' two numbers and its row; the opening's level-0 value, the four words
    of each level-0 lane message and the two words of each of the pair's sums e0, e1; the product pad h_ab; and the
    triple x, y, w. -/
inductive Slot (S : Constraints) where
  | rowAB (i : Fin 64)
  | rowC (i : Fin 64)
  | round (j : Fin (S.m - 6)) (t : Fin 2)
  | a
  | b
  | c
  | lincheckRound (j : Fin (S.kLog - 6)) (t : Fin 2)
  | row (i : Fin 64)
  | value
  | lane (j : Fin (firstLanes S.m)) (t : Fin 4)
  | hiding (i : Fin 2) (t : Fin 2)
  | product
  | x
  | y
  | w

/-- The pads of one repetition: 2(m − 6) + 2(kLog − 6) + 4·k0 + 204, k0 level 0's lanes. -/
def padCount (S : Constraints) : Nat := 2 * (S.m - 6) + 2 * (S.kLog - 6) + 4 * firstLanes S.m + 204

/-- A slot's pad, its position in the deployed order. -/
def Slot.index {S : Constraints} : Slot S → Fin (padCount S)
  | .rowAB i => ⟨i, by unfold padCount; omega⟩
  | .rowC i => ⟨64 + i, by unfold padCount; omega⟩
  | .round j t => ⟨128 + 2 * j + t, by unfold padCount; omega⟩
  | .a => ⟨128 + 2 * (S.m - 6), by unfold padCount; omega⟩
  | .b => ⟨129 + 2 * (S.m - 6), by unfold padCount; omega⟩
  | .c => ⟨130 + 2 * (S.m - 6), by unfold padCount; omega⟩
  | .lincheckRound j t => ⟨131 + 2 * (S.m - 6) + 2 * j + t, by unfold padCount; omega⟩
  | .row i => ⟨131 + 2 * (S.m - 6) + 2 * (S.kLog - 6) + i, by unfold padCount; omega⟩
  | .value => ⟨195 + 2 * (S.m - 6) + 2 * (S.kLog - 6), by unfold padCount; omega⟩
  | .lane j t => ⟨196 + 2 * (S.m - 6) + 2 * (S.kLog - 6) + 4 * j + t, by unfold padCount; omega⟩
  | .hiding i t => ⟨196 + 2 * (S.m - 6) + 2 * (S.kLog - 6) + 4 * firstLanes S.m + 2 * i + t, by unfold padCount; omega⟩
  | .product => ⟨200 + 2 * (S.m - 6) + 2 * (S.kLog - 6) + 4 * firstLanes S.m, by unfold padCount; omega⟩
  | .x => ⟨201 + 2 * (S.m - 6) + 2 * (S.kLog - 6) + 4 * firstLanes S.m, by unfold padCount; omega⟩
  | .y => ⟨202 + 2 * (S.m - 6) + 2 * (S.kLog - 6) + 4 * firstLanes S.m, by unfold padCount; omega⟩
  | .w => ⟨203 + 2 * (S.m - 6) + 2 * (S.kLog - 6) + 4 * firstLanes S.m, by unfold padCount; omega⟩

/-- **The free pads made honest**: h_ab is h_a·h_b and w is x·y; every other pad as drawn. -/
def closePads {E : Type} [Mul E] (S : Constraints) (h : Fin (padCount S) → E) : Fin (padCount S) → E := fun i =>
  if i = (Slot.product : Slot S).index then h (Slot.a : Slot S).index * h (Slot.b : Slot S).index
  else if i = (Slot.w : Slot S).index then h (Slot.x : Slot S).index * h (Slot.y : Slot S).index
  else h i

/-- A masked repetition's messages but the inner argument's: the first three phases' and the masked opening's, the
    numbers the pads cover in A. -/
structure MaskedMessages (Digest E A : Type) (S : Constraints) where
  (zerocheck : ZerocheckResponse A S)
  (lincheck : LincheckResponse A S)
  (ringSwitch : RingSwitchResponse E S)
  (opening : HiddenResponse Digest E A)

section over
variable {Digest E A B : Type} {S : Constraints}

/-- A number of K word by word through g. -/
def Wide.map (g : A → B) (v : Wide A) : Wide B := ⟨g v.c0, g v.c1⟩

variable (f : Slot S → A → B) (g : A → B)

/-- Level 0's lane message j: its four words through f at their slots, past the lanes through g. -/
def laneOver (j : Nat) (s : Said A) : Said B :=
  if h : j < firstLanes S.m then
    (⟨f (.lane ⟨j, h⟩ 0) s.1.c0, f (.lane ⟨j, h⟩ 1) s.1.c1⟩, ⟨f (.lane ⟨j, h⟩ 2) s.2.c0, f (.lane ⟨j, h⟩ 3) s.2.c1⟩)
  else (s.1.map g, s.2.map g)

/-- The masked opening's messages: level 0's value, its first message and those after its lane coins, and the pair's
    sums through f at their slots; every other number, sent in the clear, as it is. -/
def HiddenResponse.over (r : HiddenResponse Digest E A) : HiddenResponse Digest E B :=
  { r with
    value := f .value r.value
    first := laneOver f g 0 r.first
    lanes := r.lanes.mapIdx fun j s => laneOver f g (j + 1) s
    handOver := { r.handOver with
      e0 := ⟨f (.hiding 0 0) r.handOver.e0.c0, f (.hiding 0 1) r.handOver.e0.c1⟩
      e1 := ⟨f (.hiding 1 0) r.handOver.e1.c0, f (.hiding 1 1) r.handOver.e1.c1⟩ } }

/-- **A masked repetition's messages, slot by slot**: each covered number through f at its slot, a lane message past
    level 0's lanes through g; the ring switch's slices and the opening's clear numbers as they are. -/
def MaskedMessages.over (m : MaskedMessages Digest E A S) : MaskedMessages Digest E B S :=
  ⟨⟨fun i => f (.rowAB i) (m.zerocheck.rowAB i), fun i => f (.rowC i) (m.zerocheck.rowC i),
      fun j => (f (.round j 0) (m.zerocheck.rounds j).1, f (.round j 1) (m.zerocheck.rounds j).2),
      f .a m.zerocheck.a, f .b m.zerocheck.b⟩,
    ⟨fun j => (f (.lincheckRound j 0) (m.lincheck.rounds j).1, f (.lincheckRound j 1) (m.lincheck.rounds j).2),
      fun i => f (.row i) (m.lincheck.row i)⟩,
    m.ringSwitch, m.opening.over f g⟩

end over

section read
variable {Digest E : Type} [Add E] [Mul E] [Zero E] [OfNat E 1] {S : Constraints}

/-- **The prover's cover**: every covered number of one repetition's messages with its pad added. -/
def cover (h : Fin (padCount S) → E) (m : MaskedMessages Digest E E S) : MaskedMessages Digest E E S :=
  m.over (fun s x => x + h s.index) id

/-- **The verifier's reading**: a covered number as its form, received at its pad; every other as a constant. -/
def read (m : MaskedMessages Digest E E S) : MaskedMessages Digest E (Affine E (padCount S)) S :=
  m.over (fun s x => Affine.received x s.index) Affine.clear

/-- A repetition's forms evaluated at the pads h. -/
def MaskedMessages.eval (h : Fin (padCount S) → E) (m : MaskedMessages Digest E (Affine E (padCount S)) S) :
    MaskedMessages Digest E E S :=
  m.over (fun _ a => a.eval h) (Affine.eval · h)

end read

end Constructions.FlockTyped
