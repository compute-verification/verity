/* Run a program on bits for one input, a byte a wire. `compiled.py` lays the definitions out for it.
   A definition is a row of numbers: its form, the wires in, the wires out, the wires a body holds at its end, then its fields. */
#include <string.h>
#include <stdint.h>
typedef int64_t n;
typedef uint8_t bit;
enum { PRIM, RET, LET, BRANCH, SCAN, ANNOTATE };
static const n *code, *start;
static bit *end;
static n gates;

/* Wires as (slices, then first, count, stride, rows, row stride for each). */
static bit *gather(const n *w, const bit *from, bit *to) {
  for (n k = *w++; k--; w += 5)
    for (n r = 0; r < w[3]; r++) {
      const bit *at = from + w[0] + r * w[4];
      if (w[2] == 1) { memcpy(to, at, w[1]); to += w[1]; }
      else for (n i = 0; i < w[1]; i++) *to++ = at[i * w[2]];
    }
  return to;
}

/* x holds the inputs, out takes the outputs, and free is unused memory. Gives 0, or 1 when memory runs out. */
static int run(n d, const bit *x, bit *out, bit *free) {
  for (;;) {
    const n *c = code + start[d];
    switch (c[0]) {
    case PRIM:
      gates++;
      switch (c[4]) {
      case 0: *out = 0; return 0;
      case 1: *out = 1; return 0;
      case 2: *out = !x[0]; return 0;
      case 3: *out = x[0] & x[1]; return 0;
      case 4: *out = x[0] ^ x[1]; return 0;
      }
      return 2;
    case ANNOTATE: d = c[4]; continue;
    case BRANCH: d = x[c[4]] ? c[5] : c[6]; continue;
    case SCAN: {
      n times = c[4], step = c[5], kept = c[6];
      const n *s = code + start[step];
      n item = s[1] - kept, made = s[2] - kept;
      bit *in = free, *got = in + s[1];
      free = got + s[2];
      if (free > end) return 1;
      memcpy(in, x, kept);
      for (n i = 0; i < times; i++) {
        memcpy(in + kept, x + kept + i * item, item);
        int bad = run(step, in, got, free);
        if (bad) return bad;
        memcpy(in, got, kept);
        memcpy(out + kept + i * made, got + kept, made);
      }
      memcpy(out, in, kept);
      return 0;
    }
    default: { /* a body: steps, then what it returns */
      bit *held = free, *at = held + c[1];
      free = held + c[3];
      if (free > end) return 1;
      memcpy(held, x, c[1]);
      while (c[0] == LET) {
        n inner = c[4];
        const n *e = code + start[inner];
        if (free + e[1] > end) return 1;
        gather(c + 6, held, free);
        int bad = run(inner, free, at, free + e[1]);
        if (bad) return bad;
        at += e[2];
        c = code + start[c[5]];
      }
      gather(c + 4, held, out);
      return 0;
    } }
  }
}

int execute(const n *c, const n *s, n d, const bit *x, bit *out, bit *memory, n size, n *count) {
  code = c; start = s; end = memory + size; gates = 0;
  int bad = run(d, x, out, memory);
  *count = gates;
  return bad;
}
