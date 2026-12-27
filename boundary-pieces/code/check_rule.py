#!/usr/bin/env python3
"""Exhaustive check of the light-ray rule (section "The rule for the light rays"). Standard library only.

An event carries one letter a_i for each surface G_0 .. G_{m-1}:
    0, 1   not causally related to G_i, on the side of X_i / on the other side
    +, -   in the chronological future / past of G_i
Outputs:   W_k = 1 if letter k+1 is 0 and the run of ones ending at k has odd length;  W_* = 0 only if all letters are 1.
Weights:   a ray leaving G_i on side b in time direction s has weight 0 or 1, given by weight() below.

What is checked, for every word and every way in which the m+1 slices can lie above or below the event:
    ends      at an end inside U the outputs are the regions D_k that contain it, and W_* = 1; at an end in O all are 0
    launch    the four rays that leave one point have total weight 1
    payment   when a ray crosses slice k its weight drops by exactly the jump of output k, and no other slice changes it
    crossing  when two rays cross, the outgoing weights do not exceed the incoming ones
Nothing here uses the case distinction in the paper's proof. The slices are handled in parallel: a function of the
2^(m+1) slice positions is one integer with that many bits.
"""
import itertools
import sys

SIGNS = ("+", "-")
LETTERS = (0, 1, "+", "-")


def slice_masks(n):
    """full = all positions; above[k] = the positions in which slice k lies above the event."""
    size = 1 << n
    return (1 << size) - 1, [sum(1 << f for f in range(size) if f >> k & 1) for k in range(n)]


def outputs(a, odd_only=True):
    m = len(a)
    out = []
    for j in range(m):
        run = 0
        while run < m and a[(j - run) % m] == 1:
            run += 1
        out.append(int(a[(j + 1) % m] == 0 and (run % 2 == 1 if odd_only else run > 0)))
    return out + [int(any(c != 1 for c in a))]


def weight(i, b, s, a, full, above, reserve=True):
    """Weight of the ray of source i, side b, time direction s, as a bit mask over slice positions. a[i] is not read."""
    m = len(a)
    ahead = lambda k: above[k] if s == "+" else full & ~above[k]
    run = 0
    while run < m - 1 and a[(i - 1 - run) % m] == 1:
        run += 1
    if (b + run) % 2 == 0:
        return 0                                       # idle
    if b == 0:
        return ahead((i - 1) % m)
    for d in range(1, m):                              # first letter after i that is not 1
        c = a[(i + d) % m]
        if c == 0:
            return ahead((i + d - 1) % m)
        if c in SIGNS:
            return full if (c != s and reserve) else 0
    return ahead(m)                                    # all other letters are 1: the slice of U


def put(a, i, c):
    y = list(a)
    y[i] = c
    return y


def check(m, reserve=True, odd_only=True):
    full, above = slice_masks(m + 1)
    count = dict(ends=0, launch=0, payment=0, crossing=0)
    bad = dict(ends=0, launch=0, payment=0, crossing=0)
    gains = 0
    for a in itertools.product((0, 1), repeat=m):      # x_i = 1 means: the end lies in D_i
        if any(a[i] and a[(i + 1) % m] for i in range(m)):       # neighboring D_i are disjoint
            continue
        count["ends"] += 1
        bad["ends"] += outputs(a, odd_only) != list(a) + [1]
    count["ends"] += 1
    bad["ends"] += outputs((1,) * m, odd_only) != [0] * (m + 1)
    for rest in itertools.product(LETTERS, repeat=m - 1):              # by rotation the source is i = 0
        a = [None] + list(rest)
        rays = {(b, s): weight(0, b, s, a, full, above, reserve) for b in (0, 1) for s in SIGNS}
        seen = double = 0
        for w in rays.values():
            double |= seen & w
            seen |= w
        count["launch"] += 1
        bad["launch"] += bool(double) or seen != full
        for (b, s), w in rays.items():
            before_letter, after_letter = outputs(put(a, 0, b), odd_only), outputs(put(a, 0, s), odd_only)
            for k in range(m + 1):
                w_above = w & above[k]
                w_below = (w & full & ~above[k]) << (1 << k)           # same other slices, slice k below instead
                before, after = (w_above, w_below) if s == "+" else (w_below, w_above)
                jump = before_letter[k] != after_letter[k]
                count["payment"] += 1
                bad["payment"] += not ((before == above[k] and after == 0) if jump else before == after)
    for j in range(1, m):
        others = [q for q in range(1, m) if q != j]
        for rest in itertools.product(LETTERS, repeat=m - 2):
            a = [None] * m
            for q, c in zip(others, rest):
                a[q] = c
            for b, s, d, t in itertools.product((0, 1), SIGNS, (0, 1), SIGNS):
                first = [weight(0, b, s, put(a, j, c), full, above, reserve) for c in (d, t)]
                second = [weight(j, d, t, put(a, 0, c), full, above, reserve) for c in (b, s)]
                if s != t:                             # a ray enters the signed region of a front of like sign, leaves it otherwise
                    first.reverse()
                    second.reverse()
                (in1, out1), (in2, out2) = first, second
                count["crossing"] += 1
                gains += bool(out1 & ~in1 | out2 & ~in2)
                bad["crossing"] += bool(((out1 & out2) & ~(in1 & in2)) | ((out1 | out2) & ~(in1 | in2)))
    return count, bad, gains


def main():
    ok = True
    print("  m  slice positions   ends  launch   payment   crossing   failures   crossings where one ray gains weight")
    for m in (3, 5, 7, 9):
        count, bad, gains = check(m)
        ok &= not any(bad.values())
        print("%3d %16d %6d %7d %9d %10d %10d %12d" % (m, 2 ** (m + 1), count["ends"], count["launch"], count["payment"],
                                                       count["crossing"], sum(bad.values()), gains))
    print("Controls (each must fail somewhere):")
    for name, m, kw in (("a ray that meets an opposite sign keeps no reserve", 5, dict(reserve=False)),
                        ("any run counts, not only odd ones", 5, dict(odd_only=False)),
                        ("an even number of surfaces", 4, {})):
        _, bad, _ = check(m, **kw)
        found = {k: v for k, v in bad.items() if v}
        ok &= bool(found)
        print("  %-52s failures: %s" % (name, found if found else "NONE, control not caught"))
    print("RESULT check_rule:", "passed" if ok else "FAILED")
    return ok


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
