#!/usr/bin/env python3
"""Brute-force check of the combinatorial lemmas near the boundary (the lemmas "Parties", "Arcs" (in the section on the rule) and "Corners" of the paper). Standard library only.

For m = 3, 5, 7 it runs over ALL lists D_0..D_{m-1} of unions of the parties at an edge or a corner with neighbors disjoint
(and, at the purifier O, balanced: each party lies in exactly (m-1)/2 of the D_i).
Letters: 0, 1, '+', '-'.   W_k = 1 iff letter k+1 is 0 and the run of ones ending at k is odd;  W_* = 0 iff all letters are 1.

parties  in a party the outputs are the regions D_k that contain it
edges    letters of owners of the edge are free (4 values each, independent); W_k may change only if D_k owns the edge,
         and otherwise it has the value of the two parties
corners  geometry: planar sectors, nested as in the lemma "Nesting".  A point y of the half-space z>0 is described by the finest data that
         nesting allows: the set of cones on whose inner side it lies.
         height h != 0:  every letter is the side of ONE common point y, or a sign if the ball Y reaches that cone.
                         If Y stays away from K(B_k) it also stays away from all cones beyond it.
         height h  = 0:  letters of cones through the point x are free and independent, all others are the side of x.
"""
import itertools, sys
L = (0, 1, '+', '-')

def W(a):
    m = len(a); out = []
    for k in range(m):
        run = 0
        while run < m and a[(k - run) % m] == 1: run += 1
        out.append(int(a[(k + 1) % m] == 0 and run % 2 == 1))
    return out + [int(any(c != 1 for c in a))]

def lists(m, n):
    S = range(1 << n)
    def rec(D):
        if len(D) == m:
            if D[0] & D[-1] == 0: yield tuple(D)
            return
        for s in S:
            if not D or D[-1] & s == 0: yield from rec(D + [s])
    yield from rec([])

def balanced(D, p): return sum(d >> p & 1 for d in D) == (len(D) - 1) // 2

def values(choices, k_list):
    """set of values of each output over all independent choices of letters"""
    seen = {k: set() for k in k_list}
    for a in itertools.product(*choices):
        w = W(a)
        for k in k_list: seen[k].add(w[k])
        if all(len(s) == 2 for s in seen.values()): break
    return seen

def parties(m):
    n = bad = 0
    for D in lists(m, 1):
        a = [d for d in D]; n += 1; bad += W(a) != list(D) + [1]
    return n + 1, bad + (W([1] * m) != [0] * (m + 1))

def edges(m, balance=True):
    n = bad = 0
    for D in lists(m, 2):                                    # edge between P (bit 0) and R (bit 1), both in U
        free = [(d & 1) != (d >> 1 & 1) for d in D]
        ch = [L if f else ((1,) if d == 3 else (0,)) for f, d in zip(free, D)]
        v = values(ch, range(m + 1)); n += 1
        for k in range(m): bad += (not free[k]) and v[k] != {int(D[k] == 3)}
        bad += v[m] != {1}
    for D in lists(m, 1):                                    # edge between P and O
        if balance != balanced(D, 0): continue
        v = values([(1,) if d else L for d in D], range(m)); n += 1
        for k in range(m): bad += (not D[k]) and v[k] != {0}
    return n, bad

def inner_corner(m, sectors):
    """vertex away from O with `sectors` sectors.  X_i-side of cone i is the complement of B_i. B_i empty, all, or an arc of sectors."""
    N = sectors; full = (1 << N) - 1
    def arc(s): return s in (0, full) or sum((s >> j & 1) != (s >> ((j + 1) % N) & 1) for j in range(N)) == 2
    n = bad = 0
    for D in lists(m, N):
        if not all(map(arc, D)): continue
        n += 1
        prop = [d not in (0, full) for d in D]
        # points y off all cones: consistent families of inner sides {i: y in [B_i]}: monotone under inclusion,
        # disjoint sectors exclude each other, complementary sectors: exactly one.
        cones = sorted({d for d in D if d not in (0, full)})
        fam = []
        for bits in itertools.product((0, 1), repeat=len(cones)):
            ins = dict(zip(cones, bits)); ok = True
            for s, t in itertools.combinations(cones, 2):
                if s & t == 0 and ins[s] and ins[t]: ok = False
                if s | t == full and not ins[s] and not ins[t]: ok = False
                if s & t == s and ins[s] and not ins[t]: ok = False
                if s & t == t and ins[t] and not ins[s]: ok = False
            if ok: fam.append(ins)
        for ins in fam:
            side = lambda d: 1 if d == full or (d != 0 and ins.get(d, 0)) else 0
            # h != 0: any cone may be reached by Y (letter may also be a sign), except those protected by the hypothesis
            for k in list(range(m)) + ['*']:
                if k == '*': protect = lambda d: False
                elif not prop[k]: protect = lambda d: False
                else:
                    b, inn = D[k], ins[D[k]]
                    # Y on one side of K(B_k): the cones that do not enter that side are out of reach
                    region = b if inn else full ^ b
                    protect = lambda d, region=region: d == b or d == full ^ b or d & region == 0 or d & region == region
                ch = [(side(d),) if d in (0, full) or protect(d) else (side(d), '+') for d in D]
                kk = m if k == '*' else k
                v = values(ch, [kk])[kk]
                want = 1 if k == '*' else side(D[k])
                bad += v != {want}
            # h = 0 at a point x off all cones: all letters definite
            w = W([side(d) for d in D]); bad += w != [side(d) for d in D] + [1]
        # h = 0 at a point x on some cones: any set of cones whose closed sides have a common point at z>0.
        for on in itertools.product((0, 1), repeat=len(cones)):
            onset = {c for c, o in zip(cones, on) if o}
            if not onset or any((full ^ c) in cones and (full ^ c) not in onset for c in onset): continue
            if any(not (s == full ^ t) and (s & t == 0 or s | t == full or s & t in (s, t)) for s, t in itertools.combinations(onset, 2)): continue
            for ins in fam:
                # the other cones: x is on the side given by ins; a cone strictly nested or disjoint w.r.t. one through x is forced
                ok = True
                for c in cones:
                    if c in onset: continue
                    for s in onset:
                        if c & s == c and ins[c]: ok = False          # c inside s, x on K(s): x is outside [c]
                        if c & s == s and not ins[c]: ok = False
                        if c & s == 0 and c != full ^ s and ins[c]: ok = False
                        if c | s == full and c != full ^ s and not ins[c]: ok = False
                if not ok: continue
                side = lambda d: 1 if d == full or (d != 0 and ins.get(d, 0)) else 0
                ch = [L if d in onset else (side(d),) for d in D]
                v = values(ch, range(m + 1))
                for k in range(m): bad += D[k] not in onset and v[k] != {side(D[k])}
                bad += v[m] != {1}
    return n, bad

def outer_corner(m, two=True, balance=True, nesting=True):
    """vertex on the edge of O, parties P (bit 0) and R (bit 1), or only P.  X_i fills PR minus B_i."""
    n = bad = 0; full = 3 if two else 1
    for D in lists(m, 2 if two else 1):
        if balance and not all(balanced(D, p) for p in range(2 if two else 1)): continue
        n += 1
        X = [full ^ d for d in D]                                   # cone of source i; empty: letter is the constant 1
        # position of a point y: in [P], in [R], in [PR] outside both, or outside [PR]
        where = (1, 2, 0, None) if two else (1, None)
        def inside(s, y): return s != 0 and y is not None and (s == full or (y & s) != 0)
        for y in where:
            lett = lambda s: 0 if inside(s, y) else 1
            for k in range(m + 1):
                B = D[k] if k < m else full
                if B == 0: prot = lambda s: False
                else:
                    inn = inside(B, y)
                    if not nesting: prot = lambda s, B=B: s == B
                    elif inn: prot = lambda s, B=B: s == B or s & B == 0 or s & B == B     # cones that do not enter [B]
                    else: prot = lambda s, B=B: s & B == s                                 # cones inside cl[B]
                ch = [(1,) if s == 0 else ((lett(s),) if prot(s) else (lett(s), '+')) for s in X]
                v = values(ch, [k])[k]; bad += v != {int(inside(B, y))}
        # h = 0, x on one cone (the cones of P, R, PR do not meet at z>0)
        for on in ((1, 2, 3) if two else (1,)):
            y = {1: 0, 2: 0, 3: None}[on] if two else None          # side of x with respect to the other cones
            lett = lambda s: 0 if inside(s, y) else 1
            ch = [(1,) if s == 0 else (L if s == on else (lett(s),)) for s in X]
            v = values(ch, range(m + 1))
            for k in range(m + 1):
                B = D[k] if k < m else full
                if B != on: bad += v[k] != {int(inside(B, y))}
    return n, bad

if __name__ == '__main__':
    ms = (3, 5, 7); fail = 0
    for m in ms:
        for name, r in (('parties', parties(m)), ('edges', edges(m)), ('corner at O, parties P and R', outer_corner(m)),
                        ('corner at O, one party', outer_corner(m, two=False))):
            print('m=%d  %-32s lists %6d   failures %d' % (m, name, *r), flush=True); fail += r[1]
    for m, N in ((3, 2), (3, 3), (3, 4), (5, 2), (5, 3), (5, 4)):
        r = inner_corner(m, N); print('m=%d  corner away from O, %d sectors   lists %6d   failures %d' % (m, N, *r), flush=True); fail += r[1]
    controls = (edges(5, balance=False)[1], outer_corner(5, balance=False)[1], outer_corner(5, nesting=False)[1])
    print('controls, each must fail:  unbalanced edge %d,  unbalanced corner %d,  no nesting %d' % controls)
    ok = fail == 0 and all(c > 0 for c in controls)
    print('RESULT', 'passed' if ok else 'FAILED')
    sys.exit(0 if ok else 1)
