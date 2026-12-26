#!/usr/bin/env python3
"""Without the maximin formula the entropy inequalities can fail (Section 6 of the paper). Standard library only.

Wormholes of three-dimensional vacuum gravity with a moment of time symmetry. The slice of symmetry is a hyperbolic
surface, and the closed extremal curves of the spacetime are its closed geodesics. We glue the surface from ideal
triangles, one for each vertex of a tetrahedron or a cube, with the same shear s along every edge; the faces are the ends.
A closed path along the edges turns left (L) or right (R) at every vertex. It gives a closed geodesic of length l with
    2 cosh(l/2) = trace of the product of the matrices (L or R) * diag(exp(s/2), exp(-s/2)),
and l >= s * (number of edges), so the paths with at most 8 edges contain all geodesics that matter here.
S(X) is the least total length of a set of closed geodesics that separates X from the other ends.
The cut: keep only what lies above a spacelike surface that passes just above one point of one geodesic and lies below the
moment of symmetry elsewhere. This geodesic is no longer in the spacetime. The others are, for a suitable point.
"""
import itertools
import math
import sys


def solid(kind):
    """vertices, neighbors, and the faces as named outward normals"""
    if kind == "cube":
        vertices = list(itertools.product((-1, 1), repeat=3))
        faces = dict(A=(0, 0, 1), B=(1, 0, 0), C=(0, 1, 0), D=(-1, 0, 0), E=(0, -1, 0), O=(0, 0, -1))
    else:
        vertices = [(1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)]
        faces = {name: tuple(-c for c in v) for name, v in zip("ABCO", vertices)}
    dot = lambda u, v: sum(a * b for a, b in zip(u, v))
    top = {f: max(dot(n, v) for v in vertices) for f, n in faces.items()}
    around = {v: {f for f, n in faces.items() if dot(n, v) == top[f]} for v in vertices}
    neighbors = {v: [w for w in vertices if w != v and len(around[v] & around[w]) == 2] for v in vertices}
    return neighbors, around, faces


def geodesics(kind, s, most=8):
    """all closed geodesics from paths with at most `most` edges, as pairs (length, ends on one side)"""
    neighbors, around, faces = solid(kind)
    ends = frozenset(faces)

    def left(u, v, w):
        a, b = [q - p for p, q in zip(u, v)], [q - p for p, q in zip(v, w)]
        normal = (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])
        return sum(p * q for p, q in zip(normal, v)) > 0

    def length(walk):
        p, q, r, t = 1.0, 0.0, 0.0, 1.0
        for i in range(len(walk)):
            if left(walk[i - 1], walk[i], walk[(i + 1) % len(walk)]):
                p, r = p + q, r + t
            else:
                q, t = p + q, r + t
            p, q, r, t = p * math.exp(s / 2), q * math.exp(-s / 2), r * math.exp(s / 2), t * math.exp(-s / 2)
        return 2 * math.acosh((p + t) / 2)

    def one_side(walk):
        """faces on the side that does not contain O: neighbors across an edge differ if the edge is used an odd number of times"""
        odd = set()
        for i in range(len(walk)):
            odd ^= {frozenset((walk[i - 1], walk[i]))}
        side, todo = {"O": 0}, ["O"]
        while todo:
            f = todo.pop()
            for v in neighbors:
                for w in neighbors[v]:
                    pair = around[v] & around[w]
                    if f in pair:
                        g, = pair - {f}
                        value = side[f] ^ (frozenset((v, w)) in odd)
                        if g not in side:
                            side[g] = value
                            todo.append(g)
                        assert side[g] == value
        return frozenset(f for f in ends if side[f])

    found = set()

    def extend(walk):
        for w in neighbors[walk[-1]]:
            if len(walk) > 1 and w == walk[-2]:
                continue
            if w == walk[0] and len(walk) > 2 and walk[1] != walk[-1]:
                found.add((round(length(walk), 9), one_side(walk)))
            if len(walk) < most:
                extend(walk + [w])

    for v in neighbors:
        extend([v])
    return sorted(found, key=lambda q: (q[0], sorted(q[1])))


def entropies(curves):
    """least total length for every set of ends (named without O)"""
    best, changed = {frozenset(): 0.0}, True
    while changed:
        changed = False
        for X in list(best):
            for l, side in curves:
                if side and best[X] + l < best.get(X ^ side, math.inf) - 1e-9:
                    best[X ^ side], changed = best[X] + l, True
    return lambda names: best[frozenset(names)]


def main():
    ok = True
    cases = (("tetrahedron", 8 / 3, "A", ["AB", "BC", "CA"], ["A", "B", "C", "ABC"]),
             ("cube", 6.0, "AB", ["ABC", "BCD", "CDE", "DEA", "EAB"], ["AB", "BC", "CD", "DE", "EA", "ABCDE"]))
    for kind, s, cut, larger, smaller in cases:
        curves = geodesics(kind, s)
        print("%s, %d ends, all horizons of length %.2f:  %s >= %s"
              % (kind, 4 if kind == "tetrahedron" else 6, entropies(curves)("ABCDE" if kind == "cube" else "ABC"),
                 "+".join("S(%s)" % X for X in larger), "+".join("S(%s)" % X for X in smaller)))
        shortest = next(q for q in curves if q[1] == frozenset(cut))
        for name, kept, should_hold in (("whole spacetime", curves, True),
                                        ("one point of the geodesic for %s cut away" % cut, [q for q in curves if q != shortest], False)):
            S = entropies(kept)
            left_side, right_side = sum(map(S, larger)), sum(map(S, smaller))
            holds = left_side >= right_side
            ok &= holds == should_hold
            print("   %-44s S(%s) = %6.2f    %7.2f >= %7.2f   %s"
                  % (name, cut, S(cut), left_side, right_side, "holds" if holds else "fails"))
    print("RESULT check_cut:", "passed" if ok else "FAILED")
    return ok


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
