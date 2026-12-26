#!/usr/bin/env python3
"""The construction on two explicit curved spacetimes (Section 5.9 of the paper). Needs numpy. A test, not a proof.

Spacetime:  time x round sphere S^(p+1), metric -dt^2 + (round metric), for p = 1 and p = 2. It obeys the null energy
            condition. A great p-sphere at any constant time is an extremal surface. The light rays that leave it at
            right angles have area factor cos(distance)^p and end at distance pi/2, where they focus.
Ends:       six marked points A..E and O. Every slice passes through them at time 0.
Surfaces:   five great spheres, each separating one triple of neighbors from the rest, each at its own random time.
Slices:     six different random wavy slices t = u_k(x) with slope below 1.

The rays from a grid of starting points are followed through all slices and through all light fronts of the other
surfaces. The weight is read from the table in Section 4.1. Tested for every ray:
    launch      the four rays of a point have total weight 1
    slices      the weight drops by the jump of the output that is read on this slice
    crossings   the ray of the other surface through the same event is found, its weights before and after are read off
                along its own path, and the sum of the two weights does not grow
    area        the area factor equals the area of the section, computed from neighboring rays in the spacetime metric
Then the areas are added up. The total area of the five surfaces splits into three parts: used on the slices (this is
the total area of the six trial surfaces), lost where rays cross, and lost by focusing.
Control: the wrong rule "every run of ones counts, not only the odd ones" must need more area than there is.
"""
import sys

import numpy as np

M = 5
PAIRS = [(0, 1), (2, 3), (4, 0), (1, 2), (3, 4)]                  # D_0 .. D_4 = AB, CD, EA, BC, DE
ZERO, ONE, PLUS, MINUS = 0, 1, 2, 3                               # letters
SIGN = {1: PLUS, -1: MINUS}
EPS = 1e-7                                                        # distance at which weights before and after are read


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def outputs(a, odd_only=True):
    """Letters a_0..a_4 on the last axis; returns W_0..W_4, W_*."""
    out = np.zeros(a.shape[:-1] + (M + 1,), int)
    for j in range(M):
        run, alive = 0, True
        for r in range(M):
            alive = alive & (a[..., (j - r) % M] == ONE)
            run = run + alive
        out[..., j] = (a[..., (j + 1) % M] == ZERO) & ((run % 2 == 1) if odd_only else (run > 0))
    out[..., M] = ~np.all(a == ONE, axis=-1)
    return out


def weight(i, b, s, a, ahead):
    """Weight of the ray (i,b,s) where the other letters are a; ahead[..., k] says whether slice k is ahead."""
    run, alive = 0, True
    for r in range(1, M):
        alive = alive & (a[..., (i - r) % M] == ONE)
        run = run + alive
    if b == 0:
        value = ahead[..., (i - 1) % M]
    else:
        value, unread = ahead[..., M], True
        for r in range(1, M):
            c = a[..., (i + r) % M]
            value = np.where(unread & (c == ZERO), ahead[..., (i + r - 1) % M], value)
            value = np.where(unread & (c >= PLUS), c != SIGN[s], value)
            unread = unread & (c == ONE)
    return (value & ((b + run) % 2 == 1)).astype(int)


class Arrangement:
    """Marked points, surfaces, their times, and slices. `size` scales all time differences."""

    def __init__(self, p, size, rng):
        lat, lon = np.radians(-18.0), 2 * np.pi * np.arange(5) / 5
        points = np.array([[np.cos(lat) * np.cos(q), np.cos(lat) * np.sin(q), np.sin(lat)] for q in lon] + [[0, 0, 1.0]])
        points = np.hstack([points, np.zeros((6, p - 1))])
        normals = []
        for d in PAIRS:                                           # best tilt; X_i on the positive side, D_i and O on the other
            mid = unit(points[d[0]] + points[d[1]])
            flat, up = unit(np.concatenate([-mid[:2], np.zeros(p)])), np.eye(p + 2)[2]
            inside = [k for k in range(5) if k not in d]
            tilts = [np.cos(q) * flat + np.sin(q) * up for q in np.linspace(-1.2, 1.2, 241)]
            normals.append(max(tilts, key=lambda v: min(min(points[inside] @ v), min(-points[list(d) + [5]] @ v))))
        self.p = p
        self.points = unit(points + 0.06 * rng.normal(size=points.shape))
        self.normals = unit(np.array(normals) + 0.06 * rng.normal(size=(M, p + 2)))
        room = np.abs(np.arcsin(self.points @ self.normals.T)).min(axis=0)          # distance from the marked points
        self.times = rng.uniform(-0.95, 0.95, M) * room * size
        self.k = rng.normal(size=(6, M + 1, p + 2)) * rng.uniform(1, 4, size=(6, M + 1, 1))
        self.phase, self.a, self.scale = rng.uniform(0, 2 * np.pi, (6, M + 1)), rng.normal(size=(6, M + 1)), 1.0
        x, h = unit(rng.normal(size=(6000, p + 2))), 1e-5
        slope = [(self.slices(unit(x + h * e)) - self.slices(unit(x - h * e))) / (2 * h) for e in np.eye(p + 2)]
        self.scale = rng.uniform(0.3, 0.95, M + 1) * size / np.linalg.norm(slope, axis=0).max(axis=0)

    def slices(self, x, k=slice(None)):
        """Heights u_k(x): waves times a factor that vanishes at the marked points."""
        damp = np.prod(1 - np.exp((x @ self.points.T - 1) / 0.05), axis=-1)
        scale = self.scale if np.isscalar(self.scale) else self.scale[k]
        wave = sum(np.sin(x @ self.k[q, k].T + self.phase[q, k]) * self.a[q, k] for q in range(6))
        return (scale * wave * damp[:, None]) if wave.ndim == 2 else scale * wave * damp

    def distance(self, x):
        """Signed distance from the five great spheres, positive on the side of X_i."""
        return np.arcsin(np.clip(x @ self.normals.T, -1, 1))

    def letters(self, t, x):
        d, tau = self.distance(x), t[:, None] - self.times
        return np.where(tau > np.abs(d), PLUS, np.where(-tau > np.abs(d), MINUS, np.where(d > 0, ZERO, ONE)))

    def ahead(self, t, x, s):
        return s * (self.slices(x) - t[:, None]) > 0

    def ends_right(self):
        want = np.array([[int(k in d) for d in PAIRS] + [1] for k in range(5)] + [[0] * 6])
        return np.array_equal(outputs(self.letters(np.zeros(6), self.points)), want)

    def starting_points(self, i, n):
        frame, q = np.linalg.svd(self.normals[i][None])[2][1:], np.arange(n) + 0.5
        if self.p == 1:
            return np.column_stack([np.cos(2 * np.pi * q / n), np.sin(2 * np.pi * q / n)]) @ frame
        h, turn = 1 - 2 * q / n, np.pi * (1 + 5 ** 0.5) * q
        return np.column_stack([h, np.sqrt(1 - h * h) * np.cos(turn), np.sqrt(1 - h * h) * np.sin(turn)]) @ frame


def crossing(f, n):
    """For n rays at once: where the falling function f changes sign on [0, pi/2] (Illinois method); pi/2 if it does not."""
    lo, hi = np.zeros(n), np.full(n, np.pi / 2)
    f_lo, f_hi = f(lo), f(hi)
    there = (f_lo > 0) & (f_hi < 0)
    f_lo, f_hi, last = np.where(there, f_lo, 1.0), np.where(there, f_hi, -1.0), np.zeros(n)
    for _ in range(18):
        mid = np.clip((lo * f_hi - hi * f_lo) / (f_hi - f_lo), lo, hi)
        value = np.where(there, f(mid), 0)
        up = value > 0
        f_hi, f_lo = np.where(up & (last > 0), f_hi / 2, f_hi), np.where(~up & (last < 0), f_lo / 2, f_lo)
        lo, f_lo = np.where(up, mid, lo), np.where(up, value, f_lo)
        hi, f_hi = np.where(up, hi, mid), np.where(up, f_hi, np.minimum(value, -1e-300))
        last = np.where(up, 1, -1)
    assert not there.any() or np.abs(f(mid)[there]).max() < 1e-10
    return np.where(there, mid, np.pi / 2), there


def follow(A, n, result):
    """Follow all rays of arrangement A from n points of each surface. Returns the shares of the total area."""
    p, share = A.p, dict(slices=0.0, crossings=0.0, focusing=0.0, wrong=0.0, both=0.0)
    for i in range(M):
        y, total = A.starting_points(i, n), 0
        for b, side, s in ((0, 1, 1), (0, 1, -1), (1, -1, 1), (1, -1, -1)):
            def ray(lam, y=y):
                return A.times[i] + s * lam, np.cos(lam)[:, None] * y + side * np.sin(lam)[:, None] * A.normals[i]

            def before_slice(k, y=y):
                return lambda lam: s * (A.slices(ray(lam, y)[1], k) - A.times[i]) - lam

            def before_front(j, v):                               # sign v = s: the ray enters this region; v = -s: it leaves
                def f(lam):
                    t, x = ray(lam)
                    return (1 if v == s else -1) * (np.abs(A.distance(x)[:, j]) - v * (t - A.times[j]))
                return f

            kinds = [("slice", k, 0) for k in range(M + 1)] + [("front", j, v) for j in range(M) if j != i for v in (1, -1)]
            found = [crossing(before_slice(k) if kind == "slice" else before_front(k, v), n) for kind, k, v in kinds]
            lam, there = (np.stack(q, 1) for q in zip(*found))
            order = np.argsort(lam, axis=1)
            lam, there = np.take_along_axis(lam, order, 1), np.take_along_axis(there, order, 1)
            grid = np.hstack([np.zeros((n, 1)), lam, np.full((n, 1), np.pi / 2)])
            middle = [ray(q) for q in ((grid[:, 1:] + grid[:, :-1]) / 2).T]
            w = np.stack([weight(i, b, s, A.letters(t, x), A.ahead(t, x, s)) for t, x in middle], 1)
            J = np.cos(grid) ** p
            total = total + w[:, 0]
            share["focusing"] += np.sum(w * (J[:, :-1] - J[:, 1:]))
            for c in range(len(kinds)):
                room = np.minimum(grid[:, c + 1] - grid[:, c], grid[:, c + 2] - grid[:, c + 1])
                for e, (kind, k, v) in enumerate(kinds):
                    r = np.flatnonzero(there[:, c] & (order[:, c] == e))
                    if not len(r):
                        continue
                    clear = room[r] > 10 * EPS                    # no other encounter is too close
                    result["skipped"] += int(np.sum(~clear))
                    t, x = (q[r] for q in ray(lam[:, c]))
                    drop, area = w[r, c] - w[r, c + 1], J[r, c + 1]
                    if kind == "slice":
                        one, two = A.letters(t, x), A.letters(t, x)
                        one[:, i], two[:, i] = b, SIGN[s]
                        jump, wrong = (np.abs(outputs(one, q) - outputs(two, q))[:, k] for q in (True, False))
                        result["slices"] += int(clear.sum())
                        result["slices bad"] += int(np.sum((jump != drop) & clear))
                        result["wrong rule bad"] += int(np.sum((wrong > drop) & clear))
                        share["slices"] += np.sum(jump * area)
                        share["wrong"] += np.sum(wrong * area)
                        section_area(y[r[::40]], lam[r[::40], c], ray, before_slice, k, A.normals[i], p, result)
                    else:                                         # the ray of surface k through the same event
                        d = A.distance(x)[:, k]
                        foot, side2 = unit(x - np.sin(d)[:, None] * A.normals[k]), np.sign(d)[:, None]
                        w2 = []
                        for l2 in (np.abs(d) - EPS, np.abs(d) + EPS):
                            t2, x2 = A.times[k] + v * l2, np.cos(l2)[:, None] * foot + side2 * np.sin(l2)[:, None] * A.normals[k]
                            a2, ahead2 = A.letters(t2, x2), A.ahead(t2, x2, v)
                            w2.append(np.where(d > 0, weight(k, 0, v, a2, ahead2), weight(k, 1, v, a2, ahead2)))
                        drop2 = w2[0] - w2[1]
                        result["crossings"] += int(clear.sum())
                        result["crossings bad"] += int(np.sum((drop + drop2 < 0) & clear))
                        share["crossings"] += np.sum(drop * area)
                        share["both"] += np.sum((drop + drop2) * area) / 2
        result["points"] += n
        result["points bad"] += int(np.sum(total != 1))
    share = {k: v / (n * M) for k, v in share.items()}
    result["pair error"] = max(result["pair error"], abs(share["both"] - share["crossings"]))
    return share


def section_area(y, lam, ray, before_slice, k, normal, p, result):
    """Area element of the section of the front by slice k, from neighboring rays, against cos(distance)^p."""
    h, tangents = 1e-4, []
    frame = np.linalg.svd(np.stack([y, np.tile(normal, (len(y), 1))], 1))[2][:, 2:]
    for q in range(p):
        ends = []
        for sign in (1, -1):
            y2 = unit(y + sign * h * frame[:, q])
            l2, there = crossing(before_slice(k, y2), len(y))
            if not there.all():
                return
            ends.append(np.column_stack(ray(l2, y2)))
        tangents.append((ends[0] - ends[1]) / (2 * h))
    v = np.stack(tangents, 1)
    gram = v[:, :, 1:] @ v[:, :, 1:].transpose(0, 2, 1) - v[:, :, :1] @ v[:, :, :1].transpose(0, 2, 1)
    result["area error"] = max(result["area error"], np.abs(np.sqrt(np.linalg.det(gram)) - np.cos(lam) ** p).max())


def main():
    rng, good = np.random.default_rng(2026), True
    result = {k: 0 for k in ("points", "points bad", "slices", "slices bad", "crossings", "crossings bad", "skipped",
                             "wrong rule bad", "pair error", "area error")}
    used, wrong = [], []
    print("Shares of the total area of the five surfaces")
    print("  spacetime     size of the          used on      lost at      lost by  |  needed on the slices")
    print("                time differences     the slices   crossings   focusing  |  by the wrong rule")
    for p, n in ((1, 300), (2, 700)):
        for size in (1.0, 1.0, 0.5, 0.5, 0.1, 0.1):
            A = Arrangement(p, size, rng)
            share = follow(A, n, result)
            good &= A.ends_right() and abs(share["slices"] + share["crossings"] + share["focusing"] - 1) < 1e-9
            used.append(share["slices"])
            wrong.append(share["wrong"])
            print("  time x S^%d %10.1f %19.4f %12.4f %10.4f  | %12.4f"
                  % (p + 1, size, share["slices"], share["crossings"], share["focusing"], share["wrong"]))
    print("starting points %(points)d, four weights not adding up to 1: %(points bad)d" % result)
    print("encounters with slices %(slices)d, weight drop different from the jump: %(slices bad)d" % result)
    print("crossings with fronts %(crossings)d, sum of the two weights grows: %(crossings bad)d" % result)
    print("encounters left out because another one is too close: %(skipped)d" % result)
    print("loss at crossings counted on one ray or on both: differs by at most %(pair error).4f" % result)
    print("area factor and area of sections in spacetime: differ by at most %(area error).0e" % result)
    print("wrong rule: weights too small at %d encounters with slices; more area needed than there is in %d of %d cases"
          % (result["wrong rule bad"], sum(q > 1.005 for q in wrong), len(wrong)))
    good &= max(used) <= 1 and not any(result[k] for k in ("points bad", "slices bad", "crossings bad"))
    good &= result["pair error"] < 0.01 and result["area error"] < 1e-3 and result["skipped"] < 1000
    good &= result["wrong rule bad"] > 0 and sum(q > 1.005 for q in wrong) >= len(wrong) // 2
    print("RESULT check_sphere:", "passed" if good else "FAILED")
    return bool(good)


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
