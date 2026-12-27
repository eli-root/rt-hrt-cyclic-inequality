#!/usr/bin/env python3
"""The light-ray method does not prove inequalities that are reported to fail (Section 7 of the paper).
Standard library only, exact arithmetic.

Two inequalities hold in every static state. According to preprints of A. Canli they fail for boundary regions at
different times in empty AdS4:
  (I)   S(ABE)+S(ACE)+S(ADE)+S(BDE)+S(CDE) >= S(ABDE)+S(ACDE)+S(BCE)+S(AE)+S(DE)
        github.com/arhancanli/quantavane-hrt-entropy-cone-violation
  (II)  S(ABC)+S(ABD)+S(ABE)+S(ACD)+S(ACE)+S(BC)+S(DE)
                          >= S(AB)+S(AC)+S(B)+S(C)+S(D)+S(E)+S(ADE)+S(ABCD)+S(ABCE)
        number 8 in Table 1 of arXiv:1903.09148; github.com/arhancanli/quantavane-hrt-inequality-map

A local rule for an inequality consists of
    outputs  F_Y(word) in [0,1] for each region Y on the smaller side, with the right value 0 or 1 at every end,
    weights  w >= 0 of the rays, depending on the letters of the other surfaces and on which slices lie above the event,
such that
    launch   the four rays that leave a point of a surface have total weight at most kappa,
    pay      when a ray crosses a slice, its weight drops at least by the sum of |jump of F_Y| over the outputs read there,
    cross    when two rays cross, the outgoing weights do not exceed the incoming ones.
A local rule with kappa = 1 proves the inequality for whole boundaries (Section 5 of the paper).
In this file letter 1 means: on the side of the region X that is listed on the larger side. (S(X) is also the entropy of
the complement of X. In the cyclic case the complements are listed, so that the letters are those of the paper.)

Part 1  contraction maps: both inequalities hold in every static state.
Part 2  the rule of the paper, for five regions with AB and ABCDE on one slice and the rest on another, meets all these
        conditions with kappa = 1.
Part 3  for (I), with BCE read on one slice and the other outputs on another, some of the conditions with positive
        integer multipliers add up to kappa >= 7/6. For (II), with ADE on its own slice, the same gives kappa >= 9/8.
        So no local rule proves (I) or (II) with these slices. The words in these conditions respect the nesting of
        entanglement wedges: if X lies in Z, the wedge of X lies in the wedge of Z.
"""
import itertools
import json
import os
import sys
from collections import defaultdict
from fractions import Fraction

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from check_rule import outputs, slice_masks, weight

HERE = os.path.dirname(os.path.abspath(__file__))
PARTIES = "ABCDEO"
REPORTED = {
    "I": (["ABE", "ACE", "ADE", "BDE", "CDE"], ["ABDE", "ACDE", "BCE", "AE", "DE"], ["BCE"], Fraction(7, 6)),
    "II": (["ABC", "ABD", "ABE", "ACD", "ACE", "BC", "DE"], ["AB", "AC", "B", "C", "D", "E", "ADE", "ABCD", "ABCE"],
           ["ADE"], Fraction(9, 8))}
# five-region cyclic inequality; each region on the larger side is replaced by its complement, which has the same entropy
CYCLIC = (["ABO", "CDO", "EAO", "BCO", "DEO"], ["AB", "CD", "EA", "BC", "DE", "ABCDE"])
NUMBER_OF_CONDITIONS = {"I": 320, "II": 356}


def has_contraction_map(larger, smaller):
    """Is there a map of bit strings that sends the parties to themselves and never increases the distance?
    Strings of the smaller side are written as integers."""
    word = {p: tuple(int(p in X) for X in larger) for p in PARTIES}
    goal = {p: sum(int(p in Y) << r for r, Y in enumerate(smaller)) for p in PARTIES}
    cube = list(itertools.product((0, 1), repeat=len(larger)))
    neighbors = {x: [x[:i] + (1 - x[i],) + x[i + 1:] for i in range(len(x))] for x in cube}
    bits = [1 << r for r in range(len(smaller))]

    def solve(allowed, todo):
        """Remove values without a partner at distance <= 1 at some neighbor; then branch."""
        todo = set(todo)
        while todo:
            x = todo.pop()
            for y in neighbors[x]:                 # values at x changed: check the neighbors of x again
                keep = {a for a in allowed[y] if a in allowed[x] or any(a ^ b in allowed[x] for b in bits)}
                if not keep:
                    return False
                if keep != allowed[y]:
                    allowed[y] = keep
                    todo.add(y)
        open_words = [x for x in cube if len(allowed[x]) > 1]
        if not open_words:
            return all(bin(min(allowed[x]) ^ min(allowed[y])).count("1") <= 1 for x in cube for y in neighbors[x])
        x = min(open_words, key=lambda x: len(allowed[x]))
        return any(solve({**allowed, x: {a}}, [x]) for a in sorted(allowed[x]))

    start = {x: set(range(1 << len(smaller))) for x in cube}
    for p in PARTIES:
        start[word[p]] &= {goal[p]}
    return solve(start, [word[p] for p in PARTIES])


def nested_pairs(larger):
    """(i, j, f, g): region i, or its complement if f, lies in region j, or its complement if g."""
    sets, everything = [set(X) for X in larger], set(PARTIES)
    for i, j in itertools.permutations(range(len(larger)), 2):
        for f, g in itertools.product((False, True), repeat=2):
            if (everything - sets[i] if f else sets[i]) <= (everything - sets[j] if g else sets[j]):
                yield i, j, f, g


def nesting_allows(word, pairs):
    """If X lies in Z, an event on the side of X is on the side of Z, and an event in the future (past) of the surface of X
    is on the side of Z or in the future (past) of the surface of Z."""
    other = {"0": "1", "1": "0", "+": "+", "-": "-"}
    follows = {"1": "1", "+": "1+", "-": "1-", "0": "01+-"}
    return all((other[word[j]] if g else word[j]) in follows[other[word[i]] if f else word[i]] for i, j, f, g in pairs)


def need(true, what):
    """Stop with an error if the certificate file is not what it should be. (No assert: python -O would skip it.)"""
    if not true:
        raise ValueError("bad certificate: " + what)


class Conditions:
    """Each condition is a linear form  K kappa + sum W[ray] w(ray) + sum F[output, word] F(output, word)  >= 0."""

    def __init__(self, larger, smaller, own_slice):
        self.larger, self.smaller = larger, smaller
        self.pairs, self.respects_nesting = list(nested_pairs(larger)), True
        self.slice_of = {Y: int(Y in own_slice) for Y in smaller}
        self.K, self.W, self.F = 0, defaultdict(int), defaultdict(int)

    def word(self, text, **at):
        w = list(text)
        places = sorted(int(k[1:]) for k in at)
        need(len(w) == len(self.larger) and [i for i, c in enumerate(w) if c == "."] == places, "word %r" % text)
        need(all(c in ("0", "1", "+", "-", ".") for c in w), "letters of the word %r" % text)
        for k, c in at.items():
            w[int(k[1:])] = c
        return "".join(w)

    def words(self, rest, i, letters):
        """note whether nesting allows all words around the event"""
        for e in letters:
            self.respects_nesting &= nesting_allows(self.word(rest, **{"_%d" % i: e}), self.pairs)

    def add(self, c):
        mult, kind = c[0], c[1]
        need(type(mult) is int and mult > 0, "multiplier %r" % (mult,))
        need(c[2] in self.larger, "source %r" % (c[2],))
        i = self.larger.index(c[2])
        W, F = self.W, self.F
        if kind == "launch":
            rest, above = c[3:]
            need(above in range(4), "position of the slices")
            self.words(rest, i, "01+-")
            self.K += mult
            for b in "01":
                for s in "+-":
                    W[i, b, s, rest, above] -= mult
        elif kind == "pay":
            b, s, rest, g, above, jumps = c[3:]
            need(b in ("0", "1") and s in ("+", "-") and g in (0, 1) and above in range(4) and above >> g & 1, "payment %r" % (c,))
            self.words(rest, i, b + s)
            below = above ^ (1 << g)
            W[i, b, s, rest, above if s == "+" else below] += mult
            W[i, b, s, rest, below if s == "+" else above] -= mult
            need(len({Y for Y, _ in jumps}) == len(jumps), "an output occurs twice in %r" % (c,))
            for Y, sign in jumps:                  # |jump| >= sign * jump
                need(self.slice_of.get(Y) == g and sign in (-1, 1), "output %r" % (Y,))
                F[Y, self.word(rest, **{"_%d" % i: b})] -= mult * sign
                F[Y, self.word(rest, **{"_%d" % i: s})] += mult * sign
        else:
            need(kind == "cross", "kind %r" % (kind,))
            b, s, Z, d, t, rest, above = c[3:]
            need(Z in self.larger, "source %r" % (Z,))
            j = self.larger.index(Z)
            need(i != j and b in ("0", "1") and d in ("0", "1") and s in ("+", "-") and t in ("+", "-") and above in range(4),
                 "crossing %r" % (c,))
            for e in d + t:
                self.words(self.word(rest, **{"_%d" % i: ".", "_%d" % j: e}), i, b + s)
            sign = 1 if s == t else -1             # a ray enters the signed region of a front of like sign, else leaves it
            for e, f in ((d, 1), (t, -1)):
                W[i, b, s, self.word(rest, **{"_%d" % i: ".", "_%d" % j: e}), above] += sign * f * mult
            for e, f in ((b, 1), (s, -1)):
                W[j, d, t, self.word(rest, **{"_%d" % j: ".", "_%d" % i: e}), above] += sign * f * mult
        return self

    def bound(self):
        """Smallest kappa allowed by the sum of all added conditions, from w >= 0, 0 <= F <= 1 and the values at the ends."""
        if self.K <= 0 or any(v > 0 for v in self.W.values()):
            return None                            # the sum gives no bound
        ends = {"".join(str(int(p in X)) for X in self.larger): p for p in PARTIES}
        top = sum(v * int(ends[w] in Y) if w in ends else max(v, 0) for (Y, w), v in self.F.items())
        return Fraction(-top, self.K)


def rule_of_the_paper_fits(own_slice):
    """Evaluate every single condition for the cyclic inequality on the explicit rule, with kappa = 1."""
    larger, smaller = CYCLIC
    m = 5
    full, above_mask = slice_masks(m + 1)
    letter = {"0": 0, "1": 1, "+": "+", "-": "-", ".": None}
    position = lambda above: sum((above >> int(Y in own_slice) & 1) << k for k, Y in enumerate(smaller))
    memo = {}

    def w(i, b, s, rest, above):
        key = (i, b, s, rest, above)
        if key not in memo:
            memo[key] = weight(i, int(b), s, [letter[c] for c in rest], full, above_mask) >> position(above) & 1
        return memo[key]

    out = {}
    for x in itertools.product("01+-", repeat=m):
        for Y, v in zip(smaller, outputs([letter[c] for c in x])):
            out[Y, "".join(x)] = v
    ends_right = all(out[Y, "".join(str(int(p in X)) for X in larger)] == int(p in Y) for p in PARTIES for Y in smaller)
    checked = failed = 0

    def holds(c):
        nonlocal checked, failed
        q = Conditions(larger, smaller, own_slice).add(c)
        checked += 1
        failed += q.K + sum(v * w(*k) for k, v in q.W.items()) + sum(v * out[k] for k, v in q.F.items()) < 0

    for i, X in enumerate(larger):
        for r in itertools.product("01+-", repeat=m - 1):
            rest = "".join(r[:i]) + "." + "".join(r[i:])
            for above in range(4):
                holds([1, "launch", X, rest, above])
            for b, s, g, above in itertools.product("01", "+-", (0, 1), range(4)):
                if above >> g & 1:
                    jumps = []
                    for Y in smaller:
                        if int(Y in own_slice) == g:
                            jumps.append([Y, 1 if out[Y, rest.replace(".", b)] >= out[Y, rest.replace(".", s)] else -1])
                    holds([1, "pay", X, b, s, rest, g, above, jumps])
    for (i, X), (j, Z) in itertools.combinations(enumerate(larger), 2):
        for r in itertools.product("01+-", repeat=m - 2):
            r = list(r)
            r.insert(i, ".")
            r.insert(j, ".")
            for b, s, d, t, above in itertools.product("01", "+-", "01", "+-", range(4)):
                holds([1, "cross", X, b, s, Z, d, t, "".join(r), above])
    return ends_right, checked, failed


def main():
    ok = True
    for name, (larger, smaller, _, _) in REPORTED.items():
        found = has_contraction_map(larger, smaller)
        ok &= found
        print("Part 1. (%s) has a contraction map, so it holds in every static state: %s" % (name, found))

    ends_right, checked, failed = rule_of_the_paper_fits(["AB", "ABCDE"])
    ok &= ends_right and failed == 0
    print("Part 2. Rule of the paper, five regions, AB and ABCDE on one slice and the rest on another, kappa = 1:")
    print("        values at the ends %s, %d conditions, %d fail" % ("right" if ends_right else "WRONG", checked, failed))

    try:
        ok &= certificates_hold()
    except (OSError, ValueError, KeyError, TypeError, IndexError) as e:
        ok = False
        print("Part 3. FAILED, the certificates could not be checked: %s: %s" % (type(e).__name__, e))
    print("RESULT check_false_inequality:", "passed" if ok else "FAILED")
    return ok


def certificates_hold():
    """Part 3: both certificates must be in the file, complete, and give the bounds in the paper."""
    ok = True
    certificates = json.load(open(os.path.join(HERE, "false_inequality_certificates.json")))["certificates"]
    need(isinstance(certificates, list) and len(certificates) == len(REPORTED), "the file must hold %d certificates" % len(REPORTED))
    for (name, (larger, smaller, own_slice, expected)), data in zip(REPORTED.items(), certificates):
        need(data["inequality"] == "+".join(larger) + ">=" + "+".join(smaller) and data["own_slice"] == own_slice,
             "certificate %s is for another inequality" % name)
        need(len(data["conditions"]) == NUMBER_OF_CONDITIONS[name], "certificate %s has %d conditions, not %d"
             % (name, len(data["conditions"]), NUMBER_OF_CONDITIONS[name]))
        total = Conditions(larger, smaller, own_slice)
        for c in data["conditions"]:
            total.add(c)
        value = total.bound()
        ok &= value == expected and total.respects_nesting
        print("Part 3. (%s) with %s on its own slice: %d conditions add up to kappa >= %s; their words respect nesting: %s"
              % (name, own_slice[0], len(data["conditions"]), value, total.respects_nesting))
    return ok


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
