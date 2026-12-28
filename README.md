# HRT obeys the cyclic RT inequalities in two settings

Eli Root, December 26, 2026\
We prove that HRT entropies obey the five-region cyclic inequality, which every static (RT) entropy obeys, in two settings:

- **Adjoining regions at different times in empty AdS₄**, such as a disc cut into five wedges, if every region in the inequality is star-shaped in spacetime and at most two of the five regions meet at any point of the outer edge ([one-page summary](boundary-pieces/RT-HRT-5R_Boundary-Pieces_One-Pager_2026-12-26_v7.pdf)).
- **Whole boundaries of time-dependent bulks** of any dimension from three up, given the maximin formula.

The same holds for every odd number of regions.

**Why it matters.** RT entropies obey this inequality (Bao et al. 2015). For HRT in every dimension, only strong subadditivity and monogamy were known to survive in general (Wall 2012). Not every static inequality survives: in empty AdS₄ one fails for regions at different times ([Canli](https://github.com/arhancanli/quantavane-hrt-entropy-cone-violation), who posted it first, and independently [our post](https://github.com/eli-root/rt-hrt-4d-counterexample)).

**The inequality.** For five regions A, B, C, D, E and the rest, O,\
S(ABC) + S(BCD) + S(CDE) + S(DEA) + S(EAB) ≥ S(AB) + S(BC) + S(CD) + S(DE) + S(EA) + S(ABCDE).

**The idea.** The extremal surfaces lie at different times, so the static proof, which cuts and glues surfaces on one slice, does not apply. We give each term on the smaller side its own slice. Light rays carry the area of the larger side to these slices, and it never grows on the way. A ray has weight 1 if its area still counts and 0 if not. Where two rays cross, both carry the same element of area, so the weight can pass from one to the other, and the sum never grows. So no area is used twice. On each slice the area that arrives covers a trial surface, which has at least the least area there. For whole boundaries, the maximin formula turns least areas into entropies. In AdS₄, rescaled copies of the extremal surface of a star-shaped region fill a slice on which that surface has least area. There we also show that the area lost at shared edges and corners vanishes with the cutoff.

## Adjoining regions in empty AdS₄

The regions lie on one smooth spacelike slice of the boundary, which need not be at one time, and the cuts may bend. *Star-shaped* means that, seen from some boundary point, each direction meets the region's edge once, and the cone from that point over the edge is spacelike. It is enough that this holds after a conformal map, which may differ from region to region. Five equal wedges with straight cuts qualify on every such slice of slope up to 0.27 in time (light has slope 1), and, by a numerical test, particular bent cuts up to 0.93. By a computation of Canli, straight cuts of slope up to 0.90 with the circle at one time qualify too, if the cuts and the circle lie on one smooth spacelike slice. We do not assume that the extremal surfaces exist, but prove it. Canli published such a theorem first. We found ours independently, and it adds that near a common edge two such surfaces differ only at third order in the height, and a stronger uniqueness.

![Two drawings. Panel a shows a disc cut into five wedges by curved lines, with sight lines from one point to the edge of region 12. Panel b shows light rays that carry area from two extremal surfaces to two different time slices.](boundary-pieces/figures/idea.png)

**What is new.** Our proof covers star-shaped regions at slopes that are not small, even when the cuts bend by more than a small amount or the circle is clearly not at one time. As far as we know, it is the first proof for such cuts and circles at such slopes, apart from Canli's results below and their conformal images. Our first draft is from December 25, 2026.

**Canli's results.** For straight cuts and a circle at one time, [Arhan Canli](https://github.com/arhancanli/quantavane-hrt-five-wedges) (December 2026) posted a proof first, with strict sign, and for five equal wedges up to slope 0.90. [Canli's paper on small regions](https://github.com/arhancanli/quantavane-entropy-inequality-small-regions) allows slight changes of both, and for small slopes [Canli's map of the inequalities](https://github.com/arhancanli/quantavane-hrt-inequality-map) (Theorem 21) covers bent cuts and moved circles if the regions are star-shaped as seen from above. Some steps of our proof come from Canli's papers, and the text says which.

**Why believe it.** Of 60 random bent cuts with fivefold symmetry and slopes from 0.70 to 0.97 our solver handled 44, and all 44 obey the inequality, without certified error bounds. By a numerical test, at least 29 of them have only star-shaped regions.

**What to check first.** The slope bound (Proposition 28) and Proposition 30, where we use it to prove that the surfaces exist, with the three estimates in Appendix A. Next come the corners (Lemmas 20 and 21).

## Whole boundaries, given maximin

Take a wormhole with at least six boundaries, grouped into A, B, C, D, E and O. The bulk is classical, has any dimension from three up, and obeys the null energy condition. The maximin formula says that the entropy of a region is the largest value, over all time slices, of the least area on the slice. We assume it for the five pairs and for all five regions together.

![Two drawings. Panel a shows a bulk slice with six boundaries A, B, C, D, E and O and two extremal surfaces, one around C, D and E and one around E, A and B. Panel b shows light rays that carry area from these two surfaces to two different time slices. Where two rays cross, the weight moves from one to the other.](whole-boundaries/figures/idea.png)

**What is new.** As far as we know, this is the first proof of the inequality for whole boundaries in time-dependent bulks of four or more dimensions, apart from special cases such as a symmetry, a small change of a static state, a common slice for the smaller side, or late times. The first version is from December 22, 2026. The new step is the rule for crossing rays, which lets every term have its own slice.

**Why believe it.** The crossing rule is a short lemma, and a program confirms it in every case for 3, 5, 7 and 9 surfaces. The whole construction passes a numerical test in two simple static spacetimes with the surfaces at different times, and a wrong rule fails it. Not every static inequality has such a rule. For two static inequalities that are reported to fail in empty AdS₄, exact arithmetic shows that no such rule exists once one particular term has its own slice, if the weights ignore a ray’s past. This excludes only rules of this kind, not every proof.

**What it rests on.** This proof rests on the focusing of light rays, the crossing rule and, for entropies, the maximin formula. Wall (2012) and Marolf, Wall and Wang (2019) derived it under further conditions, and it is open for general time-dependent wormholes with six or more boundaries. The inequality between areas behind our result (Theorem 1 in the paper) does not need it. Slices are compact once the boundary is added, so planar black branes are not covered.

## Earlier work, open questions and files

**What others did.** [Bao, Nezami, Ooguri, Stoica, Sully and Walter](https://arxiv.org/abs/1505.07839) (2015) proved the cyclic inequalities for static states. [Wall](https://arxiv.org/abs/1211.3494) (2012) moved areas along light rays to one slice. [Bousso and Kaya](https://arxiv.org/abs/2404.11644) (2024) and [Mishra and Senthilkumar](https://github.com/anshM123/MAJOR) (November 2026) used separate slices before us. In three bulk dimensions [Czech and Dong](https://arxiv.org/abs/1905.03787) (2019) proved the inequality for simply connected bulks, and Mishra and Senthilkumar were first for whole boundaries, where our result differs only in what it assumes. Canli's results on wedges are described above. Each paper has a section that compares in detail.

**Open questions.** (1) Does the inequality hold for adjoining regions that are not star-shaped? (2) Does the maximin formula hold in every spacetime that cannot be extended? If a piece of spacetime is cut away, it can fail, and the inequality with it (Section 6 of the paper on whole boundaries). (3) Which other static inequalities have such a rule?

**Files**

- [Adjoining regions: the proof](boundary-pieces/RT-HRT-5R_Boundary-Pieces_2026-12-26_v9.pdf) (PDF, 32 pages, with [LaTeX source](boundary-pieces/RT-HRT-5R_Boundary-Pieces_2026-12-26_v9.tex)) and a [one-page summary](boundary-pieces/RT-HRT-5R_Boundary-Pieces_One-Pager_2026-12-26_v7.pdf)
- [Its programs](boundary-pieces/code) (Python 3, sympy for one of them) and [the numerical search](boundary-pieces/numerics) (numpy, scipy, numba)
- [Whole boundaries: the proof](whole-boundaries/RT-HRT-5R_Whole-Boundaries_2026-12-26_v1.4.pdf) (PDF, 18 pages, with [LaTeX source](whole-boundaries/RT-HRT-5R_Whole-Boundaries_2026-12-26_v1.4.tex))
- [Its programs](whole-boundaries/code) and [their output](whole-boundaries/code/output.txt). They need Python 3 and numpy, and run in about a minute: `cd whole-boundaries/code && python3 run_all.py`

**AI use.** AI systems (Claude, Codex and ChatGPT) found, proved and audited these results under the author's direction. Outside expert review has not happened yet.

**Acknowledgments.** We thank Xin-Xiang Ju for pointing us to the question of whether HRT entropies obey the RT inequalities.
