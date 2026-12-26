# HRT obeys the cyclic RT inequalities for whole boundaries, given maximin

Eli Root, December 26, 2026\
We prove that in time-dependent spacetimes HRT entropies obey the five-region cyclic inequality, which every static (RT) entropy obeys, when each region is a union of whole boundaries and the maximin formula holds for the five pairs and for all five regions together. The bulk is classical, has any dimension from three up, and obeys the null energy condition. The same holds for every odd number of regions.

**Why it matters.** RT entropies obey this inequality (Bao et al. 2015). For HRT in every dimension, only strong subadditivity and monogamy were known to survive in general (Wall 2012). Not every static inequality survives: in empty AdS₄ one fails for regions at different times ([Canli](https://github.com/arhancanli/quantavane-hrt-entropy-cone-violation), who posted it first, and independently [our post](https://github.com/eli-root/rt-hrt-4d-counterexample)).

**The inequality.** Take a wormhole with at least six boundaries, grouped into five regions A, B, C, D, E and the rest, O. Then\
S(ABC) + S(BCD) + S(CDE) + S(DEA) + S(EAB) ≥ S(AB) + S(BC) + S(CD) + S(DE) + S(EA) + S(ABCDE).\
The maximin formula says that the entropy of a region is the largest value, over all time slices, of the least area on the slice.

![Two drawings. Panel a shows a bulk slice with six boundaries A, B, C, D, E and O and two extremal surfaces, one around C, D and E and one around E, A and B. Panel b shows light rays that carry area from these two surfaces to two different time slices. Where two rays cross, the weight moves from one to the other.](whole-boundaries/figures/idea.png)

**The idea.** The extremal surfaces lie at different times, so the static proof, which cuts and glues surfaces on one slice, does not apply. We give each term on the smaller side its own slice. Light rays carry the area of the larger side to these slices, and it never grows on the way. A ray has weight 1 if its area still counts and 0 if not. Where two rays cross, both carry the same element of area, so the weight can pass from one to the other, and the sum never grows. So no area is used twice. On each slice the area that arrives covers a trial surface, which has at least the least area there. Maximizing over the slices gives the inequality.

**What is new.** As far as we know, this is the first proof of the inequality for whole boundaries in time-dependent bulks of four or more dimensions, apart from special cases such as a symmetry, a small change of a static state, a common slice for the smaller side, or late times. The first version is from December 22, 2026. The new step is the rule for crossing rays, which lets every term have its own slice.

**Why believe it.** The crossing rule is a short lemma, and a program confirms it in every case for 3, 5, 7 and 9 surfaces. The whole construction passes a numerical test in two simple static spacetimes with the surfaces at different times, and a wrong rule fails it. The method also does not prove too much. For two static inequalities that are reported to fail in empty AdS₄, exact arithmetic shows that no such rule exists once one particular term has its own slice, if the weights ignore a ray’s past.

**What it rests on.** Our proof rests on the focusing of light rays, the crossing rule and, for entropies, the maximin formula. We assume the formula. Wall (2012) and Marolf, Wall and Wang (2019) derived it under further conditions, and it is open for general time-dependent wormholes with six or more boundaries. The inequality between areas behind our result (Theorem 1 in the paper) does not need it. Slices are compact once the boundary is added, so planar black branes are not covered.

**What others did.** [Bao, Nezami, Ooguri, Stoica, Sully and Walter](https://arxiv.org/abs/1505.07839) (2015) proved the cyclic inequalities for static states. [Wall](https://arxiv.org/abs/1211.3494) (2012) moved areas along light rays to one slice. [Bousso and Kaya](https://arxiv.org/abs/2404.11644) (2024) and [Mishra and Senthilkumar](https://github.com/anshM123/MAJOR) (November 2026) used separate slices before us. In three bulk dimensions [Czech and Dong](https://arxiv.org/abs/1905.03787) (2019) proved the inequality for simply connected bulks, and Mishra and Senthilkumar were first for whole boundaries, where our result differs only in what it assumes. In empty AdS₄ [Arhan Canli](https://github.com/arhancanli/quantavane-hrt-five-wedges) (December 2026) proves the same inequality for another kind of region, straight wedges of a disc that are not too steep in time. Section 8 of the paper compares in detail.

**Open questions.** (1) Does the inequality hold for all regions that share an edge? (2) Does the maximin formula hold in every spacetime that cannot be extended? If a piece of spacetime is cut away, it can fail, and the inequality with it (Section 6). (3) Which other static inequalities have such a rule?

**Files**

- [The proof](whole-boundaries/RT-HRT-5R_Whole-Boundaries_2026-12-26_v1.3.pdf) (PDF, 18 pages, with [LaTeX source](whole-boundaries/RT-HRT-5R_Whole-Boundaries_2026-12-26_v1.3.tex))
- [The programs](whole-boundaries/code) and [their output](whole-boundaries/code/output.txt). They need Python 3 and numpy, and run in about a minute: `cd whole-boundaries/code && python3 run_all.py`

**AI use.** AI systems (Claude, Codex and ChatGPT) found, proved and audited this result under the author's direction. Outside expert review has not happened yet.

**Acknowledgments.** We thank Xin-Xiang Ju for pointing us to this question.
