# How to read the outputs

For five equal cuts the inequality is Q ≥ 0, with Q = 5 [S(123) − S(12)] − S(12345). The outputs give Q in two ways.

- **raw Q** is computed from the areas at a small cutoff. The paper uses these values (1.67 to 2.08 for the random cuts).
- **finite-part Q** first subtracts from each surface's area the length of its edge divided by the cutoff and the logarithmic terms of its corners. The logarithmic terms should cancel in Q. On the grid they do so only roughly, and Q is sensitive to this. It can be off by several tenths even where the mismatch looks small, so please use raw Q. Raw Q has grid errors as well, up to about 0.15 in the downhill search (1.59 became 1.74 on a finer grid). There, "Q 99 mism 9" marks a failed solve.

"mism" is the largest difference, at any corner, between the logarithmic coefficients of the surfaces of 123 and 12. It is not the error of Q. The plain "Q" is the finite-part value in `scanA_finite_part_formula.txt` and raw Q in `scanB_downhill.txt`.

The numbers are floating-point results without error bounds.
