"""damage/first_year.py -- first-year mass loss with a product layer.

The finite element model gives a fresh-surface corrosion rate: the rate
of a clean metal before any corrosion product forms. Over a year the
products cover the surface and slow corrosion down. The law of
Giessgen et al. (2019) describes this with one parameter, Lp:

    L1 = Lp * ln(1 + A / Lp)

  A   fresh-surface loss accumulated over the year (g/m2): the
      fresh-surface rate times the time the surface is wet;
  Lp  product-layer parameter (g/m2): the loss over which the effective
      rate falls by a factor e (their d*, written as a mass per area);
  L1  first-year loss (g/m2).

For A << Lp the law returns L1 ~ A (no slow-down); for A >> Lp it grows
only logarithmically with A.

Source [LIT]: Giessgen, Mittelbach, Hoche, Zheludkevich, Kainer (2019),
Enhanced predictive corrosion modeling with implicit corrosion
products, Materials and Corrosion 70, 2247-2255,
DOI 10.1002/maco.201911101, Eq. (16) with r t replaced by A.

Example (Lp = 1.9 g/m2 is their Table 3 zinc value at 22 C, 0.19
mg/cm2; A = 10 g/m2 is illustrative):
    >>> from damage.first_year import first_year_loss
    >>> round(first_year_loss(A=10.0, Lp=1.9), 2)
    3.49
"""
import math


def first_year_loss(A, Lp):
    """First-year loss L1 = Lp ln(1 + A/Lp), in the units of A and Lp
    (both g/m2, or both um of metal). A >= 0, Lp > 0."""
    if Lp <= 0.0:
        raise ValueError("Lp must be positive")
    if A < 0.0:
        raise ValueError("A must be non-negative")
    return Lp * math.log1p(A / Lp)


if __name__ == "__main__":
    import doctest
    print(doctest.testmod())
