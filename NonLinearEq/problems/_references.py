"""Recompute the cached float references from the original equations."""


def reference_solutions(dps: int = 80) -> dict:
    """Return mpmath roots keyed by problem ID, in the order of ``roots``.

    The system solves use both original equations, with decimal coefficients
    constructed directly at the requested precision. The seeds are independent
    of the cached values, and the isolated context does not change global precision.
    """
    from mpmath import mp

    ctx = mp.clone()
    ctx.dps = dps
    number = ctx.mpf
    c12, c14, c06, c42, c88, c142 = map(number, ("1.2", "1.4", "0.6", "4.2", "8.8", "1.42"))

    def p1(x):
        return (x - 3) * ctx.cos(x) - 1

    def p2(x):
        return x**2 - ctx.exp(x / 5)

    def p3(x, y):
        return ctx.sin(x + 1) - y - c12, 2 * x + ctx.cos(y) - 2

    def p4(x, y):
        return (x - c14)**2 - (y - c06)**2 - 1, c42 * x**2 + c88 * y**2 - c142

    def system_root(equations, x, y):
        return tuple(ctx.findroot(equations, (number(x), number(y))))

    return {
        "p1": tuple(ctx.findroot(p1, number(x)) for x in ("-4.6", "-1.8", "5.1")),
        "p2": tuple(ctx.findroot(p2, number(x)) for x in ("-0.9", "1.12", "35")),
        "p3": (system_root(p3, "0.5", "-0.2"),),
        "p4": (system_root(p4, "0.02", "-0.4"), system_root(p4, "0.38", "0.3")),
    }
