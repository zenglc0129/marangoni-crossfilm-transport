"""Symbolic checks for the stretched operator and local kinetics."""
import sympy as sp

def main():
    r, s, Pe, eps0 = sp.symbols("r s Pe eps0", positive=True)
    j = sp.symbols("j", integer=True)
    h = sp.Function("h")(r)
    c = sp.Function("c")(r, s)
    Dr = lambda e: sp.diff(e, r) - (s * sp.diff(h, r) / h) * sp.diff(e, s)
    lhs = (sp.diff(c, s, 2) / h**2 + eps0**2 * (Dr(Dr(c)) + (j / r) * Dr(c))) / Pe
    rhs = (
        sp.diff((1 + eps0**2 * s**2 * sp.diff(h, r) ** 2) * sp.diff(c, s), s) / (Pe * h**2)
        + (eps0**2 / (Pe * h * r**j)) * sp.diff(r**j * (h * sp.diff(c, r) - s * sp.diff(h, r) * sp.diff(c, s)), r)
        - (eps0**2 / (Pe * h)) * sp.diff(s * sp.diff(h, r) * sp.diff(c, r), s)
    )
    res_33 = sp.simplify(lhs - rhs)
    Bi, La, cs, th, AF = sp.symbols("Bi La cs th AF", real=True)
    lam_res = sp.simplify(-Bi * sp.diff(La * cs * (1 - th) - th * sp.exp(-AF * th), th) - Bi * (La * cs + sp.exp(-AF * th) * (1 - AF * th)))
    c_ex = 1 + sp.Rational(1, 5) * sp.sin(2 * sp.pi * s) ** 2
    cb_ex = 2 * sp.integrate(c_ex, (s, 0, sp.Rational(1, 2)))
    d_sgn_ex = sp.simplify((c_ex.subs(s, 0) - c_ex.subs(s, sp.Rational(1, 2))) / cb_ex)
    d_rng_ex = float(sp.simplify((c_ex.subs(s, sp.Rational(1, 4)) - c_ex.subs(s, 0)) / cb_ex))

    assert res_33 == 0
    assert lam_res == 0
    assert d_sgn_ex == 0
    assert abs(d_rng_ex - 2 / 11) < 1e-12
    print("Stretched diffusion, kinetics and stratification counterexample verified.")

if __name__ == "__main__":
    main()
