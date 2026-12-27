#!/usr/bin/env python3
"""Computer algebra checks of the formulas used in the section on the surfaces and in the appendix. Needs sympy. Each line prints True."""
import sympy as sp
ok = []
def show(name, v): ok.append(bool(v)); print('%-74s %s' % (name, bool(v)))
zero = lambda e: sp.simplify(sp.expand(e)) == 0

# 1. area density of X = e^rho (omega, tau): induced metric / e^(2 rho) = 1 + a a^T - c c^T, c = tau a + b
a1, a2, b1, b2, t = sp.symbols('a1 a2 b1 b2 t', real=True)
a, b = sp.Matrix([a1, a2]), sp.Matrix([b1, b2]); c = t*a + b
F2 = 1 + a.dot(a) - c.dot(c) - (a1*b2 - a2*b1)**2
show('F^2 is the determinant of the induced metric', zero((sp.eye(2) + a*a.T - c*c.T).det() - F2))
B = sp.symbols('B', positive=True); G = F2.subs({b1: B, b2: 0}); amin = t*B/(1 - t**2)
show('F^2 as a quadratic form in a: coefficients 1-t^2 and 1-t^2-|b|^2, no cross term',
     zero(sp.diff(G, a1, 2)/2 - (1 - t**2)) and zero(sp.diff(G, a2, 2)/2 - (1 - t**2 - B**2)) and zero(sp.diff(G, a1, a2)))
show('minimum of F^2 over a is (1-t^2-|b|^2)/(1-t^2)', zero(G.subs({a1: amin, a2: 0}) - (1 - t**2 - B**2)/(1 - t**2)))

# 2. from the null normals to the slopes: k=(kap,1), l=(lam,1), A = Z.k > 0, B = -Z.l > 0
A_, B_, kl = sp.symbols('A B kl', positive=True)      # kl = kap . lam
mu2 = (B_**2 + A_**2 + 2*A_*B_*kl)/(A_ + B_)**2
show('1 - |slope of the cone|^2 = A B |kap-lam|^2/(A+B)^2', zero(1 - mu2 - A_*B_*(2 - 2*kl)/(A_ + B_)**2))

# 3. static cones: area density sqrt(rho'^2 + f^2), f = rho sqrt(1+rho^2)
r, rp = sp.symbols('rho rhop', positive=True)
show('cone: area density^2 = rho_phi^2 + rho^2 (1+rho^2)', zero((1 + r**2)*(rp**2 + r**2) - (r*rp)**2 - rp**2 - r**2*(1 + r**2)))
f = r*sp.sqrt(1 + r**2)
show("f' = (1+2 rho^2)/sqrt(1+rho^2), increasing from 1", zero(sp.diff(f, r) - (1 + 2*r**2)/sp.sqrt(1 + r**2)) and
     sp.simplify(sp.diff(f, r, 2)*(1 + r**2)**sp.Rational(3, 2) - r*(3 + 2*r**2)) == 0)

# 4. barriers B_a = cosh(d)^(-a) on the hyperbolic plane, Laplacian = d^2/dd^2 + tanh d d/dd
d, al, de = sp.symbols('d alpha delta', positive=True)
Lop = lambda u: -sp.diff(u, d, 2) - sp.tanh(d)*sp.diff(u, d) + 2*u
Ba = sp.cosh(d)**(-al)
show('(-Lap+2) B_a = [2 - a(a-1) + a^2 sech^2 d] B_a', sp.simplify((Lop(Ba)/Ba - (2 - al*(al - 1) + al**2/sp.cosh(d)**2)).rewrite(sp.exp)) == 0)
show('a = 2+delta: coefficient -3 delta - delta^2 + a^2 sech^2 d', zero((2 - al*(al - 1)).subs(al, 2 + de) + 3*de + de**2))

# 5. edges: Y = (e(s) + e''(s) z^2/2, z), e a unit-speed curve in R^{2,1}: H_flat + 2 (d_z)^perp / z = O(z^2)
s, z = sp.symbols('s z'); g0, g1, g2, h1, h2 = sp.Rational(3, 10), sp.Rational(7, 10), sp.Rational(-2, 5), sp.Rational(6, 5), sp.Rational(1, 3)
g = g0 + g1*s + g2*s**2; th = h1*s + h2*s**2
eta = sp.diag(1, 1, -1, 1); dot = lambda u, v: (u.T*eta*v)[0]
e1 = sp.Matrix([sp.cosh(g)*sp.cos(th), sp.cosh(g)*sp.sin(th), sp.sinh(g), 0])                    # e'
Ys = e1 + sp.diff(e1, s, 2)*z**2/2; Yz = sp.diff(e1, s)*z + sp.Matrix([0, 0, 0, 1])
Yss, Ysz, Yzz = sp.diff(Ys, s), sp.diff(Ys, z), sp.diff(Yz, z)
import mpmath as mp
mp.mp.dps = 40
fun = [sp.lambdify((s, z), v, 'mpmath') for v in (Ys, Yz, Yss, Ysz, Yzz)]
def H(sv, zv):
    ys, yz, yss, ysz, yzz = [mp.matrix(fn(sv, zv)) for fn in fun]
    dt = lambda u, v: u[0]*v[0] + u[1]*v[1] - u[2]*v[2] + u[3]*v[3]
    E_, F_, G_ = dt(ys, ys), dt(ys, yz), dt(yz, yz); D = E_*G_ - F_**2
    v = (G_*yss - 2*F_*ysz + E_*yzz)/D + 2*mp.matrix([0, 0, 0, 1])/zv
    p, q = dt(v, ys), dt(v, yz); w = v - ys*(G_*p - F_*q)/D - yz*(E_*q - F_*p)/D
    return max(abs(c) for c in w)
def terms(sv, zv):   # the two terms of the bracket one by one: 2e''-2cz d_z and -2e''+2cz d_z, up to O(z^2)
    ys, yz, yss, ysz, yzz = [mp.matrix(fn(sv, zv)) for fn in fun]; dz = mp.matrix([0, 0, 0, 1])
    e2 = mp.matrix(sp.lambdify((s, z), sp.diff(e1, s), 'mpmath')(sv, zv))
    dt = lambda u, v: u[0]*v[0] + u[1]*v[1] - u[2]*v[2] + u[3]*v[3]
    E_, F_, G_ = dt(ys, ys), dt(ys, yz), dt(yz, yz); D = E_*G_ - F_**2; c = dt(e2, e2)
    def normal(v): p, q = dt(v, ys), dt(v, yz); return v - ys*(G_*p - F_*q)/D - yz*(E_*q - F_*p)/D
    a = normal((G_*yss - 2*F_*ysz + E_*yzz)/D) - 2*e2 + 2*c*zv*dz; b = 2*normal(dz)/zv + 2*e2 - 2*c*zv*dz
    return max(abs(v) for v in a), max(abs(v) for v in b)
t1, t2 = terms(mp.mpf('0.1'), mp.mpf(1)/200), terms(mp.mpf('0.1'), mp.mpf(1)/400)
show('its two terms are 2e\'\'-2cz d_z and -2e\'\'+2cz d_z up to z^2 (ratios %.3f, %.3f)' % (t1[0]/t2[0], t1[1]/t2[1]), abs(t1[0]/t2[0] - 4) < .05 and abs(t1[1]/t2[1] - 4) < .05)
vals = [H(mp.mpf('0.1'), mp.mpf(1)/n) for n in (100, 200, 400)]
show('model surface at an edge: error falls like z^2 (ratios %.3f, %.3f)' % (vals[0]/vals[1], vals[1]/vals[2]), all(abs(q - 4) < .05 for q in (vals[0]/vals[1], vals[1]/vals[2])))

# 6. focusing in empty AdS: eigenvalues of the null second fundamental form b/(1+b x) (x affine)
x, bb, et = sp.symbols('x b eta', positive=True)
show('extremal surface: expansion -2 b^2 x/(1-b^2 x^2), area factor 1-b^2 x^2', zero(bb/(1 + bb*x) - bb/(1 - bb*x) + 2*bb**2*x/(1 - bb**2*x**2)))
show('support surface: expansion at the old focal point x=1/b tends to -infinity',
     sp.limit(((bb + 2*et)/(1 + x*(bb + 2*et)) + (-bb + 2*et)/(1 + x*(-bb + 2*et))).subs(x, 1/bb), et, 0, '+') == -sp.oo)

# 7. the growing field on a static cone: K_e = |X|^2 e - 2 (e.X) X is a Killing field of the half-space
X = sp.Matrix(sp.symbols('x y z', real=True)); ev = sp.Matrix([1, 0, 0]); K = X.dot(X)*ev - 2*ev.dot(X)*X
J = K.jacobian(X); sym = J + J.T - 2*K[2]/X[2]*sp.eye(3)
show('K_e is a Killing field of (dx^2+dy^2+dz^2)/z^2', all(zero(q) for q in sym))
# 8. appendix: second derivatives of F, the model operator, the linearized mean curvature of a half-plane
aa, bb_ = [a1, a2], [b1, b2]; Fs = sp.sqrt(F2)
Q = sp.Matrix(2, 2, lambda i, j: sp.diff(F2, aa[i], aa[j])/2); Hab = sp.hessian(Fs, aa)
m0 = (1 - t**2 - b.dot(b))/(1 - t**2); vec = sp.Matrix(sp.symbols('xi1 xi2', real=True)); a0 = a - Q.inv()*sp.Matrix([sp.diff(F2, v)/2 for v in aa])
q_ = a - a0                                             # F^2 = (a-a0)^T Q (a-a0) + m0, so F_aa = (Q F^2 - Q q q^T Q)/F^3 >= m0 Q/F^3
show('F_aa = (Q F^2 - Q q q^T Q)/F^3 with F^2 = q^T Q q + m0', zero((q_.T*Q*q_)[0] + m0 - F2) and all(sp.simplify(e) == 0 for e in (Hab*Fs**3 - (Q*F2 - Q*q_*q_.T*Q))))
Hbb = sp.Matrix(2, 2, lambda i, j: sp.diff(F2, bb_[i], bb_[j])/2); ap = sp.Matrix([-a2, a1])
show('F^2 has the second derivatives -2(1 + a_perp a_perp^T) in b, so F_bb <= -1/F', all(zero(e) for e in Hbb + sp.eye(2) + ap*ap.T))
show('(-Lap+2) cosh(distance from a point) = 0', zero((-sp.diff(sp.cosh(d), d, 2) - sp.cosh(d)/sp.sinh(d)*sp.diff(sp.cosh(d), d) + 2*sp.cosh(d)).rewrite(sp.exp)))
sv, zz, l_, ep = sp.symbols('s z l epsilon', positive=True)
sinhd = (l_**2 - sv**2 - zz**2)/(2*l_*zz)               # d = signed distance from the half-circle of radius l
show('sinh d solves Lap u = 2u and |grad sinh d|^2 = 1 + sinh^2 d', zero(zz**2*(sp.diff(sinhd, sv, 2) + sp.diff(sinhd, zz, 2)) - 2*sinhd) and
     zero(zz**2*(sp.diff(sinhd, sv)**2 + sp.diff(sinhd, zz)**2) - 1 - sinhd**2))
show('(z cosh d / l)^2 = ((l^2-r^2)^2 + 4 l^2 z^2)/(4 l^4), at most 5/4', zero((zz/l_)**2*(1 + sinhd**2) - ((l_**2 - sv**2 - zz**2)**2 + 4*l_**2*zz**2)/(4*l_**4)))
W1, W2 = sp.Function('W1')(sv, zz), sp.Function('W2')(sv, zz)       # graph over {x1=t=0}: (s, x1, t, z) = (s, e z W2, e z W1, z)
Yg = sp.Matrix([sv, ep*zz*W2, ep*zz*W1, zz]); et4 = sp.diag(1, 1, -1, 1); D2 = lambda u, v: (u.T*et4*v)[0]
ys_, yz_ = Yg.diff(sv), Yg.diff(zz); g11, g12, g22 = D2(ys_, ys_), D2(ys_, yz_), D2(yz_, yz_); dd = g11*g22 - g12**2
vv = (g22*ys_.diff(sv) - 2*g12*ys_.diff(zz) + g11*yz_.diff(zz))/dd + 2*sp.Matrix([0, 0, 0, 1])/zz
p1, p2 = D2(vv, ys_), D2(vv, yz_); Hv = zz**2*(vv - ys_*(g22*p1 - g12*p2)/dd - yz_*(g11*p2 - g12*p1)/dd)
P1 = -Hv[2]/zz; P2 = Hv[1]/zz                           # products in g with E_1 = z d_t and E_2 = z d_x1
Lh = lambda u: -zz**2*(u.diff(sv, 2) + u.diff(zz, 2)) + 2*u
show("half-plane: P'(0) = (L W1, -L W2)", zero(P1.diff(ep).subs(ep, 0).doit() - Lh(W1)) and zero(P2.diff(ep).subs(ep, 0).doit() + Lh(W2)))

# 9. slopes 0.90 along two neighboring radii do not put the net on one slice
prof = lambda q: 0.9/(2*sp.pi)*(1 - sp.cos(2*sp.pi*q)); third = sp.Rational(1, 3)
dT, dX = float(2*prof(third)), float(2*third*sp.sin(sp.pi/5))
show('two radii with slopes 0.90: time difference %.4f, distance %.4f at r=1/3' % (dT, dX), dT > dX)
print('RESULT', 'passed' if all(ok) else 'FAILED')
raise SystemExit(0 if all(ok) else 1)
