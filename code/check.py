from fractions import Fraction as F
from itertools import product, combinations
from collections import Counter

c = F(1, 2)
C = F(2)
beta = F(1, 8) / C
D = 2 * C / c
delta = F(1, 2**32)

def dot(x, y, xp, yp):
    return sum((a - b) * (p - q)
               for a, b, p, q in zip(x, xp, y, yp))

def sample_types(h, t):
    # rho_h = h is a valid bounded profile for this test.
    if t == 1:
        heights = (-F(1, 8), F(0), h / 4)
    else:
        heights = (-F(1, 2), -F(9, 16), -F(15, 32))

    for scale, b, v in product(
            (F(5, 8), F(3, 4), F(7, 8)),
            heights,
            (F(3, 4), F(1), F(7, 4))):
        a = t * scale
        assert t / 2 < a <= t
        assert F(1, 2) < abs(a - b) <= 1
        assert c <= v <= C
        assert max(b, F(0)) <= C * h

        # Uniform horizontal kernel on [-h^2/4,h^2/4].
        # Its density is 2/h^2.
        for endpoint in (-h*h/4, h*h/4):
            assert c*h*h <= abs(endpoint - v*h*h) <= C*h*h

        # Actual vertical endpoint crosses the test height.
        start = b*h if b < 0 else -h*h
        assert start < 0 < a*h
        assert abs(start - b*h) <= C*h*h
        yield a, b, v

def physical(h, typ, u, sx, sy):
    a, b, v = typ
    x = (sx*u, sy*a*h)
    y = (sx*v*h*h, sy*b*h)
    assert abs(x[0] - y[0]) <= 2
    assert h/2 < abs(x[1] - y[1]) <= h
    return x, y

counts = Counter()
boundary = 0
raw_inversions = 0
error_needed = 0

for t, h, exponent, sx, sy in product(
        (F(1), F(1, 2), F(1, 4)),
        (F(1, 16), F(1, 256)),
        (6, 7, 10),
        (-1, 1), (-1, 1)):

    r = F(1, 2**exponent)
    k = h*r
    assert delta <= k < h <= 2
    assert r <= F(1, 4)
    assert C*r*r <= c/2
    assert 2*r/c <= beta

    large = list(sample_types(h, t))
    small = list(sample_types(k, t))
    assert len(large) == len(small) == 27

    for typ, typ2 in product(large, small):
        a, b, v = typ
        ap, bp, vp = typ2
        d = max(-b, F(0))
        dp = max(-bp, F(0))

        # Solve the physical dot-product equality directly.
        horizontal_gap = v*h*h - vp*k*k
        vertical_product = (a*h - ap*k) * (b*h - bp*k)
        assert horizontal_gap > 0
        u0 = -vertical_product / horizontal_gap

        x0, y = physical(h, typ, u0, sx, sy)
        xp, yp = physical(k, typ2, F(0), sx, sy)
        assert dot(x0, y, xp, yp) == 0

        q = (a - r*ap) / (v - r*r*vp)
        assert 2*beta*t <= q <= 2*t/c
        assert r*q <= beta*t

        boundary += 1

        if b <= 0 and u0 < 0:
            raw_inversions += 1

        if u0 - 2*beta*t*d < -beta*t*dp:
            error_needed += 1
            assert b > 0

        for perturbation in (-1, 0, 1):
            shift = F(perturbation, 128)
            u = u0 + shift
            x, y = physical(h, typ, u, sx, sy)
            value = dot(x, y, xp, yp)

            assert value == shift * horizontal_gap
            sign = (value > 0) - (value < 0)
            assert sign == perturbation
            counts[sign] += 1

            if value >= 0:
                # Main adjusted comparison with rho_h = h.
                left = u - 2*beta*t*d
                right = -beta*t*dp - D*t*h
                assert left >= right

                # For a genuine crossing the error is zero.
                if b <= 0:
                    assert left >= -beta*t*dp

assert boundary == 52488
assert counts == Counter({-1: 52488, 0: 52488, 1: 52488})
assert raw_inversions > 0
assert error_needed > 0

print("boundary configurations", boundary)
print("perturbation checks", sum(counts.values()))
print("negative zero positive", counts[-1], counts[0], counts[1])
print("raw inversions", raw_inversions)
print("positive error necessary", error_needed)

# Test the dependence on the sum of vertical errors.
def corners(rect):
    return list(product(rect[0], rect[1]))

def area(rect):
    return (rect[0][1] - rect[0][0]) * (rect[1][1] - rect[1][0])

rectangle_pairs = 0
corner_checks = 0
widths = [F(1, 2**j) for j in range(1, 13)]

for lam in (F(1), F(1, 2), F(1, 16)):
    family = []
    density = F(0)

    for h in widths:
        rect = ((F(0), lam/64), (3*h/4, 7*h/8))
        y = (h*h, lam*h/8)
        Y2 = -lam*h/8

        for x in corners(rect):
            assert abs(x[0] - y[0]) <= 2
            assert h/2 < x[1] - y[1] <= h
            assert Y2 < 0 < x[1]

        for endpoint in (-h*h/2, h*h/2):
            assert c*h*h <= abs(endpoint - y[0]) <= C*h*h

        assert abs(Y2 - y[1]) <= C*lam*h
        assert area(rect)/h == lam/512
        density += area(rect)/h
        family.append((h, rect, y))

    assert density == 12*lam/512

    for (h, rect, y), (k, rect2, yp) in combinations(family, 2):
        assert k <= h/2
        assert rect2[1][1] < rect[1][0]
        values = [dot(x, y, xp, yp)
                  for x, xp in product(corners(rect), corners(rect2))]
        assert min(values) >= lam*h*h/256
        rectangle_pairs += 1
        corner_checks += len(values)

    print("lambda", lam, "density", density)

assert rectangle_pairs == 198
assert corner_checks == 3168
print("rectangle pairs", rectangle_pairs)
print("corner comparisons", corner_checks)
print("all exact checks passed")
