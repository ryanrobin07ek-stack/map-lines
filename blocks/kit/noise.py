"""Vectorised gradient noise, fBm, ridged and warped variants (numpy). Deterministic from a seed."""
import numpy as np

class Noise:
    def __init__(self, seed):
        rng = np.random.default_rng(seed)
        p = rng.permutation(256)
        self.perm = np.concatenate([p, p]).astype(np.int64)
        ang = rng.random(256) * 2 * np.pi
        self.gx, self.gy = np.cos(ang), np.sin(ang)

    def perlin(self, x, y):
        xi = np.floor(x).astype(np.int64); yi = np.floor(y).astype(np.int64)
        xf = x - xi; yf = y - yi
        xi &= 255; yi &= 255
        P = self.perm
        def grad(ix, iy, dx, dy):
            h = P[P[ix] + iy]
            return self.gx[h] * dx + self.gy[h] * dy
        n00 = grad(xi, yi, xf, yf); n10 = grad(xi + 1, yi, xf - 1, yf)
        n01 = grad(xi, yi + 1, xf, yf - 1); n11 = grad(xi + 1, yi + 1, xf - 1, yf - 1)
        u = xf * xf * xf * (xf * (xf * 6 - 15) + 10); v = yf * yf * yf * (yf * (yf * 6 - 15) + 10)
        a = n00 + u * (n10 - n00); b = n01 + u * (n11 - n01)
        return (a + v * (b - a)) * 1.414

    def fbm(self, x, y, octaves=6, lac=2.0, gain=0.5):
        s = np.zeros_like(x); amp = 1.0; f = 1.0; norm = 0
        for o in range(octaves):
            s += amp * self.perlin(x * f + o * 17.3, y * f - o * 9.1)
            norm += amp; amp *= gain; f *= lac
        return s / norm

    def ridged(self, x, y, octaves=6, lac=2.0, gain=0.5):
        s = np.zeros_like(x); amp = 1.0; f = 1.0; norm = 0; w = np.ones_like(x)
        for o in range(octaves):
            n = 1 - np.abs(self.perlin(x * f + o * 31.7, y * f + o * 7.7))
            n = n * n * w
            w = np.clip(n * 1.6, 0, 1)
            s += amp * n; norm += amp; amp *= gain; f *= lac
        return s / norm
