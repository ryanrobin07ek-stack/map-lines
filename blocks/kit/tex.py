"""Procedural tiling textures (numpy noise), returned as PIL images."""
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

def tnoise(n, sigma, seed):
    r = np.random.default_rng(seed).random((n, n))
    big = np.tile(r, (3, 3)); g = gaussian_filter(big, sigma)[n:2 * n, n:2 * n]
    g = (g - g.mean()) / (g.std() + 1e-9); return g

def img(a): return Image.fromarray(np.clip(a * 255, 0, 255).astype(np.uint8))

def asphalt(n=512):
    a = 0.31 + 0.012 * tnoise(n, 24, 1) + 0.02 * tnoise(n, 3, 2) + 0.045 * tnoise(n, 0.6, 3)
    sp = np.random.default_rng(4).random((n, n)); a += np.where(sp > 0.988, 0.14, 0) + np.where(sp < 0.008, -0.07, 0)
    rgb = np.stack([a, a * 1.0, a * 1.03], -1)
    return img(rgb)

def concrete(n=512):
    a = 0.70 + 0.04 * tnoise(n, 30, 11) + 0.025 * tnoise(n, 2, 12) + 0.02 * tnoise(n, 0.7, 13)
    rgb = np.stack([a, a * 0.985, a * 0.95], -1)
    return img(rgb)

def dirt(n=512):
    a = 0.50 + 0.06 * tnoise(n, 18, 21) + 0.05 * tnoise(n, 3, 22) + 0.04 * tnoise(n, 0.7, 23)
    st = np.random.default_rng(24).random((n, n)); a += np.where(st > 0.99, 0.15, 0)
    # two wheel ruts along v (rows), road spans u 0..1 twice per tile width (u = lateral / 2.6)
    u = np.linspace(0, 1, n, endpoint=False)
    rut = np.exp(-((np.abs(((u * 2) % 1) - 0.5) - 0.28) / 0.06) ** 2)
    a = a - 0.08 * rut[None, :]
    rgb = np.stack([a * 1.0, a * 0.80, a * 0.58], -1)
    return img(rgb)

def grass(n=512):
    a = 0.62 + 0.05 * tnoise(n, 10, 31) + 0.07 * tnoise(n, 2, 32) + 0.09 * tnoise(n, 0.6, 33)
    return img(np.stack([a, a, a], -1))      # neutral detail: colour comes from vertex colours

def tiles(n=256):
    a = np.full((n, n), 0.86) + 0.02 * tnoise(n, 1.5, 41)
    k = n // 4; a[::k, :] = 0.55; a[:, ::k] = 0.55; a[1::k, :] = 0.65; a[:, 1::k] = 0.65
    return img(np.stack([a, a * 0.99, a * 0.95], -1))

def metal(n=128):
    a = 0.72 + 0.03 * tnoise(n, 6, 51) + 0.02 * tnoise(n, 0.5, 52)
    return img(np.stack([a, a, a * 1.02], -1))

def pavers(n=512, base=(0.58, 0.58, 0.57), seed=61, var=0.06):
    """interlocking blocks: 200 x 100 mm in stretcher bond, 1 m tile; each block its own shade, dark sand joints"""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:n, 0:n] / n                     # metres within the tile
    row = np.floor(y / 0.1).astype(int); xo = x + (row % 2) * 0.1
    col = np.floor(xo / 0.2).astype(int) % 5
    shade = rng.normal(0, var, (10, 5))[row % 10, col]
    fx = (xo % 0.2) / 0.2; fy = (y % 0.1) / 0.1
    joint = np.minimum(np.minimum(fx, 1 - fx) * 0.2, np.minimum(fy, 1 - fy) * 0.1) < 0.006
    bevel = np.minimum(np.minimum(fx, 1 - fx) * 0.2, np.minimum(fy, 1 - fy) * 0.1) < 0.012
    a = 1 + shade + 0.03 * tnoise(n, 1.2, seed + 1)
    a = np.where(bevel, a * 0.88, a); a = np.where(joint, 0.55, a)
    rgb = np.stack([a * base[0], a * base[1], a * base[2]], -1)
    return img(rgb)

def ballast(n=256):
    rng = np.random.default_rng(81)
    a = 0.5 + 0.10 * tnoise(n, 0.6, 82) + 0.06 * tnoise(n, 1.5, 83) + 0.04 * tnoise(n, 6, 84)
    rgb = np.stack([a * 0.95, a * 0.90, a * 0.84], -1)
    return img(rgb)

def build():
    return dict(asphalt=(asphalt(), 'jpg'), concrete=(concrete(), 'jpg'), dirt=(dirt(), 'jpg'), grass=(grass(), 'jpg'),
                tiles=(tiles(), 'jpg'), metal=(metal(), 'jpg'), cabro=(pavers(), 'jpg'), ballast=(ballast(), 'jpg'), sidewalk=(pavers(base=(0.72, 0.70, 0.66), seed=91, var=0.03), 'jpg'),
                cabro_edge=(pavers(base=(0.30, 0.29, 0.29), seed=71, var=0.04), 'jpg'))

MATERIALS = dict(
    asphalt=dict(tex='asphalt', rough=0.92, uvscale=1.0),
    asphalt_ramp=dict(tex='asphalt', rough=0.92, color=(0.96, 0.96, 0.96, 1)),
    dirt=dict(tex='dirt', rough=1.0, alpha=True),
    cabro=dict(tex='cabro', rough=0.85, alpha=True),
    cabro_edge=dict(tex='cabro_edge', rough=0.85),
    wall2=dict(color=(0.93, 0.92, 0.88, 1), rough=0.9, nocolor=True),
    roof2=dict(color=(0.32, 0.34, 0.37, 1), rough=0.6, metal=0.3, nocolor=True),
    ballast=dict(tex='ballast', rough=1.0),
    rail=dict(color=(0.45, 0.40, 0.36, 1), rough=0.4, metal=0.8, nocolor=True),
    sleeper=dict(color=(0.55, 0.54, 0.51, 1), rough=0.9, nocolor=True),
    wire=dict(color=(0.15, 0.15, 0.15, 1), rough=0.5, metal=0.5, nocolor=True, double=True),
    sidewalk=dict(tex='sidewalk', rough=0.9),
    sig_body=dict(color=(0.08, 0.08, 0.08, 1), rough=0.6, nocolor=True),
    sig_ns_r=dict(color=(0.35, 0.02, 0.02, 1), emissive=(1.0, 0.08, 0.05), nocolor=True),
    sig_ns_a=dict(color=(0.35, 0.22, 0.02, 1), emissive=(1.0, 0.6, 0.05), nocolor=True),
    sig_ns_g=dict(color=(0.02, 0.30, 0.10, 1), emissive=(0.1, 1.0, 0.35), nocolor=True),
    sig_ew_r=dict(color=(0.35, 0.02, 0.02, 1), emissive=(1.0, 0.08, 0.05), nocolor=True),
    sig_ew_a=dict(color=(0.35, 0.22, 0.02, 1), emissive=(1.0, 0.6, 0.05), nocolor=True),
    sig_ew_g=dict(color=(0.02, 0.30, 0.10, 1), emissive=(0.1, 1.0, 0.35), nocolor=True),
    mark_white=dict(color=(0.93, 0.93, 0.9, 1), rough=0.6, nocolor=True),
    mark_yellow=dict(color=(0.95, 0.75, 0.12, 1), rough=0.6, nocolor=True),
    verge=dict(tex='grass', rough=1.0, color=(1, 1, 1, 1)),
    concrete=dict(tex='concrete', rough=0.85, double=True),
    liner=dict(tex='tiles', rough=0.5, double=True),
    guardrail=dict(tex='metal', rough=0.35, metal=0.8, double=True, nocolor=True),
    post=dict(color=(0.55, 0.56, 0.58, 1), rough=0.5, metal=0.6, nocolor=True),
    delineator=dict(color=(0.95, 0.95, 0.95, 1), rough=0.5, nocolor=True, emissive=(0.0, 0.0, 0.0)),
    reflector=dict(color=(1.0, 0.45, 0.05, 1), rough=0.3, nocolor=True, emissive=(0.6, 0.25, 0.0)),
    lamp=dict(color=(1.0, 0.95, 0.85, 1), rough=0.3, nocolor=True, emissive=(1.0, 0.92, 0.75)),
    terrain=dict(tex='grass', rough=1.0),
    roof=dict(color=(0.55, 0.22, 0.14, 1), rough=0.8, nocolor=True),
    wall=dict(color=(0.86, 0.80, 0.68, 1), rough=0.9, nocolor=True),
    bark=dict(color=(0.36, 0.27, 0.19, 1), rough=0.95, nocolor=True),
    leaf=dict(color=(1, 1, 1, 1), rough=0.9),
    sign=dict(color=(0.05, 0.32, 0.17, 1), rough=0.5, nocolor=True),
    signtext=dict(color=(0.95, 0.95, 0.95, 1), rough=0.5, nocolor=True, emissive=(0.25, 0.25, 0.25)),
)
