import sys, numpy as np, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import net, profile
R = net.build(); profile.solve(R, log=lambda *a: None)
for r in sorted(R.values(), key=lambda r: r.id):
    z = r.prof.z; print(f'{r.id:6s} L={r.path.L:6.0f} zmin={z.min():6.2f} zmax={z.max():6.2f} rank={r.rank}')
views = {'hj': (net.HJ, 1500), 'hjc': (net.HJ, 420), 'split': (net.SPLIT + (60, 60), 650), 'cl': (net.CL, 750), 'rb': (net.RC, 160)}
fig, axs = plt.subplots(2, 3, figsize=(27, 18))
for ax, (k, (c, w)) in zip(axs.ravel(), views.items()):
    for r in sorted(R.values(), key=lambda r: r.prof.z.mean()):
        p = r.path.p; z = r.prof(r.path.s)
        lw = 2 * max(net.half_width(r.xs)) * 72 / (2 * w) * 18 / 2.2
        ax.scatter(p[:, 0], p[:, 1], c=z, s=max(lw, 1) ** 1.2, cmap='turbo', vmin=-7, vmax=27, linewidths=0)
        i = len(p) // 2; ax.text(p[i, 0], p[i, 1], r.id, fontsize=8, clip_on=True)
    ax.set_xlim(c[0] - w / 2, c[0] + w / 2); ax.set_ylim(c[1] - w / 2, c[1] + w / 2); ax.set_aspect('equal'); ax.set_title(k)
plt.savefig('out/zoom.png', dpi=60, bbox_inches='tight')
