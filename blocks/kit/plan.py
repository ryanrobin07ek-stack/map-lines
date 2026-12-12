import sys, numpy as np, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import net, profile
R = net.build()
profile.solve(R)
rep = profile.check(R)
for e in rep: print(('OK ' if e['ok'] else 'BAD'), e)
fig, ax = plt.subplots(figsize=(16, 13))
for r in R.values():
    p = r.path.p; z = r.prof(r.path.s) if r.prof else np.zeros(len(p))
    sc = ax.scatter(p[:, 0], p[:, 1], c=z, s=1.2, cmap='viridis', vmin=-7, vmax=27)
    m = p[len(p) // 2]; ax.text(m[0], m[1], r.id, fontsize=7)
plt.colorbar(sc, label='z (m)'); ax.set_aspect('equal'); ax.grid(alpha=.3)
plt.savefig(sys.argv[1] if len(sys.argv) > 1 else 'out/plan.png', dpi=80, bbox_inches='tight')
