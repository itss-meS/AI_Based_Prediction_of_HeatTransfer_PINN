# Domain decomposition (bonus)

The body is cut into slabs along x. Each slab has its own network (4 x 64 tanh), trained on its own piece of the heat equation and on the outer edges it owns. Code: `thermopinn/decomp.py`. Study: `benchmarks/decomp_study.py`.

## Method (XPINN-style interface conditions)
- Each slab network has the starting temperature and its outer fixed edge built in, as in the single network.
- At every cut the two neighbours are pulled together on three quantities, at the same random points: temperature (weight 100), heat flux d(theta)/dx (weight 100) and the equation residual (weight 1).
- Each network treats its neighbour's interface values as fixed numbers, exchanged once per step. So every slab can be trained in its own process (`torch.distributed`, gloo, one all-reduce of a small table per step), and the serial and parallel versions do the same maths.
- Same total points per step as the single network (4096 split over the slabs). The outer edge and interface points are drawn per step.
- The stitched prediction asks the slab that contains each point.

## Results (Adam only, 3000 steps, 2 slabs, 2-core CPU, one seed)

| Case | Setting | Time (s) | Speedup vs one network | Relative error | Peak memory (MB) |
|---|---|---|---|---|---|
| `rod_mixed` | one network | 150 | 1.00 | 0.33% | 748 |
| | 2 slabs, 1 process | 156 | 0.96 | 0.98% | 749 |
| | 2 slabs, 2 processes | 101 | 1.48 | 1.24% | 1498 |
| `plate_spot` | one network | 328 | 1.00 | 1.36% | 845 |
| | 2 slabs, 1 process | 249 | 1.32 | 2.28% | 846 |
| | 2 slabs, 2 processes | 162 | 2.02 | 2.12% | 1692 |

What it shows:
- The decomposed version works and stays inside the 3% error bar, but on these small problems **one network is more accurate** (the cut adds error, and the rod's hot spot sits next to it).
- On the plate, two slabs in two processes are 2.02 times faster. Part of that is the smaller per-slab problem (1.32 times even in one process), not only the second core.
- Decomposition is meant to pay off when a problem is too large for one network or when many processes are available. Neither is tested here.

## Limits
- The energy balance term is not part of the decomposed loss, so no energy-gap figure is given for it.
- One seed per setting. Interface weights (100, 100, 1) were not tuned.
- Slabs along x only, equal width, 1D and 2D tested (the code is written for 3D but untested there).
- More than 2 slabs is untested.

Run: `python benchmarks/decomp_study.py plate_spot --steps 3000` (`--slabs 4` to try more).
