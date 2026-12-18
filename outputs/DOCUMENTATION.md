# ThermoPINN: technical documentation

A Physics-Informed Neural Network (PINN) that predicts temperature in a solid over space and time, trained from the heat equation alone (no dataset), with parallel training and a benchmark.

## 1. Equation and units

Heat conduction, constant properties, no heat source:

    dT/dt = alpha * (d2T/dx2 + d2T/dy2 + d2T/dz2),      alpha = k / (rho * cp)

| Symbol | Meaning | Unit |
|---|---|---|
| T | temperature | degree C |
| t | time | s |
| x, y, z | position | m |
| k | thermal conductivity | W/(m K) |
| rho | density | kg/m^3 |
| cp | specific heat | J/(kg K) |
| alpha | thermal diffusivity | m^2/s |
| h | convective heat transfer coefficient | W/(m^2 K) |
| L | side length of the body | m |

The network works in scaled variables, so one network does not depend on the material:

    theta = (T - T_amb) / (T_hot - T_amb)        x, y, z = position / L
    tau   = alpha * t / L^2                        Bi = h * L / k

    d(theta)/d(tau) = laplacian(theta)

Back to real units: `T = T_amb + theta * (T_hot - T_amb)` and `t = tau * L^2 / alpha`. One unit of tau lasts L^2/alpha (for L = 0.2 m: Copper 5.7 min, Steel 51 min, Concrete 14 h).

## 2. Materials

The code reads `data/materials.csv` (columns `material, k, rho, cp, alpha, source`; see `data/README.md`). The values currently in the repo are **starter values** until the checked table is merged. Each row's `alpha` is recomputed as k / (rho * cp).

| Material | k | rho | cp | alpha (m^2/s) |
|---|---|---|---|---|
| Copper | 401 | 8960 | 385 | 1.16e-4 |
| Aluminium | 237 | 2700 | 897 | 9.79e-5 |
| Steel | 50 | 7850 | 490 | 1.30e-5 |
| Concrete | 1.7 | 2400 | 880 | 8.05e-7 |
| Glass | 1.0 | 2500 | 840 | 4.76e-7 |
| Water | 0.6 | 998 | 4182 | 1.44e-7 |
| Air | 0.026 | 1.2 | 1005 | 2.16e-5 |

## 3. Boundary conditions (scaled form, n = outward normal)

| Type | Condition | Meaning |
|---|---|---|
| Fixed temperature | theta = 0 | the face is held at ambient |
| Insulated | d(theta)/dn = 0 | no heat crosses the face |
| Convective | d(theta)/dn = -Bi * theta | heat leaves to the surrounding air; Bi = h L / k |

## 4. Geometries and ready-made cases

All shapes are a rod [0,1], a square [0,1]^2 or a cube [0,1]^3 in scaled length. Initial temperature: **sine** = sin(pi x)[sin(pi y)][sin(pi z)], or **hot spot** = exp(-|x - c|^2 / (2 sigma^2)) with centre c and sigma.

| Case | Shape | Edges | Initial | tau range | Reference solution |
|---|---|---|---|---|---|
| `rod_sine` | 1D | both ends fixed | sine | 0 to 0.2 | exact: exp(-pi^2 tau) sin(pi x) |
| `rod_mixed` | 1D | left insulated, right convective (Bi 5) | hot spot at 0.4, sigma 0.1 | 0 to 0.1 | finite difference |
| `plate_spot` | 2D | left fixed, right convective (Bi 5), top and bottom insulated | hot spot at (0.5, 0.5), sigma 0.12 | 0 to 0.06 | finite difference |
| `rod_mixed_bi`, `plate_spot_bi` | 1D, 2D | same as above, but Bi is a network input (0.01 to 10) | same | same | finite difference at each Bi |
| `block_sine` | 3D | all six faces fixed | sine | 0 to 0.05 | exact: exp(-3 pi^2 tau) sin sin sin |
| `block_center` | 3D | all six faces fixed | hot core at (0.5, 0.5, 0.5), sigma 0.12 | 0 to 0.05 | exact sine series |
| `block_spot` | 3D | left fixed, right convective (Bi 5), four faces insulated | hot spot at the centre, sigma 0.12 | 0 to 0.05 | finite difference |

## 5. How the data is generated

No training dataset is used. Training points are random samples of the problem itself:
- inside the body at random times (the heat equation),
- on the faces (the edge conditions),
- at tau = 0 (the starting temperature),
- on a grid, to compute the heat balance (energy term).

New points are drawn every step. Points are drawn as tau_end * u^p, with p = 2 in the final settings, to put more of them near the start, where temperature changes fastest.

Reference solutions are used only to check accuracy, never to train:
- **Exact formulas:** rod and cube with the sine start; the cube with a hot core and fixed faces (a sine series with 400 terms).
- **Finite difference:** explicit scheme, second order in space, half-cell treatment of the convective edge. Python for 1D, 2D and 3D (time step 0.1 dx^2 in 3D); a C++ OpenMP version for 1D and 2D. Checks: matches the exact rod formula to 0.0009%, the 3D solver to the exact cube to 2e-4, and conserves heat to 0.35% at 41 points per axis.

## 6. The network and the loss

- Fully connected, 4 hidden layers of 64 tanh units, inputs (x[, y, z], tau[, Bi]) mapped to [-1, 1] (Bi on a log scale).
- **Starting temperature and fixed edges are built into the output:** `theta = start(x) + (tau / tau_end) * D(x) * net(x, tau)`. `D` is zero on a fixed face. D is x, 1 - x, or 4x(1 - x) when both faces of an axis are fixed. Fixed faces are built in only where the starting temperature already equals the fixed value.
- Loss = 1 x heat-equation residual + 200 x edge conditions (insulated and convective faces; fixed faces are exact) + 1 x energy balance (+ 100 x starting temperature, unused when it is built in).
- **Energy conservation:** the rate of change of heat stored in the body must equal the heat flowing out through the faces, and it is part of the loss.
- Optimiser: Adam (learning rate 3e-3 falling to 3e-4), then an L-BFGS polish on fixed points. The polish is not part of the parallel benchmark.

## 7. Accuracy checks

Relative L2 error = norm(network - reference) / norm(reference) on a fixed test grid. The energy gap is the largest difference between stored-heat change and cumulative outflow, divided by the largest stored-heat change (the "total form"). Pass bars, set before the final runs: error 3% or less, energy gap 5% or less.

| Case | Seeds | Relative error | Energy gap (total) |
|---|---|---|---|
| `rod_sine` | 1 | 0.005% to 0.02% | about 0% |
| `rod_mixed` | 3 | 0.22% to 0.30% | 1.3% to 2.9% |
| `plate_spot` | 3 | 0.83% (spread 0.04) | 2.3% |
| `block_sine` | 3 | 0.09% to 0.10% | 0.2% to 0.3% |
| `block_center` | 1 | 0.38% | 0.78% |
| `block_spot` | 3 | 1.12% to 1.67% | 1.6% to 3.2% |
| Bi-input rod and plate | 1 | 0.6% to 2.1% | rod: absolute gap 0.004 or less; plate 3% to 12% |

All numbers are from CPU runs on a 2-core machine. The derivative (rate) form of the energy check still spikes at the very first instant, so the scored check is the total form; both are reported by the notebook.

## 8. Parallel implementation

- **Multi-process data-parallel (CPU):** every process holds a copy of the network and draws its own random points; after each backward pass the gradients are averaged (all-reduce, `torch.distributed`, gloo). With the same total points per step this is the same maths as the sequential run, so accuracy is not traded for speed. Also available: weak scaling (each process keeps the full batch).
- **GPU:** `TrainConfig(device="cuda")`, one process. Written, not tested on a GPU in development.
- **C++ OpenMP:** the finite-difference reference solver (`cpp/fd_solver.cpp`) runs its grid loops with OpenMP and reports speedup per thread count.

### Benchmark rules
Same seed, same total points per step, same optimiser, same number of steps, each setting in a fresh process, median of 3 repeats. Reported: training time, speedup, efficiency (speedup / cores used), cores busy (CPU time / wall time), peak memory of all processes, final error, and time to reach a common target error (1.1 x the sequential final error). A threaded sequential run is included as a fair baseline.

Run: `python benchmarks/parallel_benchmark.py plate_spot --workers 2 --repeats 3` (use `--workers 4` or more on a bigger machine). Output: `benchmarks/parallel_benchmark_plate_spot.csv` and `.json`.

### Results (`plate_spot`, 3000 Adam steps, 4096 points per step, 2-core CPU, median of 3 repeats)

| Setting | Time (s) | Speedup | Efficiency | Cores busy | Peak memory (MB) | Final error |
|---|---|---|---|---|---|---|
| sequential, 1 thread | 357 (spread 23) | 1.00 | 1.00 | 0.99 | 837 | 1.36% |
| sequential, 2 threads | 226 (spread 5) | 1.58 | 0.79 | 1.98 | 843 | 1.35% |
| data-parallel, 2 processes, same total work | 213 (spread 8) | 1.68 | 0.84 | 1.80 | 1519 | 1.51% |
| data-parallel, 2 processes, each keeps the full batch (1 run) | 422 | 1.69 (scaled) | 0.85 (T1/Tp = 0.85) | 1.81 | 1692 | 1.07% |

What it shows:
- Two processes train 1.68 times faster than one thread, at 84% efficiency. A single process that uses both cores through threads gets 1.58 times, so on 2 cores the processes win only slightly. A larger gap needs more cores (not measured).
- **Accuracy is close but not identical:** 1.51% against 1.36%, 11% higher, from one seed (each process draws its own random points). The target error for "time to target" was 1.49%, which the 2-process run did not quite reach, so no time to target is given for it.
- Two processes use about 1.8 times the memory of one (each loads its own PyTorch).
- Weak scaling (each process keeps the full 4096 points, so 8192 points per step) takes 1.18 times as long and reaches 1.07% error: more accuracy for a little more time.
- Not measured: GPU, and more than 2 cores. Adam training only; the L-BFGS polish is excluded. Files: `benchmarks/parallel_benchmark_plate_spot.csv` and `.json`.

## 9. How to reproduce

```
pip install -r requirements.txt
jupyter notebook notebooks/ThermoPINN_basic_test.ipynb      # FAST = True in the first cell for a quick run
python benchmarks/parallel_benchmark.py plate_spot --workers 2
python view_fields.py                                      # look at the saved plate field
```
The notebook builds the C++ solver with `g++ -fopenmp` (without OpenMP the solver runs on one thread and the speedup check is SKIPPED).

## 10. Limits

- A trained network is tied to one starting temperature profile. A different hot-spot position or size needs retraining (minutes for the rod, about 20 minutes for the cube on one core).
- With fixed and insulated edges one network serves every material. A convective edge needs the Biot number as an input; the Bi-input networks were trained with one seed each.
- The cube starts with a hot core and has no continuing heat source. A heater that stays on would need a source term in the equation.
- Material values are starter numbers until the checked table is merged.
- Cylinders and holes are not implemented. Domain decomposition (bonus) is in `docs/DOMAIN_DECOMPOSITION.md`; it is tested on the rod and the plate only.

## 11. References

- Cai, Wang, Wang, Perdikaris, Karniadakis, "Physics-Informed Neural Networks for Heat Transfer Problems", J. Heat Transfer 143(6), 2021.
- Raissi, Perdikaris, Karniadakis, "Physics-informed neural networks", J. Comput. Phys. 378, 2019.
- Lu, Meng, Mao, Karniadakis, "DeepXDE", SIAM Review 63(1), 2021 (heat-equation example).
- Jagtap, Karniadakis, "Extended PINNs (XPINN)", Commun. Comput. Phys. 28, 2020.
- Shukla, Jagtap, Karniadakis, "Parallel physics-informed neural networks via domain decomposition", J. Comput. Phys. 447, 2021.
- Takamoto et al., "PDEBench", NeurIPS Datasets and Benchmarks, 2022.
- Incropera and DeWitt, Fundamentals of Heat and Mass Transfer (explicit finite-difference scheme and property tables, via the ch-12 supplement).
