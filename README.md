# ThermoPINN: basic layer

A physics-informed neural network (PINN) that predicts temperature over space and time in a rod or a plate.
This is the base layer: the network, the physics, the reference solvers, parallel training and a test notebook.
There is no user interface yet.

## Run it

1. Install Python 3.10 or newer.
2. `pip install numpy matplotlib torch jupyter`
3. Optional, for the C++ solver: a compiler with OpenMP (`g++` on Linux or WSL, MSYS2 or MinGW on Windows).
4. Open `notebooks/ThermoPINN_basic_test.ipynb` and choose Run All. It takes about 8 minutes on a laptop.
   Set `FAST = True` in the first cell for a shorter, less accurate run.

The last cell prints a PASS or FAIL list. The saved notebook in this folder already contains the output of one full run.

## What is in the folder

| Path | What it does |
| --- | --- |
| `thermopinn/case.py` | Defines a test problem: shape, edge conditions, starting temperature, optional Biot range. Eight ready-made cases (rod, plate, 3D block, and Biot-number versions). |
| `thermopinn/model.py` | The neural network (plain tanh network, 4 layers of 64) and weight export to JSON. |
| `thermopinn/physics.py` | The four loss terms: heat equation, starting temperature, edge conditions, energy balance. |
| `thermopinn/train.py` | Training loop. One process, or several processes that average gradients every step. Benchmark helper. |
| `thermopinn/reference.py` | Exact formula and finite-difference solver, used to check the network. |
| `thermopinn/cpp_ref.py`, `cpp/fd_solver.cpp` | The same finite-difference solver in C++ with OpenMP. |
| `thermopinn/viz3d.py` | Interactive 3D view of the block (rotatable volume, time slider). Needs `plotly`. |
| `thermopinn/metrics.py` | Relative error, energy balance check, helpers to evaluate the network on a grid. |
| `thermopinn/materials.py`, `data/materials.csv` | Material table and the conversion from scaled time to real seconds. |
| `notebooks/` | The test notebook. |
| `outputs/` | Files written by the notebook for the website (weights, temperature fields). |

## The idea in short

Everything is scaled: `theta = (T - T_ambient) / (T_hot - T_ambient)`, position divided by plate length, and `tau = alpha * t / L^2`.
For fixed-temperature and insulated edges, one trained network works for every material, because the material only decides how many real minutes one unit of `tau` lasts.
A convective edge also depends on the Biot number `Bi = h L / k`, which differs per material. A network trained at one Bi is valid only at that Bi. The `*_bi` cases take `Bi` as a fourth input (sampled between 0.01 and 10), so one network covers that range.

The network takes `(x, y, tau)` and returns `theta`. It is trained so that it:

1. obeys the heat equation `theta_tau = theta_xx + theta_yy` at random points,
2. starts from the given temperature (built into the output, so `tau = 0` is exact),
   and where a fixed-temperature edge already matches the starting temperature, that edge is built in too (`hard_dirichlet`), so it is exact on that edge and needs no loss term,
3. obeys the edge conditions (fixed temperature, insulated, or convective with `d(theta)/dn = -Bi * theta`),
4. conserves energy: the change of stored heat equals the heat flowing through the edges.

## Parallel training

`TrainConfig(procs=N)` starts N processes. Each draws its own random points, and after every step the processes average their gradients.
With the same total number of points per step (`scaling="strong"`) this is the same maths as the sequential run, so accuracy is not traded for speed.
`tp.benchmark(...)` runs the same training for several process counts and reports time, speedup, efficiency, CPU use and final error.
`scaling="weak"` keeps the full batch in every process, to test how the run scales when the problem grows with the number of processes.

The C++ solver shows the second kind of parallelism, OpenMP threads, on the reference computation.

## Using a GPU

Single-process training can run on an NVIDIA GPU: `tp.TrainConfig(device="cuda")`. The notebook does this by itself when PyTorch can see a GPU, and prints `Training device:` in the first cell.

If it says `cpu` although you have a GPU, your PyTorch is the CPU-only build (its version ends in `+cpu`, or `torch.cuda.is_available()` is `False`). Install the CUDA build in the same virtual environment:

```
nvidia-smi                                   # shows the driver and the highest CUDA version it supports
pip uninstall -y torch
pip install torch --index-url https://download.pytorch.org/whl/cu128
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

Pick the `cuXXX` tag from the selector on pytorch.org that is not newer than the CUDA version shown by `nvidia-smi` (`cu128` is a common choice and covers newer cards). The last line should print `True`.

Notes: several processes (`procs > 1`) always train on the CPU, and `device="cuda"` with `procs > 1` raises an error. A small network on a few thousand points can be slower on a GPU than on a CPU, so the notebook's "CPU versus GPU" table shows where the GPU starts to win. The speedup of 1.7x in the parallel benchmark is for CPU processes only.

## Honest limits of this layer

- Rod (1D), plate (2D) and cube (3D), all with straight faces. No cylinder, holes or STL upload yet. The C++ solver covers 1D and 2D only; the 3D reference is the Python solver.
- Training is Adam, then an optional L-BFGS polish (`lbfgs_steps`). The polish runs in one process and is not part of the speed benchmark, which uses Adam only so every setup does the same work.
- Built-in fixed edges use `theta = ic + (tau/tau_end) * x * net`, which keeps the starting temperature exact. On the plate the Gaussian tail at the cold edge is 1.7e-4, so that edge equals the starting tail, not exactly zero.
- `time_power=2` draws more sample times near `tau = 0`. On the plate it lowered the error and the early-time energy spike (table below). On the mixed-edge rod (3 seeds) it lowered the error from 0.30% to 0.22% and the rate-form gap from 45% to 14%, but raised the total-form gap from 1.3% to 2.9%, so it is a trade there and stays off by default.
- When both faces of an axis are built in, the factor is `4x(1-x)` so its peak is 1. Without that scaling the network had to output about 64 times larger values, and the cube trained to only 12-18% error with Adam. With it, the cube reaches 0.2% with Adam alone.
- The edge weight matters a lot. With the edge-condition weight at 5, the plate error was about 5% and its total energy gap about 12%. At 200 the plate reached about 1.5% and the rods 0.02% to 0.3%. 1000 was worse than 200 (3.9% on the plate), so the value is tuned, not a rule. Wider networks (128 neurons) and more fixed points for L-BFGS did not help, and sampling more times near the start gave no gain.
- The energy balance is checked two ways. The total form (heat stored since the start against heat that has left through the edges) is the one that is scored. The rate form compares slopes in time and still shows a spike of up to about 45% at the very first instant, even when the temperature field is 0.3% off. Both are plotted in the notebook.
- The material values in `data/materials.csv` start as starter numbers. Replace them with the checked table (format and a check command are in `data/README.md`). The notebook loads that file and never overwrites it.
- Process-level parallelism uses `gloo` on the CPU. GPU training works by setting `device="cuda"` but has not been timed here.
- Speedup numbers depend on the machine. The notebook prints the numbers for the machine it runs on.

## Plate results, three seeds, same settings

3000 Adam steps, 4096 points, 200 L-BFGS steps, mean over seeds 1 to 3 (`benchmarks/corrections_study_*.json`).

| Setting | Relative error | Energy gap, total form | Rate-form gap at tau = 0 |
| --- | --- | --- | --- |
| Original | 1.60% +- 0.07 | 2.4% (worst 3.0%) | 0.18 |
| Hard cold edge | 1.03% +- 0.07 | 3.2% (worst 4.2%) | 0.20 |
| Hard cold edge + early time points | 0.83% +- 0.04 | 2.3% (worst 3.1%) | 0.03 |

One network for Bi from 0.01 to 10 (`benchmarks/bi_study.py`, one seed): rod 0.6% to 1.8% error, plate 1.2% to 2.1%, each checked at Bi = 0.0125, 0.1, 1, 3.6, 10. The plate energy gap is 3% to 12%. On the rod the relative gap is not meaningful at Bi <= 0.1, where almost no heat leaves; read the absolute gap (at most 0.004 against about 0.25 of initial heat).

## 3D block view

Open `outputs/block_spot_3d.html` in a browser (it works offline). It shows the hot-spot cube as a glowing volume in 3D space: network, finite difference and absolute error side by side, drag to rotate, scroll to zoom, slider for time. The temperature colour range follows the peak at each time, shown on the slider. The notebook creates the same file. Install the extra package with `pip install plotly`.

## 3D block results

Cube, 41-point finite-difference reference (checked: 2e-4 against the exact formula, 0.35% heat-balance gap, 0.03% against an 81-point grid). Three seeds each (`benchmarks/block_study_*.json`).

| Case | Training | Relative error | Energy gap, total form |
| --- | --- | --- | --- |
| `block_sine` (all faces at ambient, exact answer) | 3000 Adam + 100 L-BFGS | 0.09%, 0.09%, 0.10% | 0.2% to 0.3% |
| `block_spot` (left cold, right convective, rest insulated) | 2000 Adam + 2000 L-BFGS, `time_power=2` | 1.12%, 1.33%, 1.67% | 2.0%, 1.6%, 3.2% |

For `block_spot` the long L-BFGS polish is what makes the difference. With 100 steps the error was 6.4%, with 800 steps 2.1% to 3.5% (one seed above 3%), and with 2000 steps 1.1% to 1.7%. More sample points and a wider network did not help. A run takes about 15 minutes on one CPU core.

## Cube heated at the centre, any solid

Case `block_center`: a cube with a hot core, all six faces held at room temperature. Because every face is fixed, one trained network serves every solid; the material only sets the time scale (seconds = tau * L^2 / alpha).

- Reference: an exact sine series (`reference.analytic_gaussian_dirichlet`), within 2.6e-4 of the 41-point finite-difference solver.
- Shipped model: 2000 Adam + 3000 L-BFGS (`lbfgs_scale=2`, `time_power=2`): 0.378% error, 0.78% total-form energy gap. One seed. The other settings tried are in `benchmarks/block_center_study.json`.
- `outputs/cube_material_page.html` opens offline in a browser. Pick a solid, cube size, core and room temperature; it shows the network, the exact answer and the difference in real mm, degrees C and seconds. It covers tau 0 to 0.05, which is not yet fully cooled, and lists solids only (no Water or Air).
- The cube starts with a hot core and has no continuing heat source. A heater that stays on would need a source term in the equation.

## Parallel benchmark

Results (`plate_spot`, 3000 Adam steps, 4096 points per step, 2-core CPU, median of 3 repeats)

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

Run: `python benchmarks/parallel_benchmark.py plate_spot --workers 2 --repeats 3` (full details in `docs/DOCUMENTATION.md`).

## Domain decomposition (bonus)

`thermopinn/decomp.py` cuts the body into slabs, one network per slab, matched at the cuts, and can train the slabs in separate processes. On the plate (3000 Adam steps, 2 slabs, 2 cores) two processes take 162 s against 328 s for one network (2.02x), at 2.12% error against 1.36%. Details and limits: `docs/DOMAIN_DECOMPOSITION.md`. Run: `python benchmarks/decomp_study.py plate_spot`.

## Next steps

1. Check the material table and add test cases from textbooks.
2. Cylinder and other shapes.
3. Domain decomposition: one small network per region with matching conditions at the borders.
4. GPU timing on Colab or Kaggle.
5. Website: read `outputs/*.npz` and `outputs/*_weights.json`.
