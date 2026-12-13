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
| `thermopinn/case.py` | Defines a test problem: shape, edge conditions, starting temperature, optional Biot range. Five ready-made cases. |
| `thermopinn/model.py` | The neural network (plain tanh network, 4 layers of 64) and weight export to JSON. |
| `thermopinn/physics.py` | The four loss terms: heat equation, starting temperature, edge conditions, energy balance. |
| `thermopinn/train.py` | Training loop. One process, or several processes that average gradients every step. Benchmark helper. |
| `thermopinn/reference.py` | Exact formula and finite-difference solver, used to check the network. |
| `thermopinn/cpp_ref.py`, `cpp/fd_solver.cpp` | The same finite-difference solver in C++ with OpenMP. |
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

- Only a rod (1D) and a plate (2D) with a rectangular shape. No 3D block, cylinder or STL upload yet.
- Training is Adam, then an optional L-BFGS polish (`lbfgs_steps`). The polish runs in one process and is not part of the speed benchmark, which uses Adam only so every setup does the same work.
- Built-in fixed edges use `theta = ic + (tau/tau_end) * x * net`, which keeps the starting temperature exact. On the plate the Gaussian tail at the cold edge is 1.7e-4, so that edge equals the starting tail, not exactly zero.
- `time_power=2` draws more sample times near `tau = 0`. On the plate it lowered the error and the early-time energy spike (table below). It was not re-tested on the rods.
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

## Next steps

1. Check the material table and add test cases from textbooks.
2. 3D block and cylinder cases.
3. Domain decomposition: one small network per region with matching conditions at the borders.
4. GPU timing on Colab or Kaggle.
5. Website: read `outputs/*.npz` and `outputs/*_weights.json`.
