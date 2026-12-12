## AI Based Prediction of Heat Transfer PINN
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
| `thermopinn/case.py` | Defines a test problem: shape, edge conditions, starting temperature. Three ready-made cases. |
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
Because of this, one trained network works for every material. The material only decides how many real minutes one unit of `tau` lasts.
 
The network takes `(x, y, tau)` and returns `theta`. It is trained so that it:
 
1. obeys the heat equation `theta_tau = theta_xx + theta_yy` at random points,
2. starts from the given temperature (built into the output, so `tau = 0` is exact),
3. obeys the edge conditions (fixed temperature, insulated, or convective with `d(theta)/dn = -Bi * theta`),
4. conserves energy: the change of stored heat equals the heat flowing through the edges.
 
## Parallel training
 
`TrainConfig(procs=N)` starts N processes. Each draws its own random points, and after every step the processes average their gradients.
With the same total number of points per step (`scaling="strong"`) this is the same maths as the sequential run, so accuracy is not traded for speed.
`tp.benchmark(...)` runs the same training for several process counts and reports time, speedup, efficiency, CPU use and final error.
`scaling="weak"` keeps the full batch in every process, to test how the run scales when the problem grows with the number of processes.
 
The C++ solver shows the second kind of parallelism, OpenMP threads, on the reference computation.
 
## Honest limits of this layer
 
- Only a rod (1D) and a plate (2D) with a rectangular shape. No 3D block, cylinder or STL upload yet.
- Plain training with Adam. A final polish with L-BFGS would lower the error but is hard to parallelise, so it is left out of the benchmark.
- The energy-balance check is the strictest test. It compares how fast the stored heat changes with the heat leaving through the edges, so it needs the network's time slope to be right, not only its temperature. With the default energy weight of 10 the largest gap was about 13% to 40% (three seeds, mixed-edge rod, 1500 steps), while the temperature error stayed near 3%. The first fast-changing moments after the start are the weak spot. Longer training and an L-BFGS polish are the next things to try.
- The material values are starter numbers to be replaced by the checked table from the data task.
- Process-level parallelism uses `gloo` on the CPU. GPU training works by setting `device="cuda"` but has not been timed here.
- Speedup numbers depend on the machine. The notebook prints the numbers for the machine it runs on.
 
## Next steps
 
1. Check the material table and add test cases from textbooks.
2. 3D block and cylinder cases.
3. Domain decomposition: one small network per region with matching conditions at the borders.
4. GPU timing on Colab or Kaggle.
5. Website: read `outputs/*.npz` and `outputs/*_weights.json`.
 