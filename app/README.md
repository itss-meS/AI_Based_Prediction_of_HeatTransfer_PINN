# ThermoPINN Studio (connected to this project)

Run from the project folder (needs `pip install -r requirements.txt`, which includes torch):

    python app/server.py

Open http://127.0.0.1:8000 (another port: `python app/server.py 8080`).

What is connected to the project code:

- Materials: read from `data/materials.csv` through `thermopinn.materials`.
- Saved models: `outputs/<case>_weights.json` and `outputs/<case>_fields.npz` are sent as they are. The UI shows them as "trained PINN" only when the setup matches what the network was trained for (the saved plate and block at Bi = 5, the cube at any Bi).
- Other setups (changed material giving another Bi, edges, hot spot position): solved by `thermopinn.reference` (exact formula where one exists, otherwise the finite-difference solver) and labelled with that source.
- "Train PyTorch (server)" in the Heat equation + PINN tab runs real PyTorch training with `thermopinn.physics.total_loss`, `TrainConfig` and the same evaluation as `train.py`. It uses CUDA when available (and reports the GPU and synchronized training time), otherwise CPU; it shows the loss and relative L2 error while it runs, then loads the new weights. The weights are written to `outputs/app_runs/` and never overwrite the saved models.
- "Start training" (browser demo) is a small in-browser network, kept for use without PyTorch; it is not your PyTorch model.
- Parallel benchmark: reads `benchmarks/parallel_benchmark_<case>.csv` when it exists (it was not in the zip, so the README table is shown instead).
