"""
View the plate results saved by the notebook (outputs/plate_spot_fields.npz).

Run from the repo folder:
    python view_fields.py                      # window with a time slider (finds the file by itself)
    python view_fields.py --save plate.png     # save one picture instead (use --frame to pick the time)
    python view_fields.py --file other.npz     # another file with the same arrays

The file holds: x, tau, network[time, y, x], reference[time, y, x].
Left/right arrow keys also step through time.
"""
import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.widgets import Slider


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", default=None, help="default: plate_spot_fields.npz next to this script or in its outputs folder")
    ap.add_argument("--save", default=None, help="save a picture to this path and exit")
    ap.add_argument("--frame", type=int, default=-1, help="time index for --save (default: last)")
    args = ap.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    name = "plate_spot_fields.npz"
    candidates = [args.file] if args.file else [
        os.path.join(here, name), os.path.join(here, "outputs", name),
        os.path.join(here, "..", "outputs", name), os.path.join("outputs", name), name]
    path = next((c for c in candidates if c and os.path.exists(c)), None)
    if path is None:
        raise SystemExit("Could not find the .npz file. Tried:\n  " + "\n  ".join(c for c in candidates if c)
                         + "\nRun the notebook first, or pass the file: python view_fields.py --file path\\to\\file.npz")
    args.file = path
    d = np.load(path)
    net, ref, tau = d["network"], d["reference"], d["tau"]
    err = np.abs(net - ref)
    n_t = len(tau)
    emax = float(err.max()) or 1.0
    print(f"{args.file}: {n_t} times, grid {net.shape[1]} x {net.shape[2]}, "
          f"overall relative error {np.linalg.norm(net - ref) / np.linalg.norm(ref):.2%}")

    fig, ax = plt.subplots(1, 3, figsize=(13, 4.6))
    plt.subplots_adjust(bottom=0.2, left=0.05, right=0.97, wspace=0.55)
    ims = []
    for a, f, title, cmap, vmax in zip(ax, [net[0], ref[0], err[0]], ["Network", "Reference (finite difference)", "Error"],
                                       ["inferno", "inferno", "viridis"], [1.0, 1.0, emax]):
        im = a.imshow(f, origin="lower", extent=[0, 1, 0, 1], cmap=cmap, vmin=0, vmax=vmax)
        a.set_title(title); a.set_xlabel("x"); a.set_ylabel("y")
        fig.colorbar(im, ax=a, fraction=0.046, pad=0.04)
        ims.append(im)

    def show(k):
        k = int(k)
        for im, f in zip(ims, [net[k], ref[k], err[k]]):
            im.set_data(f)
        fig.suptitle(f"tau = {tau[k]:.4f}    (frame {k} of {n_t - 1})    largest error here: {err[k].max():.4f}")
        fig.canvas.draw_idle()

    if args.save:
        show(args.frame % n_t)
        fig.savefig(args.save, dpi=150, bbox_inches="tight")
        print("saved", args.save)
        return

    slider = Slider(plt.axes([0.2, 0.06, 0.6, 0.04]), "time", 0, n_t - 1, valinit=0, valstep=1)
    slider.on_changed(show)
    fig.canvas.mpl_connect("key_press_event", lambda e: slider.set_val(
        min(n_t - 1, slider.val + 1) if e.key == "right" else max(0, slider.val - 1) if e.key == "left" else slider.val))
    show(0)
    plt.show()


if __name__ == "__main__":
    main()
