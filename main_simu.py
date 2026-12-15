import argparse
from pathlib import Path

import numpy as np
import torch

from physics.projector import AttenuatedProjection, PETProjector
from rectified_flow import RectifiedFlow
from solver_pet_flowrecon import Velocity, build_model, mlem, sample_beta


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=("flowrecon", "mlem"), default="flowrecon")
    parser.add_argument("--mlem-iters", type=int, default=100, help="Standalone MLEM iterations")
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/ema.30000.pt"))
    parser.add_argument("--data", type=Path, default=Path("data/test_data.npz"))
    parser.add_argument("--steps", type=int, default=50, help="Sampling steps K")
    parser.add_argument("--em-iters", type=int, default=10, help="Inner EM iterations N")
    parser.add_argument("--beta", type=float, default=50)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    if not args.data.is_file():
        parser.error(f"Missing {args.data}. See Quick Start in README.md.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.method == "mlem":
        if args.mlem_iters < 1:
            parser.error("--mlem-iters must be positive.")
        output = args.out / "output_mlem.npy"
        if output.exists():
            parser.error(f"{output} already exists. Choose another directory with --out.")
    else:
        if min(args.steps, args.em_iters, args.runs) < 1 or not np.isfinite(args.beta) or args.beta <= 0:
            parser.error("K, N, beta and runs must be positive.")
        if not args.checkpoint.is_file():
            parser.error(f"Missing {args.checkpoint}. See Quick Start in README.md.")
        if device.type != "cuda":
            parser.error("Flow reconstruction requires a CUDA GPU.")
        if any(args.out.glob("output_proposed*.npy")):
            parser.error("Flow results already exist. Choose another directory with --out.")

    with np.load(args.data) as data:
        y = torch.from_numpy(data["measured"]).to(device)
        att = torch.from_numpy(data["attenuation"]).to(device)
    if y.shape != (1, 129, 224, 1) or att.shape != y.shape:
        parser.error("Expected measured and attenuation with shape (1, 129, 224, 1).")
    projector = AttenuatedProjection(PETProjector(device), att)
    args.out.mkdir(parents=True, exist_ok=True)

    if args.method == "mlem":
        initial = torch.ones((1, 1, 128, 1, 128), device=device)
        image = mlem(y, initial, args.mlem_iters, projector.forward, projector.back)
        if not torch.isfinite(image).all():
            raise ValueError("Invalid MLEM reconstruction.")
        np.save(output, image.reshape(128, 128).cpu().numpy())
        print(f"Saved MLEM ({args.mlem_iters} iterations) to {output}")
        return

    net = build_model(1)
    weights = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    net.load_state_dict(weights["ema"], strict=True)
    flow = RectifiedFlow(Velocity(net)).cuda().eval().requires_grad_(False)

    images = []
    for run in range(1, args.runs + 1):
        seed = args.seed + run - 1
        print(f"Reconstructing seed {seed}", flush=True)
        image = sample_beta(flow, projector, y, args.beta, seed,
                            n_iter=args.em_iters, steps=args.steps)[0]
        if image.shape != (128, 128) or not np.isfinite(image).all():
            raise ValueError("Invalid reconstruction.")
        np.save(args.out / f"output_proposed{run}.npy", image)
        images.append(image)
    if args.runs > 1:
        np.save(args.out / "output_proposed_mean.npy", np.mean(images, axis=0, dtype=np.float64))
    print(f"Saved reconstructions in {args.out}")


if __name__ == "__main__":
    main()
