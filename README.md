# PET-FlowMAP: Flow Matching-Based PET Image Reconstruction

[Fumio Hashimoto](https://fumiohashimoto.github.io/), Ziqian Huang, [Tatsuya Yokota](https://sites.google.com/site/yokotatsuya/), and [Kuang Gong](https://gong-lab.com/)

This repository provides simulation code for 2D PET image reconstruction using a flow matching model and penalized EM.

**Preprint** — [Flow Matching-Based PET Image Reconstruction](https://arxiv.org/abs/2608.20112), arXiv:2608.20112 (2026).

## Overview

![Framework](figs/overview.svg)
Overview of (a) PET-FlowDPS and (b) the proposed PET-FlowMAP. In step (1), both methods estimate a destination image using the pretrained flow model. In step (2), (a) PET-FlowDPS applies a data-consistency update using the gradient of the log-likelihood, and (b) PET-FlowMAP performs a MAP reconstruction that balances data fidelity and the conditional flow-based prior. In step (3), the refined destination estimate is propagated to the next flow time point using the respective stochastic propagation rules. The purple contours in step (2) represent the PET log-likelihood, and the blue contours in (b-2) represent the conditional flow-based prior approximated by a Gaussian distribution.

## Requirements

Create and activate the Conda environment with

```bash
conda env create -f environment.yml
conda activate flowrecon
```

## Quick Start

1. Download the pretrained model and test data from [this link](https://drive.google.com/drive/folders/1wWljph4DQ-Sy4-TbTnx1idx2dXrbOIJ7?usp=sharing).
2. Save the pretrained model as `./checkpoints/ema.30000.pt`
   and the test data as `./data/test_data.npz`.
3. Run:

   ```bash
   bash run_flowrecon_2d.sh
   ```

4. Find the five reconstructions and their pixelwise mean in `./results/`.

   ```text
   results/output_proposed1.npy
   results/output_proposed2.npy
   results/output_proposed3.npy
   results/output_proposed4.npy
   results/output_proposed5.npy
   results/output_proposed_mean.npy
   ```

**MLEM baseline** (optional)

Run 100 MLEM iterations on the same measurement.

```bash
bash run_mlem_2d.sh
```

The output is `results/output_mlem.npy`. To try a different iteration count
without overwriting the first result, run `bash run_mlem_2d.sh --mlem-iters 50 --out results/mlem50`.

## Notes

- This implementation reconstructs one 128 × 128 slice.
- PET forward and back projection use [parallelproj](https://parallelproj.readthedocs.io/).
- Edit [run_flowrecon_2d.sh](run_flowrecon_2d.sh) to change `K=50`, `N=10`, `BETA=50` or `RUNS=5`.

## Citation

If you use this code in your research, please cite the preprint.

```bibtex
@misc{Hashimoto2026FlowRecon,
  title         = {Flow Matching-Based {PET} Image Reconstruction},
  author        = {Hashimoto, Fumio and Huang, Ziqian and Yokota, Tatsuya and Gong, Kuang},
  year          = {2026},
  eprint        = {2608.20112},
  archivePrefix = {arXiv},
  primaryClass  = {eess.IV},
  url           = {https://arxiv.org/abs/2608.20112}
}
```

## Acknowledgements

- [OpenAI guided-diffusion](https://github.com/openai/guided-diffusion) and
  [rectified-flow-pytorch](https://github.com/lucidrains/rectified-flow-pytorch)
- [DDIPrecon for PET](https://github.com/fumiohashimoto/DDIPrecon_for_PET) and [parallelproj](https://parallelproj.readthedocs.io/)
- [BrainWeb](https://brainweb.bic.mni.mcgill.ca/) simulation data

See [third-party notices](THIRD_PARTY_NOTICES.md).

## Contact

For questions, please contact [Fumio Hashimoto](mailto:fumio.hashimo@ufl.edu).
