# Color-Controllable Image Generation via GAN-Diffusion Model

**Yixin Wang · University of Waterloo**

[Final report](final_report/CS680_report.pdf) · [Final results](results/experiment2/report_method_summary.csv) · [Checkpoints and raw samples](https://github.com/wangyixin2013/color-controlled-gan-diffusion/releases/tag/v1.0.0)

Can a GAN provide color control through the initial state of a frozen diffusion model? This completed research project trains a conditional GAN to generate a noisy intermediate image, then lets a pretrained DDPM finish generation **without color guidance during denoising**. Experiments on CIFAR-10 measure how the handoff timestep trades color accuracy against distribution quality and inference cost.

![A latent vector and color target enter a conditional GAN; its intermediate state is denoised by a frozen DDPM without color guidance.](final_report/figures/pipeline.png)

*The pipeline from the final report, showing the first evaluation sample at t=300 and c=0.3.*

## Main findings

- Short handoffs (t=10–100) largely preserve the GAN's initial color accuracy: the absolute mean change in paired MAE is below 0.001.
- All six hybrid models have lower pooled FID and KID than the direct GAN. Longer denoising chains improve feature-distribution alignment while increasing color error.
- At **t=300**, the hybrid reaches **0.1011 MAE**, **231.7 FID**, and **2.644 seconds/image**: lower color error and **8.6× faster inference** than guided DDPM, with a slightly higher FID.
- No hybrid improves both MAE and FID over guided DDPM. The results support a trade-off, rather than a single best method for every objective.

## Final results

Each conditional method uses 16 held-out images at each of four targets, for 64 images per method. Standard DDPM supplies 64 unconditional images. MAE averages the absolute errors in the two green-channel margins. FID and KID use pooled samples and 64 real CIFAR-10 test images. LPIPS measures within-target perceptual diversity; higher LPIPS does not imply greater realism.

For target-wise MAE and LPIPS, standard DDPM reuses the same 16 unconditional images across targets; pooled FID and KID use all 64 unique unconditional samples.

| Method | MAE ↓ | FID ↓ | KID ↓ | LPIPS | Seconds/image ↓ | Speedup vs. guided DDPM |
|---|---:|---:|---:|---:|---:|---:|
| Direct GAN | 0.0788 | 287.3 | 0.1384 | 0.347 | 0.0085 | 2672.2× |
| Hybrid t=10 | 0.0715 | 279.1 | 0.1214 | 0.340 | 0.119 | 191.0× |
| Hybrid t=25 | 0.0743 | 255.9 | 0.0766 | 0.371 | 0.254 | 89.4× |
| Hybrid t=50 | 0.0726 | 254.0 | 0.0519 | 0.381 | 0.481 | 47.1× |
| Hybrid t=100 | 0.0782 | 249.0 | 0.0574 | 0.373 | 0.943 | 24.0× |
| Hybrid t=300 | 0.1011 | 231.7 | 0.0366 | 0.379 | 2.644 | 8.6× |
| Hybrid t=500 | 0.1563 | 210.8 | 0.0098 | 0.455 | 4.562 | 5.0× |
| Guided DDPM | 0.1248 | 224.7 | 0.0160 | 0.455 | 22.654 | 1.0× |
| Standard DDPM | 0.2020 | 203.3 | 0.0090 | 0.460 | 9.382 | 2.4× |

Speedups are calculated from unrounded times. Timing uses batch size four on an NVIDIA GeForce RTX 2070 with Max-Q Design and excludes model loading, file I/O, and metric computation. These are inference savings; incomplete intermediate-GAN training-time records prevent a claim of lower total computation.

![Paired color MAE and state-matched raw and centered SWD before and after denoising across six handoff timesteps.](final_report/figures/paired-summary.png)

*Experiment 1: the same 384 hybrid samples before and after denoising. At t=300, mean MAE rises from 0.0486 to 0.1011; at t=500, from 0.0626 to 0.1563. SWD ratios compare generated states with references at the corresponding noise level; they do not establish perceptual improvement by themselves.*

![Requested versus achieved green-to-red and green-to-blue margins for all nine methods.](final_report/figures/final-response.png)

*Requested versus achieved color margins. The dashed line denotes exact matching; error bars are standard errors over 16 images per target. Denoising can amplify a green bias and overshoot the requested margin.*

![The first two evaluation images from each method for targets 0, 0.3, and 0.1.](final_report/figures/visual-comparison.png)

*The report's visual comparison: targets c=0, 0.3, and 0.1, with two samples per target. These are the first two evaluation samples, not examples selected for visual quality. Standard DDPM repeats its unconditional samples across targets.*

The [final report](final_report/CS680_report.pdf) contains the derivations, experimental protocol, paired bootstrap intervals, discussion, and references. [Full-precision CSVs and PDF figures](results/) accompany the results above.

## Method

For each handoff t ∈ {10, 25, 50, 100, 300, 500}, a separate GAN learns states from the pretrained DDPM's forward process:

$$x_t = \sqrt{\bar\alpha_t}\,x_{\mathrm{clean}} + \sqrt{1-\bar\alpha_t}\,\epsilon,\qquad \epsilon\sim\mathcal N(0,I).$$

The generator takes a 100-dimensional latent vector and a scalar target c. It uses a lightweight StyleGAN2-inspired architecture with a condition embedding, a style mapping network, modulated convolutions, noise injection, and RGB skip connections. Outputs have no final tanh because noisy diffusion states are unbounded. The discriminator sees real forward-noised states and generated states. The frozen DDPM is not used for reverse denoising or backpropagation during GAN training.

Color control acts on spatial channel means in normalized RGB units:

$$d_R(x)=\mu_G(x)-\mu_R(x),\qquad d_B(x)=\mu_G(x)-\mu_B(x),$$
$$\ell_c(x)=\max(0,c-d_R(x))+\max(0,c-d_B(x)).$$

The generator combines a non-saturating adversarial loss with this hinge loss, weighted by λ=5. The hinge loss enforces a lower bound; evaluation MAE also penalizes overshoot. Training samples c continuously from [0, 0.3], while evaluation uses {0, 0.1, 0.2, 0.3}. A target of zero requests no positive green margin; it does not request grayscale.

At inference, the GAN output initializes the frozen `google/ddpm-cifar10-32` DDPM at index t. The reverse chain takes t+1 U-Net evaluations, with no added forward noise or color guidance, and clips the final output to [−1, 1]. The direct GAN baseline is trained on exactly clean images and performs no reverse diffusion; its label t=0 is distinct from scheduler index zero. The project's focus is intermediate-state conditioning and the handoff trade-off, rather than a new GAN architecture.

## Reproduce the experiments

### Environment

```bash
git clone https://github.com/wangyixin2013/color-controlled-gan-diffusion.git
cd color-controlled-gan-diffusion
python -m venv .venv
```

Activate the environment with `.\.venv\Scripts\Activate.ps1` in Windows PowerShell, or `source .venv/bin/activate` in a POSIX shell, then install the recorded versions:

```bash
python -m pip install -r requirements.txt
```

The recorded environment uses Python 3.12.4, Windows 11, PyTorch 2.13.0+cu126, and torchvision 0.28.0+cu126. [The environment record](results/training/environment.json) and [original package listing](results/training/package_versions.txt) preserve the actual experimental versions; the package listing retains its original UTF-16 encoding. CUDA is required by clean-GAN training and guidance refinement. Evaluation downloads CIFAR-10, the base DDPM, and metric-network weights as needed. Comparable timing requires the original hardware and software.

### Checkpoints and saved tensors

The [v1.0.0 release](https://github.com/wangyixin2013/color-controlled-gan-diffusion/releases/tag/v1.0.0) mirrors the finalized experiment assets:

| Download | Contents |
|---|---|
| [selected-generator-weights.zip](https://github.com/wangyixin2013/color-controlled-gan-diffusion/releases/download/v1.0.0/selected-generator-weights.zip) | Exactly 25 selected generator state dictionaries across seven training directories. |
| [experimental-samples.zip](https://github.com/wangyixin2013/color-controlled-gan-diffusion/releases/download/v1.0.0/experimental-samples.zip) | 384 paired hybrid samples, 64 direct GAN samples, 64 standard DDPM samples, 64 final guided samples, and all 32 pilot conditions (four images each), including original tensors, trajectories, metadata, seeds, and timing. |
| [prerefinement-inputs.zip](https://github.com/wangyixin2013/color-controlled-gan-diffusion/releases/download/v1.0.0/prerefinement-inputs.zip) | Original manifests, checkpoint/guidance selections, pilot records, baseline summaries, and 48 replaced guided samples needed by the refinement procedure. |
| [asset-inventory.json](https://github.com/wangyixin2013/color-controlled-gan-diffusion/releases/download/v1.0.0/asset-inventory.json) · [SHA256SUMS.txt](https://github.com/wangyixin2013/color-controlled-gan-diffusion/releases/download/v1.0.0/SHA256SUMS.txt) | Exact member paths, byte sizes, and SHA-256 checksums. |

Download manually or use GitHub CLI. Run the following **from the repository root**, keeping all five Python files together:

```bash
gh release download v1.0.0 --repo wangyixin2013/color-controlled-gan-diffusion --pattern selected-generator-weights.zip --pattern experimental-samples.zip --pattern prerefinement-inputs.zip --pattern asset-inventory.json --pattern SHA256SUMS.txt
python -m zipfile -e selected-generator-weights.zip .
python -m zipfile -e experimental-samples.zip .
python -m zipfile -e prerefinement-inputs.zip .
```

Extract directly into the root with no extra enclosing directory. The weights restore `stylegan2_x0_clean_green/`, `stylegan2_xt_green_t10/`, `stylegan2_xt_green_t25/`, `stylegan2_xt_green_t50/`, `stylegan2_xt_green_t100/`, `stylegan2_xt_green/` (t=300), and `stylegan2_xt_green_t500/`. The sample and reproducibility archives restore the original `main_experiment/`, `x0_baseline/`, and `guidance_refinement/` runtime layout. Retain the raw tensors: clipping and quantizing to PNG changes some metric calculations.

[assets/checkpoint_manifest.csv](assets/checkpoint_manifest.csv) supplies all 28 target/timestep selections, the 25 distinct relative weight paths, and checksums. Historical selection CSVs retain their original absolute paths as records; inference resolves checkpoints relative to the scripts. The manifest is the final selection, so no new screening is needed.

### Evaluate saved samples

After extracting all three archives:

```bash
# Check the intermediate-state checkpoint selections.
python evaluate_main_experiment.py --phase check

# Experiment 1: paired metrics and figures from saved tensors.
python evaluate_main_experiment.py --phase experiment1

# Final Experiment 2: all nine methods, using refined guidance.
python refine_guidance.py --phase metrics --old main_experiment --x0 x0_baseline --out guidance_refinement
```

These metric phases reuse saved generated images. They may construct real reference states or download evaluation dependencies, and write recomputed metrics/figures into the runtime directories. The original reported CSVs and PDFs in `results/` remain unchanged. Final Experiment 2 comes from the completed guidance refinement, rather than the earlier main-experiment or x0-baseline comparison.

For inference from the selected weights, the supported generation phases are:

```bash
python evaluate_main_experiment.py --phase gan --batch-size 4
python evaluate_main_experiment.py --phase main --batch-size 4 --selected-scales 5 5 5 20
python evaluate_x0_baseline.py --phase generate
python refine_guidance.py --phase all --old main_experiment --x0 x0_baseline --out guidance_refinement
```

Generation resumes existing batches and creates missing ones. The main phase uses the original guidance strengths to preserve the pre-refinement inputs expected by `refine_guidance.py`.

`evaluate_stylegan_x300.py` is a historical quick evaluation of t=300 only, with fixed original-weight epochs 1–18, four images per target, and no CLI options:

```bash
python evaluate_stylegan_x300.py
```

It skips unavailable epochs, so the selected-weight release permits a partial replay of that historical scan. It does not reproduce checkpoint screening for all six intermediate timesteps. Similarly, `evaluate_x0_baseline.py --phase screen` requires the full training history to repeat the original x0 screening; final inference uses the supplied selections.

### Training and guidance selection

Use a separate fresh checkout before extracting inference weights to start new training; discriminator and optimizer states are not in the inference release:

```bash
python train_styleGAN.py --timesteps 300 10 25 50 100 500 --epochs 20
python evaluate_x0_baseline.py --phase train
```

All seven generators complete 20 epochs on CIFAR-10, using training batch size 64, Adam learning rate 10⁻³ and betas (0, 0.99), lazy R1 coefficient 0.01 every 16 steps, EMA half-life 10,000 images, and training seed 42. Path-length regularization is disabled. `train_styleGAN.py` also supports `--x300-epochs` and explicit `--allow-weights-only-resume`; exact training-state resume requires the original local training checkpoints. The original t=300 run resumed from a saved state.

The guided baseline tests s ∈ {1, 5, 7.5, 10, 15, 20, 100, 500}, with four pilot images per target/strength and seed base 81000. Refinement adds 7.5, 10, and 15 to the original search. Minimum balanced pilot MAE selects strengths **5, 10, 7.5, 10** for c=0, 0.1, 0.2, 0.3, breaking ties toward the smaller strength. Only the three changed guided conditions were generated again; the remaining evaluation samples were reused. Held-out evaluation uses seed base 91000. [Selection records](results/guidance_refinement/) preserve the full pilot evidence.

## Scope and limitations

These experiments use one training run per GAN and only 16 images per conditional target. Pooled FID has finite-sample bias, KID can have high variance, and intentional color shifts also affect their features. The real–real FID at N=64 is about 189.7. Scores therefore accompany visual comparisons rather than establish absolute realism or a large-scale benchmark.

Each handoff has a separately trained generator, so cross-timestep comparisons reflect both initialization quality and reverse-chain length. The control signal concerns whole-image RGB averages, not individual objects, spatial regions, or perceptual color spaces. Training uses a lower-bound hinge loss while MAE penalizes overshoot; longer chains can increase a green bias and still worsen accuracy. Inference speedups do not establish reduced total training-plus-inference cost.

## Repository contents

```text
color-controlled-gan-diffusion/
├── README.md
├── requirements.txt
├── .gitignore
├── train_styleGAN.py
├── evaluate_stylegan_x300.py
├── evaluate_main_experiment.py
├── evaluate_x0_baseline.py
├── refine_guidance.py
├── assets/checkpoint_manifest.csv
├── final_report/
│   ├── CS680_report.pdf
│   └── figures/
└── results/
    ├── checkpoint_selection/
    ├── experiment1/
    ├── experiment2/
    ├── guidance_refinement/
    └── training/
```

Code, numerical results, PDF figures, environment records, and release payloads match the [finalized experiment snapshot](https://github.com/wangyixin2013/cs680-final-project/tree/6c2c1dc24b3719b861e147066284d5e123ddcbfb). This public presentation adds the supplied final report and previews of its figures. The report includes related work, references, and an acknowledgement of ChatGPT assistance with code development, exposition, analysis, and drafting.
