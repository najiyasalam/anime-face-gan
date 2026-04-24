
# Anime Face Generation using GANs

A deep learning project that trains a **Deep Convolutional GAN (DCGAN)** to generate synthetic anime faces from random noise vectors. Built with PyTorch and designed to run on Google Colab with a T4 GPU.

---

## Table of Contents

1. [Overview](#overview)
2. [Architecture](#architecture)
3. [Project Structure](#project-structure)
4. [Requirements](#requirements)
5. [Setup & Usage](#setup--usage)
6. [Hyperparameters](#hyperparameters)
7. [Training Pipeline](#training-pipeline)
8. [Evaluation Metrics](#evaluation-metrics)
9. [Outputs](#outputs)
10. [References](#references)

---

## Overview

This project implements the DCGAN architecture (Radford et al., 2015) trained on the [Anime Face Dataset](https://www.kaggle.com/datasets/splcher/animefacedataset) from Kaggle. The Generator learns to produce realistic 64×64 RGB anime face images from a 100-dimensional latent noise vector, while the Discriminator learns to distinguish real images from generated ones.

**Key features:**
- Full DCGAN implementation with DCGAN-spec weight initialization
- Label smoothing for training stability
- Live training visualization with per-epoch generated image grids
- Comprehensive evaluation suite: IS, FID, Precision & Recall, PPL, LPIPS Diversity, and Discriminator-based metrics
- Full training checkpoint saving for resumable runs

---

## Architecture

### Generator

Takes a latent noise vector `z` of shape `(batch, 100, 1, 1)` and upsamples it through 5 transposed convolution blocks to produce a `(batch, 3, 64, 64)` image in the `[-1, 1]` range.

```
z (100×1×1) → 1024×4×4 → 512×8×8 → 256×16×16 → 128×32×32 → 3×64×64
```

Each hidden block uses `ConvTranspose2d → BatchNorm2d → ReLU`. The output layer uses `Tanh`.

### Discriminator

Takes a `(batch, 3, 64, 64)` image and classifies it as real or fake via 5 strided convolution blocks, outputting a scalar probability.

```
3×64×64 → 64×32×32 → 128×16×16 → 256×8×8 → 512×4×4 → 1×1×1
```

Each hidden block uses `Conv2d → BatchNorm2d → LeakyReLU(0.2)`. The output uses `Sigmoid`. The first layer has no BatchNorm, following the DCGAN paper.

### Weight Initialization

All Conv and ConvTranspose layers are initialized from `Normal(0, 0.02)`. BatchNorm weights from `Normal(1.0, 0.02)` with bias set to 0.

---

## Project Structure

```
/content/anime_gan/
├── data/                   # Raw dataset images (downloaded from Kaggle)
├── models/
│   ├── generator_final.pth         # Saved Generator weights
│   ├── discriminator_final.pth     # Saved Discriminator weights
│   └── training_checkpoint.pth     # Full resumable checkpoint
├── outputs/
│   ├── samples/            # Generated image grids saved every N epochs
│   ├── plots/              # All training and evaluation plots
│   └── eval/
│       ├── real/           # Real images for FID evaluation
│       ├── fake/           # Generated images for IS/FID evaluation
│       ├── evaluation_report.txt
│       └── extended_evaluation_report.txt
└── logs/                   # Training logs
```

---

## Requirements

The project runs on **Google Colab** with a **T4 GPU** (free tier). All dependencies are installed automatically in Cell 2.

| Package | Purpose |
|---|---|
| `torch` / `torchvision` | Model training and image transforms |
| `kaggle` | Dataset download via Kaggle CLI |
| `scipy` | Scientific computing (FID calculation) |
| `torch-fidelity` | IS and FID metric computation |
| `lpips` | Perceptual similarity metrics (PPL, diversity) |
| `matplotlib` / `seaborn` | Visualization and plots |
| `tqdm` | Training progress bars |
| `Pillow` | Image loading and saving |
| `numpy` | Numerical operations |

---

## Setup & Usage

### 1. Enable GPU on Colab

Before running, go to:
`Runtime → Change runtime type → Hardware accelerator → T4 GPU`

### 2. Get a Kaggle API Key

1. Go to [kaggle.com](https://www.kaggle.com) → Account → API → **Create New Token**
2. Download the `kaggle.json` file

### 3. Run the Notebook / Script

Execute cells in order. Cell 3 will prompt you to upload your `kaggle.json` — a file picker dialog will appear automatically. The dataset (~63k anime face images) will download and extract to `/content/anime_gan/data/`.

### 4. Loading a Saved Model

```python
import torch

# Instantiate models first (hyperparameters must match)
netG = Generator(LATENT_DIM, NGF, NC).to(DEVICE)
netD = Discriminator(NDF, NC).to(DEVICE)

# Load weights
netG.load_state_dict(torch.load('models/generator_final.pth'))
netD.load_state_dict(torch.load('models/discriminator_final.pth'))

# Or load full checkpoint (includes optimizer states and loss history)
checkpoint = torch.load('models/training_checkpoint.pth')
netG.load_state_dict(checkpoint['netG_state_dict'])
netD.load_state_dict(checkpoint['netD_state_dict'])
```

### 5. Generating New Images

```python
netG.eval()
with torch.no_grad():
    noise = torch.randn(64, LATENT_DIM, 1, 1, device=DEVICE)
    generated = netG(noise).detach().cpu()

# Display
import torchvision.utils as vutils
grid = vutils.make_grid(generated, nrow=8, normalize=True)
```

---

## Hyperparameters

| Parameter | Value | Description |
|---|---|---|
| `IMAGE_SIZE` | 64 | Output image resolution (64×64 px) |
| `BATCH_SIZE` | 128 | Images per training batch |
| `LATENT_DIM` | 100 | Noise vector dimension |
| `LR_G` | 0.0002 | Generator learning rate |
| `LR_D` | 0.0002 | Discriminator learning rate |
| `BETA1` | 0.5 | Adam β₁ (lower for GAN stability) |
| `BETA2` | 0.999 | Adam β₂ |
| `NUM_EPOCHS` | 50 | Total training epochs |
| `NGF` | 64 | Generator feature map base channels |
| `NDF` | 64 | Discriminator feature map base channels |
| `REAL_LABEL` | 0.9 | Soft real label (label smoothing) |
| `FAKE_LABEL` | 0.0 | Fake label |
| `SAMPLE_EVERY` | 5 | Save generated grid every N epochs |
| `NUM_EVAL_IMAGES` | 5000 | Images used for IS/FID evaluation |

---

## Training Pipeline

Each training iteration alternates between two steps:

**Step 1 — Train Discriminator** (maximize `log D(x) + log(1 - D(G(z)))`):
1. Forward pass real images → compute `loss_D_real`
2. Generate fakes from noise `z` → forward pass through D (detached) → compute `loss_D_fake`
3. `loss_D = loss_D_real + loss_D_fake` → backprop → optimizer step

**Step 2 — Train Generator** (maximize `log D(G(z))`):
1. Forward pass fakes through D (not detached)
2. Compute generator loss using `REAL_LABEL` targets (fool D)
3. `loss_G` → backprop → optimizer step

**Monitoring signals tracked per epoch:**
- `D(x)`: average Discriminator output on real images (ideal equilibrium ≈ 0.5)
- `D(G(z))` before and after the Generator update
- Smoothed loss curves via moving average

---

## Evaluation Metrics

### Standard Metrics (Cell 13)

| Metric | Tool | Direction | Notes |
|---|---|---|---|
| **Inception Score (IS)** | `torch-fidelity` | ↑ higher | Measures realism + diversity via KL divergence |
| **Fréchet Inception Distance (FID)** | `torch-fidelity` | ↓ lower | FID < 50 is generally good for anime faces |

### Extended Metrics (Cell 13b)

| Metric | Direction | What it measures |
|---|---|---|
| **Precision** | ↑ higher | Fraction of generated images that are realistic (inside real manifold) |
| **Recall** | ↑ higher | Fraction of real data modes covered by generator (diversity) |
| **F1 Score** | ↑ higher | Harmonic mean of Precision and Recall |
| **Perceptual Path Length (PPL)** | ↓ lower | Smoothness of the latent space; lower = more disentangled |
| **LPIPS Diversity** | ↑ higher | Average pairwise perceptual distance between generated images; low score signals mode collapse |
| **Pixel-Level MAE** | ↓ lower | Per-channel mean absolute error between real and fake pixel distributions |
| **D(G(z)) Mean / Std** | — | Discriminator confidence on fakes; low std may indicate mode collapse |
| **Confidence Gap** | ↓ lower | `D(x) − D(G(z))`; smaller gap = generator better fools discriminator |

Precision & Recall use k-NN manifold estimation (k=3) over 2048-dim InceptionV3 feature embeddings. PPL and LPIPS use the AlexNet-based LPIPS model.

---

## Outputs

All outputs are saved under `/content/anime_gan/outputs/`.

### Plots (`outputs/plots/`)

| File | Description |
|---|---|
| `raw_samples.png` | Grid of 32 raw unprocessed dataset images |
| `size_distribution.png` | Width/height histograms of the dataset |
| `channel_histogram_raw.png` | RGB channel intensity distributions (raw) |
| `before_after_preprocessing.png` | Side-by-side raw vs preprocessed comparison |
| `pixel_distribution_normalized.png` | Pixel value distribution after normalization |
| `preprocessed_grid.png` | Grid of 64 preprocessed training samples |
| `training_loss_curves.png` | Raw and smoothed G/D loss over all iterations |
| `discriminator_confidence.png` | D(x) and D(G(z)) over epochs |
| `epoch_loss_balance.png` | G vs D mean loss per epoch (filled area chart) |
| `generation_progression.png` | Generated faces at up to 6 epoch checkpoints |
| `final_generated_faces.png` | 64-image grid of final generated faces |
| `real_vs_fake.png` | Side-by-side real vs generated comparison |
| `evaluation_metrics.png` | IS and FID bar charts |
| `extended_evaluation_metrics.png` | 8-panel extended metrics dashboard |

### Reports (`outputs/eval/`)

| File | Description |
|---|---|
| `evaluation_report.txt` | IS and FID scores with interpretation |
| `extended_evaluation_report.txt` | Full extended metrics report (all 8 metrics) |

### Models (`models/`)

| File | Description |
|---|---|
| `generator_final.pth` | Generator `state_dict` after final epoch |
| `discriminator_final.pth` | Discriminator `state_dict` after final epoch |
| `training_checkpoint.pth` | Full checkpoint including optimizer states, loss history, and hyperparameters |

---

## Results

### Training Environment

| Property | Value |
|---|---|
| Platform | Google Colab |
| GPU | Tesla T4 (14.56 GB VRAM) |
| CUDA Version | 13.0 |
| Dataset size | 63,565 images |
| Total batches per epoch | 496 |
| Average epoch duration | ~1 min 27 sec |
| **Total training time** | **72.5 minutes** |

### Model Size

| Model | Trainable Parameters |
|---|---|
| Generator | 3,576,704 |
| Discriminator | 2,765,568 |
| **Total** | **6,342,272** |

### Training Loss Progression

The table below captures selected epoch snapshots showing how losses and discriminator confidence evolved across training.

| Epoch | D Loss | G Loss | D(x) | D(G(z)) |
|---|---|---|---|---|
| 1 | 0.8950 | 5.9026 | 0.744 | 0.162 / 0.016 |
| 5 | 0.6822 | 4.2882 | 0.773 | 0.126 / 0.028 |
| 10 | 0.7280 | 3.3324 | 0.746 | 0.153 / 0.063 |
| 20 | 0.6852 | 2.9825 | 0.759 | 0.141 / 0.085 |
| 30 | 0.5496 | 3.3506 | 0.809 | 0.091 / 0.055 |
| 40 | 0.5630 | 3.5890 | 0.821 | 0.079 / 0.056 |
| 50 | 0.5367 | 3.7931 | 0.830 | 0.070 / 0.051 |

**Observations:**
- Generator loss fell sharply in the first 10 epochs (5.90 → 3.33) as the model learned basic face structure, then stabilised in the 3.3–3.8 range through later epochs.
- Discriminator loss steadily decreased from 0.895 to 0.537, reflecting improving discrimination ability.
- D(x) rose from 0.744 to 0.830, indicating the Discriminator became increasingly confident on real images.
- D(G(z)) dropped from 0.162 to 0.070, showing the Generator was less consistently fooling the Discriminator by the end — a natural GAN dynamic at convergence.

### Evaluation Metrics

#### Standard Metrics (IS & FID)

| Metric | Score | Interpretation |
|---|---|---|
| Inception Score (IS) | **2.1977 ± 0.0463** | Above baseline (>1); moderate realism and diversity |
| Fréchet Inception Distance (FID) | **53.5131** | Fair — close to the <50 good threshold for anime faces |

#### Extended Metrics

| Metric | Score | Interpretation |
|---|---|---|
| Precision | 0.2010 | ~20% of generated images fall within the real data manifold |
| Recall | 0.0680 | ~7% of real data modes are covered by the generator |
| F1 Score | 0.1016 | Precision/Recall trade-off; recall is the limiting factor |
| PPL Mean | 3.8517 ± 2.6508 | Moderate latent space smoothness |
| LPIPS Diversity | 0.3017 ± 0.0564 | Reasonable output diversity; no severe mode collapse |
| D(x) Mean | 0.5603 | Discriminator is near equilibrium on real images |
| D(G(z)) Mean | 0.1531 | Generator fools discriminator ~15% of the time |
| D(G(z)) Std | 0.1132 | Sufficient variance — mode collapse risk: **Low ✅** |
| Confidence Gap | 0.4072 | Gap between real/fake discriminator scores |

#### Pixel-Level Statistics (Real vs. Generated)

| Channel | Real μ | Real σ | Fake μ | Fake σ | MAE |
|---|---|---|---|---|---|
| R | 0.369 | 0.576 | 0.292 | 0.531 | 0.0019 |
| G | 0.174 | 0.576 | 0.100 | 0.534 | 0.0010 |
| B | 0.144 | 0.534 | 0.098 | 0.491 | 0.0008 |

Generated images are slightly darker than real images across all channels (lower mean), but the distributions are close, with MAE under 0.002 in all channels.

### Summary

The model successfully learns to generate recognisable anime faces within 50 epochs. The FID of 53.5 is just above the commonly cited <50 threshold for this dataset, and the LPIPS diversity score of 0.30 confirms that the generator explores a variety of outputs without collapsing to a single mode. Precision (0.20) is higher than recall (0.07), meaning the generated images that do fall within the real manifold tend to be convincing, but the generator does not yet cover the full diversity of the training data.

---

## Challenges

### 1. Training Time (Primary Challenge)

The most significant practical challenge was the **72.5-minute total training time** on a free Colab T4 GPU (50 epochs × ~1 min 27 sec per epoch, across 496 batches of 128 images). This created several downstream difficulties:

- **Session timeout risk.** Google Colab disconnects idle sessions after ~90 minutes and terminates runtime after 12 hours. A full 50-epoch run sits close to the idle timeout boundary, making unattended training risky without periodic interaction.
- **No mid-run iteration.** Because each full run takes over an hour, hyperparameter tuning required committing to a configuration and waiting. There was no practical way to quickly test small changes (e.g., adjusting learning rate or latent dimension) without another full-length run.

### 2. Colab Environment Constraints

- **Ephemeral filesystem.** All outputs are stored in `/content/`, which is wiped when the session ends. Without manually downloading checkpoints and generated outputs before disconnect, all training artefacts are lost.

---

## References

- Goodfellow, I. et al. (2014). [Generative Adversarial Nets](https://arxiv.org/abs/1406.2661). *NeurIPS 2014.*
- Heusel, M. et al. (2017). [GANs Trained by a Two Time-Scale Update Rule Converge to a Local Nash Equilibrium (FID)](https://arxiv.org/abs/1706.08500). *NeurIPS 2017.*
- Jiang, Y. (2021, November). Performance analysis anime character generation based on DCGAN model. In *2021 2nd International Conference on Intelligent Computing and Human-Computer Interaction (ICHCI)* (pp. 82–85). IEEE.
- Kammoun, A., Slama, R., Tabia, H., Ouni, T., & Abid, M. (2022). Generative adversarial networks for face generation: A survey. *ACM Computing Surveys, 55*(5), 1–37.
- Kynkäänniemi, T. et al. (2019). [Improved Precision and Recall Metric for Assessing Generative Models](https://arxiv.org/abs/1904.06991). *NeurIPS 2019.*
- Li, B., Zhu, Y., Wang, Y., Lin, C. W., Ghanem, B., & Shen, L. (2021). AniGAN: Style-guided generative adversarial networks for unsupervised anime face generation. *IEEE Transactions on Multimedia, 24*, 4077–4091.
- Li, Z., & Wan, Q. (2021, November). Generating anime characters and experimental analysis based on DCGAN model. In *2021 2nd International Conference on Intelligent Computing and Human-Computer Interaction (ICHCI)* (pp. 27–31). IEEE.
- Ou, X. (2024, October). Deep convolutional generative adversarial networks (DCGAN)-based anime face generation. In *2024 2nd International Conference on Image, Algorithms and Artificial Intelligence (ICIAAI 2024)* (pp. 863–872). Atlantis Press.
- Radford, A., Metz, L., & Chintala, S. (2015). [Unsupervised Representation Learning with Deep Convolutional Generative Adversarial Networks](https://arxiv.org/abs/1511.06434). *ICLR 2016.*
- Zhang, R. et al. (2018). [The Unreasonable Effectiveness of Deep Features as a Perceptual Metric (LPIPS)](https://arxiv.org/abs/1801.03924). *CVPR 2018.*
- Dataset: [Anime Face Dataset](https://www.kaggle.com/datasets/splcher/animefacedataset) by splcher on Kaggle.
=======

