# GAN Stability Study: Traditional Minimax vs. Actor-Critic RL

This repository contains a PyTorch-based comparative research study that evaluates the training stability of a standard Traditional GAN against an RL-Stabilized GAN utilizing an Advantage Actor-Critic (A2C) agent.

The experiment is run on the FashionMNIST dataset using a lightweight DCGAN architecture.

## Overview of the Approaches

### 1. Traditional GAN
A standard Minimax GAN trained with fixed learning rates for both the Generator and Discriminator (`2e-4`). The Generator aims to fool the Discriminator, while the Discriminator tries to distinguish between real and fake images. This approach is prone to mode collapse and high loss variance as one network overpowers the other.

### 2. RL-Stabilized GAN (A2C)
An Advantage Actor-Critic (A2C) agent dynamically stabilizes the training process in real-time. The agent acts as a **Smooth Delta Controller**:
- **State Representation (6-dim):** Looks at the `log(G_loss) - log(D_loss)` ratio, its derivative, and the rolling variance of both losses.
- **Actor Actions:** Outputs tiny, smooth momentum adjustments (deltas) to the Generator and Discriminator learning rates, rather than absolute multipliers. It also controls adaptive label smoothing and instance noise injection.
- **Critic Reward:** Heavily penalizes local loss variance (`var(G) + var(D)`), deviation from a Nash Equilibrium log-ratio, and Discriminator collapse.

By clamping exploration noise and acting as a variance dampener, the A2C agent actively prevents the extreme oscillations typical of GAN training.

## Results & Comparative Analysis

The RL-Stabilized (A2C) GAN drastically outperforms the Traditional GAN in terms of stability and variance reduction.

```text
============================================================
  TRADITIONAL GAN
============================================================
  Generator     | Var: 1.144426 | Std: 1.069778
  Discriminator | Var: 0.463071 | Std: 0.680493
  Combined Variance:       1.607496
  Late-Training Var (G+D): 1.127814

============================================================
  RL-STABILIZED GAN (A2C)
============================================================
  Generator     | Var: 0.242352 | Std: 0.492293
  Discriminator | Var: 0.174433 | Std: 0.417652
  Combined Variance:       0.416785
  Late-Training Var (G+D): 0.986590

============================================================
  Full-Training Variance Reduction (RL vs Traditional):
    Generator:     +78.82%
    Discriminator: +46.83%

  Late-Training Variance Reduction (last 25%):
    Generator:     +62.91%
    Discriminator: -37.69%

  VERDICT: RL-Stabilized (A2C) is MORE stable overall
    Traditional combined var: 1.607496
    RL-A2C combined var:      0.416785
```

### Visual Comparison
![Loss Curve Stability Comparison](gan_stability_comparison.png)

## Requirements
- Python 3.12+
- PyTorch (CUDA supported)
- torchvision
- matplotlib
- numpy

## Running the Study
Run the main script to sequentially train both models and output the comparative analysis:
```bash
python gan_stability_study.py
```
Outputs will be logged to the console and saved to `results.txt`. The side-by-side plot will be generated as `gan_stability_comparison.png`.
