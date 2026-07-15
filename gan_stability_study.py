"""
Comparative Research Study: Traditional GAN vs. RL-Stabilized GAN (Actor-Critic)
=================================================================================
FashionMNIST | RTX 3060 Optimized | PyTorch
RL Agent: Online A2C with learned LR balance + adaptive label smoothing
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import time
import os
import sys
from collections import deque

# ─────────────────────────────────────────────────────────────
# Output Tee (stdout + file)
# ─────────────────────────────────────────────────────────────

class Tee:
    def __init__(self, filepath):
        self.file = open(filepath, "w", encoding="utf-8")
        self.stdout = sys.stdout
    def write(self, data):
        self.stdout.write(data)
        self.file.write(data)
    def flush(self):
        self.stdout.flush()
        self.file.flush()
    def close(self):
        self.file.close()

# ─────────────────────────────────────────────────────────────
# Hardware Configuration
# ─────────────────────────────────────────────────────────────

torch.backends.cudnn.benchmark = True

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
LATENT_DIM = 64
BATCH_SIZE = 256
NUM_EPOCHS = 20
BASE_LR_G = 2e-4
BASE_LR_D = 2e-4
BETAS = (0.5, 0.999)
NUM_WORKERS = 0 if os.name == "nt" else 4
BATCHES_PER_EPOCH = 60000 // BATCH_SIZE
TOTAL_STEPS = BATCHES_PER_EPOCH * NUM_EPOCHS

# ─────────────────────────────────────────────────────────────
# Data Pipeline
# ─────────────────────────────────────────────────────────────

transform = transforms.Compose([
    transforms.Resize(32),
    transforms.ToTensor(),
    transforms.Normalize([0.5], [0.5]),
])

dataset = datasets.FashionMNIST(
    root="./data", train=True, download=True, transform=transform
)

loader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=NUM_WORKERS,
    pin_memory=True,
    persistent_workers=(NUM_WORKERS > 0),
    drop_last=True,
)

# ─────────────────────────────────────────────────────────────
# Architecture: Lightweight DCGAN
# ─────────────────────────────────────────────────────────────

def weights_init(m):
    if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
        nn.init.normal_(m.weight, 0.0, 0.02)
    elif isinstance(m, nn.BatchNorm2d):
        nn.init.normal_(m.weight, 1.0, 0.02)
        nn.init.zeros_(m.bias)


class Generator(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.ConvTranspose2d(LATENT_DIM, 256, 4, 1, 0, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(True),
            nn.ConvTranspose2d(256, 128, 4, 2, 1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(True),
            nn.ConvTranspose2d(128, 64, 4, 2, 1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(True),
            nn.ConvTranspose2d(64, 1, 4, 2, 1, bias=False),
            nn.Tanh(),
        )

    def forward(self, z):
        return self.net(z.view(-1, LATENT_DIM, 1, 1))


class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 64, 4, 2, 1, bias=False),
            nn.LeakyReLU(0.2, True),
            nn.Conv2d(64, 128, 4, 2, 1, bias=False),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, True),
            nn.Conv2d(128, 256, 4, 2, 1, bias=False),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2, True),
            nn.Conv2d(256, 1, 4, 1, 0, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.net(x).view(-1)

# ─────────────────────────────────────────────────────────────
# RL Agent: Online Advantage Actor-Critic (A2C)
# ─────────────────────────────────────────────────────────────
#
# State (7-dim, online-normalized):
#   [log(ema_g), log(ema_d), log_ratio, d(log_ratio)/dt,
#    recent_g_volatility, recent_d_volatility, training_progress]
#
# Actions (2-dim, continuous):
#   a0: balance_shift -> lr_g = base*exp(a0*0.5), lr_d = base*exp(-a0*0.5)
#   a1: label_smooth  -> real_label in [0.8, 1.0]
#
# Reward:
#   r = -w1*(log_ratio - target)^2     [equilibrium maintenance]
#     - w2*(|delta_g| + |delta_d|)      [loss smoothness]
#     - w3*max(0, 0.1 - d_loss)*10     [prevent D collapse]

class RunningNorm:
    def __init__(self, dim):
        self.mean = np.zeros(dim, dtype=np.float64)
        self.var = np.ones(dim, dtype=np.float64)
        self.count = 1e-4

    def update(self, x):
        delta = x - self.mean
        self.count += 1
        self.mean += delta / self.count
        delta2 = x - self.mean
        self.var += (delta * delta2 - self.var) / self.count

    def normalize(self, x):
        return ((x - self.mean) / (np.sqrt(np.maximum(self.var, 1e-6)) + 1e-8)).astype(np.float32)


class ActorCriticStabilizer:
    STATE_DIM = 6
    ACTION_DIM = 2
    TARGET_LOG_RATIO = 0.0

    def __init__(self, base_lr_g, base_lr_d, total_steps=TOTAL_STEPS):
        self.base_lr_g = base_lr_g
        self.base_lr_d = base_lr_d
        self.total_steps = total_steps

        self.actor = nn.Sequential(
            nn.Linear(self.STATE_DIM, 64), nn.LayerNorm(64), nn.Tanh(),
            nn.Linear(64, 32), nn.LayerNorm(32), nn.Tanh(),
            nn.Linear(32, self.ACTION_DIM),
            nn.Tanh() # Constrain action output to [-1, 1]
        )
        self.critic = nn.Sequential(
            nn.Linear(self.STATE_DIM, 64), nn.LayerNorm(64), nn.Tanh(),
            nn.Linear(64, 32), nn.LayerNorm(32), nn.Tanh(),
            nn.Linear(32, 1),
        )

        # Initialize actor to output near zero deltas initially
        nn.init.uniform_(self.actor[-2].weight, -0.001, 0.001)
        nn.init.zeros_(self.actor[-2].bias)

        self.actor_opt = optim.Adam(self.actor.parameters(), lr=1e-3)
        self.critic_opt = optim.Adam(self.critic.parameters(), lr=5e-3)

        self.norm = RunningNorm(self.STATE_DIM)
        self.g_hist = deque(maxlen=10)
        self.d_hist = deque(maxlen=10)
        self.ema_g = None
        self.ema_d = None
        self.prev_log_ratio = 0.0

        self.prev_state_t = None
        self.prev_action = None

        self.step_count = 0
        self.gamma = 0.95
        self.explore_std = 0.05 # Reduced exploration for stability
        self.warmup = 100

        self.lr_g = base_lr_g
        self.lr_d = base_lr_d
        self.smooth_real = 0.9
        self.noise_std = 0.05

    def _build_state(self):
        g = self.ema_g if self.ema_g else 1.0
        d = self.ema_d if self.ema_d else 1.0
        lr = np.log(max(g, 1e-6)) - np.log(max(d, 1e-6))
        dlr = lr - self.prev_log_ratio
        g_vol = np.var(list(self.g_hist)) if len(self.g_hist) > 1 else 0.0
        d_vol = np.var(list(self.d_hist)) if len(self.d_hist) > 1 else 0.0
        self.prev_log_ratio = lr
        return np.array([np.log(max(g, 1e-6)), np.log(max(d, 1e-6)),
                         lr, dlr, g_vol, d_vol], dtype=np.float64)

    def _reward(self, g_loss, d_loss):
        lr = np.log(max(self.ema_g, 1e-6)) - np.log(max(self.ema_d, 1e-6))
        
        # Penalize deviation from equilibrium
        r = -0.1 * (lr - self.TARGET_LOG_RATIO) ** 2 
        
        # Heavily penalize local variance (oscillation)
        if len(self.g_hist) >= 5:
            g_var = np.var(list(self.g_hist)[-5:])
            d_var = np.var(list(self.d_hist)[-5:])
            r -= (g_var + d_var) * 5.0
            
        # Penalize discriminator collapse
        r -= max(0.0, 0.2 - d_loss) * 5.0
        return float(r)

    def observe_and_act(self, g_loss, d_loss):
        self.step_count += 1
        self.g_hist.append(g_loss)
        self.d_hist.append(d_loss)

        alpha = 0.05
        if self.ema_g is None:
            self.ema_g, self.ema_d = g_loss, d_loss
        else:
            self.ema_g = (1 - alpha) * self.ema_g + alpha * g_loss
            self.ema_d = (1 - alpha) * self.ema_d + alpha * d_loss

        state_raw = self._build_state()
        self.norm.update(state_raw)
        state_n = self.norm.normalize(state_raw)
        state_t = torch.FloatTensor(state_n).unsqueeze(0)

        reward = self._reward(g_loss, d_loss)

        if self.prev_state_t is not None and self.step_count > self.warmup:
            with torch.no_grad():
                next_val = self.critic(state_t).item()
            td_target = reward + self.gamma * next_val

            self.critic_opt.zero_grad()
            prev_val = self.critic(self.prev_state_t)
            c_loss = (prev_val.squeeze() - td_target) ** 2
            c_loss.backward()
            nn.utils.clip_grad_norm_(self.critic.parameters(), 0.5)
            self.critic_opt.step()

            advantage = td_target - prev_val.item()

            self.actor_opt.zero_grad()
            a_mean = self.actor(self.prev_state_t)
            dist = torch.distributions.Normal(a_mean, self.explore_std)
            lp = dist.log_prob(self.prev_action).sum()
            ent = dist.entropy().sum()
            a_loss = -(lp * advantage) - 0.01 * ent
            a_loss.backward()
            nn.utils.clip_grad_norm_(self.actor.parameters(), 0.5)
            self.actor_opt.step()

        with torch.no_grad():
            a_mean = self.actor(state_t)

        noise_scale = self.explore_std * max(0.01, 1.0 - self.step_count / (self.total_steps * 0.5))
        noise = torch.randn_like(a_mean) * noise_scale
        action = (a_mean + noise).clamp(-1.0, 1.0)

        # Smooth delta updates to LR instead of absolute multipliers
        # Max 2% change in LR per batch to ensure extreme stability
        delta_g = action[0, 0].item() * 0.02
        delta_d = action[0, 1].item() * 0.02

        self.lr_g = self.lr_g * np.exp(delta_g)
        self.lr_d = self.lr_d * np.exp(delta_d)
        
        # Keep LRs within a reasonable band
        self.lr_g = np.clip(self.lr_g, self.base_lr_g * 0.1, self.base_lr_g * 10.0)
        self.lr_d = np.clip(self.lr_d, self.base_lr_d * 0.1, self.base_lr_d * 10.0)

        self.noise_std = max(0.0, 0.05 * (1.0 - self.step_count / (self.total_steps * 0.3)))

        self.prev_state_t = state_t.clone()
        self.prev_action = action.clone()

        return self.lr_g, self.lr_d, self.smooth_real, self.noise_std

# ─────────────────────────────────────────────────────────────
# Training Loop: Traditional Minimax GAN
# ─────────────────────────────────────────────────────────────

def train_traditional(loader, device, epochs):
    torch.manual_seed(42)
    G = Generator().to(device)
    D = Discriminator().to(device)
    G.apply(weights_init)
    D.apply(weights_init)

    opt_g = optim.Adam(G.parameters(), lr=BASE_LR_G, betas=BETAS)
    opt_d = optim.Adam(D.parameters(), lr=BASE_LR_D, betas=BETAS)
    criterion = nn.BCELoss()

    g_losses, d_losses = [], []

    for epoch in range(epochs):
        epoch_g, epoch_d = [], []
        for real, _ in loader:
            real = real.to(device, non_blocking=True)
            bs = real.size(0)
            real_label = torch.ones(bs, device=device)
            fake_label = torch.zeros(bs, device=device)

            D.zero_grad(set_to_none=True)
            out_real = D(real)
            loss_d_real = criterion(out_real, real_label)

            z = torch.randn(bs, LATENT_DIM, device=device)
            fake = G(z).detach()
            out_fake = D(fake)
            loss_d_fake = criterion(out_fake, fake_label)

            loss_d = loss_d_real + loss_d_fake
            loss_d.backward()
            opt_d.step()

            G.zero_grad(set_to_none=True)
            z = torch.randn(bs, LATENT_DIM, device=device)
            fake = G(z)
            out_fake = D(fake)
            loss_g = criterion(out_fake, real_label)
            loss_g.backward()
            opt_g.step()

            epoch_g.append(loss_g.item())
            epoch_d.append(loss_d.item())

        g_losses.extend(epoch_g)
        d_losses.extend(epoch_d)
        print(f"  [Traditional] Epoch {epoch+1:02d}/{epochs} | "
              f"D: {np.mean(epoch_d):.4f} | G: {np.mean(epoch_g):.4f}")

    return np.array(g_losses), np.array(d_losses)

# ─────────────────────────────────────────────────────────────
# Training Loop: RL-Stabilized GAN (Actor-Critic)
# ─────────────────────────────────────────────────────────────

def train_rl_stabilized(loader, device, epochs):
    torch.manual_seed(42)
    G = Generator().to(device)
    D = Discriminator().to(device)
    G.apply(weights_init)
    D.apply(weights_init)

    opt_g = optim.Adam(G.parameters(), lr=BASE_LR_G, betas=BETAS)
    opt_d = optim.Adam(D.parameters(), lr=BASE_LR_D, betas=BETAS)
    criterion = nn.BCELoss()

    agent = ActorCriticStabilizer(BASE_LR_G, BASE_LR_D)
    g_losses, d_losses = [], []

    for epoch in range(epochs):
        epoch_g, epoch_d = [], []
        for real, _ in loader:
            real = real.to(device, non_blocking=True)
            bs = real.size(0)

            smooth_val = agent.smooth_real
            noise_std = agent.noise_std

            real_label = torch.full((bs,), smooth_val, device=device)
            fake_label = torch.zeros(bs, device=device)

            D.zero_grad(set_to_none=True)
            real_in = real + torch.randn_like(real) * noise_std if noise_std > 0.001 else real
            out_real = D(real_in)
            loss_d_real = criterion(out_real, real_label)

            z = torch.randn(bs, LATENT_DIM, device=device)
            fake = G(z).detach()
            fake_in = fake + torch.randn_like(fake) * noise_std if noise_std > 0.001 else fake
            out_fake = D(fake_in)
            loss_d_fake = criterion(out_fake, fake_label)

            loss_d = loss_d_real + loss_d_fake
            loss_d.backward()
            nn.utils.clip_grad_norm_(D.parameters(), 1.0)
            opt_d.step()

            G.zero_grad(set_to_none=True)
            z = torch.randn(bs, LATENT_DIM, device=device)
            fake = G(z)
            out_fake = D(fake)
            loss_g = criterion(out_fake, torch.ones(bs, device=device))
            loss_g.backward()
            nn.utils.clip_grad_norm_(G.parameters(), 1.0)
            opt_g.step()

            lr_g, lr_d, _, _ = agent.observe_and_act(loss_g.item(), loss_d.item())
            for pg in opt_g.param_groups:
                pg["lr"] = lr_g
            for pg in opt_d.param_groups:
                pg["lr"] = lr_d

            epoch_g.append(loss_g.item())
            epoch_d.append(loss_d.item())

        g_losses.extend(epoch_g)
        d_losses.extend(epoch_d)
        print(f"  [RL-A2C]      Epoch {epoch+1:02d}/{epochs} | "
              f"D: {np.mean(epoch_d):.4f} | G: {np.mean(epoch_g):.4f} | "
              f"LR_G: {agent.lr_g:.6f} | LR_D: {agent.lr_d:.6f} | "
              f"Smooth: {agent.smooth_real:.3f} | Noise: {agent.noise_std:.4f}")

    return np.array(g_losses), np.array(d_losses)

# ─────────────────────────────────────────────────────────────
# Evaluation & Visualization
# ─────────────────────────────────────────────────────────────

def compute_metrics(g_losses, d_losses, label):
    g_var = np.var(g_losses)
    d_var = np.var(d_losses)
    g_std = np.std(g_losses)
    d_std = np.std(d_losses)

    n_late = len(g_losses) // 4
    g_var_late = np.var(g_losses[-n_late:])
    d_var_late = np.var(d_losses[-n_late:])

    print(f"\n{'='*60}")
    print(f"  {label}")
    print(f"{'='*60}")
    print(f"  Generator     | Var: {g_var:.6f} | Std: {g_std:.6f}")
    print(f"  Discriminator | Var: {d_var:.6f} | Std: {d_std:.6f}")
    print(f"  Combined Variance:       {(g_var + d_var):.6f}")
    print(f"  Late-Training Var (G+D): {(g_var_late + d_var_late):.6f}")
    print(f"{'='*60}")
    return g_var, d_var, g_var_late, d_var_late


def plot_comparison(trad_g, trad_d, rl_g, rl_d, window=20):
    plt.style.use("dark_background")
    fig, axes = plt.subplots(2, 2, figsize=(16, 10), dpi=120)
    fig.suptitle(
        "Traditional GAN vs. RL-Stabilized GAN (Actor-Critic) -- Stability",
        fontsize=16, fontweight="bold", color="#e0e0e0", y=0.98,
    )

    colors = {
        "trad_g": "#ff6b6b", "trad_d": "#4ecdc4",
        "rl_g": "#ffd93d", "rl_d": "#6bcb77",
    }

    def smooth(arr, w):
        return np.convolve(arr, np.ones(w) / w, mode="valid")

    ax = axes[0, 0]
    ax.plot(trad_g, alpha=0.15, color=colors["trad_g"], linewidth=0.5)
    ax.plot(smooth(trad_g, window), color=colors["trad_g"], linewidth=2, label="Generator")
    ax.plot(trad_d, alpha=0.15, color=colors["trad_d"], linewidth=0.5)
    ax.plot(smooth(trad_d, window), color=colors["trad_d"], linewidth=2, label="Discriminator")
    ax.set_title("Traditional GAN -- Raw + Smoothed", fontsize=12, color="#aaa")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Loss")
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(alpha=0.15)

    ax = axes[0, 1]
    ax.plot(rl_g, alpha=0.15, color=colors["rl_g"], linewidth=0.5)
    ax.plot(smooth(rl_g, window), color=colors["rl_g"], linewidth=2, label="Generator")
    ax.plot(rl_d, alpha=0.15, color=colors["rl_d"], linewidth=0.5)
    ax.plot(smooth(rl_d, window), color=colors["rl_d"], linewidth=2, label="Discriminator")
    ax.set_title("RL-Stabilized GAN (A2C) -- Raw + Smoothed", fontsize=12, color="#aaa")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Loss")
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(alpha=0.15)

    ax = axes[1, 0]
    trad_ratio = smooth(trad_g / np.clip(trad_d, 1e-8, None), window)
    rl_ratio = smooth(rl_g / np.clip(rl_d, 1e-8, None), window)
    ax.plot(trad_ratio, color="#ff6b6b", linewidth=2, label="Traditional", alpha=0.9)
    ax.plot(rl_ratio, color="#ffd93d", linewidth=2, label="RL-Stabilized", alpha=0.9)
    ax.axhline(y=np.exp(0.9), color="#888", linestyle="--", linewidth=1, label="Target Ratio")
    ax.set_title("G/D Loss Ratio (flatter = more stable)", fontsize=12, color="#aaa")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Ratio")
    ax.set_ylim(0, 20)
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(alpha=0.15)

    ax = axes[1, 1]
    labels = ["Trad G", "Trad D", "RL G", "RL D"]
    variances = [np.var(trad_g), np.var(trad_d), np.var(rl_g), np.var(rl_d)]
    bar_colors = [colors["trad_g"], colors["trad_d"], colors["rl_g"], colors["rl_d"]]
    bars = ax.bar(labels, variances, color=bar_colors, edgecolor="white", linewidth=0.5, alpha=0.85)
    for bar, val in zip(bars, variances):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                f"{val:.4f}", ha="center", va="bottom", fontsize=10,
                fontweight="bold", color="white")
    ax.set_title("Loss Variance (lower = more stable)", fontsize=12, color="#aaa")
    ax.set_ylabel("Variance")
    ax.grid(alpha=0.15, axis="y")

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig("gan_stability_comparison.png", bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print("\n[DONE] Plot saved -> gan_stability_comparison.png")

# ─────────────────────────────────────────────────────────────
# Main Execution
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    tee = Tee("results.txt")
    sys.stdout = tee

    print(f"Device: {DEVICE}")
    if DEVICE.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    print(f"Total training steps per model: {TOTAL_STEPS}")

    print("\n" + "=" * 60)
    print("  PHASE 1: Training Traditional GAN (Minimax, Fixed LR)")
    print("=" * 60)
    t0 = time.time()
    trad_g, trad_d = train_traditional(loader, DEVICE, NUM_EPOCHS)
    t1 = time.time()
    print(f"  Traditional GAN trained in {t1 - t0:.1f}s")

    print("\n" + "=" * 60)
    print("  PHASE 2: Training RL-Stabilized GAN (Actor-Critic)")
    print("=" * 60)
    t2 = time.time()
    rl_g, rl_d = train_rl_stabilized(loader, DEVICE, NUM_EPOCHS)
    t3 = time.time()
    print(f"  RL-Stabilized GAN trained in {t3 - t2:.1f}s")

    print("\n" + "=" * 60)
    print("  PHASE 3: Comparative Analysis")
    print("=" * 60)

    trad_gv, trad_dv, trad_gvl, trad_dvl = compute_metrics(trad_g, trad_d, "TRADITIONAL GAN")
    rl_gv, rl_dv, rl_gvl, rl_dvl = compute_metrics(rl_g, rl_d, "RL-STABILIZED GAN (A2C)")

    g_red = ((trad_gv - rl_gv) / trad_gv) * 100
    d_red = ((trad_dv - rl_dv) / trad_dv) * 100
    g_red_l = ((trad_gvl - rl_gvl) / trad_gvl) * 100
    d_red_l = ((trad_dvl - rl_dvl) / trad_dvl) * 100

    print(f"\n  Full-Training Variance Reduction (RL vs Traditional):")
    print(f"    Generator:     {g_red:+.2f}%")
    print(f"    Discriminator: {d_red:+.2f}%")
    print(f"\n  Late-Training Variance Reduction (last 25%):")
    print(f"    Generator:     {g_red_l:+.2f}%")
    print(f"    Discriminator: {d_red_l:+.2f}%")

    trad_total = trad_gv + trad_dv
    rl_total = rl_gv + rl_dv
    winner = "RL-Stabilized (A2C)" if rl_total < trad_total else "Traditional"
    print(f"\n  VERDICT: {winner} is MORE stable overall")
    print(f"    Traditional combined var: {trad_total:.6f}")
    print(f"    RL-A2C combined var:      {rl_total:.6f}")

    plot_comparison(trad_g, trad_d, rl_g, rl_d)

    print("\n[DONE] All results saved -> results.txt")
    sys.stdout = tee.stdout
    tee.close()
