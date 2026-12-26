"""Detached-radius Val-2 LoRA adapter for decision-focused Stage 2 SOCP tuning (Port-5).

Grounding:
- Yeh et al. (2025), *End-to-End Conformal Calibration for Optimization Under Uncertainty*
  [models/algo_traiding/Yeh_2025_E2E_Conformal_Calibration.pdf | pp. 7, 25 | Prop. 3.3, Theorem D.1]:
  detaching conformal radius ``r_fixed`` avoids single-order-statistic quantile gradient degeneracy while
  preserving post-adaptation split-conformal coverage on ``Val-2_cal -> Test``.
- Hu et al. (2022), *LoRA: Low-Rank Adaptation of Large Language Models*:
  zero-initialized ``lora_b`` + normal-initialized ``lora_a`` starts ``DeltaW = 0`` (exact Port-4 parity at step 0)
  with Frobenius trust-region projection ``||DeltaW||_F <= trust_rho``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from src.stage2.socp_solver import solve_socp_differentiable


@dataclass(frozen=True)
class LoRAFitSummary:
    """Diagnostic summary of detached-radius Val-2 LoRA optimization."""

    grad_norm_step0: float
    initial_loss: float
    final_loss: float
    delta_w_fro_norm: float
    n_epochs: int
    n_steps: int

    def to_dict(self) -> dict[str, float | int]:
        return {
            "grad_norm_step0": float(self.grad_norm_step0),
            "initial_loss": float(self.initial_loss),
            "final_loss": float(self.final_loss),
            "delta_w_fro_norm": float(self.delta_w_fro_norm),
            "n_epochs": int(self.n_epochs),
            "n_steps": int(self.n_steps),
        }


class DetachedRadiusLoRAAdapter(nn.Module):
    """Low-rank adapter mapping frozen Stage 1 ``h_repr [..., N, d_in]`` to bounded ``(mu_eff, sigma_eff)`` shifts."""

    def __init__(
        self,
        d_in: int,
        rank: int = 4,
        alpha_lora: float = 4.0,
        trust_rho: float = 0.25,
        *,
        adapt_mu: bool = False,
        max_log_scale_shift: float = 0.35,
        max_mu_shift: float = 0.01,
        seed: int = 42,
    ) -> None:
        super().__init__()
        if d_in <= 0:
            raise ValueError(f"d_in must be > 0, got {d_in}")
        if rank <= 0:
            raise ValueError(f"rank must be > 0, got {rank}")
        if alpha_lora <= 0.0:
            raise ValueError(f"alpha_lora must be > 0, got {alpha_lora}")
        if trust_rho < 0.0:
            raise ValueError(f"trust_rho must be >= 0, got {trust_rho}")
        if max_log_scale_shift < 0.0 or max_mu_shift < 0.0:
            raise ValueError("max_log_scale_shift and max_mu_shift must be >= 0")

        self.d_in: int = int(d_in)
        self.rank: int = int(rank)
        self.alpha_lora: float = float(alpha_lora)
        self.trust_rho: float = float(trust_rho)
        self.adapt_mu: bool = bool(adapt_mu)
        self.c_out: int = 2 if self.adapt_mu else 1
        self.max_log_scale_shift: float = float(max_log_scale_shift)
        self.max_mu_shift: float = float(max_mu_shift)
        self.seed: int = int(seed)

        self.lora_b = nn.Parameter(torch.zeros(self.c_out, self.rank, dtype=torch.float32))  # [c_out, rank]
        self.lora_a = nn.Parameter(torch.empty(self.rank, self.d_in, dtype=torch.float32))  # [rank, d_in]

        gen = torch.Generator()
        gen.manual_seed(self.seed)
        nn.init.normal_(self.lora_a, mean=0.0, std=1.0 / math.sqrt(float(self.d_in)), generator=gen)

    @property
    def delta_w(self) -> torch.Tensor:
        """Low-rank weight update ``DeltaW = (alpha_lora / rank) * (lora_b @ lora_a)`` of shape ``[c_out, d_in]``."""
        out = (self.alpha_lora / float(self.rank)) * torch.matmul(self.lora_b, self.lora_a)
        assert out.shape == (self.c_out, self.d_in)
        return out

    def project_trust_region(self) -> float:
        """Project ``(lora_a, lora_b)`` in-place so ``||delta_w||_F <= trust_rho`` holds strictly."""
        with torch.no_grad():
            fro = float(torch.linalg.norm(self.delta_w, ord="fro").item())
            if fro > self.trust_rho:
                if self.trust_rho == 0.0:
                    self.lora_b.zero_()
                    return 0.0
                half_scale = math.sqrt(self.trust_rho / fro)
                self.lora_a.mul_(half_scale)
                self.lora_b.mul_(half_scale)
                fro_post = float(torch.linalg.norm(self.delta_w, ord="fro").item())
                if fro_post > self.trust_rho and fro_post > 0.0:
                    self.lora_b.mul_((self.trust_rho / fro_post) * (1.0 - 1e-7))
                fro = float(torch.linalg.norm(self.delta_w, ord="fro").item())
        return fro

    def adapt_tensors(
        self,
        h_repr: torch.Tensor,
        mu_bar: torch.Tensor,
        sigma_bar: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Adapt funnel moments ``(mu_bar, sigma_bar) [..., N]`` from embeddings ``h_repr [..., N, d_in]``."""
        if h_repr.ndim < 2 or int(h_repr.shape[-1]) != self.d_in:
            raise ValueError(
                f"h_repr must have shape [..., N, {self.d_in}], got {tuple(h_repr.shape)}"
            )
        prefix_shape = tuple(h_repr.shape[:-1])
        if tuple(mu_bar.shape) != prefix_shape:
            raise ValueError(f"mu_bar shape {tuple(mu_bar.shape)} != expected {prefix_shape}")
        if tuple(sigma_bar.shape) != prefix_shape:
            raise ValueError(f"sigma_bar shape {tuple(sigma_bar.shape)} != expected {prefix_shape}")

        dw = self.delta_w.to(device=h_repr.device, dtype=h_repr.dtype)  # [c_out, d_in]
        raw = torch.matmul(h_repr, dw.transpose(0, 1))  # [..., N, c_out]
        delta_sigma = raw[..., 0]  # [..., N]
        scale_mult = torch.exp(self.max_log_scale_shift * torch.tanh(delta_sigma))
        sigma_eff = torch.clamp(sigma_bar, min=1e-8) * scale_mult

        if self.adapt_mu:
            delta_mu = raw[..., 1]  # [..., N]
            mu_eff = mu_bar + self.max_mu_shift * torch.tanh(delta_mu)
        else:
            mu_eff = mu_bar

        assert tuple(mu_eff.shape) == prefix_shape
        assert tuple(sigma_eff.shape) == prefix_shape
        return mu_eff, sigma_eff

    def forward(
        self,
        h_repr: torch.Tensor,
        mu_bar: torch.Tensor,
        sigma_bar: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.adapt_tensors(h_repr, mu_bar, sigma_bar)

    def adapt_numpy(
        self,
        h_repr: np.ndarray,
        mu_bar: np.ndarray,
        sigma_bar: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """NumPy convenience wrapper returning float64 ``(mu_eff, sigma_eff) [..., N]`` without tracking grads."""
        device = self.lora_a.device
        h_t = torch.as_tensor(np.asarray(h_repr, dtype=np.float64), device=device, dtype=torch.float64)
        mu_t = torch.as_tensor(np.asarray(mu_bar, dtype=np.float64), device=device, dtype=torch.float64)
        sig_t = torch.as_tensor(np.asarray(sigma_bar, dtype=np.float64), device=device, dtype=torch.float64)
        with torch.no_grad():
            mu_eff_t, sig_eff_t = self.adapt_tensors(h_t, mu_t, sig_t)
        return (
            np.asarray(mu_eff_t.cpu().numpy(), dtype=np.float64),
            np.asarray(sig_eff_t.cpu().numpy(), dtype=np.float64),
        )


def _to_f64_tensor(arr: np.ndarray | torch.Tensor) -> torch.Tensor:
    if isinstance(arr, torch.Tensor):
        return arr.detach().to(device="cpu", dtype=torch.float64)
    return torch.as_tensor(np.asarray(arr, dtype=np.float64), dtype=torch.float64)


def fit_val2_detached_lora(
    h_repr_lora: np.ndarray | torch.Tensor,
    mu_bar_lora: np.ndarray | torch.Tensor,
    sigma_bar_lora: np.ndarray | torch.Tensor,
    y_fun_lora: np.ndarray | torch.Tensor,
    b_std_steps: Sequence[np.ndarray],
    psi_std_steps: Sequence[np.ndarray],
    r_fixed_steps: Sequence[float | torch.Tensor],
    *,
    step_indices: Sequence[int],
    valid_mask_lora: np.ndarray | None = None,
    rank: int = 4,
    alpha_lora: float = 4.0,
    trust_rho: float = 0.25,
    lr: float = 5e-3,
    epochs: int = 15,
    adapt_mu: bool = False,
    eps_w: float = 1e-8,
    eps_tc: float = 1e-4,
    lambda_tc: float = 5e-4,
    lambda_div: float = 1e-2,
    lambda_real: float = 0.0,
    w_max: float = 1.0,
    seed: int = 42,
) -> tuple[DetachedRadiusLoRAAdapter, LoRAFitSummary]:
    """Fit ``DetachedRadiusLoRAAdapter`` strictly on ``Val-2_lora`` with detached conformal radii ``r_fixed``."""
    h_all = _to_f64_tensor(h_repr_lora)  # [T_lora, N, d_in]
    mu_all = _to_f64_tensor(mu_bar_lora)  # [T_lora, N]
    sig_all = _to_f64_tensor(sigma_bar_lora)  # [T_lora, N]
    y_all = _to_f64_tensor(y_fun_lora)  # [T_lora, N]

    if h_all.ndim != 3:
        raise ValueError(f"h_repr_lora must be 3D [T_lora, N, d_in], got {tuple(h_all.shape)}")
    t_lora, n_assets, d_in = int(h_all.shape[0]), int(h_all.shape[1]), int(h_all.shape[2])
    if tuple(mu_all.shape) != (t_lora, n_assets):
        raise ValueError(f"mu_bar_lora shape {tuple(mu_all.shape)} != ({t_lora}, {n_assets})")
    if tuple(sig_all.shape) != (t_lora, n_assets):
        raise ValueError(f"sigma_bar_lora shape {tuple(sig_all.shape)} != ({t_lora}, {n_assets})")
    if tuple(y_all.shape) != (t_lora, n_assets):
        raise ValueError(f"y_fun_lora shape {tuple(y_all.shape)} != ({t_lora}, {n_assets})")

    n_steps = len(step_indices)
    if n_steps == 0:
        raise ValueError("step_indices must be non-empty")
    if not (len(b_std_steps) == n_steps == len(psi_std_steps) == len(r_fixed_steps)):
        raise ValueError(
            "b_std_steps, psi_std_steps, r_fixed_steps, and step_indices must have equal length"
        )
    if epochs < 0:
        raise ValueError(f"epochs must be >= 0, got {epochs}")
    if lr <= 0.0:
        raise ValueError(f"lr must be > 0, got {lr}")
    if not (math.isfinite(w_max) and 0.0 < float(w_max) <= 1.0):
        raise ValueError(f"w_max must lie in (0, 1], got {w_max}")
    if isinstance(lambda_real, bool) or not math.isfinite(float(lambda_real)) or not (0.0 <= float(lambda_real) <= 1.0):
        raise ValueError(f"lambda_real must be finite and lie in [0, 1], got {lambda_real!r}")
    lam_real = float(lambda_real)

    if valid_mask_lora is None:
        mask_all = torch.ones((t_lora, n_assets), dtype=torch.bool)
    else:
        mask_np = np.asarray(valid_mask_lora, dtype=bool)
        if mask_np.shape != (t_lora, n_assets):
            raise ValueError(f"valid_mask_lora shape {mask_np.shape} != ({t_lora}, {n_assets})")
        mask_all = torch.as_tensor(mask_np, dtype=torch.bool)

    step_idx_list: list[int] = []
    b_std_tensors: list[torch.Tensor] = []
    psi_std_tensors: list[torch.Tensor] = []
    r_detached_tensors: list[torch.Tensor] = []
    f_base_det_tensors: list[torch.Tensor] = []
    d_base_det_tensors: list[torch.Tensor] = []

    for m, raw_idx in enumerate(step_indices):
        t_idx = int(raw_idx)
        if not (0 <= t_idx < t_lora):
            raise ValueError(f"step_indices[{m}]={t_idx} out of range [0, {t_lora})")
        if not bool(torch.any(mask_all[t_idx]).item()):
            raise ValueError(f"valid_mask_lora[{t_idx}] has zero active assets")
        step_idx_list.append(t_idx)

        b_arr = np.asarray(b_std_steps[m], dtype=np.float64)
        if b_arr.ndim != 2 or b_arr.shape[0] != n_assets:
            raise ValueError(f"b_std_steps[{m}] must have shape ({n_assets}, K), got {b_arr.shape}")
        b_t = torch.as_tensor(np.where(np.isfinite(b_arr), b_arr, 0.0), dtype=torch.float64)
        b_std_tensors.append(b_t)

        psi_arr = np.asarray(psi_std_steps[m], dtype=np.float64)
        if psi_arr.shape != (n_assets,):
            raise ValueError(f"psi_std_steps[{m}] must have shape ({n_assets},), got {psi_arr.shape}")
        psi_clean = np.maximum(np.where(np.isfinite(psi_arr), psi_arr, 1.0), 1e-8)
        psi_t = torch.as_tensor(psi_clean, dtype=torch.float64)
        psi_std_tensors.append(psi_t)

        act_m = mask_all[t_idx]  # [N]
        sig_m = torch.where(act_m & torch.isfinite(sig_all[t_idx]), sig_all[t_idx], 1e-4)  # [N]
        f_base_det = (sig_m.detach()[:, None] * b_t).detach()  # [N, K]
        d_base_det = ((sig_m.detach() * sig_m.detach()) * psi_t).detach()  # [N]
        assert f_base_det.shape == b_t.shape
        assert d_base_det.shape == (n_assets,)
        assert not f_base_det.requires_grad and not d_base_det.requires_grad
        f_base_det_tensors.append(f_base_det)
        d_base_det_tensors.append(d_base_det)

        r_raw = r_fixed_steps[m]
        if isinstance(r_raw, torch.Tensor):
            r_t = r_raw.detach().to(device="cpu", dtype=torch.float64).reshape(())
        else:
            r_t = torch.tensor(float(r_raw), dtype=torch.float64)
        r_t.requires_grad_(False)
        assert not r_t.requires_grad
        assert r_t.grad is None
        r_detached_tensors.append(r_t)

    torch.manual_seed(int(seed))
    adapter = DetachedRadiusLoRAAdapter(
        d_in=d_in,
        rank=rank,
        alpha_lora=alpha_lora,
        trust_rho=trust_rho,
        adapt_mu=adapt_mu,
        seed=seed,
    )

    def evaluate_sequence_loss() -> torch.Tensor:
        first_mask = mask_all[step_idx_list[0]]
        w_prev_t = first_mask.to(dtype=torch.float64) / first_mask.sum().clamp(min=1).to(dtype=torch.float64)
        losses: list[torch.Tensor] = []

        for m, t_idx in enumerate(step_idx_list):
            act_t = mask_all[t_idx]  # [N]
            h_t = torch.where(act_t[:, None] & torch.isfinite(h_all[t_idx]), h_all[t_idx], 0.0)  # [N, d_in]
            mu_t = torch.where(act_t & torch.isfinite(mu_all[t_idx]), mu_all[t_idx], 0.0)  # [N]
            sig_t = torch.where(act_t & torch.isfinite(sig_all[t_idx]), sig_all[t_idx], 1e-4)  # [N]
            y_t = torch.where(act_t & torch.isfinite(y_all[t_idx]), y_all[t_idx], 0.0)  # [N]

            mu_eff_t, sig_eff_t = adapter.adapt_tensors(h_t, mu_t, sig_t)
            f_t = sig_eff_t[:, None] * b_std_tensors[m]  # [N, K]
            d_t = (sig_eff_t * sig_eff_t) * psi_std_tensors[m]  # [N]
            r_t = r_detached_tensors[m]
            f_base_det = f_base_det_tensors[m]  # [N, K]
            d_base_det = d_base_det_tensors[m]  # [N]
            assert not r_t.requires_grad
            assert not f_base_det.requires_grad and not d_base_det.requires_grad

            w_m = solve_socp_differentiable(
                mu_eff=mu_eff_t,
                factor_f=f_t,
                diag_d=d_t,
                r_fixed=r_t,
                active_mask=act_t,
                w_prev=w_prev_t,
                eps_w=eps_w,
                eps_tc=eps_tc,
                lambda_tc=lambda_tc,
                lambda_div=lambda_div,
                w_max=float(w_max),
            )  # [N]

            # Fisher-consistent decision-focused outer loss matching the inner SOCP scale and L2 term:
            # E[grad_{DeltaW} L_out | DeltaW = 0] = 0 for all lambda_real in [0, 1].
            diff_w = w_m - w_prev_t
            p_turn = torch.sum(torch.sqrt(diff_w * diff_w + eps_tc * eps_tc) - eps_tc)
            div_reg = 0.5 * float(lambda_div) * torch.sum(w_m * w_m)
            ft_base_w = torch.matmul(f_base_det.transpose(0, 1), w_m)  # [K]
            quad_base = torch.sum(ft_base_w * ft_base_w) + torch.sum(d_base_det * (w_m * w_m))
            sigma_base = torch.sqrt(quad_base + eps_w)
            y_tilde = y_t - mu_t
            r_real_m = 0.5 * ((torch.dot(w_m, y_tilde) ** 2) / sigma_base + sigma_base)
            risk_term = r_t * ((1.0 - lam_real) * sigma_base + lam_real * r_real_m)
            mu_target = y_t if adapt_mu else torch.zeros_like(y_t)
            step_loss = -torch.dot(w_m, mu_target) + float(lambda_tc) * p_turn + div_reg + risk_term
            losses.append(step_loss)
            w_prev_t = w_m

        return torch.stack(losses).mean()

    optimizer = torch.optim.Adam(adapter.parameters(), lr=float(lr))
    grad_norm_step0 = 0.0
    initial_loss = 0.0

    if epochs == 0:
        optimizer.zero_grad(set_to_none=True)
        loss0 = evaluate_sequence_loss()
        initial_loss = float(loss0.detach().item())
        loss0.backward()
        sq0 = sum(
            float(p.grad.detach().pow(2).sum().item())
            for p in adapter.parameters()
            if p.grad is not None
        )
        grad_norm_step0 = math.sqrt(sq0)
        optimizer.zero_grad(set_to_none=True)
        fro_norm = adapter.project_trust_region()
        return adapter, LoRAFitSummary(
            grad_norm_step0=grad_norm_step0,
            initial_loss=initial_loss,
            final_loss=initial_loss,
            delta_w_fro_norm=fro_norm,
            n_epochs=0,
            n_steps=n_steps,
        )

    for epoch_idx in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        loss = evaluate_sequence_loss()
        loss.backward()

        if epoch_idx == 0:
            initial_loss = float(loss.detach().item())
            sq_norm = sum(
                float(p.grad.detach().pow(2).sum().item())
                for p in adapter.parameters()
                if p.grad is not None
            )
            grad_norm_step0 = math.sqrt(sq_norm)

        nn.utils.clip_grad_norm_(adapter.parameters(), max_norm=10.0)
        optimizer.step()
        adapter.project_trust_region()

    optimizer.zero_grad(set_to_none=True)
    fro_final = adapter.project_trust_region()
    with torch.no_grad():
        final_loss = float(evaluate_sequence_loss().item())

    return adapter, LoRAFitSummary(
        grad_norm_step0=grad_norm_step0,
        initial_loss=initial_loss,
        final_loss=final_loss,
        delta_w_fro_norm=fro_final,
        n_epochs=int(epochs),
        n_steps=n_steps,
    )


__all__ = [
    "DetachedRadiusLoRAAdapter",
    "LoRAFitSummary",
    "fit_val2_detached_lora",
]
