"""
Physics-Informed Hydrological Loss Functions (PI-Loss).
Implements:
  - Vadose-Zone Admissibility Barrier (Lvadose) [Equation 7]
  - Aquifer Mass-Balance Constraint (Lmass) [Equations 8-9]
  - Composite Objective: Ltotal = LMSE + lambda1 * Lvadose + lambda2 * Lmass [Equation 6]
"""

import torch
import torch.nn as nn
from typing import Dict, Tuple


class PhysicsInformedHydrologicalLoss(nn.Module):
    """
    Composite Physics-Informed Loss (PI-Loss).
    
    Ltotal = LMSE + lambda1 * Lvadose + lambda2 * Lmass
    
    Parameters:
      lambda1: Weight on vadose-zone admissibility penalty
      lambda2: Weight on mass-balance violation penalty
      eps_h: Sensor noise tolerance for depth rise (default 0.01 m = 1 cm)
      eps_s: Tolerance for unmodeled lateral inflow / irrigation return flow (default 20 mm)
      Sy: Specific yield assigned by aquifer lithology (e.g. 0.15 for sand, 0.025 for basalt)
    """
    def __init__(
        self,
        lambda1: float = 0.1,
        lambda2: float = 0.05,
        eps_h: float = 0.01,
        eps_s: float = 20.0,
        Sy: float = 0.15
    ):
        super().__init__()
        self.lambda1 = lambda1
        self.lambda2 = lambda2
        self.eps_h = eps_h
        self.eps_s = eps_s
        self.Sy = Sy
        self.mse = nn.MSELoss()
        self.relu = nn.ReLU()

    def denormalize_depth(
        self,
        h_scaled: torch.Tensor,
        scaler_center: torch.Tensor,
        scaler_scale: torch.Tensor
    ) -> torch.Tensor:
        """
        Converts standardized network outputs back to physical meters below ground level (mbgl).
        h_phys = h_scaled * scale + center
        """
        # Align broadcasting if needed:
        if h_scaled.dim() == 2 and scaler_scale.dim() == 1:
            scale = scaler_scale.unsqueeze(1)
            center = scaler_center.unsqueeze(1)
        else:
            scale = scaler_scale
            center = scaler_center
        return h_scaled * scale + center

    def compute_vadose_loss(
        self,
        h_hat_phys: torch.Tensor,
        h_prev: torch.Tensor,
        delta_vadose: torch.Tensor,
        scaler_scale: torch.Tensor
    ) -> torch.Tensor:
        """
        Vadose-zone admissibility penalty (Equation 7), evaluated across all forecast
        horizons (t+1, t+7, t+30) and normalized by RobustScaler scale:
        Lvadose = mean_{t, k} [ReLU(-(h_hat_{t+k} - h_{t-1}) - eps_h) / scale] * delta_{t, k}
        """
        delta_h = h_hat_phys - h_prev.unsqueeze(1)  # (B, H)
        scale_b = torch.clamp(scaler_scale, min=1e-4).unsqueeze(1)
        dv = delta_vadose if delta_vadose.dim() == 2 else delta_vadose.unsqueeze(1)
        rise_penalty = self.relu(-delta_h - self.eps_h) / scale_b
        vadose_penalty = rise_penalty * dv
        return torch.mean(vadose_penalty)

    def compute_mass_balance_loss(
        self,
        h_hat_phys: torch.Tensor,
        h_t_minus_W: torch.Tensor,
        B_net: torch.Tensor,
        scaler_scale: torch.Tensor
    ) -> torch.Tensor:
        """
        Aquifer mass-balance penalty (Equations 8-9), normalized into depth-scale units:
        Delta S_t = 1000 * Sy * (h_{t-W} - h_hat_t)  [mm]
        Lmass = (1/N) * sum_t ReLU(Delta S_t - B_t - eps_S) / (1000 * Sy * scale)
        """
        h_hat_eval = h_hat_phys[:, 0]
        delta_S = 1000.0 * self.Sy * (h_t_minus_W - h_hat_eval)
        denom = torch.clamp(1000.0 * self.Sy * scaler_scale, min=1e-4)
        violation = self.relu(delta_S - B_net - self.eps_s) / denom
        return torch.mean(violation)

    def forward(
        self,
        y_pred_scaled: torch.Tensor,
        y_true_scaled: torch.Tensor,
        phys_meta: Dict[str, torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Computes the complete composite loss.
        
        Returns:
          total_loss, mse_loss, vadose_loss, mass_loss
        """
        # 1. Data Fidelity (MSE) in normalized space
        mse_loss = self.mse(y_pred_scaled, y_true_scaled)
        
        if self.lambda1 <= 0.0 and self.lambda2 <= 0.0:
            zero_tensor = torch.tensor(0.0, device=y_pred_scaled.device)
            return mse_loss, mse_loss, zero_tensor, zero_tensor
            
        # 2. Denormalize to physical units (meters)
        h_hat_phys = self.denormalize_depth(
            y_pred_scaled,
            phys_meta['scaler_center'],
            phys_meta['scaler_scale']
        )
        
        # 3. Vadose Admissibility Penalty
        if self.lambda1 > 0.0:
            dv_tensor = phys_meta.get('delta_vadose_horizons', phys_meta['delta_vadose'])
            vadose_loss = self.compute_vadose_loss(
                h_hat_phys,
                phys_meta['h_prev'],
                dv_tensor,
                phys_meta['scaler_scale']
            )
        else:
            vadose_loss = torch.tensor(0.0, device=y_pred_scaled.device)
            
        # 4. Mass-Balance Penalty
        if self.lambda2 > 0.0:
            mass_loss = self.compute_mass_balance_loss(
                h_hat_phys,
                phys_meta['h_t_minus_W'],
                phys_meta['B_net_water'],
                phys_meta['scaler_scale']
            )
        else:
            mass_loss = torch.tensor(0.0, device=y_pred_scaled.device)
            
        # 5. Composite Objective
        total_loss = mse_loss + (self.lambda1 * vadose_loss) + (self.lambda2 * mass_loss)
        return total_loss, mse_loss, vadose_loss, mass_loss
