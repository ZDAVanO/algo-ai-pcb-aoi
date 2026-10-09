import torch
import torch.nn as nn
import torch.nn.functional as F
import segmentation_models_pytorch as smp


class HeuristicWeightedFocalLoss(nn.Module):
    """
    Focal Loss with heuristic spatial weighting.
    Penalizes classification errors more heavily in spatial regions where 
    the algorithmic feature (e.g. LCA difference map, morphology) detects suspicion.
    """
    def __init__(self, gamma: float = 2.0, beta: float = 3.0):
        """
        Args:
            gamma: Focusing parameter for Focal Loss (higher means more focus on hard examples).
            beta: Scaling weight for heuristic map. W = 1.0 + beta * heuristic_map.
        """
        super().__init__()
        self.gamma = gamma
        self.beta = beta

    def forward(
        self, 
        logits: torch.Tensor, 
        targets: torch.Tensor, 
        heuristic_map: torch.Tensor = None
    ) -> torch.Tensor:
        """
        Args:
            logits: Predicted logits of shape (B, C, H, W)
            targets: Ground truth class indices of shape (B, H, W)
            heuristic_map: Auxiliary feature map (B, C_aux, H, W) or (B, H, W)
        """
        # Per-pixel Cross Entropy loss (B, H, W)
        ce_loss = F.cross_entropy(logits, targets, reduction="none")

        # p_t: probability of true class
        p_t = torch.exp(-ce_loss)
        focal_term = ((1.0 - p_t) ** self.gamma) * ce_loss

        # Spatial weighting based on heuristic map
        if heuristic_map is not None and self.beta > 0:
            # If multiple auxiliary channels, take max intensity across channels
            if heuristic_map.ndim == 4:
                # heuristic_map: (B, C_aux, H, W)
                h_weight = heuristic_map.max(dim=1)[0]  # (B, H, W)
            else:
                h_weight = heuristic_map

            h_weight = torch.clamp(h_weight, 0.0, 1.0)
            weights = 1.0 + self.beta * h_weight
            loss = (weights * focal_term).sum() / weights.sum()
        else:
            loss = focal_term.mean()

        return loss


class HeuristicGuidedCombinedLoss(nn.Module):
    """
    Composite loss combining Dice Loss (for global mask overlap / class balance)
    with Heuristic Weighted Focal Loss (for local defect spot penalization).
    """
    def __init__(
        self, 
        beta: float = 3.0, 
        gamma: float = 2.0, 
        focal_weight: float = 1.0,
        dice_weight: float = 1.0
    ):
        super().__init__()
        self.dice_loss_fn = smp.losses.DiceLoss(mode="multiclass", from_logits=True)
        self.focal_loss_fn = HeuristicWeightedFocalLoss(gamma=gamma, beta=beta)
        self.focal_weight = focal_weight
        self.dice_weight = dice_weight

    def forward(
        self, 
        logits: torch.Tensor, 
        targets: torch.Tensor, 
        heuristic_map: torch.Tensor = None
    ) -> torch.Tensor:
        loss_dice = self.dice_loss_fn(logits, targets)
        loss_focal = self.focal_loss_fn(logits, targets, heuristic_map=heuristic_map)
        return self.dice_weight * loss_dice + self.focal_weight * loss_focal
