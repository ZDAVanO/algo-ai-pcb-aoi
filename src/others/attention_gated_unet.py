import torch
import torch.nn as nn
import torch.nn.functional as F
import segmentation_models_pytorch as smp
import config as cfg


class SpatialAttentionGate(nn.Module):
    """
    Lightweight spatial attention gate for skip-connections.
    Maps downsampled auxiliary channels into a spatial attention weight map [0, 1]
    and applies residual gating: feature * (1.0 + scale * gate).
    """
    def __init__(self, in_channels: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, 1, kernel_size=1),
            nn.Sigmoid()
        )
        # Learnable scale parameter initialized to 1.0
        self.scale = nn.Parameter(torch.tensor(1.0))

    def forward(self, skip_feature: torch.Tensor, aux_map: torch.Tensor) -> torch.Tensor:
        """
        Args:
            skip_feature: Feature tensor from encoder (B, C, H_i, W_i)
            aux_map: Auxiliary feature map (B, C_aux, H, W)
        """
        # Interpolate auxiliary map to current skip-connection spatial dimensions
        if aux_map.shape[2:] != skip_feature.shape[2:]:
            aux_resized = F.interpolate(
                aux_map, 
                size=skip_feature.shape[2:], 
                mode="bilinear", 
                align_corners=False
            )
        else:
            aux_resized = aux_map

        gate = self.conv(aux_resized)  # (B, 1, H_i, W_i)
        return skip_feature * (1.0 + self.scale * gate)


class AttentionGatedUNet(nn.Module):
    """
    U-Net with Spatial Attention Gating on Skip Connections.
    
    Channels 0 and 1 (test, ref) are passed through the visual encoder.
    Channels 2+ (diff, LCA, morphology) are routed to spatial attention gates
    that modulate encoder skip connections before passing them to the decoder.
    
    If input contains only 2 channels, gating is bypassed (behaves as standard U-Net).
    """
    def __init__(
        self,
        in_channels: int = None,
        aux_channels: int = None,
        encoder_name: str = None,
        encoder_weights: str = None,
        num_classes: int = None,
    ):
        super().__init__()

        if in_channels is None:
            in_channels = cfg.IN_CHANNELS
        if encoder_name is None:
            encoder_name = cfg.ENCODER_NAME
        if num_classes is None:
            num_classes = len(cfg.DEFECT_CLASSES)

        if aux_channels is None:
            aux_channels = max(0, in_channels - 2)

        self.aux_channels = aux_channels
        self.num_classes = num_classes

        # Visual encoder always receives 2 channels (test, ref)
        base_model = smp.Unet(
            encoder_name=encoder_name,
            encoder_weights=encoder_weights,
            in_channels=2,
            classes=num_classes,
            activation=None,
        )

        self.encoder = base_model.encoder
        self.decoder = base_model.decoder
        self.segmentation_head = base_model.segmentation_head

        # Attention gates for skip-connection pyramid levels (indices 1..5)
        # Level 0 is the raw input, levels 1..4 are skip connections, level 5 is bottleneck
        if self.aux_channels > 0:
            # 5 gates for levels 1 through 5
            self.gates = nn.ModuleList([
                SpatialAttentionGate(in_channels=self.aux_channels)
                for _ in range(5)
            ])
        else:
            self.gates = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor of shape (B, C, H, W).
               x[:, 0:1] -> test image
               x[:, 1:2] -> reference image
               x[:, 2:]  -> auxiliary algorithmic features (if C > 2)
        """
        # Split visual images (test, ref) from auxiliary algorithmic features
        x_vis = x[:, :2, :, :]
        
        # 1. Forward through encoder
        features = self.encoder(x_vis)  # List of 6 tensors: [f0, f1, f2, f3, f4, f5]

        # 2. Apply Attention Gating on skip connections if auxiliary channels exist
        if self.aux_channels > 0 and x.shape[1] > 2:
            x_aux = x[:, 2:, :, :]
            gated_features = [features[0]]  # f0 (resolution H, W) is not modified
            for i, gate in enumerate(self.gates):
                feat_idx = i + 1  # f1 .. f5
                gated_feat = gate(features[feat_idx], x_aux)
                gated_features.append(gated_feat)
            features = gated_features

        # 3. Forward through decoder and head
        decoder_output = self.decoder(features)
        masks = self.segmentation_head(decoder_output)

        return masks
