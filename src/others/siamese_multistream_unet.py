import torch
import torch.nn as nn

class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.conv(x)


class EncoderBlock(nn.Module):
    """Reusable convolutional encoder block with max pooling."""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = DoubleConv(in_channels, out_channels)
        self.pool = nn.MaxPool2d(2)

    def forward(self, x):
        features = self.conv(x)
        pooled = self.pool(features)
        return features, pooled


class SiameseMultiStreamUNet(nn.Module):
    def __init__(self, math_channels=2, num_classes=7):
        super().__init__()
        
        # ==========================================
        # 1. SIAMESE ENCODER (Shared for Test & Ref)
        # ==========================================
        self.vis_enc1 = EncoderBlock(1, 32)
        self.vis_enc2 = EncoderBlock(32, 64)
        self.vis_enc3 = EncoderBlock(64, 128)
        self.vis_enc4 = EncoderBlock(128, 256)
        
        # ==========================================
        # 2. MATH ENCODER (Separate for auxiliary features)
        # ==========================================
        self.math_enc1 = EncoderBlock(math_channels, 32)
        self.math_enc2 = EncoderBlock(32, 64)
        self.math_enc3 = EncoderBlock(64, 128)
        self.math_enc4 = EncoderBlock(128, 256)
        
        # ==========================================
        # BOTTLENECK (Concatenation at lowest resolution)
        # Input: 256 (Test) + 256 (Ref) + 256 (Math) = 768
        # ==========================================
        self.bottleneck = DoubleConv(768, 512)
        
        # ==========================================
        # DECODER (Late Fusion across scale levels)
        # ==========================================
        self.up4 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        # 256(Up) + 256(Test) + 256(Ref) + 256(Math) = 1024
        self.dec4 = DoubleConv(1024, 256)
        
        self.up3 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        # 128(Up) + 128(Test) + 128(Ref) + 128(Math) = 512
        self.dec3 = DoubleConv(512, 128)
        
        self.up2 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        # 64(Up) + 64(Test) + 64(Ref) + 64(Math) = 256
        self.dec2 = DoubleConv(256, 64)
        
        self.up1 = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
        # 32(Up) + 32(Test) + 32(Ref) + 32(Math) = 128
        self.dec1 = DoubleConv(128, 32)
        
        self.final_conv = nn.Conv2d(32, num_classes, kernel_size=1)

    def forward(self, x):
        # x shape: (B, C, H, W)
        x_test = x[:, 0:1, :, :]   # Channel 0: Test
        x_ref = x[:, 1:2, :, :]    # Channel 1: Ref
        x_math = x[:, 2:, :, :]    # Channels 2+: Math features
        
        # --- Pass Test image through Siamese Encoder ---
        t1, p_t1 = self.vis_enc1(x_test)
        t2, p_t2 = self.vis_enc2(p_t1)
        t3, p_t3 = self.vis_enc3(p_t2)
        t4, p_t4 = self.vis_enc4(p_t3)
        
        # --- Pass Ref image through shared Siamese Encoder ---
        r1, p_r1 = self.vis_enc1(x_ref)
        r2, p_r2 = self.vis_enc2(p_r1)
        r3, p_r3 = self.vis_enc3(p_r2)
        r4, p_r4 = self.vis_enc4(p_r3)
        
        # --- Pass Math channels through Math Encoder ---
        m1, p_m1 = self.math_enc1(x_math)
        m2, p_m2 = self.math_enc2(p_m1)
        m3, p_m3 = self.math_enc3(p_m2)
        m4, p_m4 = self.math_enc4(p_m3)
        
        # --- Bottleneck ---
        b_in = torch.cat([p_t4, p_r4, p_m4], dim=1)
        b = self.bottleneck(b_in)
        
        # --- Decoder (Late Fusion Skip Connections) ---
        d4 = self.up4(b)
        d4 = self.dec4(torch.cat([d4, t4, r4, m4], dim=1))
        
        d3 = self.up3(d4)
        d3 = self.dec3(torch.cat([d3, t3, r3, m3], dim=1))
        
        d2 = self.up2(d3)
        d2 = self.dec2(torch.cat([d2, t2, r2, m2], dim=1))
        
        d1 = self.up1(d2)
        d1 = self.dec1(torch.cat([d1, t1, r1, m1], dim=1))
        
        return self.final_conv(d1)