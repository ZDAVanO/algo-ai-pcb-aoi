import torch
import torch.nn as nn
import segmentation_models_pytorch as smp

class SiameseMultiStreamUNet(nn.Module):
    def __init__(self, manual_channels=6, num_classes=7):
        super().__init__()
        
        # 1. Siamese Encoder for Test and Ref (in_channels=1 for grayscale)
        # Using SMP to instantiate encoder
        base_model = smp.Unet(encoder_name="resnet18", in_channels=1, classes=num_classes)
        self.siamese_encoder = base_model.encoder
        
        # 2. Separate encoder for mathematical channels (LCA, Diff, TopHat)
        self.math_encoder = smp.encoders.get_encoder("resnet18", in_channels=manual_channels, weights=None)
        
        # 3. Decoder: since features from different encoders are concatenated,
        # calculate exact channel counts at each feature level.
        siamese_ch = self.siamese_encoder.out_channels
        math_ch = self.math_encoder.out_channels
        
        self.fusion_convs = nn.ModuleList([
            # Sum: Test_ch + Ref_ch + Math_ch + Diff_ch
            # Since Test, Ref and Diff originate from the same encoder, their channel counts match.
            nn.Conv2d(siamese_ch[i] * 3 + math_ch[i], siamese_ch[i], kernel_size=1) 
            for i in range(len(siamese_ch))
        ])
        
        self.decoder = base_model.decoder
        self.head = base_model.segmentation_head

    def forward(self, x):
        # x shape: (B, 5, H, W)
        # Split multi-channel input into logical components
        test_img = x[:, 0:1, :, :]      # 1 channel (Test)
        ref_img = x[:, 1:2, :, :]       # 1 channel (Ref)
        math_features = x[:, 2:, :, :]  # Mathematical feature channels (Lost, Added, LCA)

        # Siamese branch (shared weights)
        features_test = self.siamese_encoder(test_img)
        features_ref = self.siamese_encoder(ref_img)
        
        # Math branch
        features_math = self.math_encoder(math_features)

        # Fusion: concatenate features across each feature pyramid level
        fused_features = []
        for i in range(len(features_test)):
            # Absolute difference between Test and Template features
            # Highlights anomaly locations in the latent space
            diff_f = torch.abs(features_test[i] - features_ref[i])

            # Concatenate all 4 branches
            concat_f = torch.cat([
                features_test[i], 
                features_ref[i], 
                features_math[i], 
                diff_f
            ], dim=1)

            # Reduce channels back to decoder input dimension
            fused_f = self.fusion_convs[i](concat_f)
            fused_features.append(fused_f)

        # Decode concatenated features via standard decoder
        decoder_output = self.decoder(fused_features)
        masks = self.head(decoder_output)
        
        return masks