import torch
import torch.nn as nn
import segmentation_models_pytorch as smp

class SiameseMultiStreamUNet(nn.Module):
    def __init__(self, manual_channels=6, num_classes=7):
        super().__init__()
        
        # 1. Siamese Encoder для Test і Ref (in_channels=1, бо grayscale)
        # Використовуємо SMP просто щоб дістати енкодер
        base_model = smp.Unet(encoder_name="resnet18", in_channels=1, classes=num_classes)
        self.siamese_encoder = base_model.encoder
        
        # 2. Окремий енкодер для твоїх математичних каналів (LCA, Diff, TopHat)
        self.math_encoder = smp.encoders.get_encoder("resnet18", in_channels=manual_channels, weights=None)
        
        # 3. Декодер. Оскільки ми будемо склеювати фічі з різних енкодерів,
        # нам треба точно порахувати кількість каналів на кожному рівні.
        siamese_ch = self.siamese_encoder.out_channels
        math_ch = self.math_encoder.out_channels
        
        self.fusion_convs = nn.ModuleList([
            # Сумуємо: Test_ch + Ref_ch + Math_ch + Diff_ch
            # Оскільки Test, Ref і Diff виходять з одного енкодера, їх канали однакові.
            nn.Conv2d(siamese_ch[i] * 3 + math_ch[i], siamese_ch[i], kernel_size=1) 
            for i in range(len(siamese_ch))
        ])
        
        self.decoder = base_model.decoder
        self.head = base_model.segmentation_head

    def forward(self, x):
        # x shape: (B, 5, H, W)
        # Розбиваємо мульти-вхід на логічні частини
        test_img = x[:, 0:1, :, :]      # 1 канал (Test)
        ref_img = x[:, 1:2, :, :]       # 1 канал (Ref)
        math_features = x[:, 2:, :, :]  # канали математики (Lost, Added, LCA)

        # Siamese гілка (спільні ваги)
        features_test = self.siamese_encoder(test_img)
        features_ref = self.siamese_encoder(ref_img)
        
        # Math гілка
        features_math = self.math_encoder(math_features)

        # Fusion: склеюємо фічі на кожному рівні піраміди
        fused_features = []
        for i in range(len(features_test)):
            # Обчислюємо різницю між фічами Тесту та Еталону
            # Це допомагає моделі миттєво побачити "аномалію" в структурі
            diff_f = torch.abs(features_test[i] - features_ref[i])

            # Конкатенуємо все разом (Тепер 4 гілки)
            concat_f = torch.cat([
                features_test[i], 
                features_ref[i], 
                features_math[i], 
                diff_f
            ], dim=1)

            # Згортаємо назад до потрібної розмірності для декодера
            fused_f = self.fusion_convs[i](concat_f)
            fused_features.append(fused_f)

        # Проганяємо через стандартний декодер (тепер передаємо список як один аргумент)
        decoder_output = self.decoder(fused_features)
        masks = self.head(decoder_output)
        
        return masks