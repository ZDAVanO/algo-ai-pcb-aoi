import cv2
import segmentation_models_pytorch as smp
import albumentations as A
# from albumentations.pytorch import ToTensorV2
import config as cfg


# from siamese_unet import SiameseMultiStreamUNet
# from siamese_multistream_unet import SiameseMultiStreamUNet

# MARK: create_unet_model
def create_unet_model(in_channels: int = None, encoder_name: str = None):
    if in_channels is None:
        in_channels = cfg.IN_CHANNELS
    if encoder_name is None:
        encoder_name = cfg.ENCODER_NAME

    model = smp.Unet(
        encoder_name=encoder_name,
        encoder_weights=None, 
        # encoder_weights="imagenet",
        in_channels=in_channels, 
        classes=len(cfg.DEFECT_CLASSES), 
        activation=None, 
        # decoder_dropout=0.2,
        # decoder_attention_type='scse',
    )

    # model = SiameseMultiStreamUNet(
    #     manual_channels=3, 
    #     num_classes=len(cfg.DEFECT_CLASSES)
    # )

    # math_channels=2 (c_diff_lost_lca, c_diff_added_lca)
    # model = SiameseMultiStreamUNet(
    #     math_channels=2, 
    #     num_classes=len(cfg.DEFECT_CLASSES)
    # )

    return model

# MARK: get_train_augmentations
def get_train_augmentations():
    train_transform = A.Compose([
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.Affine(translate_percent=0.0625, scale=(0.9, 1.1), rotate=(-45, 45), p=0.5),
        # A.OneOf([
        #     A.GridDistortion(num_steps=5, distort_limit=0.05, p=1.0),
        #     A.ElasticTransform(alpha=1, sigma=50, p=1.0)
        # ], p=0.2),
        # A.RandomBrightnessContrast(p=0.5),
        # # ToTensorV2(),
        A.Perspective(scale=(0.02, 0.05), keep_size=True, p=0.5),
    ], mask_interpolation=cv2.INTER_NEAREST)

    return train_transform





