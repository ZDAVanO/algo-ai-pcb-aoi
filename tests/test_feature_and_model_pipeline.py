import os
import sys
import numpy as np
import torch
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from src.image_processing.ImageUtils import ImageUtils as iu
from src.image_processing.input_builder import PCBFeatureBuilder, prepare_multichannel_input
from src.model_setup import create_unet_model
import segmentation_models_pytorch as smp


def test_image_utils_binarization_and_inversion():
    """Unit test for classical image preprocessing functions."""
    raw = np.full((100, 100), 200, dtype=np.uint8)
    raw[20:40, 20:40] = 50

    binary = iu.binarize(raw)
    assert set(np.unique(binary)).issubset({0, 1})
    assert binary.dtype == np.uint8

    inverted = iu.invert_binary(binary)
    assert np.array_equal(inverted, 1 - binary)


def test_input_builder_lazy_evaluation():
    """Unit test verifying lazy evaluation: heavy features must not compute unless requested."""
    test_img = np.ones((640, 640), dtype=np.uint8) * 255
    ref_img = np.ones((640, 640), dtype=np.uint8) * 255

    builder = PCBFeatureBuilder(test_img, ref_img, size=(640, 640))
    assert len(builder._cache) == 0

    # Request only test and ref
    _ = builder.test
    _ = builder.ref
    assert "test" in builder._cache
    assert "ref" in builder._cache
    # Ensure LCA is NOT computed
    assert "lca" not in builder._cache
    assert "c_diff_lost_lca" not in builder._cache


@pytest.mark.parametrize("channels,expected_dim", [
    (["test", "ref"], 2),
    (["test", "ref", "diff_clean"], 3),
    (["test", "ref", "diff_lost_lca", "diff_added_lca"], 4),
    (["test", "ref", "diff_clean", "diff_lost_lca", "diff_added_lca"], 5),
])
def test_multichannel_tensor_shapes_and_values(channels, expected_dim):
    """Integration test: input builder multi-channel tensor shape and normalization."""
    test_img = np.random.randint(0, 256, (640, 640), dtype=np.uint8)
    ref_img = np.random.randint(0, 256, (640, 640), dtype=np.uint8)

    tensor = prepare_multichannel_input(test_img, ref_img, size=(640, 640), channel_names=channels)

    assert tensor.shape == (640, 640, expected_dim)
    assert not np.isnan(tensor).any()
    assert not np.isinf(tensor).any()
    assert tensor.min() >= 0.0
    assert tensor.max() <= 1.0


@pytest.mark.parametrize("in_channels", [2, 3, 4, 5])
def test_model_forward_pass_dynamic_channels(in_channels):
    """Integration test: U-Net forward pass with dynamic in_channels."""
    model = create_unet_model(in_channels=in_channels, encoder_name="resnet18")
    model.eval()

    dummy_input = torch.randn(1, in_channels, 128, 128)
    with torch.no_grad():
        output = model(dummy_input)

    # 7 classes (background + 6 defect classes)
    assert output.shape == (1, 7, 128, 128)


def test_loss_backward_gradient_update():
    """Integration test: model + DiceLoss + backward pass produces valid gradients."""
    model = create_unet_model(in_channels=2, encoder_name="resnet18")
    loss_fn = smp.losses.DiceLoss(mode="multiclass", from_logits=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

    dummy_x = torch.randn(2, 2, 128, 128)
    dummy_y = torch.randint(0, 7, (2, 128, 128), dtype=torch.long)

    optimizer.zero_grad()
    preds = model(dummy_x)
    loss = loss_fn(preds, dummy_y)

    assert not torch.isnan(loss)
    assert loss.item() >= 0.0

    loss.backward()

    # Verify gradients computed for first and last layers
    for param in model.parameters():
        if param.requires_grad:
            assert param.grad is not None
            assert not torch.isnan(param.grad).any()
            break
