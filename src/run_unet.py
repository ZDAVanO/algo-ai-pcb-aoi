import torch
import segmentation_models_pytorch as smp
from train import PCBDataset, DEVICE
import matplotlib.pyplot as plt
import cv2
from ImageUtils import ImageUtils as iu
import numpy as np

def prepare_input(test_path, ref_path):
    # 1. Читання зображень
    test_img = cv2.imread(test_path, cv2.IMREAD_GRAYSCALE)
    ref_img = cv2.imread(ref_path, cv2.IMREAD_GRAYSCALE)
    H, W = 256, 256  # або ваш розмір
    test_img = cv2.resize(test_img, (W, H))
    ref_img = cv2.resize(ref_img, (W, H))

    # 2. Генерація каналів (аналогічно train)
    bin_test = iu.binarize(test_img)
    c1_test = (bin_test > 0).astype(np.float32)
    bin_ref = iu.binarize(ref_img)
    c2_ref = (bin_ref > 0).astype(np.float32)
    skel_res = iu.process_pcb_skeleton(test_img, invert=True)
    c3_skel = skel_res['skeleton'].astype(np.float32)
    skel_ref_res = iu.process_pcb_skeleton(ref_img, invert=True)
    c3_skel_ref = skel_ref_res['skeleton'].astype(np.float32)
    pos_diff, neg_diff = iu.compare_binary_images(ref_img, test_img)
    c4_diff_p = pos_diff.astype(np.float32)
    c5_diff_n = neg_diff.astype(np.float32)

    combined = np.stack([c1_test, c2_ref, c3_skel, c3_skel_ref, c4_diff_p, c5_diff_n], axis=-1)
    image_tensor = torch.from_numpy(combined).float().permute(2, 0, 1)
    return image_tensor

# === Вкажіть свої шляхи до зображень ===
test_path = r"C:\Vault\Desktop\00041000_test.jpg"
ref_path = r"C:\Vault\Desktop\00041000_temp.jpg" 

image_tensor = prepare_input(test_path, ref_path)




# 1. Завантаження датасету (можна взяти перший елемент)
# dataset = PCBDataset(root_dir=r"C:\Vault\GitHub\algo-ai-pcb-aoi\data\DeepPCB-master\PCBData")
# image_tensor, mask_tensor = dataset[0]  # Візьмемо перший зразок




# 2. Завантаження моделі та ваг
model = smp.Unet(
    encoder_name="resnet18",
    encoder_weights=None,
    in_channels=6,
    classes=1,
    activation=None
)
model.load_state_dict(torch.load("poc_model_weights.pth", map_location=DEVICE))
model.to(DEVICE)
model.eval()

# 3. Інференс
with torch.no_grad():
    input_tensor = image_tensor.unsqueeze(0).to(DEVICE)  # Додаємо batch dimension
    output = model(input_tensor)
    pred_mask = torch.sigmoid(output).cpu().squeeze().numpy()  # Від 0 до 1






# 4. Візуалізація
# plt.figure(figsize=(12, 4))
# for i in range(6):
#     plt.subplot(2, 3, i+1)
#     plt.title(f"Input channel {i}")
#     plt.imshow(image_tensor[i].cpu(), cmap='gray')
#     plt.axis('off')
# plt.tight_layout()
# plt.show()

# plt.subplot(1,3,1)
# plt.title("Input (channel 0)")
# plt.imshow(image_tensor[0].cpu(), cmap='gray')
# plt.subplot(1,3,2)

# # plt.title("Ground Truth")
# # plt.imshow(mask_tensor[0].cpu(), cmap='gray')
# # plt.subplot(1,3,3)

# plt.title("Prediction")
# plt.imshow(pred_mask, cmap='gray')
# plt.show()





plt.figure(figsize=(16, 6))
# Вхідні канали
for i in range(6):
    plt.subplot(2, 4, i+1)
    plt.title(f"Input channel {i}")
    plt.imshow(image_tensor[i].cpu(), cmap='gray')
    plt.axis('off')
# Prediction справа внизу
plt.subplot(2, 4, 7)
plt.title("Prediction")
plt.imshow(pred_mask, cmap='gray')
plt.axis('off')
plt.tight_layout()
plt.show()




