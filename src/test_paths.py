import os
import glob



DATA_ROOT_DIR = r"C:\Vault\GitHub\algo-ai-pcb-aoi\data\DeepPCB-master\PCBData"



test_paths = sorted(glob.glob(os.path.join(DATA_ROOT_DIR, "**", "*_test.jpg"), recursive=True))
temp_paths = sorted(glob.glob(os.path.join(DATA_ROOT_DIR, "**", "*_temp.jpg"), recursive=True))
        # Маска дефектів (Ground Truth)
mask_paths = sorted(glob.glob(os.path.join(DATA_ROOT_DIR, "**", "*_mask.jpg"), recursive=True)) # or _defect.jpg

print(f"Found {len(test_paths)} test files.")
print(f"Found {len(temp_paths)} temp files.")
print(f"Found {len(mask_paths)} mask files.")

# Перевірка відповідності базових імен
def get_base(path, suffix):
    return os.path.basename(path).replace(suffix, "")

test_bases = set(get_base(p, "_test.jpg") for p in test_paths)
temp_bases = set(get_base(p, "_temp.jpg") for p in temp_paths)
mask_bases = set(get_base(p, "_mask.jpg") for p in mask_paths)

missing_temp = test_bases - temp_bases
missing_mask = test_bases - mask_bases
extra_temp = temp_bases - test_bases
extra_mask = mask_bases - test_bases

if missing_temp:
    print(f"Missing temp for {len(missing_temp)} test files:", list(missing_temp)[:5])
if missing_mask:
    print(f"Missing masks for {len(missing_mask)} test files:", list(missing_mask)[:5])
if extra_temp:
    print(f"Extra temp without test files: {list(extra_temp)[:5]}")
if extra_mask:
    print(f"Extra masks without test files: {list(extra_mask)[:5]}")