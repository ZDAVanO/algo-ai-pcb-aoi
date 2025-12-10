import os
import glob



DATA_ROOT_DIR = r"C:\Vault\GitHub\algo-ai-pcb-aoi\data\DeepPCB-master\PCBData"



test_paths = sorted(glob.glob(os.path.join(DATA_ROOT_DIR, "**", "*_test.jpg"), recursive=True))
temp_paths = sorted(glob.glob(os.path.join(DATA_ROOT_DIR, "**", "*_temp.jpg"), recursive=True))
        # Маска дефектів (Ground Truth)
mask_paths = sorted(glob.glob(os.path.join(DATA_ROOT_DIR, "**", "*_mask.jpg"), recursive=True)) # або _defect.jpg

print(f"Знайдено {len(test_paths)} тестових файлів.")
print(f"Знайдено {len(temp_paths)} тимчасових файлів.")
print(f"Знайдено {len(mask_paths)} файлів масок.")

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
    print(f"Відсутні temp для {len(missing_temp)} тестових файлів:", list(missing_temp)[:5])
if missing_mask:
    print(f"Відсутні маски для {len(missing_mask)} тестових файлів:", list(missing_mask)[:5])
if extra_temp:
    print(f"Зайві temp без тестових файлів: {list(extra_temp)[:5]}")
if extra_mask:
    print(f"Зайві маски без тестових файлів: {list(extra_mask)[:5]}")