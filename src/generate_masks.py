import os
import cv2
import numpy as np
import glob

# Шлях до папки з даними (DeepPCB зазвичай має структуру group/номер/...)
# Вкажіть тут корінь папки, де лежать subfolders (наприклад PCBData)
ROOT_DIR = r"C:\Vault\GitHub\algo-ai-pcb-aoi\data\DeepPCB-master\PCBData"
MASKS_DIR = r"C:\Vault\GitHub\algo-ai-pcb-aoi\data\DeepPCB-master\PCBData\masks_2"

def generate_masks():
    # Шукаємо всі текстові файли з анотаціями
    # У DeepPCB файли анотацій часто називаються так само як картинки, але .txt
    # Наприклад: 123001_test.jpg і 123001_not.txt (анотації)
    
    # annotation_files = glob.glob(os.path.join(ROOT_DIR, "*", "*_not.txt"))
    annotation_files = glob.glob(os.path.join(ROOT_DIR, "**", "*.txt"), recursive=True)
    print("Шукаємо за шаблоном:", os.path.join(ROOT_DIR, "**", "*.txt"))
    # print("Знайдено файли:", annotation_files)
    annotation_files = glob.glob(os.path.join(ROOT_DIR, "*", "*", "*.txt"))
    
    print(f"Знайдено {len(annotation_files)} файлів анотацій. Починаємо генерацію...")

    for txt_path in annotation_files:
        print(f"Обробка: {txt_path}")
        # Формуємо шляхи до картинок на основі імені txt файлу
        # Приклад шляху: .../group001/00001_not.txt
        folder_path = os.path.dirname(txt_path)
        filename = os.path.basename(txt_path)
        base_name = os.path.splitext(filename)[0].replace("_not", "") 
        
        # Замість folder_path беремо сусідню папку з картинками
        group_path = os.path.dirname(folder_path)  # .../group92000
        img_folder = os.path.join(group_path, folder_path.split(os.sep)[-1].replace('_not', ''))  # .../group92000/92000

        test_path = os.path.join(img_folder, f"{base_name}_test.jpg")
        temp_path = os.path.join(img_folder, f"{base_name}_temp.jpg")
        
        # Зберігаємо маски в окрему структуру папок (зберігаючи групування)
        group_name = os.path.basename(group_path)
        save_folder = os.path.join(MASKS_DIR, group_name)
        os.makedirs(save_folder, exist_ok=True)

        # save_mask_path = os.path.join(save_folder, f"{base_name}_mask.jpg")
        # ЗМІНА 1: Зберігаємо як .png, щоб не втратити точні значення пікселів (класів)
        save_mask_path = os.path.join(save_folder, f"{base_name}_mask.png")

        # Перевірка чи існують картинки
        if not os.path.exists(test_path) or not os.path.exists(temp_path):
            print(f"  ПОМИЛКА: Не знайдено картинки для {txt_path}")
            print(f"  Шукали: {test_path}")
            continue

        # 1. Завантаження
        test_img = cv2.imread(test_path, cv2.IMREAD_GRAYSCALE)
        temp_img = cv2.imread(temp_path, cv2.IMREAD_GRAYSCALE)

        # 2. Груба різниця (Feature Engineering)
        # Використовуємо absdiff, щоб знайти всі відмінності
        diff = cv2.absdiff(test_img, temp_img)
        
        # Поріг відсікання шумів (можна погратись, 25-50 зазвичай ок)
        _, diff_thresh = cv2.threshold(diff, 40, 255, cv2.THRESH_BINARY)

        # 3. Читання координат і створення чистої маски
        final_mask = np.zeros_like(diff_thresh)
        
        with open(txt_path, 'r') as f:
            lines = f.readlines()
            for line in lines:
                # # Формат DeepPCB: x_min y_min x_max y_max type
                # parts = list(map(int, line.strip().split()[:4])) 
                # if len(parts) < 4: continue
                
                # x1, y1, x2, y2 = parts
                
                # # Захист від виходу за межі картинки
                # x1 = max(0, x1); y1 = max(0, y1)
                # x2 = min(test_img.shape[1], x2); y2 = min(test_img.shape[0], y2)

                # # ТРЮК: Копіюємо різницю ТІЛЬКИ в зону квадрата
                # # Ми беремо 'diff_thresh' (де форма дефекту) і вставляємо у пусту 'final_mask'
                # # Але тільки в межах [y1:y2, x1:x2]
                # final_mask[y1:y2, x1:x2] = diff_thresh[y1:y2, x1:x2]
                
                # # ОПЦІЯ: Якщо різниця надто мала (наприклад, освітлення ідеальне, 
                # # а дефект не виділився), можна просто замалювати квадрат білим.
                # # Але для сегментації краще спробувати витягнути форму.
                # # Якщо хочете просто квадрати - розкоментуйте рядок нижче:
                # # cv2.rectangle(final_mask, (x1, y1), (x2, y2), 255, -1)



                # ЗМІНА 2: Читаємо 5-й елемент (type)
                # Формат DeepPCB: x_min y_min x_max y_max type
                parts = list(map(int, line.strip().split())) 
                if len(parts) < 5: continue # Пропускаємо, якщо немає типу
                
                x1, y1, x2, y2, defect_type = parts[:5]
                
                # Захист від виходу за межі картинки
                x1 = max(0, x1); y1 = max(0, y1)
                x2 = min(test_img.shape[1], x2); y2 = min(test_img.shape[0], y2)

                # ТРЮК: Копіюємо різницю ТІЛЬКИ в зону квадрата
                # Але тепер присвоюємо значення defect_type (1-6) замість 255
                
                roi_diff = diff_thresh[y1:y2, x1:x2]
                roi_mask = final_mask[y1:y2, x1:x2]
                
                # Там де в різниці є білі пікселі (>0), ставимо номер класу
                roi_mask[roi_diff > 0] = defect_type
                
                final_mask[y1:y2, x1:x2] = roi_mask

        # 4. Збереження результату
        cv2.imwrite(save_mask_path, final_mask)
        print(f"Згенеровано: {save_mask_path}")

if __name__ == "__main__":
    generate_masks()