import os
import sys
import subprocess
import glob

# ==========================================
# 0. АВТОМАТИЧЕСКАЯ ПРОВЕРКА БИБЛИОТЕК
# ==========================================
def install_if_missing(package_name, import_name=None):
    if import_name is None:
        import_name = package_name
    try:
        __import__(import_name)
    except ImportError:
        print(f"Устанавливаю библиотеку {package_name}, подождите...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", package_name])

install_if_missing("torch")
install_if_missing("torchvision")
install_if_missing("segmentation-models-pytorch", "segmentation_models_pytorch")
install_if_missing("opencv-python", "cv2")
install_if_missing("scikit-learn", "sklearn")
install_if_missing("tqdm")

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
import segmentation_models_pytorch as smp
from tqdm import tqdm

# ==========================================
# 1. НАСТРОЙКИ
# ==========================================
# Скрипт ищет папку dataset рядом с собой

IMAGES_DIR = r"C:\Users\HUAWEI\Desktop\Shock_detection\dataset_S9A7\images"
MASKS_DIR = r"C:\Users\HUAWEI\Desktop\Shock_detection\dataset_S9A7\masks"
MODEL_SAVE_PATH =  r"C:\Users\HUAWEI\Desktop\Shock_detection\S9A7_multishock_unet.pth"

IMG_W = 512          # Ширина кадра
IMG_H = 384          # Высота кадра
BATCH_SIZE = 4       # Если выдаст ошибку нехватки памяти (Out of Memory), поставьте 2
EPOCHS = 40         # Количество эпох обучения
LEARNING_RATE = 1e-4
NUM_CLASSES = 3      # 0 - фон, 1 - прямой скачок, 2 - косой скачок

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"\n==========================================")
print(f"Устройство для обучения: {DEVICE.upper()}")
if DEVICE == "cpu":
    print("Видеокарта NVIDIA не найдена, обучение пойдет на процессоре (займет ~10-15 мин).")
print(f"==========================================\n")

# ==========================================
# 2. ЗАГРУЗКА ДАННЫХ
# ==========================================
class MultiShockDataset(Dataset):
    def __init__(self, image_paths, mask_paths, img_w, img_h):
        self.image_paths = image_paths
        self.mask_paths = mask_paths
        self.img_w = img_w
        self.img_h = img_h

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img = cv2.imread(self.image_paths[idx])
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        if (img.shape[1], img.shape[0]) != (self.img_w, self.img_h):
            img = cv2.resize(img, (self.img_w, self.img_h))
        
        img = img.astype(np.float32) / 255.0
        img = np.transpose(img, (2, 0, 1))

        mask = cv2.imread(self.mask_paths[idx], cv2.IMREAD_GRAYSCALE)
        if (mask.shape[1], mask.shape[0]) != (self.img_w, self.img_h):
            mask = cv2.resize(mask, (self.img_w, self.img_h), interpolation=cv2.INTER_NEAREST)

        return torch.tensor(img), torch.tensor(mask, dtype=torch.long)

if not os.path.exists(IMAGES_DIR) or not os.path.exists(MASKS_DIR):
    raise FileNotFoundError(
        f"Не найдены папки с данными!\nУбедитесь, что рядом со скриптом лежит папка 'dataset', а внутри неё 'images' и 'masks'."
    )

all_images = sorted(glob.glob(os.path.join(IMAGES_DIR, "*.*")))
all_masks = sorted(glob.glob(os.path.join(MASKS_DIR, "*.*")))

if len(all_images) == 0 or len(all_images) != len(all_masks):
    raise ValueError(f"Количество картинок ({len(all_images)}) и масок ({len(all_masks)}) не совпадает или равно нулю!")

print(f"Успешно найдено {len(all_images)} пар (картинка + маска). Начинаю обучение...")

# Делим строго по порядку кадров без перемешивания
train_imgs, val_imgs, train_masks, val_masks = train_test_split(
    all_images, all_masks, test_size=0.2, shuffle=False
)

train_loader = DataLoader(MultiShockDataset(train_imgs, train_masks, IMG_W, IMG_H), batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(MultiShockDataset(val_imgs, val_masks, IMG_W, IMG_H), batch_size=BATCH_SIZE, shuffle=False)

# ==========================================
# 3. МОДЕЛЬ И ФУНКЦИЯ ОШИБКИ
# ==========================================
model = smp.Unet(
    encoder_name="resnet34",
    encoder_weights="imagenet",
    in_channels=3,
    classes=NUM_CLASSES,
).to(DEVICE)

dice_loss = smp.losses.DiceLoss(mode="multiclass")
ce_loss = torch.nn.CrossEntropyLoss()

def loss_fn(pred, target):
    return 0.7 * dice_loss(pred, target) + 0.3 * ce_loss(pred, target)

optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

# ==========================================
# 4. ЦИКЛ ОБУЧЕНИЯ
# ==========================================
best_val_loss = float("inf")

for epoch in range(EPOCHS):
    model.train()
    train_loss = 0.0
    
    for images, masks in tqdm(train_loader, desc=f"Эпоха {epoch+1}/{EPOCHS}"):
        images, masks = images.to(DEVICE), masks.to(DEVICE)
        
        optimizer.zero_grad()
        outputs = model(images)
        loss = loss_fn(outputs, masks)
        loss.backward()
        optimizer.step()
        
        train_loss += loss.item()
        
    train_loss /= len(train_loader)

    model.eval()
    val_loss = 0.0
    with torch.no_grad():
        for images, masks in val_loader:
            images, masks = images.to(DEVICE), masks.to(DEVICE)
            outputs = model(images)
            loss = loss_fn(outputs, masks)
            val_loss += loss.item()
            
    val_loss /= len(val_loader)
    print(f"Итог эпохи {epoch+1}: Ошибка обучения = {train_loss:.4f} | Ошибка проверки = {val_loss:.4f}")

    if val_loss < best_val_loss:
        best_val_loss = val_loss
        torch.save(model.state_dict(), MODEL_SAVE_PATH)
        print(f"--> Сохранена лучшая модель в {MODEL_SAVE_PATH}")

print("\nОбучение полностью завершено! Теперь можно запускать обработку видео.")