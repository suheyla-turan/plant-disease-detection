"""egitim.ipynb için yardımcı modül: Dataset sınıfı ve görüntü ön işleme fonksiyonları.

Neden ayrı dosya: Windows'ta DataLoader'ın paralel işçileri (num_workers > 0)
notebook içinde tanımlanan sınıf/fonksiyonları göremez. Bu dosyada tanımlanınca
görselleri birden fazla işlemci çekirdeği aynı anda okuyup işleyebilir.
"""
import random
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageFilter, ImageOps
from torch.utils.data import Dataset

cv2.setNumThreads(0)  # her işçi tek çekirdek kullansın, çekirdekler birbirini ezmesin


class BitkiDataset(Dataset):
    """Manifest satırlarından (görsel, sınıf numarası) döndürür."""

    def __init__(self, df, root, label_col, classes, transform, arka_plan_p=0.0):
        self.paths = [str(Path(root) / p) for p in df.path]
        idx = {c: i for i, c in enumerate(classes)}
        self.y = np.array([idx[c] for c in df[label_col]], dtype=np.int64)
        self.wild = (df.domain == "wild").values
        self.transform = transform
        # arka_plan_p > 0: lab görsellerinin düz arka planı bu olasılıkla wild bir görselden alınan
        # bulanık doğal arka planla değiştirilir (sadece train'de kullanılır)
        self.arka_plan_p = arka_plan_p
        self.bg_paths = [p for p, w in zip(self.paths, self.wild) if w]

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert("RGB")
        if self.arka_plan_p and not self.wild[i] and random.random() < self.arka_plan_p:
            img = arka_plan_degistir(img, random.choice(self.bg_paths))
        return self.transform(img), self.y[i]


def yaprak_maskesi(rgb):
    """Lab (PlantVillage) görselinde yaprağı düz arka plandan ayırır: doygunluk eşiği + en büyük bileşen."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    mk = (hsv[..., 1] > 45).astype(np.uint8) * 255
    mk = cv2.morphologyEx(mk, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    n, lbl, st, _ = cv2.connectedComponentsWithStats(mk)
    if n <= 1:
        return None
    mk = ((lbl == 1 + np.argmax(st[1:, 4])) * 255).astype(np.uint8)
    kontur, _ = cv2.findContours(mk, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    dolu = np.zeros_like(mk)
    cv2.drawContours(dolu, kontur, -1, 255, -1)   # yapraktaki lekeler/delikler maskeye dahil olsun
    return dolu


def arka_plan_degistir(img, bg_path):
    """Yaprağı bulanıklaştırılmış doğal bir arka planın üstüne koyar. Maske güvenilmezse görsel aynen döner."""
    rgb = np.asarray(img)
    mk = yaprak_maskesi(rgb)
    if mk is None or not 0.1 < (mk > 0).mean() < 0.9:   # segmentasyon başarısız: dokunma
        return img
    h, w = rgb.shape[:2]
    bg = np.asarray(Image.open(bg_path).convert("RGB").resize((w, h)))
    bg = cv2.GaussianBlur(bg, (0, 0), random.uniform(2, 5))   # arka plandaki başka yaprak/lekeler sınıf bilgisi taşımasın
    a = cv2.GaussianBlur(mk, (5, 5), 0)[..., None] / 255.0     # yumuşak kenar
    return Image.fromarray((rgb * a + bg * (1 - a)).astype(np.uint8))


# ---- Ön işleme fonksiyonları (PIL RGB görsel alır, PIL RGB görsel döndürür)

def hist_esitle(img):
    """Histogram eşitleme, yalnızca parlaklık (Y) kanalında; renkler korunur."""
    y, cb, cr = img.convert("YCbCr").split()
    return Image.merge("YCbCr", (ImageOps.equalize(y), cb, cr)).convert("RGB")


_clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))


def clahe(img):
    """CLAHE (bölgesel histogram eşitleme), LAB renk uzayının L kanalında."""
    lab = cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2LAB)
    lab[..., 0] = _clahe.apply(lab[..., 0])
    return Image.fromarray(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB))


_LOG_LUT = (255 * np.log1p(np.arange(256)) / np.log(256)).astype(np.uint8)


def log_donusum(img):
    """Log dönüşümü: karanlık bölgeleri açar, parlakları sıkıştırır."""
    return Image.fromarray(_LOG_LUT[np.asarray(img)])


def keskinlestir(img):
    """Unsharp mask: kenarları ve leke sınırlarını belirginleştirir."""
    return img.filter(ImageFilter.UnsharpMask(radius=2, percent=100, threshold=2))
