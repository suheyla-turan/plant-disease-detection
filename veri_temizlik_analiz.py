"""Veri temizliği analizi (hastalık manifest'i). Eğitim yok, sadece rapor:
1) Algısal hash (pHash) ile yinelenen / neredeyse aynı görseller, özellikle bölümler arası (train <-> val/test sızıntısı)
2) Wild görsellerde yeşil (yaprak) piksel oranı ve bulanıklık (Laplace varyansı)
3) Model tabanlı şüpheli etiketler: ConvNeXt+ResNet hastalık modelleri train wild görselinde etiketten çok emin şekilde farklı diyorsa
"""
from pathlib import Path
import numpy as np, pandas as pd, cv2, torch, torch.nn as nn
from PIL import Image
from torchvision import models, transforms as T

cv2.setNumThreads(4)
ROOT = Path("PlantDoc_birlesik")
OUT = Path("ciktilar/veri_temizlik"); OUT.mkdir(parents=True, exist_ok=True)
m = pd.read_csv(ROOT / "manifest_hastalik_500.csv")
print(len(m), "görsel")

# ---------- 1) pHash + görüntü istatistikleri ----------
def ozellik(p):
    im = cv2.imread(str(ROOT / p))
    if im is None:
        return None
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    d = cv2.dct(np.float32(cv2.resize(g, (32, 32), interpolation=cv2.INTER_AREA)))[:8, :8]
    bits = (d > np.median(d)).flatten()
    h = np.packbits(bits).view(">u8")[0]
    k = cv2.resize(g, (512, int(512 * g.shape[0] / g.shape[1])) if g.shape[1] > 512 else (g.shape[1], g.shape[0]))
    lap = cv2.Laplacian(k, cv2.CV_64F).var()
    hsv = cv2.cvtColor(cv2.resize(im, (256, 256)), cv2.COLOR_BGR2HSV)
    yesil = ((hsv[..., 0] >= 25) & (hsv[..., 0] <= 95) & (hsv[..., 1] >= 40) & (hsv[..., 2] >= 30)).mean()
    return h, lap, yesil, im.shape[1], im.shape[0]

oz = [ozellik(p) for p in m.path]
ok = np.array([o is not None for o in oz])
print("okunamayan:", (~ok).sum())
m = m[ok].reset_index(drop=True); oz = [o for o in oz if o is not None]
m["phash"] = np.array([o[0] for o in oz], dtype=np.uint64)
m["laplace"] = [o[1] for o in oz]; m["yesil_oran"] = [o[2] for o in oz]
m["w"] = [o[3] for o in oz]; m["h"] = [o[4] for o in oz]

LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
H = m.phash.values
ciftler = []
for i0 in range(0, len(H), 400):
    x = (H[i0:i0 + 400, None] ^ H[None, :]).view(np.uint8).reshape(-1, len(H), 8)
    dist = LUT[x].sum(-1)
    ii, jj = np.nonzero(dist <= 4)
    ii = ii + i0
    sel = ii < jj
    for a, b in zip(ii[sel], jj[sel]):
        ciftler.append((a, b, int(dist[a - i0, b])))
c = pd.DataFrame(ciftler, columns=["i", "j", "hamming"])
c["split_i"] = m.split.values[c.i]; c["split_j"] = m.split.values[c.j]
c["label_i"] = m.label.values[c.i]; c["label_j"] = m.label.values[c.j]
c["path_i"] = m.path.values[c.i]; c["path_j"] = m.path.values[c.j]
c["domain_i"] = m.domain.values[c.i]
c.to_csv(OUT / "yinelenen_ciftler.csv", index=False)
capraz = c[c.split_i != c.split_j]
print(f"\nYinelenen/neredeyse aynı çift (Hamming<=4): {len(c)}  | bölümler arası: {len(capraz)}")
print(capraz.groupby(["split_i", "split_j"]).size().to_string() if len(capraz) else "")
print("farklı etiketli yinelenen çift:", (c.label_i != c.label_j).sum())
sizinti = set(capraz.loc[capraz.split_i.isin(["val", "test"]), "i"]) | set(capraz.loc[capraz.split_j.isin(["val", "test"]), "j"])
for s in ["val", "test"]:
    idx = [k for k in sizinti if m.split[k] == s]
    print(f"  {s}: train'de kopyası olan görsel {len(idx)} (wild: {sum(m.domain[k] == 'wild' for k in idx)})")

# ---------- 2) yeşil oran / bulanıklık (wild) ----------
w = m[m.domain == "wild"]
print("\nWild yeşil oran yüzdelikleri:", np.percentile(w.yesil_oran, [5, 10, 25, 50]).round(3))
print("Wild Laplace varyansı yüzdelikleri:", np.percentile(w.laplace, [5, 10, 25, 50]).round(1))
az_yesil = w[w.yesil_oran < 0.05]; bulanik = w[w.laplace < 30]
print(f"yeşil oranı < %5: {len(az_yesil)} | Laplace < 30 (bulanık): {len(bulanik)}")
w[["path", "split", "label", "yesil_oran", "laplace", "w", "h"]].to_csv(OUT / "wild_istatistik.csv", index=False)

# ---------- 3) model tabanlı şüpheli etiketler (train wild) ----------
norm = [T.ToTensor(), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])]
def yukle(p):
    ck = torch.load(p / "best.pt", map_location="cuda")
    if ck.get("arch") == "convnext_tiny":
        mm = models.convnext_tiny(); mm.classifier[2] = nn.Linear(mm.classifier[2].in_features, len(ck["classes"]))
    else:
        mm = models.resnet50(); mm.fc = nn.Linear(mm.fc.in_features, len(ck["classes"]))
    mm.load_state_dict(ck["model"]); return mm.cuda().eval(), ck["classes"], ck["img_size"]
cnx, DC, S = yukle(Path("ciktilar/disease_manifest_hastalik_500_guclu_aug+res320+convnext"))
res, _, _ = yukle(Path("ciktilar/disease_manifest_hastalik_500_guclu_aug+res320"))
tf = T.Compose([T.Resize(int(S * 1.14)), T.CenterCrop(S)] + norm)
tw = m[(m.split == "train") & (m.domain == "wild")].reset_index(drop=True)
P = []
with torch.no_grad(), torch.autocast("cuda"):
    for i in range(0, len(tw), 64):
        x = torch.stack([tf(Image.open(ROOT / p).convert("RGB")) for p in tw.path[i:i + 64]]).cuda()
        P.append(((torch.softmax(cnx(x).float(), 1) + torch.softmax(res(x).float(), 1)) / 2).cpu())
P = torch.cat(P).numpy()
y = tw.label.map({c: i for i, c in enumerate(DC)}).values
tw["tahmin"] = [DC[i] for i in P.argmax(1)]
tw["tahmin_olasilik"] = P.max(1); tw["etiket_olasilik"] = P[np.arange(len(y)), y]
tw["tur_farkli"] = [a.split("__")[0] != b.split("__")[0] for a, b in zip(tw.label, tw.tahmin)]
sup = tw[(tw.tahmin != tw.label) & (tw.tahmin_olasilik > 0.8) & (tw.etiket_olasilik < 0.05)].sort_values("etiket_olasilik")
sup[["path", "label", "tahmin", "tahmin_olasilik", "etiket_olasilik", "tur_farkli", "yesil_oran", "laplace"]].to_csv(
    OUT / "supheli_etiketler_train_wild.csv", index=False)
print(f"\nTrain wild: {len(tw)} | model etiketle uyuşmuyor: {(tw.tahmin != tw.label).sum()} | "
      f"çok emin uyuşmazlık (şüpheli): {len(sup)} (türü de farklı: {sup.tur_farkli.sum()})")
print(sup.groupby(["label", "tahmin"]).size().sort_values(ascending=False).head(12).to_string())

# ---------- örnek ızgaralar ----------
def izgara(paths, basliklar, dosya, n=24):
    paths, basliklar = list(paths)[:n], list(basliklar)[:n]
    if not paths:
        return
    s = 200; cols = 6; rows = (len(paths) + cols - 1) // cols
    g = np.full((rows * (s + 30), cols * s, 3), 255, np.uint8)
    for k, (p, b) in enumerate(zip(paths, basliklar)):
        im = cv2.resize(cv2.imread(str(ROOT / p)), (s, s))
        r, cc = divmod(k, cols)
        g[r * (s + 30) + 30:r * (s + 30) + 30 + s, cc * s:(cc + 1) * s] = im
        cv2.putText(g, b[:34], (cc * s + 3, r * (s + 30) + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 0), 1)
    cv2.imwrite(str(OUT / dosya), g)

izgara(sup.path, [f"{a.replace('__', ':')[:15]}>{b.replace('__', ':')[:15]}" for a, b in zip(sup.label, sup.tahmin)], "supheli_etiketler.jpg")
izgara(az_yesil.sort_values("yesil_oran").path, [f"{l[:22]} g{y:.2f}" for l, y in zip(az_yesil.sort_values("yesil_oran").label, az_yesil.sort_values("yesil_oran").yesil_oran)], "az_yesil.jpg")
izgara(bulanik.sort_values("laplace").path, [f"{l[:22]} L{v:.0f}" for l, v in zip(bulanik.sort_values("laplace").label, bulanik.sort_values("laplace").laplace)], "bulanik.jpg")
cx = capraz.head(12)
izgara([p for a, b in zip(cx.path_i, cx.path_j) for p in (a, b)],
       [f"{s}:{l[:20]}" for a, b, sa, sb, la, lb in zip(cx.path_i, cx.path_j, cx.split_i, cx.split_j, cx.label_i, cx.label_j) for s, l in ((sa, la), (sb, lb))],
       "yinelenen_capraz.jpg")
print("\nÇıktılar:", OUT)
