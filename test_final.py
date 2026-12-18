"""Seçilen model (guclu_aug+res320) ile: TTA seçimi val'de, test seti tek sefer."""
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn
from PIL import Image
from torchvision import models, transforms as T
from sklearn.metrics import f1_score, classification_report, confusion_matrix
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

ROOT = Path("PlantDoc_birlesik")
OUT = Path("ciktilar/species_manifest_tur_1500_guclu_aug+res320")
ck = torch.load(OUT / "best.pt", map_location="cuda")
CLASSES = ck["classes"]; S = ck["img_size"]
print("img_size", S, "epoch", ck.get("epoch"))
model = models.resnet50(); model.fc = nn.Linear(model.fc.in_features, len(CLASSES))
model.load_state_dict(ck["model"]); model = model.cuda().eval()
norm = [T.ToTensor(), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])]
merkez = T.Compose([T.Resize(int(S * 1.14)), T.CenterCrop(S)] + norm)
tam = T.Compose([T.Resize((S, S))] + norm)
buyuk = T.Compose([T.Resize(int(S * 1.3)), T.CenterCrop(int(S * 1.3))] + norm)

m = pd.read_csv(ROOT / "manifest.csv")


def gorunumler(df):
    views = {k: [] for k in ["merkez", "merkez_hflip", "merkez_vflip", "tam", "tam_hflip", "buyuk"]}
    sm = lambda x: torch.softmax(model(x).float(), 1).cpu()
    with torch.no_grad(), torch.autocast("cuda"):
        for i in range(0, len(df), 32):
            imgs = [Image.open(ROOT / p).convert("RGB") for p in df.path[i:i + 32]]
            xm = torch.stack([merkez(im) for im in imgs]).cuda()
            xt = torch.stack([tam(im) for im in imgs]).cuda()
            xb = torch.stack([buyuk(im) for im in imgs]).cuda()
            views["merkez"].append(sm(xm)); views["merkez_hflip"].append(sm(xm.flip(3)))
            views["merkez_vflip"].append(sm(xm.flip(2)))
            views["tam"].append(sm(xt)); views["tam_hflip"].append(sm(xt.flip(3)))
            views["buyuk"].append(sm(xb))
    return {k: torch.cat(v).numpy() for k, v in views.items()}


secenekler = {
    "normal (merkez)": ["merkez"],
    "merkez+hflip": ["merkez", "merkez_hflip"],
    "5 gorunum": ["merkez", "merkez_hflip", "merkez_vflip", "tam", "tam_hflip"],
    "6 gorunum": ["merkez", "merkez_hflip", "merkez_vflip", "tam", "tam_hflip", "buyuk"],
}


def skorla(df, V):
    y = df.species.map({c: i for i, c in enumerate(CLASSES)}).values
    w = (df.domain == "wild").values
    out, preds = [], {}
    for ad, ks in secenekler.items():
        p = np.mean([V[k] for k in ks], 0).argmax(1); preds[ad] = p
        out.append({"TTA": ad, "wild_f1": f1_score(y[w], p[w], average="macro"),
                    "wild_acc": (p[w] == y[w]).mean(), "acc": (p == y).mean()})
    return pd.DataFrame(out).round(4), preds, y, w


# 1) TTA seçimi sadece val'de
va = m[m.split == "val"].reset_index(drop=True)
rv, _, _, _ = skorla(va, gorunumler(va))
print("VAL\n", rv.to_string(index=False))
en_iyi_tta = rv.iloc[1:].sort_values("wild_f1", ascending=False).iloc[0]["TTA"]
print("val'de seçilen TTA:", en_iyi_tta)

# 2) Test: tek sefer
te = m[m.split == "test"].reset_index(drop=True)
rt, preds, y, w = skorla(te, gorunumler(te))
print("TEST\n", rt.to_string(index=False))
rv.to_csv(OUT / "tta_val.csv", index=False); rt.to_csv(OUT / "test_sonuclari.csv", index=False)

for ad, dosya in [("normal (merkez)", "test_wild_rapor.txt"), (en_iyi_tta, "test_wild_rapor_tta.txt")]:
    p = preds[ad]
    rap = classification_report(y[w], p[w], labels=range(len(CLASSES)), target_names=CLASSES, digits=3, zero_division=0)
    (OUT / dosya).write_text(f"{ad}\n{rap}", encoding="utf-8")
    print(f"--- {ad} ---\n{rap}")

p = preds[en_iyi_tta]
cm = confusion_matrix(y[w], p[w], labels=range(len(CLASSES)), normalize="true")
fig, ax = plt.subplots(figsize=(10, 9))
ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
ax.set_xticks(range(len(CLASSES)), CLASSES, rotation=90); ax.set_yticks(range(len(CLASSES)), CLASSES)
for i in range(len(CLASSES)):
    for j in range(len(CLASSES)):
        if cm[i, j] >= 0.05:
            ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", fontsize=7, color="white" if cm[i, j] > 0.5 else "black")
ax.set_xlabel("Tahmin"); ax.set_ylabel("Gerçek"); ax.set_title(f"Test wild - guclu_aug+res320 ({en_iyi_tta})")
fig.tight_layout(); fig.savefig(OUT / "test_wild_confusion.png", dpi=130)
