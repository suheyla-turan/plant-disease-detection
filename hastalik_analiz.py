"""Hastalık modeli: val wild hata analizi + tür modeliyle hiyerarşik birleştirme (sadece val, test açılmaz)."""
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn
from PIL import Image
from torchvision import models, transforms as T
from sklearn.metrics import f1_score, classification_report, confusion_matrix
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

ROOT = Path("PlantDoc_birlesik")
DIS = Path("ciktilar/disease_manifest_hastalik_500_guclu_aug+res320")
SPE = Path("ciktilar/species_manifest_tur_1500_guclu_aug+res320")
OUT = DIS / "analiz"; OUT.mkdir(exist_ok=True)
norm = [T.ToTensor(), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])]


def yukle(p):
    ck = torch.load(p / "best.pt", map_location="cuda")
    if ck.get("arch") == "convnext_tiny":
        m = models.convnext_tiny(); m.classifier[2] = nn.Linear(m.classifier[2].in_features, len(ck["classes"]))
    else:
        m = models.resnet50(); m.fc = nn.Linear(m.fc.in_features, len(ck["classes"]))
    m.load_state_dict(ck["model"]); return m.cuda().eval(), ck["classes"], ck["img_size"]


def olasiliklar(model, S, paths):
    tf = T.Compose([T.Resize(int(S * 1.14)), T.CenterCrop(S)] + norm)
    out = []
    with torch.no_grad(), torch.autocast("cuda"):
        for i in range(0, len(paths), 64):
            x = torch.stack([tf(Image.open(ROOT / p).convert("RGB")) for p in paths[i:i + 64]]).cuda()
            out.append(torch.softmax(model(x).float(), 1).cpu())
    return torch.cat(out).numpy()


va = pd.read_csv(ROOT / "manifest_hastalik_500.csv").query("split == 'val'").reset_index(drop=True)
dm, DC, DS = yukle(DIS); sm, SC, SS = yukle(SPE)
Pd = olasiliklar(dm, DS, list(va.path)); Ps = olasiliklar(sm, SS, list(va.path))

y = va.label.map({c: i for i, c in enumerate(DC)}).values
w = (va.domain == "wild").values
tur_of = np.array([SC.index(c.split("__")[0]) for c in DC])   # her hastalık sınıfının türü
M = np.zeros((len(SC), len(DC))); M[tur_of, np.arange(len(DC))] = 1


def skor(pred, ad):
    return {"yontem": ad, "wild_f1": f1_score(y[w], pred[w], average="macro"),
            "wild_acc": (pred[w] == y[w]).mean(), "acc": (pred == y).mean(),
            "wild_tur_dogru": (tur_of[pred[w]] == tur_of[y[w]]).mean()}


p_tek = Pd.argmax(1)
sert = (Pd * M[Ps.argmax(1)]).argmax(1)                  # önce tür, sonra o türün hastalıkları arasında
yumusak = (Pd * Ps[:, tur_of]).argmax(1)                 # P(hastalık) x P(tür)
yumusak_kok = (Pd * np.sqrt(Ps[:, tur_of])).argmax(1)    # tür modeline daha az ağırlık
r = pd.DataFrame([skor(p_tek, "sadece hastalık modeli"), skor(sert, "hiyerarşik (sert)"),
                  skor(yumusak, "hiyerarşik (yumuşak)"), skor(yumusak_kok, "hiyerarşik (yumuşak, sqrt)")]).round(4)
print("VAL\n" + r.to_string(index=False)); r.to_csv(OUT / "hiyerarsik_val.csv", index=False)
print("Tür modelinin kendi wild tür doğruluğu:", round((Ps.argmax(1)[w] == tur_of[y[w]]).mean(), 4))

# ---- hata analizi (sadece hastalık modeli, val wild) ----
yt, pt = y[w], p_tek[w]
hata = yt != pt
ayni_tur = tur_of[yt] == tur_of[pt]
print(f"\nVal wild hata: {hata.sum()} / {len(yt)}")
print(f"  aynı türün başka hastalığı: {(hata & ayni_tur).sum()}  | tür de yanlış: {(hata & ~ayni_tur).sum()}")
ciftler = pd.Series([f"{DC[a]} -> {DC[b]}" for a, b in zip(yt[hata], pt[hata])]).value_counts()
print("\nEn sık karışan çiftler (gerçek -> tahmin):\n" + ciftler.head(15).to_string())
ciftler.to_csv(OUT / "karisan_ciftler.csv", header=["adet"])
rap = classification_report(yt, pt, labels=range(len(DC)), target_names=DC, digits=3, zero_division=0)
print(rap); (OUT / "val_wild_rapor.txt").write_text(rap, encoding="utf-8")

cm = confusion_matrix(yt, pt, labels=range(len(DC)), normalize="true")
cm = np.nan_to_num(cm)
fig, ax = plt.subplots(figsize=(14, 12)); ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
ax.set_xticks(range(len(DC)), DC, rotation=90, fontsize=7); ax.set_yticks(range(len(DC)), DC, fontsize=7)
for i in range(len(DC)):
    for j in range(len(DC)):
        if cm[i, j] >= 0.1:
            ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", fontsize=6, color="white" if cm[i, j] > 0.5 else "black")
ax.set_xlabel("Tahmin"); ax.set_ylabel("Gerçek"); ax.set_title("Val wild - hastalık modeli")
fig.tight_layout(); fig.savefig(OUT / "val_wild_confusion.png", dpi=120)
pd.DataFrame({"path": va.path[w].values, "gercek": [DC[i] for i in yt], "tahmin": [DC[i] for i in pt]}).to_csv(
    OUT / "val_wild_tahminler.csv", index=False)
