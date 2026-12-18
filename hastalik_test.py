"""Hastalık sistemi (ConvNeXt + ResNet hastalık ortalaması x tür modeli) - TTA seçimi val'de, test tek sefer."""
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn
from PIL import Image
from torchvision import models, transforms as T
from sklearn.metrics import f1_score, classification_report, confusion_matrix
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

ROOT = Path("PlantDoc_birlesik")
C = Path("ciktilar")
CNX = C / "disease_manifest_hastalik_500_guclu_aug+res320+convnext"
RES = C / "disease_manifest_hastalik_500_guclu_aug+res320"
SPE = C / "species_manifest_tur_1500_guclu_aug+res320"
OUT = C / "hastalik_final_test"; OUT.mkdir(exist_ok=True)
norm = [T.ToTensor(), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])]


def yukle(p):
    ck = torch.load(p / "best.pt", map_location="cuda")
    if ck.get("arch") == "convnext_tiny":
        m = models.convnext_tiny(); m.classifier[2] = nn.Linear(m.classifier[2].in_features, len(ck["classes"]))
    else:
        m = models.resnet50(); m.fc = nn.Linear(m.fc.in_features, len(ck["classes"]))
    m.load_state_dict(ck["model"]); return m.cuda().eval(), ck["classes"], ck["img_size"]


def gorunumler(model, S, paths):
    """6 TTA görünümünün olasılıkları: merkez, merkez yatay/dikey çevirme, tüm görsel (+yatay), büyük merkez."""
    merkez = T.Compose([T.Resize(int(S * 1.14)), T.CenterCrop(S)] + norm)
    tam = T.Compose([T.Resize((S, S))] + norm)
    buyuk = T.Compose([T.Resize(int(S * 1.3)), T.CenterCrop(int(S * 1.3))] + norm)
    V = {k: [] for k in ["merkez", "merkez_h", "merkez_v", "tam", "tam_h", "buyuk"]}
    sm = lambda x: torch.softmax(model(x).float(), 1).cpu()
    with torch.no_grad(), torch.autocast("cuda"):
        for i in range(0, len(paths), 32):
            imgs = [Image.open(ROOT / p).convert("RGB") for p in paths[i:i + 32]]
            xm = torch.stack([merkez(im) for im in imgs]).cuda()
            xt = torch.stack([tam(im) for im in imgs]).cuda()
            xb = torch.stack([buyuk(im) for im in imgs]).cuda()
            V["merkez"].append(sm(xm)); V["merkez_h"].append(sm(xm.flip(3))); V["merkez_v"].append(sm(xm.flip(2)))
            V["tam"].append(sm(xt)); V["tam_h"].append(sm(xt.flip(3))); V["buyuk"].append(sm(xb))
    return {k: torch.cat(v).numpy() for k, v in V.items()}


TTA = {"normal": ["merkez"], "5 gorunum": ["merkez", "merkez_h", "merkez_v", "tam", "tam_h"],
       "6 gorunum": ["merkez", "merkez_h", "merkez_v", "tam", "tam_h", "buyuk"]}
cm_, DC, cs = yukle(CNX); rm, DC2, rs = yukle(RES); sm_, SC, ss = yukle(SPE)
assert DC == DC2
tur_of = np.array([SC.index(c.split("__")[0]) for c in DC])
m = pd.read_csv(ROOT / "manifest_hastalik_500.csv")


def degerlendir(df):
    paths = list(df.path)
    Vc, Vr, Vs = gorunumler(cm_, cs, paths), gorunumler(rm, rs, paths), gorunumler(sm_, ss, paths)
    y = df.label.map({c: i for i, c in enumerate(DC)}).values
    w = (df.domain == "wild").values
    L = np.unique(y[w])   # wild'da hiç örneği olmayan sınıf (spider_mites) wild F1'e sahte 0 olarak girmesin
    rows, preds = [], {}
    for t, ks in TTA.items():
        o = lambda V: np.mean([V[k] for k in ks], 0)
        Pc, Pr, Ps = o(Vc), o(Vr), o(Vs)
        sistemler = {"ResNet (tek)": Pr, "ConvNeXt (tek)": Pc,
                     "ConvNeXt+ResNet+tür": (Pc + Pr) / 2 * Ps[:, tur_of]}
        for ad, P in sistemler.items():
            p = P.argmax(1); preds[(ad, t)] = p
            rows.append({"sistem": ad, "TTA": t, "wild_f1": f1_score(y[w], p[w], labels=L, average="macro"),
                         "wild_acc": (p[w] == y[w]).mean(), "acc": (p == y).mean()})
    return pd.DataFrame(rows).round(4), preds, y, w, L


va = m[m.split == "val"].reset_index(drop=True)
rv, _, _, _, _ = degerlendir(va)
print("VAL\n" + rv.to_string(index=False)); rv.to_csv(OUT / "val_sonuclari.csv", index=False)
sec = rv[rv.sistem == "ConvNeXt+ResNet+tür"].sort_values("wild_f1", ascending=False).iloc[0]["TTA"]
print("val'de seçilen TTA:", sec)

te = m[m.split == "test"].reset_index(drop=True)
rt, preds, y, w, L = degerlendir(te)
print("TEST\n" + rt.to_string(index=False)); rt.to_csv(OUT / "test_sonuclari.csv", index=False)

p = preds[("ConvNeXt+ResNet+tür", sec)]
rap = classification_report(y[w], p[w], labels=L, target_names=[DC[i] for i in L], digits=3, zero_division=0)
(OUT / "test_wild_rapor.txt").write_text(f"ConvNeXt+ResNet+tür, TTA={sec}\n{rap}", encoding="utf-8")
print(rap)
pr = preds[("ResNet (tek)", "normal")]
rap0 = classification_report(y[w], pr[w], labels=L, target_names=[DC[i] for i in L], digits=3, zero_division=0)
(OUT / "test_wild_rapor_resnet_tek.txt").write_text(rap0, encoding="utf-8")
hata = p[w] != y[w]; ayni = tur_of[p[w]] == tur_of[y[w]]
print(f"Test wild hata: {hata.sum()}/{w.sum()} | aynı tür başka hastalık: {(hata & ayni).sum()} | tür yanlış: {(hata & ~ayni).sum()}")

cm = np.nan_to_num(confusion_matrix(y[w], p[w], labels=L, normalize="true"))
names = [DC[i] for i in L]
fig, ax = plt.subplots(figsize=(14, 12)); ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
ax.set_xticks(range(len(L)), names, rotation=90, fontsize=7); ax.set_yticks(range(len(L)), names, fontsize=7)
for i in range(len(L)):
    for j in range(len(L)):
        if cm[i, j] >= 0.1:
            ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", fontsize=6, color="white" if cm[i, j] > 0.5 else "black")
ax.set_xlabel("Tahmin"); ax.set_ylabel("Gerçek"); ax.set_title(f"Test wild - ConvNeXt+ResNet+tür ({sec})")
fig.tight_layout(); fig.savefig(OUT / "test_wild_confusion.png", dpi=120)
