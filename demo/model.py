"""Final sistem: (ConvNeXt + ResNet50 hastalık olasılıkları) / 2 x tür olasılığı, 5 görünümlü TTA.
hastalik_test.py ile aynı hesap; tek fark, görselleri teker teker almasıdır."""
from pathlib import Path
import numpy as np, torch, torch.nn as nn
from PIL import Image
from torchvision import models, transforms as T

C = Path(__file__).resolve().parent.parent / "ciktilar"
DEV = "cuda" if torch.cuda.is_available() else "cpu"
NORM = T.Compose([T.ToTensor(), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
GORUNUM = ["Orta bölge", "Orta, yatay çevrilmiş", "Orta, dikey çevrilmiş", "Fotoğrafın tamamı", "Tamamı, yatay çevrilmiş"]


def _yukle(ad):
    ck = torch.load(C / ad / "best.pt", map_location=DEV)
    if ck.get("arch") == "convnext_tiny":
        m = models.convnext_tiny(); m.classifier[2] = nn.Linear(m.classifier[2].in_features, len(ck["classes"]))
    else:
        m = models.resnet50(); m.fc = nn.Linear(m.fc.in_features, len(ck["classes"]))
    m.load_state_dict(ck["model"])
    return m.to(DEV).eval(), ck["classes"], ck["img_size"]


cnx, HASTALIK, S = _yukle("disease_manifest_hastalik_500_guclu_aug+res320+convnext")
res, _h, _s1 = _yukle("disease_manifest_hastalik_500_guclu_aug+res320")
tur, TUR, _s2 = _yukle("species_manifest_tur_1500_guclu_aug+res320")
assert _h == HASTALIK and S == _s1 == _s2
TUR_OF = np.array([TUR.index(c.split("__")[0]) for c in HASTALIK])
_merkez = T.Compose([T.Resize(int(S * 1.14)), T.CenterCrop(S)])
_tam = T.Resize((S, S))


def gorunumler(im):
    a, b = _merkez(im), _tam(im)
    h, v = Image.Transpose.FLIP_LEFT_RIGHT, Image.Transpose.FLIP_TOP_BOTTOM
    return [a, a.transpose(h), a.transpose(v), b, b.transpose(h)]


@torch.no_grad()
def tahmin(im):
    g = gorunumler(im)
    x = torch.stack([NORM(i) for i in g]).to(DEV)
    with torch.autocast(DEV, enabled=DEV == "cuda"):
        c, r, t = (torch.softmax(m(x).float(), 1).cpu().numpy() for m in (cnx, res, tur))
    birlestir = lambda c, r, t: (c + r) / 2 * t[..., TUR_OF]
    oran = lambda p: p / p.sum(-1, keepdims=True)
    return {"gorseller": g, "cnx": c.mean(0), "res": r.mean(0), "tur": t.mean(0),
            "son": oran(birlestir(c.mean(0), r.mean(0), t.mean(0))), "tekil": oran(birlestir(c, r, t))}
