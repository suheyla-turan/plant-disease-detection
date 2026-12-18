"""Train setini alt örnekleme ile dengeler (val/test'e dokunmaz).

--mode species : her türden N görsel (1. model için). Türün içinde hastalıklar
                 eşit paylaştırılır; her hastalıkta önce wild, sonra lab görseller alınır.
--mode disease : her tür__hastalık sınıfından N görsel (2. model için), önce wild.
"""
import argparse
import pandas as pd


def take(g, n, seed):
    """Önce wild görsellerden, eksik kalırsa lab görsellerden n tane seç."""
    w = g[g.domain == "wild"].sample(frac=1, random_state=seed)
    l = g[g.domain == "lab"].sample(frac=1, random_state=seed)
    return pd.concat([w, l]).head(n)


def species_balanced(tr, n, seed):
    out = []
    for sp, g in tr.groupby("species"):
        groups = {d: gg for d, gg in g.groupby("disease")}
        quota = {d: 0 for d in groups}
        left = min(n, len(g))
        while left > 0:  # kotayı hastalıklara sırayla dağıt (yetmeyen sınıfın payı diğerlerine geçer)
            open_ = [d for d in groups if quota[d] < len(groups[d])]
            share = max(1, left // len(open_))
            for d in open_:
                add = min(share, len(groups[d]) - quota[d], left)
                quota[d] += add
                left -= add
                if left == 0:
                    break
        out += [take(groups[d], quota[d], seed) for d in groups]
    return pd.concat(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="manifest.csv")
    ap.add_argument("--mode", choices=["species", "disease"], required=True)
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    m = pd.read_csv(a.manifest)
    tr = m[m.split == "train"]
    if a.mode == "species":
        bal = species_balanced(tr, a.n, a.seed)
    else:
        bal = pd.concat([take(g, a.n, a.seed) for _, g in tr.groupby("label")])
    pd.concat([bal, m[m.split != "train"]]).sort_index().to_csv(a.out, index=False)
    key = "species" if a.mode == "species" else "label"
    c = bal[key].value_counts()
    print(f"{a.out}: train={len(bal)}  min={c.min()} max={c.max()}  wild payı=%{100*(bal.domain=='wild').mean():.0f}")


if __name__ == "__main__":
    main()
