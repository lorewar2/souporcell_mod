import numpy as np
import pandas as pd
import plotly.express as px
import umap
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score

INPUT = "clusters.tsv"
K = None           
MIN_RANGE = 1e-6   
N_NEIGHBORS = 30
MIN_DIST = 0.0      
SEED = 42

df = pd.read_csv(INPUT, sep="\t", header=None)   # use sep=r"\s+" if not tab-separated
barcodes = df[0].astype(str)
original = df[1].astype(str)
X = df.iloc[:, 2:].dropna(axis=1, how="all").to_numpy(dtype=float)

value_range = X.max(axis=1) - X.min(axis=1)
keep = np.isfinite(X).all(axis=1) & (value_range > MIN_RANGE)
print(f"Keeping {keep.sum()} of {len(keep)} cells ({(~keep).sum()} uninformative)")

X = X[keep]
barcodes = barcodes[keep].to_numpy()
original = original[keep].to_numpy()

Xn = (X - X.mean(axis=1, keepdims=True)) / X.std(axis=1, keepdims=True)


emb = umap.UMAP(
    n_components=3,
    n_neighbors=N_NEIGHBORS,
    min_dist=MIN_DIST,
    metric="euclidean",
    random_state=SEED,
).fit_transform(Xn)

k = K or X.shape[1]
labels = KMeans(n_clusters=k, n_init=20, random_state=SEED).fit_predict(emb)

print("\nk   silhouette")
for test_k in range(2, X.shape[1] + 5):
    test = KMeans(n_clusters=test_k, n_init=10, random_state=SEED).fit_predict(emb)
    s = silhouette_score(emb, test, sample_size=min(5000, len(emb)), random_state=SEED)
    print(f"{test_k:<3} {s:.3f}")

print(f"\nAgreement with column 2 (ARI): {adjusted_rand_score(original, labels):.3f}")
print(pd.crosstab(original, labels, rownames=["column 2"], colnames=["kmeans"]))

out = pd.DataFrame({
    "barcode": barcodes,
    "original": original,
    "kmeans": labels.astype(str),
    "UMAP1": emb[:, 0],
    "UMAP2": emb[:, 1],
    "UMAP3": emb[:, 2],
})
out.to_csv("umap3d_kmeans.tsv", sep="\t", index=False)

for col in ["kmeans", "original"]:
    order = sorted(out[col].unique(), key=lambda v: (len(v), v))
    fig = px.scatter_3d(
        out, x="UMAP1", y="UMAP2", z="UMAP3",
        color=col,
        category_orders={col: order},
        color_discrete_sequence=px.colors.qualitative.Alphabet,
        hover_data=["barcode", "original", "kmeans"],
        title=f"3D UMAP coloured by {col}",
    )
    fig.update_traces(marker=dict(size=3, opacity=0.8))
    fig.update_layout(legend=dict(itemsizing="constant"))
    fig.write_html(f"umap3d_{col}.html")
    fig.show()