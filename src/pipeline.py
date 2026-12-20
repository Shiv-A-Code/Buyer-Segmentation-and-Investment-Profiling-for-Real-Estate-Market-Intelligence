"""Buyer Segmentation & Investment Profiling - end-to-end ML pipeline (SRS Steps 1-6).
Run:  python src/pipeline.py
"""
import json, warnings
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score, davies_bouldin_score, adjusted_rand_score
from sklearn.decomposition import PCA
from scipy.cluster.hierarchy import linkage, dendrogram

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
DATA, OUT = ROOT / "data", ROOT / "outputs"
FIG, TAB = OUT / "figures", OUT / "tables"
REF_YEAR, SEED, FINAL_K = 2025, 42, 4   # data ends Dec-2025; SRS recommends 4 segments

# ---------------------------------------------------------------- Step 1: cleaning
def clean():
    c = pd.read_csv(DATA / "clients.csv"); p = pd.read_csv(DATA / "properties.csv")
    log = {"clients_raw": len(c), "properties_raw": len(p)}
    # normalise labels
    for col in ["client_type", "gender", "country", "region", "acquisition_purpose", "loan_applied", "referral_channel"]:
        c[col] = c[col].astype(str).str.strip().str.title() if col not in ("country", "gender") else c[col].astype(str).str.strip().str.upper() if col == "gender" else c[col].astype(str).str.strip()
    c["client_type"] = c["client_type"].replace({"Company": "Corporate"})  # SRS wording
    c["country"] = c["country"].replace({"Usa": "USA", "Uk": "UK"})
    c["country"] = c["country"].replace({"Us": "USA"})
    # missing values
    log["missing_client_cells"] = int(c.isna().sum().sum())
    for col in c.select_dtypes("object").columns.union(c.select_dtypes("string").columns):
        c[col] = c[col].replace({"Nan": np.nan, "": np.nan}); c[col] = c[col].fillna(c[col].mode()[0])
    c["satisfaction_score"] = c["satisfaction_score"].fillna(c["satisfaction_score"].median())
    # duplicates
    log["duplicate_rows"] = int(c.duplicated().sum()); log["duplicate_client_ids"] = int(c.client_id.duplicated().sum())
    c = c.drop_duplicates().drop_duplicates("client_id")
    # two mixed DOB formats (m/d/yyyy and mm-dd-yyyy): year is unambiguous, day/month are not -> use year
    c["birth_year"] = c.date_of_birth.astype(str).str.extract(r"(\d{4})$")[0].astype(float)
    c["age"] = REF_YEAR - c["birth_year"]
    c["age"] = c["age"].where(c["age"].between(18, 100)); c["age"] = c["age"].fillna(c["age"].median())
    # properties
    p["sale_price"] = p.sale_price.astype(str).str.replace(r"[\$,]", "", regex=True).astype(float)
    p["transaction_date"] = pd.to_datetime(p.transaction_date, format="%m-%d-%Y")
    p = p.drop_duplicates("listing_id")
    log["clients_clean"], log["properties_clean"] = len(c), len(p)
    return c.drop(columns=["date_of_birth", "birth_year"]), p, log

def client_property_features(c, p):
    """SRS segments talk about multiple units / large investments -> derive them from sold listings."""
    s = p[p.listing_status == "Sold"]
    g = s.groupby("client_ref").agg(units_purchased=("listing_id", "size"), total_spend=("sale_price", "sum"),
            avg_unit_price=("sale_price", "mean"), avg_floor_area=("floor_area_sqft", "mean"),
            office_share=("unit_category", lambda x: (x == "Office").mean()),
            first_purchase=("transaction_date", "min"))
    m = c.merge(g, left_on="client_id", right_index=True, how="left")
    for col in ["units_purchased", "total_spend", "avg_unit_price", "avg_floor_area", "office_share"]:
        m[col] = m[col].fillna(0)
    m["is_international"] = (m.country != "USA").astype(int)
    m["has_purchase"] = (m.units_purchased > 0).astype(int)
    return m

# ---------------------------------------------------------------- Steps 2-3: encoding + scaling
NUM = ["age", "satisfaction_score", "units_purchased", "total_spend"]          # scaled (SRS Step 3 + value metrics)
OHE = ["client_type", "acquisition_purpose", "loan_applied", "referral_channel", "region_group"]  # one-hot (SRS Step 2)
CORR = NUM + ["avg_unit_price", "office_share", "is_international"]

def encode_scale(m):
    enc = m.copy()
    # Label encoding (kept for reference / tree models / profiling) for the SRS-listed fields
    for col in ["client_type", "region", "acquisition_purpose", "referral_channel", "country"]:
        enc[col + "_le"] = LabelEncoder().fit_transform(enc[col])
    # One-hot encoding of low-cardinality fields (used for distance-based clustering)
    # country/region have 10 and 57 levels: one-hot of 57 regions would swamp the distance metric, so geography
    # enters the clustering as a 2-level one-hot (Domestic = USA / International) and the full label-encoded
    # country/region columns are kept for profiling and the dashboard maps.
    enc["region_group"] = np.where(enc.country == "USA", "Domestic", "International"); m = m.assign(region_group=enc.region_group)
    ohe = pd.get_dummies(m[OHE], dtype=float)
    scaler = StandardScaler()
    num = pd.DataFrame(scaler.fit_transform(m[NUM]), columns=[f"{c}_z" for c in NUM], index=m.index)
    X = pd.concat([num, ohe], axis=1)
    return enc, X, scaler

# ---------------------------------------------------------------- Steps 4-5: models + selection
def select_k(X, kmax=10):
    rows = []
    for k in range(2, kmax + 1):
        km = KMeans(k, n_init=20, random_state=SEED).fit(X)
        hc = AgglomerativeClustering(k, linkage="ward").fit(X)
        rows.append(dict(k=k, inertia=km.inertia_, silhouette_kmeans=silhouette_score(X, km.labels_),
                         davies_bouldin=davies_bouldin_score(X, km.labels_),
                         silhouette_hier=silhouette_score(X, hc.labels_),
                         ari_kmeans_vs_hier=adjusted_rand_score(km.labels_, hc.labels_)))
    return pd.DataFrame(rows)

def knee(ks, inertia):
    """Elbow = point of max distance from the chord joining first and last inertia values."""
    x = np.array(ks, float); y = np.array(inertia, float)
    x, y = (x - x.min()) / np.ptp(x), (y - y.min()) / np.ptp(y)
    return int(ks[int(np.argmax(np.abs(x + y - 1) / np.sqrt(2)))])

# ---------------------------------------------------------------- Step 6: interpretation
def profile(m):
    g = m.groupby("cluster")
    t = pd.DataFrame({
        "clients": g.size(), "share_%": (g.size() / len(m) * 100).round(1),
        "avg_age": g.age.mean().round(1), "avg_satisfaction": g.satisfaction_score.mean().round(2),
        "investment_%": (g.acquisition_purpose.apply(lambda s: (s == "Investment").mean()) * 100).round(1),
        "loan_%": (g.loan_applied.apply(lambda s: (s == "Yes").mean()) * 100).round(1),
        "corporate_%": (g.client_type.apply(lambda s: (s == "Corporate").mean()) * 100).round(1),
        "international_%": (g.is_international.mean() * 100).round(1),
        "avg_units": g.units_purchased.mean().round(2), "avg_total_spend": g.total_spend.mean().round(0),
        "avg_unit_price": g.avg_unit_price.mean().round(0), "office_share_%": (g.office_share.mean() * 100).round(1),
        "top_channel": g.referral_channel.agg(lambda s: s.mode()[0]), "top_country": g.country.agg(lambda s: s.mode()[0])})
    return t

def name_segments(t):
    """Descriptive, data-driven names (no forced fit) + the closest SRS persona with an honest evidence flag."""
    names, persona = {}, {}
    lux = t["avg_units"].idxmax()
    names[lux] = "Luxury Multi-Unit Investors"; persona[lux] = "C4 Luxury Investors"
    rest = t.drop(index=lux); med_age = rest.avg_age.median(); med_sat = rest.avg_satisfaction.median()
    for i, r in rest.iterrows():
        age = "Younger" if r.avg_age <= med_age else "Mature"; sat = "Satisfied" if r.avg_satisfaction >= med_sat else "Dissatisfied"
        names[i] = f"{age} {sat} Buyers"
    young = rest[rest.avg_age <= med_age]
    if len(young):
        fb = young["loan_%"].idxmax(); persona[fb] = "C2 First-Time Buyers"
    for i in t.index: persona.setdefault(i, "No close SRS persona")
    return names, persona

def significance(m):
    from scipy.stats import chi2_contingency, f_oneway
    rows = []
    for col, lab in [("acquisition_purpose", "Investment purpose"), ("loan_applied", "Loan applied"), ("client_type", "Client type"),
                     ("is_international", "International"), ("referral_channel", "Referral channel")]:
        chi, pv, *_ = chi2_contingency(pd.crosstab(m.cluster, m[col])); rows.append((lab, "chi-square", chi, pv))
    for col in ["age", "satisfaction_score", "units_purchased", "total_spend"]:
        f, pv = f_oneway(*[g[col] for _, g in m.groupby("cluster")]); rows.append((col, "ANOVA F", f, pv))
    return pd.DataFrame(rows, columns=["variable", "test", "statistic", "p_value"])

def main():
    c, p, log = clean()
    m = client_property_features(c, p)
    enc, X, scaler = encode_scale(m)

    sel = select_k(X); sel.to_csv(TAB / "k_selection.csv", index=False)
    k_elbow, k_sil = knee(sel.k, sel.inertia), int(sel.loc[sel.silhouette_kmeans.idxmax(), "k"])
    log.update(k_elbow=k_elbow, k_silhouette_best=k_sil, k_final=FINAL_K)

    km = KMeans(FINAL_K, n_init=50, random_state=SEED).fit(X)
    hc = AgglomerativeClustering(FINAL_K, linkage="ward").fit(X)
    m["cluster"] = km.labels_; m["hier_cluster"] = hc.labels_
    log.update(silhouette_final=float(silhouette_score(X, km.labels_)), davies_bouldin_final=float(davies_bouldin_score(X, km.labels_)),
               silhouette_hier_final=float(silhouette_score(X, hc.labels_)), ari_kmeans_vs_hier=float(adjusted_rand_score(km.labels_, hc.labels_)))
    # stability: ARI across random restarts
    aris = [adjusted_rand_score(km.labels_, KMeans(FINAL_K, n_init=5, random_state=s).fit(X).labels_) for s in range(1, 11)]
    log["stability_ari_mean"] = float(np.mean(aris))

    t = profile(m); names, persona = name_segments(t)
    t.insert(0, "segment", t.index.map(names)); t.insert(1, "closest_srs_persona", t.index.map(persona)); m["segment"] = m.cluster.map(names)
    sig = significance(m); sig.to_csv(TAB / "cluster_significance.csv", index=False); log["persona"] = {int(k): v for k, v in persona.items()}
    t.to_csv(TAB / "segment_profile.csv"); log["names"] = {int(k): v for k, v in names.items()}

    # cross-tab of K-Means vs hierarchical (validation)
    pd.crosstab(m.cluster, m.hier_cluster).to_csv(TAB / "kmeans_vs_hierarchical.csv")
    # feature drivers: standardised centroid deviations
    cent = pd.DataFrame(km.cluster_centers_, columns=X.columns); cent.index = [names[i] for i in cent.index]
    cent.to_csv(TAB / "centroids_scaled.csv")

    # ------------------------------------------------ outputs for the dashboard
    pca = PCA(2, random_state=SEED).fit(X); xy = pca.transform(X); m["pc1"], m["pc2"] = xy[:, 0], xy[:, 1]
    log["pca_var_explained"] = [float(v) for v in pca.explained_variance_ratio_]
    m.drop(columns=["first_name", "last_name"]).to_csv(OUT / "clients_segmented.csv", index=False)
    enc.drop(columns=["first_name", "last_name"]).to_csv(OUT / "clients_encoded.csv", index=False)
    json.dump(log, open(OUT / "run_log.json", "w"), indent=2, default=str)

    # ------------------------------------------------ figures
    plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False})
    # EDA
    fig, ax = plt.subplots(2, 3, figsize=(15, 8))
    m.age.plot.hist(bins=25, ax=ax[0, 0], color="#2b6cb0"); ax[0, 0].set_title("Age distribution")
    m.satisfaction_score.value_counts().sort_index().plot.bar(ax=ax[0, 1], color="#2b6cb0"); ax[0, 1].set_title("Satisfaction score")
    m.country.value_counts().plot.bar(ax=ax[0, 2], color="#2b6cb0"); ax[0, 2].set_title("Clients by country")
    m.acquisition_purpose.value_counts().plot.pie(ax=ax[1, 0], autopct="%1.0f%%"); ax[1, 0].set_ylabel(""); ax[1, 0].set_title("Acquisition purpose")
    m.referral_channel.value_counts().plot.bar(ax=ax[1, 1], color="#2b6cb0"); ax[1, 1].set_title("Referral channel")
    m.total_spend.plot.hist(bins=30, ax=ax[1, 2], color="#2b6cb0"); ax[1, 2].set_title("Total spend per client (USD)")
    plt.tight_layout(); plt.savefig(FIG / "01_eda_overview.png"); plt.close()
    # correlation
    plt.figure(figsize=(7, 5.5)); cm = m[CORR].corr(); plt.imshow(cm, cmap="RdBu_r", vmin=-1, vmax=1)
    plt.xticks(range(len(cm)), cm.columns, rotation=45, ha="right"); plt.yticks(range(len(cm)), cm.columns); plt.colorbar()
    for i in range(len(cm)):
        for j in range(len(cm)): plt.text(j, i, f"{cm.iloc[i, j]:.2f}", ha="center", va="center", fontsize=7)
    plt.title("Correlation of numeric features"); plt.tight_layout(); plt.savefig(FIG / "02_correlation.png"); plt.close()
    # elbow + silhouette
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    ax[0].plot(sel.k, sel.inertia, "o-"); ax[0].axvline(k_elbow, ls="--", c="r"); ax[0].set_title(f"Elbow (inertia) - knee at k={k_elbow}"); ax[0].set_xlabel("k")
    ax[1].plot(sel.k, sel.silhouette_kmeans, "o-", label="K-Means"); ax[1].plot(sel.k, sel.silhouette_hier, "s--", label="Hierarchical (Ward)")
    ax[1].axvline(FINAL_K, ls=":", c="g", label=f"chosen k={FINAL_K}"); ax[1].legend(); ax[1].set_title("Silhouette score"); ax[1].set_xlabel("k")
    ax[2].plot(sel.k, sel.davies_bouldin, "o-", c="#c05621"); ax[2].set_title("Davies-Bouldin (lower = better)"); ax[2].set_xlabel("k")
    plt.tight_layout(); plt.savefig(FIG / "03_k_selection.png"); plt.close()
    # dendrogram
    Z = linkage(X, "ward"); plt.figure(figsize=(10, 5)); dendrogram(Z, truncate_mode="lastp", p=24, no_labels=True, color_threshold=Z[-(FINAL_K - 1), 2])
    plt.title("Hierarchical clustering (Ward) - truncated dendrogram"); plt.ylabel("Distance"); plt.tight_layout(); plt.savefig(FIG / "04_dendrogram.png"); plt.close()
    # PCA scatter
    plt.figure(figsize=(7.5, 6))
    for s, grp in m.groupby("segment"): plt.scatter(grp.pc1, grp.pc2, s=9, alpha=.6, label=s)
    plt.legend(); plt.xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.0%})"); plt.ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.0%})")
    plt.title("Segments in PCA space"); plt.tight_layout(); plt.savefig(FIG / "05_pca_segments.png"); plt.close()
    # centroid heatmap
    plt.figure(figsize=(11, 4)); h = cent.loc[:, (cent.abs() > 0.15).any()]; plt.imshow(h, cmap="RdBu_r", aspect="auto", vmin=-1.2, vmax=1.2)
    plt.xticks(range(h.shape[1]), h.columns, rotation=60, ha="right", fontsize=7); plt.yticks(range(len(h)), h.index); plt.colorbar(label="centroid value")
    plt.title("Cluster centroids (scaled/encoded features)"); plt.tight_layout(); plt.savefig(FIG / "06_centroid_heatmap.png"); plt.close()
    # segment size & behaviour
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    t.set_index("segment")["clients"].plot.bar(ax=ax[0], color="#2b6cb0"); ax[0].set_title("Segment size")
    t.set_index("segment")[["investment_%", "loan_%", "corporate_%", "international_%"]].plot.bar(ax=ax[1]); ax[1].set_title("Behaviour mix (%)")
    t.set_index("segment")["avg_total_spend"].plot.bar(ax=ax[2], color="#38a169"); ax[2].set_title("Avg total spend (USD)")
    for a in ax: a.tick_params(axis="x", rotation=25)
    plt.tight_layout(); plt.savefig(FIG / "07_segment_behaviour.png"); plt.close()
    print(json.dumps(log, indent=2, default=str)); print(sel.round(3).to_string()); print(t.T.to_string())

if __name__ == "__main__":
    main()
