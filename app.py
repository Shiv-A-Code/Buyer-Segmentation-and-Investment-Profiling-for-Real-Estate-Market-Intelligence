"""Streamlit dashboard - Buyer Segmentation & Investment Profiling (Parcl Co.)
Run:  streamlit run app.py   (run `python src/pipeline.py` first to generate outputs/)"""
from pathlib import Path
import json
import pandas as pd, plotly.express as px, streamlit as st

ROOT = Path(__file__).parent; OUT = ROOT / "outputs"
st.set_page_config(page_title="Parcl Buyer Intelligence", page_icon="🏢", layout="wide")

@st.cache_data
def load():
    df = pd.read_csv(OUT / "clients_segmented.csv")
    return df, pd.read_csv(OUT / "tables/segment_profile.csv"), pd.read_csv(OUT / "tables/k_selection.csv"), json.load(open(OUT / "run_log.json"))
df, prof, ksel, log = load()
SEGS = sorted(df.segment.unique()); PAL = dict(zip(SEGS, px.colors.qualitative.Set2))

# ---------------- sidebar filters (SRS: country, region, acquisition purpose, client type)
st.sidebar.title("Filters")
countries = st.sidebar.multiselect("Country", sorted(df.country.unique()))
regions = st.sidebar.multiselect("Region", sorted(df[df.country.isin(countries)].region.unique() if countries else df.region.unique()))
purpose = st.sidebar.multiselect("Acquisition purpose", sorted(df.acquisition_purpose.unique()))
ctype = st.sidebar.multiselect("Client type", sorted(df.client_type.unique()))
f = df.copy()
for col, sel in [("country", countries), ("region", regions), ("acquisition_purpose", purpose), ("client_type", ctype)]:
    if sel: f = f[f[col].isin(sel)]
st.sidebar.metric("Clients in view", f"{len(f):,} / {len(df):,}")
if f.empty: st.title("Parcl Buyer Intelligence"); st.warning("No clients match the filters."); st.stop()

st.title("🏢 Buyer Segmentation & Investment Profiling")
st.caption("K-Means (k=%d) on age, satisfaction, units, spend, client type, purpose, loan, channel and geography." % log["k_final"])
t1, t2, t3, t4, t5 = st.tabs(["Segmentation Overview", "Investor Behavior", "Geographic Analysis", "Segment Insights", "Model Diagnostics"])

with t1:
    a, b, c, d = st.columns(4)
    a.metric("Clients", f"{len(f):,}"); b.metric("Segments", f.segment.nunique())
    c.metric("Investment buyers", f"{(f.acquisition_purpose=='Investment').mean():.0%}"); d.metric("Avg total spend", f"${f.total_spend.mean():,.0f}")
    l, r = st.columns(2)
    cnt = f.segment.value_counts().rename_axis("segment").reset_index(name="clients")
    l.plotly_chart(px.pie(cnt, names="segment", values="clients", hole=.45, color="segment", color_discrete_map=PAL, title="Cluster distribution"), width='stretch')
    r.plotly_chart(px.scatter(f, x="pc1", y="pc2", color="segment", color_discrete_map=PAL, opacity=.6, title="Segments in PCA space (2 components)", hover_data=["client_id", "country"]), width='stretch')

with t2:
    l, r = st.columns(2)
    g = f.groupby(["segment", "acquisition_purpose"]).size().reset_index(name="n")
    l.plotly_chart(px.bar(g, x="segment", y="n", color="acquisition_purpose", barmode="group", title="Acquisition purpose by segment"), width='stretch')
    g = f.groupby(["segment", "loan_applied"]).size().reset_index(name="n")
    r.plotly_chart(px.bar(g, x="segment", y="n", color="loan_applied", barmode="stack", title="Loan behavior by segment"), width='stretch')
    l, r = st.columns(2)
    l.plotly_chart(px.box(f, x="segment", y="total_spend", color="segment", color_discrete_map=PAL, title="Total spend per client (USD)"), width='stretch')
    g = f.groupby(["segment", "referral_channel"]).size().reset_index(name="n")
    r.plotly_chart(px.bar(g, x="segment", y="n", color="referral_channel", barmode="relative", title="Acquisition channel by segment"), width='stretch')
    st.plotly_chart(px.scatter(f, x="units_purchased", y="total_spend", color="segment", color_discrete_map=PAL, opacity=.6, title="Units purchased vs total spend"), width='stretch')

with t3:
    cg = f.groupby("country").agg(clients=("client_id", "size"), avg_spend=("total_spend", "mean"), investment_pct=("acquisition_purpose", lambda s: (s == "Investment").mean() * 100),
                                  top_segment=("segment", lambda s: s.mode()[0])).reset_index()
    cg["country"] = cg["country"].replace({"UK": "United Kingdom", "USA": "United States"})
    st.plotly_chart(px.scatter_geo(cg, locations="country", locationmode="country names", size="clients", color="top_segment", color_discrete_map=PAL, hover_data=["avg_spend", "investment_pct"],
                    projection="natural earth", title="Clients by country (bubble = size, colour = dominant segment)").update_layout(height=480), width='stretch')
    top = f.region.value_counts().head(15).index
    g = f[f.region.isin(top)].groupby(["region", "segment"]).size().reset_index(name="n")
    st.plotly_chart(px.bar(g, y="region", x="n", color="segment", color_discrete_map=PAL, orientation="h", title="Segment mix in the 15 largest regions").update_layout(height=520, yaxis={"categoryorder": "total ascending"}), width='stretch')
    mix = pd.crosstab(f.country, f.segment, normalize="index").mul(100).round(1)
    st.dataframe(mix.style.format("{:.1f}%"), width='stretch')

with t4:
    st.subheader("Descriptive statistics per segment (filtered view)")
    s = f.groupby("segment").agg(clients=("client_id", "size"), avg_age=("age", "mean"), avg_satisfaction=("satisfaction_score", "mean"), avg_units=("units_purchased", "mean"),
            avg_total_spend=("total_spend", "mean"), median_total_spend=("total_spend", "median"),
            investment_pct=("acquisition_purpose", lambda x: (x == "Investment").mean() * 100), loan_pct=("loan_applied", lambda x: (x == "Yes").mean() * 100),
            corporate_pct=("client_type", lambda x: (x == "Corporate").mean() * 100), international_pct=("is_international", lambda x: x.mean() * 100)).round(2)
    st.dataframe(s, width='stretch')
    pick = st.selectbox("Segment spotlight", SEGS)
    row = prof[prof.segment == pick].iloc[0]
    st.info(f"**{pick}**  ·  closest SRS persona: *{row.closest_srs_persona}*  ·  {int(row.clients)} clients ({row['share_%']}% of base) · avg age {row.avg_age} · satisfaction {row.avg_satisfaction} · avg spend ${row.avg_total_spend:,.0f}")
    st.download_button("Download filtered clients (CSV)", f.to_csv(index=False), "segmented_clients.csv", "text/csv")

with t5:
    c1, c2, c3 = st.columns(3)
    c1.metric("Silhouette (K-Means)", f"{log['silhouette_final']:.3f}"); c2.metric("Davies-Bouldin", f"{log['davies_bouldin_final']:.2f}"); c3.metric("Stability (ARI, 10 restarts)", f"{log['stability_ari_mean']:.2f}")
    l, r = st.columns(2)
    l.plotly_chart(px.line(ksel, x="k", y="inertia", markers=True, title=f"Elbow method (knee at k={log['k_elbow']})"), width='stretch')
    r.plotly_chart(px.line(ksel, x="k", y=["silhouette_kmeans", "silhouette_hier"], markers=True, title="Silhouette score by k"), width='stretch')
    st.image(str(OUT / "figures/04_dendrogram.png"), caption="Hierarchical clustering (Ward) dendrogram")
    st.caption("Silhouette scores below ~0.25 indicate weak cluster separation: segments are overlapping behavioural profiles rather than isolated groups.")
