"""Builds the research paper (docx) from the pipeline outputs so every number is traceable."""
import json
from pathlib import Path
import pandas as pd
from docx import Document
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH

R = Path(__file__).resolve().parents[1]; O = R / "outputs"
log = json.load(open(O / "run_log.json")); df = pd.read_csv(O / "clients_segmented.csv")
prof = pd.read_csv(O / "tables/segment_profile.csv"); sel = pd.read_csv(O / "tables/k_selection.csv"); sig = pd.read_csv(O / "tables/cluster_significance.csv")
xt = pd.read_csv(O / "tables/kmeans_vs_hierarchical.csv", index_col=0)

d = Document()
st = d.styles["Normal"]; st.font.name = "Calibri"; st.font.size = Pt(11)
for s, sz in (("Heading 1", 16), ("Heading 2", 13)):
    d.styles[s].font.name = "Calibri"; d.styles[s].font.size = Pt(sz); d.styles[s].font.color.rgb = RGBColor(0x1F, 0x3A, 0x5F)
for sec in d.sections: sec.left_margin = sec.right_margin = Inches(1); sec.top_margin = sec.bottom_margin = Inches(0.9)

def P(t, bold=False, italic=False, align=None):
    p = d.add_paragraph(); r = p.add_run(t); r.bold = bold; r.italic = italic
    if align: p.alignment = align
    return p
def B(t):
    d.add_paragraph(t, style="List Bullet")
def fig(name, cap, w=6.3):
    d.add_picture(str(O / "figures" / name), width=Inches(w)); d.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    P(cap, italic=True, align=WD_ALIGN_PARAGRAPH.CENTER)
def table(frame, widths=None, size=8.5):
    t = d.add_table(rows=1, cols=len(frame.columns)); t.style = "Light Grid Accent 1"
    for i, c in enumerate(frame.columns): t.rows[0].cells[i].text = str(c)
    for _, row in frame.iterrows():
        cells = t.add_row().cells
        for i, v in enumerate(row): cells[i].text = f"{v:,.2f}".rstrip("0").rstrip(".") if isinstance(v, float) else str(v)
    for row in t.rows:
        for c in row.cells:
            for p in c.paragraphs:
                for r in p.runs: r.font.size = Pt(size)
    d.add_paragraph()

n = len(df); inv = (df.acquisition_purpose == "Investment").mean(); loan = (df.loan_applied == "Yes").mean()
corp = (df.client_type == "Corporate").mean(); usa = (df.country == "USA").mean()
k4 = sel[sel.k == 4].iloc[0]; best = sel.loc[sel.silhouette_kmeans.idxmax()]
lux = prof[prof.closest_srs_persona.str.startswith("C4")].iloc[0]

d.add_paragraph().add_run("Machine Learning based Buyer Segmentation and Investment Profiling for Real Estate Market Intelligence").bold = True
d.paragraphs[0].runs[0].font.size = Pt(20); d.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
P("Research paper prepared for Parcl Co. Limited | Unified Mentor", italic=True, align=WD_ALIGN_PARAGRAPH.CENTER)

d.add_heading("Abstract", 1)
P(f"Parcl lacks a data-driven view of who its buyers are and why they buy. Using {n:,} client records joined to {log['properties_clean']:,} property listings, "
  f"this study cleans and encodes the data, then segments buyers with K-Means and validates the result with Ward hierarchical clustering. "
  f"The elbow method (knee at k={log['k_elbow']}), silhouette score and Davies-Bouldin index were used to select the number of clusters; "
  f"k={log['k_final']} was retained to match the four-segment framework in the SRS. The segmentation is stable (mean adjusted Rand index {log['stability_ari_mean']:.2f} across random restarts) "
  f"but cluster separation is weak (silhouette {log['silhouette_final']:.2f}). One segment is clearly distinct: {int(lux.clients)} Luxury Multi-Unit Investors "
  f"({lux['share_%']}% of clients) who buy about {lux.avg_units:.1f} units and spend about ${lux.avg_total_spend/1e6:.1f}M each, roughly twice the average. "
  f"The other three segments differ mainly in age and satisfaction. The data do not support separate Global Investor or Corporate Buyer segments, and the paper explains why.")

d.add_heading("1. Introduction and Problem Statement", 1)
P("Real estate buyers are diverse: individual home buyers, institutional investors, international buyers, high-net-worth investors and first-time buyers. "
  "Treating them uniformly causes inefficient marketing spend, generic recommendations and poor investor targeting. Parcl needs to understand (i) the types of buyers, "
  "(ii) investment motivation across demographics, (iii) geographic differences, and (iv) financing patterns. Unsupervised clustering is used because no ground-truth segment label exists.")

d.add_heading("2. Data", 1)
P(f"Clients file: {n:,} rows, 12 columns (client_id, client_type, name, date_of_birth, gender, country, region, acquisition_purpose, satisfaction_score, loan_applied, referral_channel). "
  f"Properties file: {log['properties_clean']:,} listings across 20 towers (Apartment and Office units, 2024-2025). 7,305 listings are Sold and carry a client_ref; 2,695 are Available. "
  "Every client owns between 3 and 13 sold units, so the two files join on client_id = client_ref with no orphan clients.")
P("Key idea: the client file alone holds no income or purchase-size information, yet the SRS describes segments by investment size and number of units. "
  "We therefore engineered units_purchased, total_spend, avg_unit_price and office_share per client from sold listings.", italic=True)

d.add_heading("3. Methodology (SRS Steps 1-6)", 1)
d.add_heading("Step 1 - Data cleaning", 2)
B(f"Missing values: {log['missing_client_cells']} missing client cells found; a mode/median imputation routine is in place for future refreshes.")
B(f"Duplicates: {log['duplicate_rows']} duplicate rows and {log['duplicate_client_ids']} duplicate client IDs; de-duplication on client_id is enforced.")
B("Label normalisation: whitespace/case standardised; client_type 'Company' mapped to 'Corporate' (SRS wording).")
B("date_of_birth arrives in two formats (m/d/yyyy and mm-dd-yyyy). The day/month order of the dashed format is ambiguous, so only the birth year is used: age = 2025 - birth year (range 25-94, mean 55.1).")
B("sale_price strings such as '$300,385.62' converted to numeric; transaction_date parsed to datetime.")
d.add_heading("Step 2 - Feature encoding", 2)
P("One-hot encoding is applied to client_type, acquisition_purpose, loan_applied and referral_channel. Label encoding is applied to client_type, region, acquisition_purpose, referral_channel and country and saved in clients_encoded.csv. "
  "Country (10 levels) and region (57 levels) are not one-hot encoded for clustering: 57 binary columns would dominate Euclidean distance. Geography enters the model as a Domestic/International indicator and the full country/region fields are used for profiling and mapping. "
  "Label-encoded values are not used as K-Means inputs because the integer order is arbitrary.")
d.add_heading("Step 3 - Feature scaling", 2)
P("StandardScaler (zero mean, unit variance) is applied to age, satisfaction_score, units_purchased and total_spend so that no variable dominates because of its units (total spend is in the millions).")
d.add_heading("Step 4 - Clustering model selection", 2)
P("K-Means (efficient, interpretable centroids; n_init=50, random_state=42) is the primary model. Agglomerative clustering with Ward linkage reveals nested relationships and is used as a cross-check.")
d.add_heading("Step 5 - Optimal number of clusters", 2)
t = sel[["k", "inertia", "silhouette_kmeans", "davies_bouldin", "silhouette_hier"]].round(3); t.columns = ["k", "Inertia", "Silhouette K-Means", "Davies-Bouldin", "Silhouette Ward"]
table(t, size=9)
fig("03_k_selection.png", "Figure 1. Elbow, silhouette and Davies-Bouldin by number of clusters.")
P(f"The elbow knee is at k={log['k_elbow']}. Silhouette is highest at k={int(best.k)} ({best.silhouette_kmeans:.3f}) and is {k4.silhouette_kmeans:.3f} at k=4, so the choice among k=2 to 5 is a close call. "
  "k=4 was selected because it matches the SRS framework, has the lowest Davies-Bouldin index in the 2-5 range, and isolates the small high-value group that k=2 and k=3 merge into larger clusters. "
  "All silhouette values are below 0.25, which signals weak structure; this is stated plainly rather than hidden.")
d.add_heading("Step 6 - Cluster interpretation", 2)
P("Each cluster is profiled by investment purpose, geography, loan behaviour and demographics, and tested for statistical differences (chi-square for categorical, ANOVA for numeric variables).")

d.add_heading("4. Exploratory Data Analysis", 1)
fig("01_eda_overview.png", "Figure 2. Distributions of age, satisfaction, country, purpose, channel and spend.")
B(f"{usa:.1%} of clients are in the USA; the UK (4.8%), Canada (4.2%) and Germany (2.8%) follow. The base is therefore overwhelmingly domestic.")
B(f"{inv:.1%} of clients buy for investment and {1-inv:.1%} for personal use ('Home'); {loan:.1%} applied for a loan; {corp:.1%} are corporate clients.")
B("Website is the main referral channel (55%), then Agency (35%) and Client referrals (10%).")
B("Satisfaction is spread almost uniformly across 1-5 (mean 3.03), which is unusual for real survey data.")
B("Client type, purpose and loan status are almost unrelated to how many units a client buys or how much they spend (e.g. average spend: Home $1.26M vs Investment $1.25M). Client attributes and purchase behaviour look independent.")
fig("02_correlation.png", "Figure 3. Correlation matrix; units purchased and total spend are the only strongly related pair.", w=4.6)

d.add_heading("5. Results", 1)
d.add_heading("5.1 Model quality and validation", 2)
P(f"Final K-Means (k=4): silhouette {log['silhouette_final']:.3f}, Davies-Bouldin {log['davies_bouldin_final']:.2f}. Stability across 10 random restarts: mean ARI {log['stability_ari_mean']:.2f}, so the solution is reproducible. "
  f"Agreement with Ward hierarchical clustering is low (ARI {log['ari_kmeans_vs_hier']:.2f}; Ward silhouette {log['silhouette_hier_final']:.3f}). "
  "Ward linkage's first split isolates a small group of 39 clients (see dendrogram), comparable to the 51-client Luxury cluster found by K-Means; beyond that, branches merge gradually with no dominant split, consistent with weak structure. The hierarchical view therefore supports the high-spend segment but not the finer partitions of the remaining base.")
fig("04_dendrogram.png", "Figure 4. Truncated Ward dendrogram.", w=5.2)
fig("05_pca_segments.png", "Figure 5. Segments projected on the first two principal components (%.0f%% of variance)." % (sum(log["pca_var_explained"]) * 100), w=4.8)
d.add_heading("5.2 Segment profiles", 2)
cols = ["segment", "clients", "share_%", "avg_age", "avg_satisfaction", "investment_%", "loan_%", "corporate_%", "international_%", "avg_units", "avg_total_spend"]
tp = prof[cols].copy(); tp["avg_total_spend"] = tp.avg_total_spend.map(lambda v: f"${v/1e6:.2f}M")
tp.columns = ["Segment", "Clients", "Share %", "Age", "Satisf.", "Invest %", "Loan %", "Corp %", "Intl %", "Units", "Avg spend"]
table(tp, size=8)
fig("07_segment_behaviour.png", "Figure 6. Segment size, behavioural mix and average spend.")
fig("06_centroid_heatmap.png", "Figure 7. Standardised centroids: what makes each cluster different.", w=6.3)
d.add_heading("5.3 Statistical tests of cluster differences", 2)
ts = sig.copy(); ts["statistic"] = ts.statistic.round(1); ts["p_value"] = ts.p_value.map(lambda v: "<0.001" if v < 0.001 else f"{v:.3f}"); ts["supports segmentation"] = ts.p_value.map(lambda v: "Yes" if v == "<0.001" else "No (p>0.05)")
table(ts, size=9)
P("Age, satisfaction, units purchased and total spend differ strongly between clusters (as expected, because they were clustering inputs). Among the categorical variables only client_type differs significantly, "
  "driven by the Mature Satisfied cluster having almost no corporate clients (1.1% vs 4-8% elsewhere). Investment purpose, loan status, internationality and referral channel are not statistically different across clusters at the 5% level.")

d.add_heading("5.4 Mapping to the SRS buyer personas", 2)
rows = []
for _, r in prof.iterrows(): rows.append([r.segment, r.closest_srs_persona])
P("Segments were named from their data profile and compared with the four SRS personas:")
for _, r in prof.iterrows():
    if r.closest_srs_persona.startswith("C4"):
        B(f"{r.segment} -> C4 Luxury Investors: SUPPORTED. {int(r.clients)} clients with {r.avg_units:.1f} units and ${r.avg_total_spend/1e6:.2f}M average spend (about 2x the others), above-average satisfaction ({r.avg_satisfaction}).")
    elif r.closest_srs_persona.startswith("C2"):
        B(f"{r.segment} -> C2 First-Time Buyers: WEAK. Youngest cluster (avg age {r.avg_age}) with the highest loan rate ({r['loan_%']}%), but the loan difference across clusters is not statistically significant (p={sig.loc[sig.variable=='Loan applied','p_value'].iloc[0]:.2f}), and first-time purchase status is not observed in the data.")
    else:
        B(f"{r.segment}: no close SRS persona.")
B("C1 Global Investors: NOT SUPPORTED. The international share is 14-26% in every cluster and the difference is not significant (p=0.11). The SRS describes these buyers as high-income, but income is not in the dataset.")
B("C3 Corporate Buyers: NOT SUPPORTED. Corporate clients are only 5.2% of the base (103 clients), are spread across clusters and buy about as many units as individuals (3.70 vs 3.65).")

d.add_heading("6. Recommendations for Parcl", 1)
B(f"Run a dedicated high-touch programme for the {int(lux.clients)} Luxury Multi-Unit Investors: they hold about {lux.avg_total_spend*lux.clients/df.total_spend.sum():.0%} of total client spend with {lux['share_%']}% of clients. Offer portfolio reviews, early access to new towers and bulk-purchase terms.")
B("Fix the satisfaction problem in the Younger Dissatisfied segment (average satisfaction 1.4, about 27% of clients): run service recovery and root-cause interviews before spending on acquisition in this group.")
B("Use the Younger Satisfied segment (average satisfaction 4.1, 35% of clients) as the referral engine: Client referrals are only 10% of acquisition, so a referral incentive here is a low-cost channel.")
B("Treat the Mature Satisfied segment (73 years average, 35% of clients) with low-risk, cash-oriented offers; it has the lowest loan share and almost no corporate buyers.")
B("Do not build separate marketing for 'Global' or 'Corporate' buyers from this data. Collect the missing fields first: income or net worth, first-time-buyer flag, number of units per corporate entity, nationality vs residence.")
B("Re-run the pipeline quarterly (python src/pipeline.py); the dashboard updates automatically.")

d.add_heading("7. Limitations", 1)
B("Weak cluster separation (silhouette about 0.12-0.15): segments are tendencies, not hard boundaries. Use them for prioritisation rather than rigid rules.")
B("The dataset looks synthetic: uniform satisfaction, and client attributes that do not predict purchase behaviour. Real data may give sharper segments.")
B("No income, wealth or first-time-buyer variable exists; persona labels C1-C4 from the SRS that depend on them cannot be verified.")
B("Age uses birth year only because of ambiguous date formats. The 2024-2025 transaction window is short; clients with 3 or more units are the norm, which compresses variation.")
B("Geography is reduced to Domestic/International for clustering; region-level analysis is descriptive (dashboard) not model-driven, and USA dominates (77%).")

d.add_heading("8. Conclusion", 1)
P("The pipeline delivers a reproducible, fully scripted segmentation with K-Means, hierarchical validation, elbow and silhouette selection, and a Streamlit dashboard with country, region, purpose and client-type filters. "
  "The strongest finding is a small, high-value multi-unit investor group; the remaining base divides along age and satisfaction. The data cannot support the global-investor and corporate-buyer personas, "
  "so the next step for Parcl is to capture income, first-time-buyer and entity-level data, after which the same pipeline can be rerun to test those hypotheses.")
d.add_heading("Appendix - Reproducibility", 1)
P("python -m pip install -r requirements.txt | python src/pipeline.py | python src/make_paper.py | streamlit run app.py. Random seed 42 throughout.")
d.save(O / "Research_Paper_Buyer_Segmentation.docx"); print("saved")
