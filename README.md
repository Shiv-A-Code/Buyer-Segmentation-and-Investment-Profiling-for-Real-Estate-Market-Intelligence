# Buyer Segmentation & Investment Profiling (Parcl Co.)

```bash
pip install -r requirements.txt
python src/pipeline.py      # Steps 1-6: clean, encode, scale, cluster, evaluate, profile -> outputs/
python src/make_paper.py    # rebuilds outputs/Research_Paper_Buyer_Segmentation.docx
streamlit run app.py        # dashboard
```

| SRS item | Where |
|---|---|
| Step 1 Cleaning | `pipeline.clean()` |
| Step 2 Encoding (one-hot + label) | `pipeline.encode_scale()` |
| Step 3 Scaling (StandardScaler) | `pipeline.encode_scale()` |
| Step 4 K-Means + Hierarchical (Ward) | `pipeline.main()` |
| Step 5 Elbow + Silhouette (+ Davies-Bouldin) | `pipeline.select_k()`, `outputs/tables/k_selection.csv` |
| Step 6 Interpretation + significance tests | `pipeline.profile()`, `significance()` |
| Streamlit: overview, behaviour, geography, insights, filters | `app.py` |
| Research paper | `outputs/Research_Paper_Buyer_Segmentation.docx` |
