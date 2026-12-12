import pandas as pd
from sklearn.cluster import AgglomerativeClustering
from agglomerative import prepare_sample
from base_preprocessor import CLUST_NUM_FEATURES, CLUST_PROFILE_ONLY_FEATURES

df, X = prepare_sample(5000)
cols = CLUST_NUM_FEATURES + CLUST_PROFILE_ONLY_FEATURES

for k in (4, 5, 6):
    df["Cluster"] = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(X)
    print(f"\n===== ward k={k} =====")
    print((df["Cluster"].value_counts(normalize=True).sort_index() * 100).round(1))
    print(df.groupby("Cluster")[cols].mean().round(2))
    for c in ["MarketSegment", "CustomerType", "DepositType", "Meal"]:
        print(pd.crosstab(df["Cluster"], df[c], normalize="index").round(2))
        