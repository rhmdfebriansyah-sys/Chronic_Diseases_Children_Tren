"""Dashboard Streamlit — Clustering Provinsi Berdasarkan Penyakit Kronis Anak (Tema 2).
Jalankan:  streamlit run app.py
"""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (davies_bouldin_score, mean_absolute_error, mean_absolute_percentage_error,
                             mean_squared_error, r2_score, silhouette_score)
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

st.set_page_config(page_title="Penyakit Kronis Anak — ML Dashboard", page_icon="🩺", layout="wide")

SEED = 42
DIS = ["Asthma_Prevalence_pct", "Pneumonia_Prevalence_pct", "Anemia_Prevalence_pct"]
LBL = {"Asthma_Prevalence_pct": "Asma", "Pneumonia_Prevalence_pct": "Pneumonia", "Anemia_Prevalence_pct": "Anemia"}
INTERVENSI = {"Asma": "pengendalian polusi udara & edukasi pemicu asma",
              "Pneumonia": "imunisasi PCV/Hib, ASI eksklusif, deteksi dini ISPA",
              "Anemia": "suplementasi zat besi, perbaikan gizi & PMT"}
MODELS = {
    "Decision Tree": lambda: DecisionTreeRegressor(max_depth=3, random_state=SEED),
    "Random Forest": lambda: RandomForestRegressor(n_estimators=300, max_depth=4, random_state=SEED),
    "SVR (RBF)": lambda: make_pipeline(StandardScaler(), SVR(C=10, epsilon=0.1)),
    "KNN (k=3)": lambda: make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=3)),
}


# ---------------------------------------------------------------- data
@st.cache_data
def load(file):
    raw = pd.read_csv(file)
    df = raw.dropna(how="all").copy()
    for c in DIS:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=DIS + ["Province", "Year"])
    df["Year"] = df["Year"].astype(int)
    return raw, df.reset_index(drop=True)


@st.cache_data
def k_search(X):
    rows = []
    for k in range(2, 8):
        km = KMeans(n_clusters=k, n_init=20, random_state=SEED).fit(X)
        rows.append([k, km.inertia_, silhouette_score(X, km.labels_), davies_bouldin_score(X, km.labels_)])
    return pd.DataFrame(rows, columns=["k", "Inertia", "Silhouette", "DBI"])


def name_clusters(df, col):
    prof = df.groupby(col)[DIS].mean()
    z = (prof - df[DIS].mean()) / df[DIS].std()
    names = {}
    for i, r in z.iterrows():
        hi = [LBL[c] for c, v in r.items() if v > 0.5]
        names[i] = "Risiko rendah" if not hi else "Tinggi: " + ", ".join(hi)
    return prof.rename(columns=LBL), z.rename(columns=LBL), names


@st.cache_data
def regression(df):
    d = df.sort_values(["Province", "Year"]).copy()
    lag = d.groupby("Province")[DIS].shift(1).add_suffix("_lag1")
    sup = pd.concat([d[["Province", "Year"] + DIS], lag], axis=1).dropna()
    sup = pd.get_dummies(sup, columns=["Province"], prefix="Prov", dtype=int)
    feat = [c for c in sup.columns if c.endswith("_lag1") or c.startswith("Prov_")]
    split = sup.Year.max() - 1                      # 2 tahun terakhir = data uji
    train, test = sup[sup.Year < split], sup[sup.Year >= split]

    def met(y, p):
        return dict(MAE=mean_absolute_error(y, p), RMSE=mean_squared_error(y, p) ** .5,
                    R2=r2_score(y, p), MAPE=mean_absolute_percentage_error(y, p) * 100)

    rows, preds = [], []
    for t in DIS:
        rows.append({"Target": LBL[t], "Model": "Baseline (naive)", **met(test[t], test[t + "_lag1"])})
        for name, mk in MODELS.items():
            p = mk().fit(train[feat], train[t]).predict(test[feat])
            rows.append({"Target": LBL[t], "Model": name, **met(test[t], p)})
            preds.append(pd.DataFrame({"Target": LBL[t], "Model": name, "Aktual": test[t].values, "Prediksi": p}))
    return sup, feat, split, pd.DataFrame(rows), pd.concat(preds)


# ---------------------------------------------------------------- sidebar
st.sidebar.title("🩺 Early Childhood Health Analytics")
st.sidebar.caption("Clustering Provinsi Berdasarkan Penyakit Kronis Anak")
up = st.sidebar.file_uploader("Unggah CSV (opsional)", type="csv")
try:
    raw, df = load(up if up is not None else "chronic_disease_children_trend.csv")
except FileNotFoundError:
    st.warning("Letakkan `chronic_disease_children_trend.csv` di folder yang sama dengan app.py, atau unggah lewat sidebar.")
    st.stop()

page = st.sidebar.radio("Halaman", ["📊 Data & Tren", "🧩 Clustering", "📈 Prediksi (Regresi)", "✅ Sistem Keputusan"])
prov_sel = st.sidebar.multiselect("Filter provinsi (grafik tren)", sorted(df.Province.unique()), default=sorted(df.Province.unique()))

scaler = StandardScaler().fit(df[DIS])
X = scaler.transform(df[DIS])
kres = k_search(X)
k_auto = int(kres.sort_values(["Silhouette", "DBI"], ascending=[False, True]).iloc[0].k)
# Nilai k disimpan di session_state agar tetap berlaku di semua halaman;
# slider-nya sendiri ada di halaman Clustering.
if "K" not in st.session_state:
    st.session_state.K = k_auto
K = st.session_state.K


def _set_k():
    st.session_state.K = st.session_state.k_slider


kmeans = KMeans(n_clusters=K, n_init=20, random_state=SEED).fit(X)
df["Cluster"] = kmeans.labels_
prof, z, NAMA = name_clusters(df, "Cluster")
df["Nama_Cluster"] = df.Cluster.map(NAMA)
df["Label"] = df.Province + " " + df.Year.astype(str)

# ---------------------------------------------------------------- pages
if page == "📊 Data & Tren":
    st.title("Data Understanding")
    c = st.columns(4)
    c[0].metric("Baris terisi", f"{len(df)} / {len(raw)}")
    c[1].metric("Provinsi", df.Province.nunique())
    c[2].metric("Rentang tahun", f"{df.Year.min()}–{df.Year.max()}")
    c[3].metric("Baris kosong dibuang", len(raw) - len(df))

    dsel = df[df.Province.isin(prov_sel)]
    st.subheader("Tren prevalensi per tahun")
    cols = st.columns(3)
    for col, d in zip(cols, DIS):
        fig = px.line(dsel, x="Year", y=d, color="Province", markers=True, title=LBL[d], labels={d: "%", "Year": "Tahun"})
        fig.update_layout(height=320, legend=dict(orientation="h", y=-0.3), margin=dict(t=40, b=10))
        col.plotly_chart(fig, width="stretch")

    a, b = st.columns([3, 2])
    with a:
        st.subheader("Statistika deskriptif")
        st.dataframe(df[DIS].rename(columns=LBL).describe().T.round(2), width="stretch")
        st.dataframe(df.groupby("Province")[DIS].mean().rename(columns=LBL).round(2), width="stretch")
    with b:
        st.subheader("Korelasi antarpenyakit")
        corr = df[DIS].rename(columns=LBL).corr().round(2)
        st.plotly_chart(px.imshow(corr, text_auto=True, color_continuous_scale="RdBu_r", zmin=-1, zmax=1),
                        width="stretch")
    with st.expander("Lihat data lengkap"):
        st.dataframe(df[["Province", "Year"] + DIS], width="stretch")

elif page == "🧩 Clustering":
    st.title("Clustering Provinsi–Tahun")
    st.caption("Unit analisis = profil satu provinsi pada satu tahun. Fitur dinormalisasi dengan StandardScaler.")

    hc = AgglomerativeClustering(n_clusters=K, linkage="ward").fit(X)
    c = st.columns(4)
    c[0].metric("Silhouette K-Means ↑", f"{silhouette_score(X, kmeans.labels_):.3f}")
    c[1].metric("DBI K-Means ↓", f"{davies_bouldin_score(X, kmeans.labels_):.3f}")
    c[2].metric("Silhouette Hierarchical ↑", f"{silhouette_score(X, hc.labels_):.3f}")
    c[3].metric("DBI Hierarchical ↓", f"{davies_bouldin_score(X, hc.labels_):.3f}")
    st.slider("Jumlah cluster (k)", 2, 7, value=K, key="k_slider", on_change=_set_k,
              help=f"Rekomendasi otomatis (Silhouette tertinggi): k = {k_auto}")

    t1, t2, t3, t4 = st.tabs(["Penentuan k", "Peta cluster", "Profil cluster", "Dendrogram"])
    with t1:
        a, b = st.columns(2)
        a.plotly_chart(px.line(kres, x="k", y="Inertia", markers=True, title="Elbow Method"), width="stretch")
        m = kres.melt("k", ["Silhouette", "DBI"])
        b.plotly_chart(px.line(m, x="k", y="value", color="variable", markers=True, title="Silhouette & DBI"),
                       width="stretch")
        st.dataframe(kres.round(3), width="stretch", hide_index=True)
    with t2:
        mode = st.radio("Tampilan", ["PCA 2D", "3D (fitur asli)"], horizontal=True)
        df["Nama"] = df.Cluster.map(lambda i: f"C{i}: {NAMA[i]}")
        if mode == "PCA 2D":
            pca = PCA(2, random_state=SEED).fit(X)
            P = pca.transform(X)
            fig = px.scatter(df, x=P[:, 0], y=P[:, 1], color="Nama", symbol="Province", hover_name="Label",
                             labels={"x": f"PC1 ({pca.explained_variance_ratio_[0]:.0%})",
                                     "y": f"PC2 ({pca.explained_variance_ratio_[1]:.0%})"})
        else:
            fig = px.scatter_3d(df, x=DIS[0], y=DIS[1], z=DIS[2], color="Nama", symbol="Province", hover_name="Label",
                                labels=LBL)
        fig.update_traces(marker=dict(size=10))
        fig.update_layout(height=520)
        st.plotly_chart(fig, width="stretch")
        pv = df.pivot(index="Province", columns="Year", values="Cluster")
        st.markdown("**Keanggotaan cluster per tahun** (melihat perpindahan cluster)")
        st.plotly_chart(px.imshow(pv, text_auto=True, aspect="auto", color_continuous_scale="Viridis"),
                        width="stretch")
    with t3:
        zz = z.copy()
        zz.index = [f"C{i}: {NAMA[i]}" for i in zz.index]
        fig = px.imshow(zz, text_auto=".2f", color_continuous_scale="RdYlGn_r", color_continuous_midpoint=0,
                        title="Z-score rata-rata cluster (merah = di atas rata-rata)")
        st.plotly_chart(fig, width="stretch")
        tbl = prof.round(2)
        tbl["Nama"] = tbl.index.map(NAMA)
        tbl["Jumlah"] = df.Cluster.value_counts().sort_index()
        st.dataframe(tbl, width="stretch")
        st.dataframe(pd.crosstab(df.Province, df.Nama_Cluster), width="stretch")
    with t4:
        Z = linkage(X, method="ward")
        dn = dendrogram(Z, labels=df.Label.tolist(), no_plot=True)
        fig = go.Figure()
        for xs, ys in zip(dn["icoord"], dn["dcoord"]):
            fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color="#4c72b0"), showlegend=False,
                                     hoverinfo="skip"))
        fig.add_hline(y=Z[-(K - 1), 2], line_dash="dash", line_color="red", annotation_text=f"potong k={K}")
        fig.update_layout(height=480, xaxis=dict(tickvals=list(range(5, 10 * len(df), 10)), ticktext=dn["ivl"],
                                                 tickangle=-90), yaxis_title="Jarak (Ward)")
        st.plotly_chart(fig, width="stretch")
        st.dataframe(pd.crosstab(kmeans.labels_, hc.labels_, rownames=["K-Means"], colnames=["Hierarchical"]))

elif page == "📈 Prediksi (Regresi)":
    st.title("Prediksi Prevalensi Tahun Berikutnya")
    sup, feat, split, ev, preds = regression(df)
    st.caption(f"Fitur: prevalensi tahun t + provinsi (one-hot) → target tahun t+1. "
               f"Split berbasis waktu: train < {split}, test ≥ {split}. Baseline = nilai tahun lalu.")

    target = st.selectbox("Penyakit", [LBL[d] for d in DIS])
    e = ev[ev.Target == target].round(3)
    best = e.loc[e.RMSE.idxmin()]
    st.success(f"Model terbaik untuk **{target}**: **{best.Model}** (RMSE {best.RMSE:.3f}, MAPE {best.MAPE:.1f}%)")
    a, b = st.columns([3, 2])
    a.dataframe(e.drop(columns="Target"), width="stretch", hide_index=True)
    b.plotly_chart(px.bar(e, x="Model", y="RMSE", color="Model", title="RMSE data uji (↓)").update_layout(showlegend=False),
                   width="stretch")

    p = preds[preds.Target == target]
    fig = px.scatter(p, x="Aktual", y="Prediksi", color="Model", title="Aktual vs Prediksi (data uji)")
    lo, hi = p[["Aktual", "Prediksi"]].min().min(), p[["Aktual", "Prediksi"]].max().max()
    fig.add_shape(type="line", x0=lo, y0=lo, x1=hi, y1=hi, line=dict(dash="dash", color="gray"))
    st.plotly_chart(fig, width="stretch")

    t = [d for d in DIS if LBL[d] == target][0]
    rf = MODELS["Random Forest"]().fit(sup[feat], sup[t])
    imp = pd.Series(rf.feature_importances_, index=feat).sort_values()
    st.plotly_chart(px.bar(imp, orientation="h", title="Feature importance (Random Forest)").update_layout(showlegend=False),
                    width="stretch")

else:
    st.title("Sistem Pendukung Keputusan")
    sup, feat, split, ev, _ = regression(df)
    ml = ev[ev.Model != "Baseline (naive)"]
    BEST = ml.loc[ml.groupby("Target").RMSE.idxmin()].set_index("Target").Model.to_dict()

    st.markdown("""
**Logika keputusan (Rule + ML)**
1. **Regresi (ML):** prediksi prevalensi tahun depan dengan model terbaik per penyakit.
2. **Clustering (ML):** profil prediksi dimasukkan ke model K-Means → cluster risiko.
3. **Rule:** penyakit di atas ambang = *waspada*. Skor = jumlah penyakit waspada + 1 bila cluster bukan "Risiko rendah".
   Skor ≥ 2 → **TINGGI**, 1 → **SEDANG**, 0 → **RENDAH**.
""")
    q = st.slider("Ambang waspada (persentil data historis)", 50, 95, 75, 5)
    TH = {LBL[d]: float(df[d].quantile(q / 100)) for d in DIS}
    st.caption("Ambang: " + " · ".join(f"{k} > {v:.2f}%" for k, v in TH.items()))

    def decide(vals):
        waspada = [k for k, v in vals.items() if v > TH[k]]
        cl = int(kmeans.predict(scaler.transform(pd.DataFrame([[vals[LBL[d]] for d in DIS]], columns=DIS)))[0])
        skor = len(waspada) + int(NAMA[cl] != "Risiko rendah")
        prio = "TINGGI" if skor >= 2 else "SEDANG" if skor == 1 else "RENDAH"
        fokus = waspada or [k for k in INTERVENSI if k in NAMA[cl]]
        return cl, waspada, prio, "; ".join(INTERVENSI[k] for k in fokus) or "pemantauan rutin"

    tab1, tab2 = st.tabs(["Prediksi tahun depan per provinsi", "Simulasi input manual"])
    with tab1:
        last_year = df.Year.max()
        last = df[df.Year == last_year]
        Xf = pd.get_dummies(last[["Province"]], prefix="Prov", dtype=int)
        for d in DIS:
            Xf[d + "_lag1"] = last[d].values
        Xf = Xf.reindex(columns=feat, fill_value=0)
        out = last[["Province"]].copy()
        for d in DIS:
            out[LBL[d]] = MODELS[BEST[LBL[d]]]().fit(sup[feat], sup[d]).predict(Xf).round(2)
        res = []
        for _, r in out.iterrows():
            cl, w, pr, aksi = decide({LBL[d]: r[LBL[d]] for d in DIS})
            res.append([f"C{cl}: {NAMA[cl]}", ", ".join(w) or "-", pr, aksi])
        out[["Cluster", "Waspada", "Prioritas", "Rekomendasi"]] = res
        st.markdown(f"**Prediksi {last_year + 1}** — model: " + ", ".join(f"{k}: {v}" for k, v in BEST.items()))
        color = {"TINGGI": "background-color:#f8d7da", "SEDANG": "background-color:#fff3cd", "RENDAH": "background-color:#d1e7dd"}
        st.dataframe(out.style.map(lambda v: color.get(v, ""), subset=["Prioritas"]), width="stretch",
                     hide_index=True)
        miss = sorted(set(df.Province) - set(last.Province))
        if miss:
            st.info(f"Tidak diprediksi karena tidak ada data {last_year}: {', '.join(miss)}")
        st.download_button("⬇️ Unduh rekomendasi (CSV)", out.to_csv(index=False), f"rekomendasi_{last_year + 1}.csv")
    with tab2:
        c = st.columns(3)
        vals = {LBL[d]: c[i].number_input(f"{LBL[d]} (%)", 0.0, 100.0, float(round(df[d].mean(), 2)), 0.1)
                for i, d in enumerate(DIS)}
        cl, w, pr, aksi = decide(vals)
        icon = {"TINGGI": "🔴", "SEDANG": "🟡", "RENDAH": "🟢"}[pr]
        st.metric("Prioritas", f"{icon} {pr}")
        st.write(f"**Cluster:** C{cl} — {NAMA[cl]}  \n**Melewati ambang:** {', '.join(w) or '-'}  \n**Rekomendasi:** {aksi}")

st.sidebar.markdown("---")
st.sidebar.caption("Keterbatasan: 4 provinsi; Sumatera Selatan hanya 2015–2017.")
