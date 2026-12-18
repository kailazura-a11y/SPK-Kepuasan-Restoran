# -*- coding: utf-8 -*-
"""
Dashboard SPK Kepuasan Pelanggan Restoran (Streamlit)
Tugas Besar Analitika Data TKI124307 - Teknik Industri UPN Veteran Jakarta

Jalankan dari folder app/ :   streamlit run app.py
Model dilatih ulang saat aplikasi dibuka (regresi logistik, prosedur yang sama dengan notebook):
split CustomerID mod 5, scaler hanya dari data latih, kelas berbobot, ambang = persentil skor OOF data latih.
"""
import json
import os

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.linear_model import LogisticRegression

st.set_page_config(page_title="SPK Kepuasan Pelanggan Restoran", layout="wide")
HERE = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(HERE, "config.json"), encoding="utf-8") as f:
    CFG = json.load(f)

CATS = {
    "Gender": ["Female", "Male"],
    "VisitFrequency": ["Daily", "Weekly", "Monthly", "Rarely"],
    "PreferredCuisine": ["American", "Chinese", "Indian", "Italian", "Mexican"],
    "TimeOfVisit": ["Breakfast", "Lunch", "Dinner"],
    "DiningOccasion": ["Casual", "Business", "Celebration"],
    "MealType": ["Dine-in", "Takeaway"],
}
BINF = ["OnlineReservation", "DeliveryOrder", "LoyaltyProgramMember"]
NUMF = ["Age", "Income", "AverageSpend", "GroupSize", "WaitTime", "SpendPerPerson"]
REQUIRED = ["Age", "Gender", "Income", "VisitFrequency", "AverageSpend", "PreferredCuisine", "TimeOfVisit",
            "GroupSize", "DiningOccasion", "MealType", "OnlineReservation", "DeliveryOrder",
            "LoyaltyProgramMember", "WaitTime"]
UNITS = {"Age": "tahun", "Income": "USD/tahun", "AverageSpend": "USD", "GroupSize": "orang", "WaitTime": "menit"}


# ----------------------------------------------------------------------------- data & model
@st.cache_data
def load_data():
    for p in [os.path.join(HERE, "..", "data_clean", "restaurant_satisfaction_clean.csv"),
              os.path.join(HERE, "data_clean", "restaurant_satisfaction_clean.csv"),
              os.path.join(HERE, "restaurant_satisfaction_clean.csv")]:
        if os.path.exists(p):
            return pd.read_csv(p)
    return None


def make_X(d):
    d = d.copy()
    d["SpendPerPerson"] = d["AverageSpend"] / d["GroupSize"]
    X = d[NUMF].astype(float).copy()
    for c, lv in CATS.items():
        for l in lv[1:]:
            X[f"{c}={l}"] = (d[c] == l).astype(float)
    for b in BINF:
        X[b] = d[b].astype(float)
    return X


def scale(X, mu, sd):
    Z = X.copy()
    Z[NUMF] = (Z[NUMF] - mu) / sd
    return Z


def fit_lr(X, y):
    mu, sd = X[NUMF].mean(), X[NUMF].std(ddof=0)
    m = LogisticRegression(C=1.0, penalty="l2", class_weight="balanced", max_iter=5000)
    m.fit(scale(X, mu, sd).values, y)
    return m, mu, sd


@st.cache_resource
def train_model():
    df = load_data()
    if df is None:
        return None
    tr = df[df["CustomerID"] % CFG["split_mod"] != 0].reset_index(drop=True)
    X, y = make_X(tr), tr["HighSatisfaction"].values
    # skor OOF (5 fold, fold = indeks mod 5) untuk menetapkan ambang kapasitas
    oof = np.zeros(len(y))
    fold = np.arange(len(y)) % 5
    for k in range(5):
        a, b = fold != k, fold == k
        m, mu, sd = fit_lr(X[a], y[a])
        oof[b] = m.predict_proba(scale(X[b], mu, sd).values)[:, 1]
    thr = np.sort(oof)[::-1][int(np.ceil(len(oof) * CFG["kapasitas_prioritas"])) - 1]
    m, mu, sd = fit_lr(X, y)
    return {"model": m, "mu": mu, "sd": sd, "thr": float(thr), "train": tr, "cols": list(X.columns)}


def score(d, M):
    return M["model"].predict_proba(scale(make_X(d), M["mu"], M["sd"]).values)[:, 1]


def psi(a, b, bins=10):
    q = np.quantile(a, np.linspace(0, 1, bins + 1))
    q[0], q[-1] = -np.inf, np.inf
    s = 0.0
    for i in range(bins):
        pa = max(((a > q[i]) & (a <= q[i + 1])).mean(), 1e-4)
        pb = max(((b > q[i]) & (b <= q[i + 1])).mean(), 1e-4)
        s += (pb - pa) * np.log(pb / pa)
    return float(s)


# ----------------------------------------------------------------------------- validasi input
def validate(d):
    """Mengembalikan (daftar_pesan_error, daftar_peringatan). Tidak melempar exception."""
    errs, warns = [], []
    miss_cols = [c for c in REQUIRED if c not in d.columns]
    if miss_cols:
        return [f"Kolom wajib tidak ada: {', '.join(miss_cols)}"], []
    for i, r in d.iterrows():
        tag = f"Baris {i + 2}" + (f" (ID {r['CustomerID']})" if "CustomerID" in d.columns else "")
        for c in REQUIRED:
            if pd.isna(r[c]) or str(r[c]).strip() == "":
                errs.append(f"{tag}: kolom {c} kosong.")
        for c, (lo, hi) in CFG["rentang_valid"].items():
            v = pd.to_numeric(r[c], errors="coerce")
            if pd.isna(v):
                if not (pd.isna(r[c]) or str(r[c]).strip() == ""):
                    errs.append(f"{tag}: {c} harus berupa angka ({UNITS[c]}).")
            elif v < lo or v > hi:
                errs.append(f"{tag}: {c}={v:g} di luar rentang sah {lo:g}-{hi:g} {UNITS[c]}.")
            else:
                tlo, thi = CFG["rentang_data_latih"][c]
                if v < tlo or v > thi:
                    warns.append(f"{tag}: {c}={v:g} di luar rentang data latih ({tlo:g}-{thi:g} {UNITS[c]}); prediksi kurang andal.")
        for c, lv in CATS.items():
            if not (pd.isna(r[c]) or str(r[c]).strip() == "") and r[c] not in lv:
                errs.append(f"{tag}: {c}='{r[c]}' tidak dikenal. Pilihan: {', '.join(lv)}.")
        for c in BINF:
            if not (pd.isna(r[c]) or str(r[c]).strip() == "") and str(r[c]).strip() not in ("0", "1", "0.0", "1.0"):
                errs.append(f"{tag}: {c} harus 0 atau 1.")
        gs = pd.to_numeric(r["GroupSize"], errors="coerce")
        if not pd.isna(gs) and gs != int(gs):
            errs.append(f"{tag}: GroupSize harus bilangan bulat.")
    return errs, warns


# ----------------------------------------------------------------------------- UI
st.title("SPK Kepuasan Pelanggan Restoran")
st.caption(f"Tugas Besar Analitika Data | {CFG['catatan_data']} Hasil simulasi bukan dampak lapangan terbukti.")

df = load_data()
M = train_model()
if df is None or M is None:
    st.error("Berkas data_clean/restaurant_satisfaction_clean.csv tidak ditemukan. Pastikan struktur folder paket tidak diubah.")
    st.stop()

# filter global
st.sidebar.header("Filter data")
meal = st.sidebar.multiselect("Jenis makan", CATS["MealType"], default=CATS["MealType"])
tov = st.sidebar.multiselect("Waktu kunjungan", CATS["TimeOfVisit"], default=CATS["TimeOfVisit"])
loy = st.sidebar.multiselect("Anggota loyalitas (1=ya)", [0, 1], default=[0, 1])
onl = st.sidebar.multiselect("Reservasi online (1=ya)", [0, 1], default=[0, 1])
wr = st.sidebar.slider("Rentang waktu tunggu (menit)", 0.0, 60.0, (0.0, 60.0))
f = df[df.MealType.isin(meal) & df.TimeOfVisit.isin(tov) & df.LoyaltyProgramMember.isin(loy)
       & df.OnlineReservation.isin(onl) & df.WaitTime.between(wr[0], wr[1])]
st.sidebar.write(f"Data terfilter: **{len(f)}** dari {len(df)} kunjungan")

tabs = st.tabs(["Ringkasan KPI", "Eksplorasi", "Prediksi & prioritas", "Skenario biaya-manfaat", "Monitoring", "Panduan"])

with tabs[0]:
    if len(f) == 0:
        st.warning("Tidak ada data pada filter ini. Longgarkan filter di sidebar.")
    else:
        c1, c2, c3, c4 = st.columns(4)
        k, n = int(f.HighSatisfaction.sum()), len(f)
        p = k / n
        z = 1.959964
        den = 1 + z * z / n
        ctr = (p + z * z / (2 * n)) / den
        hw = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
        c1.metric("KPI: % puas tinggi", f"{p:.1%}", help="Proporsi kunjungan HighSatisfaction=1")
        c2.metric("CI 95% (Wilson)", f"{ctr - hw:.1%} - {ctr + hw:.1%}")
        c3.metric("Rata-rata waktu tunggu (menit)", f"{f.WaitTime.mean():.1f}")
        c4.metric("Kunjungan tunggu > 30 menit", f"{(f.WaitTime > 30).mean():.1%}")
        st.info("Interpretasi: hanya sebagian kecil kunjungan mencapai kepuasan tinggi; waktu tunggu yang lama, "
                "ketiadaan reservasi online dan non-anggota loyalitas berasosiasi dengan peluang lebih rendah (asosiasi, bukan sebab-akibat).")

with tabs[1]:
    if len(f) == 0:
        st.warning("Tidak ada data pada filter ini.")
    else:
        a, b = st.columns(2)
        col = a.selectbox("Faktor kategori", ["MealType", "OnlineReservation", "LoyaltyProgramMember", "DeliveryOrder",
                                              "DiningOccasion", "VisitFrequency", "TimeOfVisit", "WaitCategory"])
        t = f.groupby(col)["HighSatisfaction"].mean().mul(100).rename("% puas tinggi")
        a.bar_chart(t)
        a.caption("Satuan: % pelanggan puas tinggi per kategori.")
        w = f.groupby("WaitCategory")["HighSatisfaction"].mean().mul(100).rename("% puas tinggi")
        b.bar_chart(w)
        b.caption("% puas tinggi menurut kategori waktu tunggu (menit).")
        st.dataframe(f.groupby("Cluster").agg(n=("CustomerID", "count"), usia=("Age", "mean"), belanja=("AverageSpend", "mean"),
                                              tunggu=("WaitTime", "mean"), puas_tinggi=("HighSatisfaction", "mean")).round(2),
)
        st.caption("Profil klaster K-Means (k=3), dihitung pada data terfilter.")

with tabs[2]:
    st.subheader("Prediksi satu pelanggan")
    st.write(f"Ambang prioritas (persentil skor OOF data latih untuk kapasitas {CFG['kapasitas_prioritas']:.0%}): **{M['thr']:.3f}**")
    c = st.columns(4)
    age = c[0].number_input("Usia (tahun)", value=35.0, step=1.0)
    inc = c[1].number_input("Pendapatan (USD/tahun)", value=80000.0, step=1000.0)
    spend = c[2].number_input("Rata-rata pengeluaran (USD)", value=100.0, step=5.0)
    grp = c[3].number_input("Ukuran grup (orang)", value=3.0, step=1.0)
    c = st.columns(4)
    wait = c[0].number_input("Waktu tunggu (menit)", value=20.0, step=1.0)
    gender = c[1].selectbox("Gender", CATS["Gender"])
    freq = c[2].selectbox("Frekuensi kunjungan", CATS["VisitFrequency"], index=1)
    cuis = c[3].selectbox("Masakan favorit", CATS["PreferredCuisine"])
    c = st.columns(4)
    tmv = c[0].selectbox("Waktu kunjungan", CATS["TimeOfVisit"], index=1)
    occ = c[1].selectbox("Acara", CATS["DiningOccasion"])
    mt = c[2].selectbox("Jenis makan", CATS["MealType"])
    onl_i = c[3].selectbox("Reservasi online", [0, 1])
    c = st.columns(2)
    dlv = c[0].selectbox("Pernah pesan antar", [0, 1])
    loy_i = c[1].selectbox("Anggota loyalitas", [0, 1])
    if st.button("Hitung skor"):
        one = pd.DataFrame([dict(Age=age, Gender=gender, Income=inc, VisitFrequency=freq, AverageSpend=spend, PreferredCuisine=cuis,
                                 TimeOfVisit=tmv, GroupSize=grp, DiningOccasion=occ, MealType=mt, OnlineReservation=onl_i,
                                 DeliveryOrder=dlv, LoyaltyProgramMember=loy_i, WaitTime=wait)])
        errs, warns = validate(one)
        for e in errs:
            st.error(e)
        for w_ in warns:
            st.warning(w_)
        if not errs:
            s = float(score(one, M)[0])
            st.metric("Skor peluang puas tinggi", f"{s:.1%}")
            st.success("Masuk daftar prioritas (skor >= ambang)." if s >= M["thr"] else "Di bawah ambang prioritas.")

    st.subheader("Daftar prioritas dari berkas CSV")
    st.caption("Kolom wajib: " + ", ".join(REQUIRED) + " (+ CustomerID opsional). Contoh: app/contoh_input.csv; contoh tidak sah: app/contoh_input_tidak_sah.csv")
    up = st.file_uploader("Unggah CSV", type=["csv"])
    cap = st.slider("Kapasitas program (% pelanggan teratas)", 5, 50, int(CFG["kapasitas_prioritas"] * 100)) / 100
    if up is not None:
        try:
            inp = pd.read_csv(up)
        except Exception as e:  # berkas rusak
            inp = None
            st.error(f"Berkas tidak dapat dibaca sebagai CSV: {e}")
        if inp is not None:
            if len(inp) == 0:
                st.error("Berkas kosong (tidak ada baris data).")
            else:
                errs, warns = validate(inp)
                if errs:
                    st.error(f"{len(errs)} masalah ditemukan; prediksi dibatalkan sampai data diperbaiki:")
                    st.write(pd.Series(errs).head(30).to_frame("Pesan kesalahan"))
                else:
                    for w_ in warns[:10]:
                        st.warning(w_)
                    out = inp.copy()
                    out["SkorPeluangPuasTinggi"] = score(inp, M).round(4)
                    kcap = max(1, int(np.ceil(len(out) * cap)))
                    out["Peringkat"] = out["SkorPeluangPuasTinggi"].rank(ascending=False, method="first").astype(int)
                    out["Ditandai_Prioritas"] = np.where(out["Peringkat"] <= kcap, "Ya", "Tidak")
                    st.success(f"{len(out)} baris valid; {kcap} pelanggan teratas ditandai sesuai kapasitas {cap:.0%}.")
                    out = out.sort_values("Peringkat")
                    st.dataframe(out)
                    st.download_button("Unduh hasil (CSV)", out.to_csv(index=False).encode("utf-8"), "hasil_prioritas.csv", "text/csv")

with tabs[3]:
    st.subheader("Skenario manfaat bersih (simulasi)")
    st.caption("Efek diambil dari koefisien regresi logistik (asosiasi, bukan kausal). Realisasi efek 50% = kasus konservatif.")
    sc = CFG["skenario"]
    c = st.columns(4)
    margin = c[0].number_input("Margin (0-1)", 0.0, 1.0, float(CFG["margin"]), 0.05)
    rev = c[1].number_input("Kunjungan ulang/tahun", 0.0, 10.0, float(CFG["kunjungan_ulang_per_tahun"]), 0.1)
    real = c[2].slider("Realisasi efek model (%)", 10, 100, 100) / 100
    V = round(margin * rev * df.AverageSpend.mean(), 2)
    c[3].metric("Nilai 1 pelanggan puas tinggi (USD)", f"{V:.2f}")
    X0 = make_X(df)
    base = M["model"].predict_proba(scale(X0, M["mu"], M["sd"]).values)[:, 1].sum()

    def delta(Xm):
        return M["model"].predict_proba(scale(Xm, M["mu"], M["sd"]).values)[:, 1].sum() - base

    a = st.columns(3)
    thw = a[0].slider("A: ambang waktu tunggu (menit)", 20, 55, int(sc["A_ambang_tunggu_menit"]))
    cut = a[1].slider("A: pemotongan waktu tunggu (%)", 10, 50, int(sc["A_potong_persen"] * 100)) / 100
    costA = a[2].number_input("A: biaya per kunjungan (USD)", 0.0, 20.0, float(sc["A_biaya_per_kunjungan"]), 0.25)
    b = st.columns(2)
    convB = b[0].slider("B: konversi reservasi online (%)", 1, 50, int(sc["B_konversi"] * 100)) / 100
    costB = b[1].number_input("B: biaya per pelanggan (USD)", 0.0, 20.0, float(sc["B_biaya"]), 0.25)
    c2 = st.columns(2)
    convC = c2[0].slider("C: konversi loyalitas (%)", 1, 50, int(sc["C_konversi"] * 100)) / 100
    costC = c2[1].number_input("C: biaya per pelanggan (USD)", 0.0, 20.0, float(sc["C_biaya"]), 0.25)
    XA = X0.copy()
    mk = df.WaitTime.values > thw
    XA.loc[mk, "WaitTime"] = df.WaitTime.values[mk] * (1 - cut)
    XB = X0.copy(); XB["OnlineReservation"] = 1.0
    XC = X0.copy(); XC["LoyaltyProgramMember"] = 1.0
    rows = []
    for nm, dl, nt, cu in [("A. Percepat layanan", delta(XA), int(mk.sum()), costA),
                           ("B. Dorong reservasi online", delta(XB) * convB, int((df.OnlineReservation == 0).sum()), costB),
                           ("C. Ajak masuk loyalitas", delta(XC) * convC, int((df.LoyaltyProgramMember == 0).sum()), costC)]:
        rows.append({"Program": nm, "Diperlakukan": nt, "Tambahan puas tinggi": round(dl * real, 1), "Biaya (USD)": round(nt * cu, 1),
                     "Manfaat bersih (USD)": round(dl * real * V - nt * cu, 1),
                     "Biaya break-even/unit (USD)": round(dl * real * V / nt, 2) if nt else np.nan})
    st.dataframe(pd.DataFrame(rows))
    st.caption(f"Per {len(df)} kunjungan pada data. Manfaat bersih = tambahan puas tinggi x nilai per pelanggan - biaya program.")

with tabs[4]:
    st.subheader("Monitoring demonstratif")
    tr = M["train"]
    st.write("**Kualitas data** (data bersih): " +
             f"missing={int(df.isna().sum().sum())}, ID ganda={int(df.CustomerID.duplicated().sum())}, "
             f"waktu tunggu negatif={int((df.WaitTime < 0).sum())}, usia < 18={int((df.Age < 18).sum())}.")
    shift = st.slider("Geser waktu tunggu data uji (menit) - simulasi perubahan data", -20, 30, 12)
    te = df[df["CustomerID"] % CFG["split_mod"] == 0].copy()
    te2 = te.copy(); te2["WaitTime"] = (te2["WaitTime"] + shift).clip(lower=0)
    pv = psi(te["WaitTime"].values, te2["WaitTime"].values)
    s1, s2 = score(te, M), score(te2, M)
    c = st.columns(4)
    c[0].metric("PSI WaitTime", f"{pv:.3f}")
    c[1].metric("Ditandai (sebelum)", int((s1 >= M["thr"]).sum()))
    c[2].metric("Ditandai (sesudah)", int((s2 >= M["thr"]).sum()))
    c[3].metric("Skor rata-rata", f"{s1.mean():.3f} -> {s2.mean():.3f}")
    if pv >= CFG["psi_tindak"]:
        st.error("PSI >= 0,25: TINDAK - tinjau data & latih ulang model; hentikan penggunaan otomatis daftar prioritas.")
    elif pv >= CFG["psi_tinjau"]:
        st.warning("PSI 0,10-0,25: TINJAU - periksa penyebab pergeseran.")
    else:
        st.success("PSI < 0,10: stabil.")
    st.table(pd.DataFrame({
        "Indikator": ["Missing/rentang input", "PSI fitur utama", "Metrik model (recall/precision, bila label tersedia)", "Proporsi kunjungan ditandai"],
        "Frekuensi": ["Setiap unggah", "Mingguan", "Bulanan (setelah label survei terkumpul)", "Mingguan"],
        "Ambang tinjau": ["> 0 baris tidak sah", "PSI >= 0,10 (tindak >= 0,25)", "Recall turun > 0,10 dari 0,62", "Menyimpang > 5 poin dari 20%"],
        "Penanggung jawab": ["Staf data/analis", "Analis data", "Analis data + manajer restoran", "Manajer restoran"]}))
    st.caption("Ini simulasi singkat; bukan bukti pemantauan jangka panjang.")

with tabs[5]:
    st.markdown("""
**Cara pakai singkat**
1. Gunakan *filter* di sidebar untuk melihat KPI dan pola per segmen.
2. Tab *Prediksi & prioritas*: isi satu pelanggan atau unggah CSV (lihat contoh). Input tidak sah ditolak dengan pesan jelas.
3. Tab *Skenario*: ubah asumsi biaya/efek; hasil adalah simulasi.
4. Tab *Monitoring*: geser waktu tunggu untuk memperagakan perubahan data.

**Keterbatasan**: data sekunder diduga sintetis; tidak ada kolom tanggal dan teks; efek bersifat asosiasi; model dipelajari dari 1.200 baris dan diuji pada 300 baris.
""")
