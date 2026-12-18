# Petunjuk Dashboard SPK Kepuasan Pelanggan Restoran

## Menjalankan
```
cd app
pip install -r requirements.txt
streamlit run app.py
```
Browser terbuka di `http://localhost:8501`. Struktur folder paket jangan diubah (aplikasi membaca `../data_clean/restaurant_satisfaction_clean.csv`).

## Konfigurasi (`config.json`)
Kapasitas program (0,20), biaya undangan, asumsi skenario A/B/C, rentang input sah, rentang data latih, ambang PSI. Ubah lalu jalankan ulang aplikasi.

## Contoh
| Berkas | Fungsi | Hasil yang diharapkan |
|---|---|---|
| `contoh_input.csv` | 10 pelanggan valid | skor + 2 pelanggan teratas (20%) ditandai; bandingkan dengan `contoh_output.csv` (selisih skor kecil mungkin akibat versi pustaka) |
| `contoh_input_tidak_sah.csv` | 6 baris bermasalah | prediksi ditolak; pesan per baris: usia 16, Gender 'Other', tunggu negatif, grup 12 (peringatan), Income kosong, biner 2, tunggu 75 (peringatan) |

## Rentang dan satuan input
Usia 18–100 tahun · Pendapatan 1–1.000.000 USD/tahun · Rata-rata pengeluaran 0,01–500 USD · Ukuran grup 1–20 orang (bilangan bulat) · Waktu tunggu 0–180 menit · biner 0/1 · kategori sesuai pilihan. Nilai di luar rentang data latih memicu peringatan.

## Catatan
Skor adalah peringkat peluang relatif (model berbobot kelas), bukan probabilitas terkalibrasi. Hasil skenario adalah simulasi. Data diduga sintetis.
