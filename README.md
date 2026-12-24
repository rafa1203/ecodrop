# EcoDrop (versi uji ViT-L/14)

> Cabang `uji-vit-l14` hanya mengganti model foto menjadi ViT-L/14 untuk diuji. Aplikasi utama berasal dari
> cabang `main` dan tetap memakai ViT-B/32. Data lokasi, aturan rekomendasi, dan rumus Haversine sama persis.
> `BACA_SAYA.txt`, `CLAUDE.md`, dan isi folder `pengujian/hasil/` menjelaskan aplikasi utama.

Aplikasi web untuk mencari lokasi penyetoran sampah terdekat di DKI Jakarta: bank sampah, dropbox e-waste,
collection point B3, dan TPS. Pengguna memotret sampahnya atau mencari jenisnya dari 58 jenis sampah,
lalu jarak ke lokasi yang sesuai dihitung dengan rumus Haversine.

Dibuat sebagai Capstone Project Program Studi Informatika, Universitas Mercu Buana.
Aplikasi utama: https://ecodrop-rafah.streamlit.app<br>
Versi uji: https://ecodrop-vit-l14.streamlit.app

## Cara memakai

1. **Jenis sampah.** Unggah atau potret foto sampah, lalu periksa saran jenisnya. Bila aplikasi meminta
   memilih, pilih salah satu dari tiga saran (tempat setor tiap saran ikut ditampilkan) atau ketik nama
   bendanya di kotak pencarian.
2. **Lokasi Anda.** Tekan *Gunakan lokasi saya* dan izinkan akses lokasi, atau ketuk titik pada peta.
3. **Lokasi terdekat.** Lihat daftar dan peta lokasi yang sesuai, lalu tekan *Buka titik di Google Maps* dan
   *Rute* di Google Maps untuk petunjuk arah.
   Jumlah hasil dan radius dapat diatur. Untuk sampah tanpa lokasi setor (misalnya sisa makanan),
   aplikasi menampilkan saran penanganannya.

## Menjalankan

```bash
pip install -r requirements.txt
streamlit run app.py
```

REST API (opsional): `uvicorn ecodrop.api:app --reload`. Pengujian: `pytest -q`.

Saat foto pertama dikenali, aplikasi mengunduh encoder gambar CLIP ViT-L/14 (sekitar 309 MB) dan vektor
deskripsinya dari dataset Kaggle [`rafahwildan/ecodrop-vit-l14-int8`](https://www.kaggle.com/datasets/rafahwildan/ecodrop-vit-l14-int8), lalu mengecek
SHA-256-nya. Kedua berkas dibuat dengan langkah yang sama seperti `tools/siapkan_model.py`, memakai bobot
OpenCLIP `ViT-L-14` `datacomp_xl_s13b_b90k` (lisensi MIT).

## Data

3.127 lokasi dari e-Bank Sampah Jakarta, portal e-waste, dan layer TPS di Jakarta Satu milik Dinas
Lingkungan Hidup Provinsi DKI Jakarta (diakses 17 November 2026), tanpa Kepulauan Seribu.
Daftar 58 jenis sampah (`data/jenis_sampah.csv`) disusun dari Instruksi Gubernur DKI Jakarta Nomor 5
Tahun 2026 dan Portal E-Waste DLH DKI.

## Pengenalan foto

Foto dikenali secara *zero-shot* dengan OpenCLIP ViT-L/14 (DataComp): tiap jenis sampah diwakili
beberapa deskripsi teks (`model/prompt_jenis.csv`), dan aplikasi menampilkan tiga jenis yang paling mirip
untuk dipilih pengguna. Hasil uji pada 2.497 foto (TrashNet, TrashIVL, E-Waste Vision): jenis benar ada
di tiga saran pada 93,5% foto, dan tujuan penyetoran dari saran pertama benar pada 87,9% foto.

Jenis teratas langsung dipilih hanya bila peluangnya minimal 0,6 **dan** saran kedua mengarah ke tempat
setor yang sama; selain itu pengguna diminta memilih. Pada foto uji yang langsung terpilih, tujuannya benar
pada 95,8% foto.

Hasil berkas int8 ini hampir sama dengan versi penuh (fp32) pada foto yang sama. Tujuan benar pada 87,9%
berbanding 87,7% foto di atas, dan 75,4% berbanding 76,2% pada 642 potongan foto TACO yang lebih sulit.
Kartu model aslinya menganjurkan pemakaian untuk penelitian, sehingga hasil foto tetap perlu diperiksa pengguna.
