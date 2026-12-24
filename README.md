# EcoDrop

Aplikasi web untuk mencari lokasi penyetoran sampah terdekat di DKI Jakarta: bank sampah, dropbox e-waste,
collection point B3, dan TPS. Pengguna memotret sampahnya atau mencari jenisnya dari 58 jenis sampah,
lalu jarak ke lokasi yang sesuai dihitung dengan rumus Haversine.

Dibuat sebagai Capstone Project Program Studi Informatika, Universitas Mercu Buana.
Aplikasi: https://ecodrop-rafah.streamlit.app

Sejak 25 Desember 2026 foto dikenali dengan OpenCLIP ViT-L/14. Versi sebelumnya, yang memakai ViT-B/32, disimpan
di cabang [`versi-vit-b32`](https://github.com/rafa1203/ecodrop/tree/versi-vit-b32).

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
deskripsinya dari dataset Kaggle
[`rafahwildan/ecodrop-vit-l14-int8`](https://www.kaggle.com/datasets/rafahwildan/ecodrop-vit-l14-int8),
lalu mengecek SHA-256-nya. Kedua berkas dibuat dengan langkah pada `tools/siapkan_model.py` dari bobot
OpenCLIP `ViT-L-14` `datacomp_xl_s13b_b90k` (lisensi MIT).

## Data

3.127 lokasi dari e-Bank Sampah Jakarta, portal e-waste, dan layer TPS di Jakarta Satu milik Dinas
Lingkungan Hidup Provinsi DKI Jakarta (diakses 17 November 2026), tanpa Kepulauan Seribu.
Daftar 58 jenis sampah (`data/jenis_sampah.csv`) disusun dari Instruksi Gubernur DKI Jakarta Nomor 5
Tahun 2026 dan Portal E-Waste DLH DKI.

## Pengenalan foto

Foto dikenali secara *zero-shot* dengan OpenCLIP ViT-L/14 (DataComp) yang diringkas ke int8: tiap jenis sampah
diwakili beberapa deskripsi teks (`model/prompt_jenis.csv`), dan aplikasi menampilkan tiga jenis yang paling mirip
untuk dipilih pengguna. Jenis teratas langsung dipilih hanya bila peluangnya minimal 0,6 **dan** saran kedua
mengarah ke tempat setor yang sama; selain itu pengguna diminta memilih.

Hasil uji terakhir (25 Desember 2026), tanpa melatih model:

| Foto uji | Jumlah foto | Jenis benar di tiga saran | Tempat setor benar | Langsung dipilih | Benar dari yang dipilih |
|---|---|---|---|---|---|
| 58 jenis sampah | 1.477 | 98,4% | 95,6% | 60,7% | 99,3% |
| TrashNet, TrashIVL, E-Waste Vision | 2.497 | 93,5% | 87,9% | 54,8% | 95,8% |
| Potongan foto TACO | 642 | 78,0% | 75,4% | 36,8% | 92,4% |
| *Pembanding: model sebelumnya (ViT-B/32) pada 2.497 foto yang sama* | 2.497 | 87,8% | 80,1% | 44,9% | 95,3% |

Rinciannya ada di `pengujian/hasil/`: `ringkasan_uji_58_jenis.txt`, `ringkasan_uji_foto.txt`, dan
`ringkasan_analisis_ambang.txt`.

Sebagian besar foto 58 jenis rapi karena berasal dari dataset dan toko online, dan jumlahnya hanya 10 sampai 30 per
jenis, jadi hasil pada foto sampah rumah tangga bisa lebih rendah. Jenis yang masih lemah adalah pakaian dan kain
(tempat setor benar 50,0%), plastik kemasan lain (70,6%), dan puntung rokok (76,7%).

Kartu model aslinya membatasi cakupan model ini untuk penelitian, bukan untuk layanan yang sudah beroperasi. EcoDrop
adalah prototipe penelitian, sehingga hasil foto tetap perlu diperiksa pengguna.
