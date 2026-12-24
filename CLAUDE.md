# EcoDrop — konteks proyek

Capstone Project individu Rafah Wildan (Informatika, Universitas Mercu Buana).
Judul: "EcoDrop: Sistem Rekomendasi Lokasi Penyetoran Sampah Terdekat di DKI Jakarta Berdasarkan Hasil
Klasifikasi Sampah Menggunakan Metode Haversine". Laporan bersifat individu; jangan menyebut kelompok,
anggota kelompok lain, atau aplikasi Flutter.

Gunakan bahasa Indonesia untuk antarmuka, komentar kode, dan penjelasan.

## Cara kerja sistem

1. Masukan jenis sampah: kode salah satu dari 58 jenis EcoDrop (`data/jenis_sampah.csv`, mis. AN05) atau
   salah satu dari 12 label umum Garbage Classification (`data/aturan_label.csv`, untuk model 12 kelas),
   beserta confidence 0–1. Pilihan manual memakai confidence 1,0.
2. Pengenalan foto (`ecodrop/foto.py`): zero-shot OpenCLIP ViT-L/14 (DataComp) sejak 25 Desember 2026; versi
   ViT-B/32 ada di cabang `versi-vit-b32`. Encoder gambar ONNX int8 (`model/visual_vit_l14.onnx`, 309 MB) dan
   vektor 184 deskripsi teks (`model/teks_vit_l14.npy`; urutan per jenis, baris awal tiap jenis di
   `konfigurasi.json` › `awal_deskripsi`) diunduh dari dataset Kaggle `rafahwildan/ecodrop-vit-l14-int8`
   lalu dicek SHA-256-nya. Skor jenis = kemiripan kosinus tertinggi di antara
   deskripsinya × skala logit, lalu softmax. Aplikasi menampilkan tiga saran; saran pertama langsung dipilih
   hanya bila peluangnya ≥ 0,6 dan saran kedua berada di kelompok tujuan yang sama (`kelompok_tujuan`:
   bank_sampah, ewaste_b3, tps, tanpa_lokasi). Aturan ini (iterasi 4) ada di
   `MesinRekomendasi.perlu_konfirmasi_foto(saran)` dan dipakai app.py serta `POST /ecodrop/kenali-foto`
   (atribut `perlu_konfirmasi`, `alasan_konfirmasi`: `di_bawah_ambang` atau `tujuan_berbeda`).
3. Jika confidence < 0,6 dan belum dikonfirmasi, status `perlu_konfirmasi` (lokasi belum ditampilkan).
4. Jenis dipetakan ke jenis lokasi: anorganik -> bank_sampah; e-waste kecil -> dropbox_ewaste dan
   collection_point_b3; e-waste besar dan B3 -> collection_point_b3; residu dan obat -> tps;
   organik, tekstil, jelantah, puing, furnitur -> tanpa lokasi (hanya pesan arahan).
5. Lokasi disaring sesuai jenis, jarak Haversine (R = 6371 km) dihitung tervektorisasi dengan NumPy,
   lalu diambil k terdekat (bawaan 5, maksimal 20, opsional radius_km).
6. Keluaran tiap lokasi: urutan, id, nama, jenis_lokasi, jenis_lokasi_nama, jarak_km, jarak_m, latitude,
   longitude, alamat, kelurahan, kecamatan, kota, keterangan, jam_buka, akurasi ("tepat"/"perkiraan"),
   url_rute. Antarmuka memakai tautan pin koordinat Google Maps. Ada peringatan bila pengguna di luar DKI.
7. Status: `ok`, `perlu_konfirmasi`, `tanpa_lokasi`, `tidak_ditemukan`.

## Struktur

- `ecodrop/haversine.py` — `haversine_km`, `haversine_km_vektor`.
- `ecodrop/rekomendasi.py` — `MesinRekomendasi(path_lokasi=None, path_aturan=None, path_jenis=None)` dengan
  `daftar_label()`, `daftar_jenis()`, `aturan_untuk(label)`,
  `cari_terdekat(lat, lon, jenis_lokasi, top_k=5, radius_km=None)`,
  `rekomendasi(label, confidence, lat, lon, top_k=5, radius_km=None, dikonfirmasi=False)`.
  Konstanta: `AMBANG_CONFIDENCE = 0.6`, `TOP_K_MAKS = 20`, `BATAS_DKI`.
- `ecodrop/foto.py` — `PengenalFoto().kenali(gambar_PIL, k=3)` -> `[{"kode", "peluang"}]`. Tanpa PyTorch.
- `ecodrop/api.py` — FastAPI, router prefix `/ecodrop`: `GET /kesehatan`, `GET /label`, `GET /jenis`,
  `POST /rekomendasi`, `POST /kenali-foto` (multipart, field `foto`), `GET /lokasi-terdekat`.
- `app.py` — antarmuka Streamlit (iterasi 3, aturan konfirmasi tujuan pada iterasi 4): unggah/potret foto ->
  tiga saran, kotak pencarian 58 jenis,
  GPS/peta/koordinat, hasil berupa peta dan kartu lokasi. Paket Streamlit dikunci versinya.
- `model/` — `prompt_jenis.csv` (deskripsi bahasa Inggris per jenis) dan `konfigurasi.json` (alamat dan
  SHA-256 berkas model). Berkas `.onnx` dan `teks_vit_l14.npy` diunduh aplikasi, tidak masuk git.
- `tools/siapkan_model.py` — membuat kedua berkas model dan `konfigurasi.json` dari bobot OpenCLIP (butuh
  torch, open_clip_torch, onnx). Bila `prompt_jenis.csv` atau `jenis_sampah.csv` diubah, jalankan skrip ini,
  unggah kedua berkas ke dataset Kaggle, simpan `konfigurasi.json` yang baru, lalu ulangi pengujian.
- `.github/workflows/uji-model-foto.yml` — dijalankan manual: 34 tes, black-box, uji foto publik, dan analisis
  ambang dengan berkas model yang sebenarnya; hasilnya di-commit ke `pengujian/hasil/`.
- `data/lokasi_ecodrop.csv` — 3.127 lokasi (bank sampah 1.923, dropbox e-waste 34, collection point B3 51,
  TPS 1.119) dari tiga platform DLH DKI Jakarta; tanpa Kepulauan Seribu.
- `data/jenis_sampah.csv` — 58 jenis: kode, nama, contoh, kelompok, jenis_lokasi, pesan, dasar, perlu_dicek.
- `tests/` — pytest (34 tes). Jalankan: `pytest -q`.
- `pengujian/` — black-box 28 skenario (BB-27/BB-28 untuk konfirmasi tujuan, memakai gambar PNG), akurasi Haversine vs geodesik WGS84 (pyproj), waktu respons
  (`jalankan_pengujian.py`); akurasi foto (`siapkan_data_uji.py data_uji` lalu `uji_foto.py data_uji`, daftar foto di `data_uji_foto/`,
  bagian pengembangan 30% untuk menyusun deskripsi, angka laporan dari bagian uji 70%); pengaruh ambang
  dan aturan konfirmasi tujuan (`analisis_ambang.py`, dari `hasil/hasil_uji_foto.csv`); hasil uji 58 jenis
  (`hasil/uji_58_jenis.csv`, dijalankan di Kaggle, fotonya tidak masuk repositori).

Jangan mengubah isi `data/` dan logika `ecodrop/` tanpa alasan; hasil pengujian di laporan bergantung
padanya. Jika logika diubah, jalankan ulang `pytest` dan skrip pengujian.

## Hasil pengujian foto (25 Desember 2026, ONNX int8 reduce_range)

Foto 58 jenis (1.477 foto): top-1 90,0%, top-3 98,4%, tujuan 95,6%; langsung terpilih 60,7% dengan tujuan benar
99,3%. Jenis terlemah: TK01 50,0%, AN11 70,6%, RS08 76,7%. Fotonya kebanyakan rapi dan hanya 10-30 per jenis.
Foto publik (bagian uji, 2.497 foto): TrashNet (tingkat bahan) top-1 80,7%, top-3 92,3%, tujuan 85,0%; TrashIVL (tingkat jenis)
top-1 82,8%, top-3 94,8%, tujuan 93,0%; E-Waste Vision top-1 94,3%, top-3 98,3%, tujuan 96,8%.
Gabungan: top-1 82,9%, top-3 93,5%, tujuan 87,9%.
Aturan konfirmasi tujuan: foto yang langsung terpilih 54,8% (tanpa aturan ini 81,1%), ketepatan
tujuannya 95,8% (tanpa aturan ini 91,2%), kesalahan tujuan yang lolos 58 foto (tanpa aturan ini 178).
Versi penuh (fp32) hampir sama: tujuan 95,6% pada foto 58 jenis dan 87,7% pada foto publik.
Pembanding ViT-B/32 int8 (model aplikasi sebelumnya) pada foto publik: top-1 68,6%, top-3 87,8%, tujuan 80,1%.
ViT-L/14 lebih akurat, tetapi berkasnya sekitar tiga kali lebih besar (309 MB) dan lebih lambat: 0,13 detik per
foto di server GitHub dan 0,5-1 detik di CPU Kaggle (ViT-B/32 17 ms), dengan RAM proses sekitar 620 MB.
Kuantisasi int8 memakai reduce_range agar perhitungan tidak meluap di CPU tanpa VNNI (mis. server Streamlit).
Hasil per foto bisa sedikit berbeda antarmesin/versi pustaka, tetapi akurasi gabungan berubah kurang dari 1
poin persen.

## Rencana berikutnya

Uji SUS (rencana 20 responden, target rata-rata ≥ 68), demonstrasi kepada dosen pembimbing, uji coba di
iPhone 15, dan uji foto lapangan untuk jenis yang belum tercakup dataset publik. Laporan Bab I–V sudah
ditulis; hasil SUS dimasukkan ke Subbab 4.4, 4.5.5, Bab V, dan lampiran setelah survei.
