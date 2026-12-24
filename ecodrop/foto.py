"""
Pengenalan jenis sampah dari foto secara zero-shot dengan CLIP.

Cara kerja:
  1. Setiap jenis dari 58 jenis sampah EcoDrop diberi beberapa deskripsi teks berbahasa Inggris
     sesuai contoh bendanya (model/prompt_jenis.csv). Tiap deskripsi diubah menjadi vektor oleh
     encoder teks CLIP (model/teks_vit_l14.npy). Langkah ini dikerjakan sekali saat model disiapkan
     (tools/siapkan_model.py), jadi aplikasi tidak memerlukan encoder teks.
  2. Foto pengguna diubah menjadi vektor oleh encoder gambar CLIP (berkas ONNX).
  3. Skor tiap jenis adalah kemiripan kosinus tertinggi antara foto dan deskripsi-deskripsi jenis
     itu. Skor dikalikan skala logit model lalu diubah menjadi peluang dengan softmax. Tiga jenis
     dengan peluang tertinggi ditampilkan sebagai saran, dan pengguna memilih atau mengonfirmasi
     jenis yang benar.

Model: OpenCLIP (Ilharco dkk., 2021) ViT-L/14 yang dilatih pada DataComp (Gadre dkk., 2023). Encoder
gambarnya diringkas ke int8 dan dijalankan dengan ONNX Runtime, sehingga aplikasi tidak memerlukan
PyTorch. Sampai 24 Desember 2026 aplikasi memakai ViT-B/32 (lihat cabang versi-vit-b32).
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import os
import shutil
import tempfile
import time
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

FOLDER_MODEL = Path(__file__).resolve().parent.parent / "model"


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blok in iter(lambda: f.read(1 << 20), b""):
            h.update(blok)
    return h.hexdigest()


def _unduh_sekali(url, tujuan, sha256):
    """Unduh satu berkas ke tujuan. Berkas dipakai hanya bila SHA-256-nya cocok.

    Kaggle dapat mengirim berkas dalam bentuk zip. Dalam hal itu isinya dibuka dulu, baru dicek."""
    sementara = []

    def berkas_sementara():
        fd, nama = tempfile.mkstemp(dir=tujuan.parent, suffix=".unduh")
        os.close(fd)
        sementara.append(nama)
        return nama

    try:
        hasil = berkas_sementara()
        permintaan = urllib.request.Request(url, headers={"User-Agent": "EcoDrop"})
        with urllib.request.urlopen(permintaan, timeout=60) as sumber, open(hasil, "wb") as keluar:
            shutil.copyfileobj(sumber, keluar, 1 << 20)
        if zipfile.is_zipfile(hasil):
            with zipfile.ZipFile(hasil) as z:
                isi = [n for n in z.namelist() if not n.endswith("/")]
                if len(isi) != 1:
                    raise RuntimeError("Isi berkas zip model tidak sesuai.")
                dibuka = berkas_sementara()
                with z.open(isi[0]) as sumber, open(dibuka, "wb") as keluar:
                    shutil.copyfileobj(sumber, keluar, 1 << 20)
            os.remove(hasil)
            hasil = dibuka
        if _sha256(hasil) != sha256:
            raise RuntimeError("Berkas model yang diunduh tidak cocok (SHA-256 berbeda).")
        os.replace(hasil, tujuan)
    finally:
        for nama in sementara:
            if os.path.exists(nama):
                os.remove(nama)


def _unduh(url, tujuan, sha256, percobaan=4):
    """Unduh berkas, dan coba lagi bila gagal. Kaggle dapat menolak sementara (kode 429) saat ramai."""
    for ke in range(percobaan):
        try:
            return _unduh_sekali(url, tujuan, sha256)
        except Exception:
            if ke == percobaan - 1:
                raise
            time.sleep(3 * 2 ** ke)  # 3, 6, lalu 12 detik


def pastikan_berkas_model(folder_model=FOLDER_MODEL):
    """Pastikan encoder gambar (ONNX) dan vektor teks tersedia. Berkas yang belum ada diunduh dari
    alamat di konfigurasi.json, lalu SHA-256-nya dicek. Mengembalikan (berkas ONNX, berkas teks)."""
    folder_model = Path(folder_model)
    cfg = json.loads((folder_model / "konfigurasi.json").read_text(encoding="utf-8"))
    hasil = []
    for bagian in ("onnx", "teks"):
        tujuan = folder_model / cfg[f"berkas_{bagian}"]
        if not (tujuan.exists() and _sha256(tujuan) == cfg[f"sha256_{bagian}"]):
            _unduh(cfg[f"url_{bagian}"], tujuan, cfg[f"sha256_{bagian}"])
        hasil.append(tujuan)
    return tuple(hasil)


def _kembalikan_memori():
    """Kembalikan memori sisa pemuatan model ke sistem (hanya berlaku di Linux). Memori server Streamlit
    terbatas, sedangkan pemuatan model ini memakai memori sementara yang besar."""
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):
        pass


class PengenalFoto:
    def __init__(self, folder_model=FOLDER_MODEL, threads=2):
        import onnxruntime as ort

        folder_model = Path(folder_model)
        self.cfg = json.loads((folder_model / "konfigurasi.json").read_text(encoding="utf-8"))
        self.kode = list(self.cfg["kode"])
        berkas_onnx, berkas_teks = pastikan_berkas_model(folder_model)
        self.teks = np.load(berkas_teks).astype(np.float32)
        self.awal = np.array(self.cfg["awal_deskripsi"], dtype=np.int64)  # baris pertama tiap jenis
        if len(self.awal) != len(self.kode) or self.awal[-1] >= len(self.teks):
            raise ValueError("Konfigurasi deskripsi tidak cocok dengan berkas vektor teks.")
        self.mean = np.array(self.cfg["mean"], dtype=np.float32)[:, None, None]
        self.std = np.array(self.cfg["std"], dtype=np.float32)[:, None, None]

        opsi = ort.SessionOptions()
        opsi.intra_op_num_threads = threads
        self.sesi = ort.InferenceSession(str(berkas_onnx), opsi, providers=["CPUExecutionProvider"])
        _kembalikan_memori()

    def praproses(self, gambar):
        """Sama dengan praproses CLIP: sisi terpendek diubah ke ukuran input (bikubik), potong tengah,
        lalu normalisasi per kanal."""
        n = self.cfg["ukuran"]
        g = ImageOps.exif_transpose(gambar).convert("RGB")  # foto ponsel sering diputar lewat EXIF
        w, h = g.size
        s = n / min(w, h)
        g = g.resize((max(n, round(w * s)), max(n, round(h * s))), Image.BICUBIC)
        w, h = g.size
        kiri, atas = int(round((w - n) / 2.0)), int(round((h - n) / 2.0))
        g = g.crop((kiri, atas, kiri + n, atas + n))
        x = np.asarray(g, dtype=np.float32).transpose(2, 0, 1) / 255.0
        return ((x - self.mean) / self.std)[None]

    def peluang(self, gambar):
        """Peluang tiap jenis (array sepanjang jumlah kode, berjumlah 1)."""
        emb = self.sesi.run(None, {"pixel": self.praproses(gambar)})[0][0]
        skor = np.maximum.reduceat(self.teks @ emb, self.awal)  # kemiripan tertinggi per jenis
        logit = self.cfg["skala_logit"] * skor
        p = np.exp(logit - logit.max())
        return p / p.sum()

    def kenali(self, gambar, k=3):
        """k jenis dengan peluang tertinggi: [{"kode": "AN05", "peluang": 0.83}, ...]"""
        p = self.peluang(gambar)
        urut = np.argsort(-p)[:k]
        return [{"kode": self.kode[i], "peluang": round(float(p[i]), 4)} for i in urut]
