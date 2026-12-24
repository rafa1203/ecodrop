"""
Menyiapkan model pengenalan foto EcoDrop (dijalankan sekali, bukan oleh aplikasi). Tidak ada model yang dilatih.

  1. Mengunduh bobot OpenCLIP ViT-L/14 DataComp (datacomp_xl_s13b_b90k, lisensi MIT).
  2. Menghitung vektor teks: tiap deskripsi di model/prompt_jenis.csv dipasangkan dengan empat
     templat kalimat, diubah oleh encoder teks CLIP, lalu dirata-ratakan per deskripsi
     (teks_vit_l14.npy, satu baris per deskripsi, berurutan per jenis). Skor sebuah jenis adalah
     kemiripan tertinggi di antara deskripsinya.
  3. Mengekspor encoder gambar ke ONNX, lalu mengkuantisasi bobot MatMul ke int8 per kanal agar
     berkasnya sekitar empat kali lebih kecil dan inferensi di CPU lebih cepat. Rentang bobot
     dipersempit (reduce_range) agar hasilnya sama di CPU dengan atau tanpa instruksi VNNI.
  4. Menulis konfigurasi.json (ukuran input, normalisasi, urutan kode, skala logit, serta alamat dan
     SHA-256 kedua berkas).

Berkas yang dipakai aplikasi sekarang dibuat dengan langkah ini di Kaggle pada 25 Desember 2026.
Bila model/prompt_jenis.csv atau data/jenis_sampah.csv diubah: jalankan skrip ini, unggah kedua berkas ke
dataset Kaggle dengan nama visual.onnx dan teks.npy, simpan konfigurasi.json yang baru, lalu ulangi pengujian.

Butuh: torch, open_clip_torch, onnx, onnxruntime, onnxscript, pandas.
Jalankan dari folder utama:  python tools/siapkan_model.py
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import open_clip
from onnxruntime.quantization import QuantType, quantize_dynamic

AKAR = Path(__file__).resolve().parent.parent
TEMPLAT = ["a photo of {}.", "a close-up photo of {}.", "a photo of {} thrown away as trash.",
           "a low quality photo of {}."]

ap = argparse.ArgumentParser()
ap.add_argument("--arch", default="ViT-L-14")
ap.add_argument("--bobot", default="datacomp_xl_s13b_b90k")
ap.add_argument("--keluar", default=str(AKAR / "model"))
ap.add_argument("--alamat", help="alamat unduhan dataset Kaggle",
                default="https://www.kaggle.com/api/v1/datasets/download/rafahwildan/ecodrop-vit-l14-int8")
a = ap.parse_args()
keluar = Path(a.keluar)
keluar.mkdir(parents=True, exist_ok=True)

torch.manual_seed(0)
model, _, pre = open_clip.create_model_and_transforms(a.arch, pretrained=a.bobot or None)
model.eval()
ukuran = model.visual.image_size
ukuran = ukuran[0] if isinstance(ukuran, (tuple, list)) else ukuran

# 1) vektor teks per jenis
tok = open_clip.get_tokenizer(a.arch)
jenis = pd.read_csv(AKAR / "data" / "jenis_sampah.csv", encoding="utf-8-sig")
prompt = pd.read_csv(AKAR / "model" / "prompt_jenis.csv").set_index("kode")
assert set(jenis.kode) == set(prompt.index), "Kode di prompt_jenis.csv harus sama dengan jenis_sampah.csv"
vektor, awal = [], []
with torch.no_grad():
    for k in jenis.kode:
        awal.append(len(vektor))
        for d in prompt.loc[k, "prompt_en"].split("|"):
            f = model.encode_text(tok([t.format(d) for t in TEMPLAT]))
            f = (f / f.norm(dim=-1, keepdim=True)).mean(0)
            vektor.append((f / f.norm()).numpy())
berkas_teks = keluar / "teks_vit_l14.npy"
np.save(berkas_teks, np.array(vektor, dtype=np.float32))


# 2) encoder gambar -> ONNX (keluaran sudah dinormalisasi panjangnya)
class EncoderGambar(torch.nn.Module):
    def __init__(self, visual):
        super().__init__()
        self.visual = visual

    def forward(self, x):
        f = self.visual(x)
        return f / f.norm(dim=-1, keepdim=True)


fp32 = keluar / "visual_fp32.onnx"
torch.onnx.export(EncoderGambar(model.visual), torch.randn(1, 3, ukuran, ukuran), str(fp32),
                  input_names=["pixel"], output_names=["emb"],
                  dynamic_axes={"pixel": {0: "n"}, "emb": {0: "n"}}, opset_version=17, dynamo=False)
berkas_onnx = keluar / "visual_vit_l14.onnx"
quantize_dynamic(str(fp32), str(berkas_onnx), weight_type=QuantType.QInt8, per_channel=True,
                 reduce_range=True, op_types_to_quantize=["MatMul"])
fp32.unlink()

normalisasi = pre.transforms[-1]
konfigurasi = {
    "model": f"OpenCLIP {a.arch}, bobot {a.bobot} (DataComp)",
    "ukuran": int(ukuran),
    "mean": [float(x) for x in normalisasi.mean],
    "std": [float(x) for x in normalisasi.std],
    "skala_logit": round(float(model.logit_scale.exp().item()), 4),
    "templat": TEMPLAT,
    "kode": list(jenis.kode),
    "awal_deskripsi": awal,
}
for bagian, berkas, nama in (("onnx", berkas_onnx, "visual.onnx"), ("teks", berkas_teks, "teks.npy")):
    konfigurasi[f"berkas_{bagian}"] = berkas.name
    konfigurasi[f"url_{bagian}"] = f"{a.alamat}/{nama}"
    konfigurasi[f"sha256_{bagian}"] = hashlib.sha256(berkas.read_bytes()).hexdigest()
    print(berkas.name, f"{berkas.stat().st_size / 1e6:.1f} MB", konfigurasi[f"sha256_{bagian}"])
(keluar / "konfigurasi.json").write_text(json.dumps(konfigurasi, indent=1, ensure_ascii=False), encoding="utf-8")
