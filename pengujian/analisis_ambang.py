"""
Analisis ambang confidence dan aturan konfirmasi tujuan dari hasil uji foto (bagian uji).

Membaca pengujian/hasil/hasil_uji_foto.csv (keluaran uji_foto.py), lalu menghitung:
  1. untuk ambang 0,30 sampai 0,90: persentase foto yang langsung terpilih, serta ketepatan jenis dan
     tujuan pada foto yang langsung terpilih;
  2. perbandingan aturan lama (peluang teratas >= ambang) dengan aturan iterasi keempat
     (peluang teratas >= ambang DAN saran kedua mengarah ke kelompok tujuan yang sama).
Jalankan: python pengujian/analisis_ambang.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

AKAR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(AKAR))
from ecodrop.rekomendasi import AMBANG_CONFIDENCE, MesinRekomendasi, kelompok_tujuan  # noqa: E402

OUT = AKAR / "pengujian" / "hasil"
KELOMPOK_BENAR = {"bank sampah": "bank_sampah", "e-waste/B3": "ewaste_b3", "TPS": "tps",
                  "tanpa lokasi": "tanpa_lokasi"}


def main():
    m = MesinRekomendasi()
    d = pd.read_csv(OUT / "hasil_uji_foto.csv", encoding="utf-8-sig")
    u = d[d.bagian == "uji"].copy()
    g = lambda k: kelompok_tujuan(m.jenis[k]["jenis_lokasi"])  # noqa: E731
    u["k1"], u["k2"] = u.saran_1.map(g), u.saran_2.map(g)
    u["kb"] = u.tujuan_benar.map(KELOMPOK_BENAR)

    baris = []
    for a in np.round(np.arange(0.30, 0.901, 0.05), 2):
        x = u[u.peluang_1 >= a]
        baris.append({"ambang": a, "persen_langsung_terpilih": len(x) / len(u) * 100,
                      "persen_jenis_benar": x.top1_benar.mean() * 100,
                      "persen_tujuan_benar": (x.k1 == x.kb).mean() * 100})
    tabel = pd.DataFrame(baris)
    tabel.to_csv(OUT / "analisis_ambang.csv", index=False, encoding="utf-8-sig")

    def ringkas(nama, otomatis):
        x = u[otomatis]
        salah = x.k1 != x.kb
        return (f"{nama}: langsung terpilih {otomatis.mean():.1%}, tujuan benar {1 - salah.mean():.1%}, "
                f"salah tujuan lolos {salah.sum()}, anorganik ke TPS {((x.kb == 'bank_sampah') & (x.k1 == 'tps')).sum()}, "
                f"sampah elektronik salah arah {((x.kb == 'ewaste_b3') & (x.k1 != 'ewaste_b3')).sum()}")

    atas = u.peluang_1 >= AMBANG_CONFIDENCE
    teks = [f"Analisis ambang dan aturan konfirmasi tujuan (bagian uji, {len(u)} foto)", "",
            tabel.round(1).to_string(index=False), "",
            ringkas(f"Aturan lama (peluang >= {AMBANG_CONFIDENCE})", atas),
            ringkas("Aturan iterasi 4 (peluang >= ambang dan saran 1-2 setujuan)", atas & (u.k1 == u.k2)),
            ringkas("Pembanding: ambang 0,8 saja", u.peluang_1 >= 0.8)]
    (OUT / "ringkasan_analisis_ambang.txt").write_text("\n".join(teks), encoding="utf-8")
    print("\n".join(teks))


if __name__ == "__main__":
    main()
