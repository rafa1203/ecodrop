"""
Mengunduh foto uji publik dan menyusunnya untuk pengujian/uji_foto.py.

Foto yang diambil persis sama dengan pengujian/data_uji_foto/daftar_semua.txt (3.557 foto):
  trashnet/   TrashNet, github.com/garythung/trashnet
  trashivl/   TrashIVL, github.com/0815LHL/TrashIVL
  ewaste/     E-Waste Vision Dataset, github.com/NifulIslam/EWasteNet-A-Two-Stream-DeiT-Approach-for-E-Waste-Classification

Butuh git dan internet.
Jalankan dari folder utama:  python pengujian/siapkan_data_uji.py data_uji
"""

import re
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

DAFTAR = Path(__file__).resolve().parent / "data_uji_foto" / "daftar_semua.txt"
TRASHNET = "https://raw.githubusercontent.com/garythung/trashnet/master/data/dataset-resized.zip"
REPO = {"trashivl": ("https://github.com/0815LHL/TrashIVL", ""),
        "ewaste": ("https://github.com/NifulIslam/EWasteNet-A-Two-Stream-DeiT-Approach-for-E-Waste-Classification",
                   "dataset/")}


def git(*perintah, masukan=None):
    subprocess.run(["git", *perintah], input=masukan, text=True, check=True)


def main(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    daftar = [b for b in DAFTAR.read_text(encoding="utf-8").splitlines() if b]

    if not (folder / "trashnet").exists():
        berkas = folder / "trashnet.zip"
        urllib.request.urlretrieve(TRASHNET, berkas)
        with zipfile.ZipFile(berkas) as z:
            z.extractall(folder / "_tn", [n for n in z.namelist()
                                          if n.startswith("dataset-resized/") and n.endswith(".jpg")])
        (folder / "_tn" / "dataset-resized").rename(folder / "trashnet")

    for nama, (url, dalam) in REPO.items():
        if (folder / nama).exists():
            continue
        klon = folder / f"_{nama}"  # hanya foto yang ada di daftar yang diunduh, bukan seluruh repositori
        git("clone", "-q", "--depth", "1", "--filter=blob:none", "--no-checkout", url, str(klon))
        pola = ["/" + re.sub(r"([\\*?\[\]!#])", r"\\\1", dalam + b[len(nama) + 1:])
                for b in daftar if b.startswith(nama + "/")]
        git("-C", str(klon), "sparse-checkout", "set", "--no-cone", "--stdin", masukan="\n".join(pola))
        git("-C", str(klon), "checkout", "-q")
        (klon / dalam if dalam else klon).rename(folder / nama)

    hilang = [b for b in daftar if not (folder / b).exists()]
    print(f"{len(daftar) - len(hilang)} dari {len(daftar)} foto siap di {folder}")
    if hilang:
        sys.exit("Foto yang belum ada: " + ", ".join(hilang[:5]))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data_uji")
