"""
Aplikasi Dimensi Metrik pada Penempatan Sensor Kebakaran
di Kawasan Kampus Universitas Andalas

Tahapan komputasi:
1. Konstruksi Graf (simpul, sisi, keterhubungan, simpul daun/pendant)
2. Perhitungan Matriks Jarak (BFS) dan Diameter Graf
3. Penentuan Batas Atas (validasi himpunan pembeda W1-W5)
4. Penentuan Batas Bawah (Dimensi Metrik Fraksional melalui LP)
5. Verifikasi Dimensi Metrik (Integer Linear Programming / ILP)
6. Penentuan Dimensi Metrik, Basis Metrik, Simpul Prioritas, dan Ilustrasi r(R | W1)
"""

from collections import defaultdict, deque
import csv
import math
import time

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linprog, milp
from scipy.sparse import csr_matrix


# ============================================================
# KONFIGURASI KELUARAN
# ============================================================

JEDA = 0.05                           # Jeda (detik) antarbaris ringkasan
JEDA_TABEL = 0.01                     # Jeda (detik) antarbaris tabel representasi
LEBAR = 72                            # Lebar garis pembatas pada keluaran konsol
TAMPILKAN_DETAIL_REPRESENTASI = False # True = cetak tabel representasi 258 simpul
EKSPOR_DATA_CSV = False               # True = ekspor matriks_ketetanggaan.csv & daftar_sisi.csv


# ============================================================
# DATA PRIMER GRAF KAWASAN KAMPUS UNIVERSITAS ANDALAS
# ============================================================

# Daftar 258 simpul (gedung dan lantai)
# Konvensi: tanpa angka = lantai 1, angka 1 = lantai 2, angka 2 = lantai 3, dst.
DAFTAR_SIMPUL = [
    # AA-AH : Asrama Mahasiswa
    "AA", "AA1", "AA2", "AA3",
    "AB", "AB1", "AB2", "AB3", "AB4",
    "AC", "AC1", "AC2", "AC3",
    "AD", "AD1", "AD2", "AD3", "AD4",
    "AE", "AE1", "AE2", "AE3",
    "AF", "AF1", "AF2", "AF3", "AF4",
    "AG", "AG1", "AG2", "AG3", "AG4",
    "AH", "AH1", "AH2",

    # ADA : Rusun Nakes, ADB : Rusun ASN
    "ADA", "ADA1", "ADA2", "ADA3",
    "ADB", "ADB1", "ADB2",

    # AR : Gedung Serbaguna Pertamina
    "AR", "AR1",

    # AU : Auditorium
    "AU", "AU1",

    # BC : Business Center
    "BC", "BC1",

    # BK : Bank
    "BK", "BK1",

    # CFA : Barak DPR, CFB : Cafe Uniang Abak, CFC : Unand Co-Workspace
    "CFA",
    "CFB",
    "CFC",

    # CH : Convention Hall
    "CH", "CH1",

    # EBA-EBD : Fakultas Ekonomi dan Bisnis
    "EBA", "EBA1",
    "EBB", "EBB1", "EBB2",
    "EBC", "EBC1", "EBC2",
    "EBD",

    # FA-FB : Fakultas Farmasi dan Masjid Adz-Dzikra
    "FA", "FA1", "FA2",
    "FB",

    # FU : Gedung Futsal
    "FU",

    # GA-GJ : Gedung Kuliah A-J
    "GA", "GA1",
    "GB", "GB1",
    "GC", "GC1", "GC2",
    "GD", "GD1",
    "GE", "GE1",
    "GF", "GF1", "GF2",
    "GG", "GG1", "GG2",
    "GH", "GH1",
    "GI", "GI1", "GI2",
    "GJ", "GJ1", "GJ2",

    # HA-HF : Fakultas Hukum
    "HA", "HA1",
    "HB", "HB1", "HB2",
    "HC",
    "HD",
    "HE", "HE1",
    "HF", "HF1",

    # IBA-IBC : Fakultas Ilmu Budaya
    "IBA", "IBA1",
    "IBB", "IBB1", "IBB2",
    "IBC",

    # KA-KE : Fakultas Kedokteran
    "KA", "KA1", "KA2", "KA3",
    "KB", "KB1", "KB2", "KB3",
    "KC", "KC1", "KC2", "KC3",
    "KD", "KD1",
    "KE",

    # KLI : Klinik Medika Andalas
    "KLI",

    # KEP : Fakultas Keperawatan
    "KEP", "KEP1", "KEP2", "KEP3",

    # LS : Laboratorium Sentral
    "LS", "LS1", "LS2",

    # MA-MJ : Kawasan FMIPA, FKM, dan LPPM
    "MA", "MA1",
    "MB", "MB1", "MB2",
    "MC", "MC1", "MC2",
    "MD",
    "ME", "ME1", "ME2",
    "MF", "MF1", "MF2",
    "MG", "MG1", "MG2",
    "MH", "MH1", "MH2",
    "MI", "MI1",
    "MJ",

    # MNI : Masjid Nurul Ilmi
    "MNI", "MNI1",

    # PA-PJ : Fakultas Pertanian dan Fakultas Teknologi Pertanian
    "PA", "PA1", "PA2",
    "PB", "PB1", "PB2",
    "PC", "PC1",
    "PD", "PD1", "PD2",
    "PE", "PE1", "PE2",
    "PF", "PF1", "PF2",
    "PG", "PG1",
    "PH",
    "PI", "PI1", "PI2",
    "PJ",

    # PKM : Pusat Kegiatan Mahasiswa
    "PKM", "PKM1",

    # POM : SPBU
    "POM",

    # PR : Perpustakaan
    "PR", "PR1", "PR2", "PR3", "PR4", "PR5",

    # PSA-PSB : Pascasarjana dan Queen Cafe
    "PSA", "PSA1", "PSA2",
    "PSB",

    # PTA-PTH : Fakultas Peternakan
    "PTA", "PTA1",
    "PTB", "PTB1", "PTB2",
    "PTC", "PTC1", "PTC2",
    "PTD", "PTD1", "PTD2",
    "PTE",
    "PTF", "PTF1",
    "PTG", "PTG1",
    "PTH",

    # R : Rektorat
    "R", "R1", "R2", "R3",

    # RS : RS Unand
    "RS", "RS1", "RS2",

    # SPA-SPF : Fakultas Ilmu Sosial dan Ilmu Politik
    "SPA", "SPA1",
    "SPB", "SPB1", "SPB2",
    "SPC",
    "SPD",
    "SPE", "SPE1", "SPE2",
    "SPF", "SPF1",

    # TA-TI : Fakultas Teknik
    "TA", "TA1", "TA2", "TA3",
    "TB",
    "TC", "TC1",
    "TD", "TD1",
    "TE",
    "TF", "TF1", "TF2",
    "TG", "TG1", "TG2",
    "TH", "TH1",
    "TI", "TI1", "TI2",

    # TFM : Tefa Mart
    "TFM", "TFM1",

    # TIN : Fakultas Teknologi Informasi
    "TIN", "TIN1",
]


# Daftar 414 sisi (jalur akses langsung antargedung dan antarlantai)
DAFTAR_SISI = [
    # --- Area A ---
    ("AA", "AA1"), ("AA1", "AA2"), ("AA2", "AA3"),
    ("AB", "AB1"), ("AB1", "AB2"), ("AB2", "AB3"), ("AB3", "AB4"),
    ("AC", "AC1"), ("AC1", "AC2"), ("AC2", "AC3"),
    ("AD", "AD1"), ("AD1", "AD2"), ("AD2", "AD3"), ("AD3", "AD4"),
    ("AE", "AE1"), ("AE1", "AE2"), ("AE2", "AE3"),
    ("AF", "AF1"), ("AF1", "AF2"), ("AF2", "AF3"), ("AF3", "AF4"),
    ("AG", "AG1"), ("AG1", "AG2"), ("AG2", "AG3"), ("AG3", "AG4"),
    ("AH", "AH1"), ("AH1", "AH2"),
    ("BC", "BC1"), ("PKM", "PKM1"),
    ("AA", "BC"), ("AB", "BC"), ("AC", "BC"), ("AD", "BC"),
    ("AE", "BC"), ("AF", "BC"), ("AG", "BC"), ("AH", "BC"),
    ("AA", "AB"), ("AB", "AC"), ("AC", "AD"), ("AD", "AE"),
    ("AF", "AG"), ("AG", "AH"), ("AA", "PKM"), ("AH", "PKM"), ("PKM", "POM"),

    # --- Area B ---
    ("ADA", "ADA1"), ("ADA1", "ADA2"), ("ADA2", "ADA3"),
    ("ADB", "ADB1"), ("ADB1", "ADB2"),
    ("RS", "RS1"), ("RS1", "RS2"),
    ("KLI", "ADA"), ("ADA", "ADB"), ("ADB", "RS"),
    ("RS", "KLI"), ("RS", "ADA"), ("RS", "KE"),

    # --- Area C ---
    ("KA", "KA1"), ("KA1", "KA2"), ("KA2", "KA3"),
    ("KB", "KB1"), ("KB1", "KB2"), ("KB2", "KB3"),
    ("KC", "KC1"), ("KC1", "KC2"), ("KC2", "KC3"),
    ("KD", "KD1"),
    ("KE", "KA"), ("KA", "KB"), ("KB", "KC"), ("KC", "KD"), ("KD", "KE"),
    ("KD", "KA"), ("KD", "KB"),
    ("KA1", "KB1"), ("KA2", "KB2"), ("KA", "KB1"),
    ("KB2", "KC2"), ("KB1", "KC1"), ("KB1", "KC"), ("KB1", "KEP"),

    # --- Area D ---
    ("MNI", "MNI1"), ("CH", "CH1"), ("BK", "BK1"), ("TFM", "TFM1"),
    ("MNI", "CH"), ("MNI", "BK"), ("BK", "PB"), ("PB", "TFM"),
    ("TFM", "CH"), ("CH", "PB"), ("PB", "MNI"),

    # --- Area E ---
    ("KEP", "KEP1"), ("KEP1", "KEP2"), ("KEP2", "KEP3"),

    # --- Area F ---
    ("HA", "HA1"), ("HB", "HB1"), ("HB1", "HB2"), ("HF", "HF1"), ("HE", "HE1"),
    ("HA", "HB"), ("HB", "HC"), ("HD", "HC"), ("HC", "HE"), ("HE", "HF"),
    ("HB", "HD"), ("HF", "HD"),

    # --- Area G ---
    ("SPA", "SPA1"), ("SPB", "SPB1"), ("SPB1", "SPB2"),
    ("SPE", "SPE1"), ("SPE1", "SPE2"), ("SPF", "SPF1"),
    ("SPA", "SPB"), ("SPB", "SPD"), ("SPD", "SPE"), ("SPE", "SPF"),
    ("SPE", "SPC"), ("SPC", "SPD"), ("SPB", "SPC"),

    # --- Area H ---
    ("IBA", "IBA1"), ("IBB", "IBB1"), ("IBB1", "IBB2"),
    ("IBA", "IBB"), ("IBB", "IBC"),

    # --- Area I ---
    ("PSA", "PSA1"), ("PSA1", "PSA2"), ("PSA", "PSB"),

    # --- Area J ---
    ("AR", "AR1"),

    # --- Area K ---
    ("FA", "FA1"), ("FA1", "FA2"), ("FA", "FB"),

    # --- Area L ---
    ("TIN", "TIN1"),

    # --- Area M ---
    ("PR", "PR1"), ("PR1", "PR2"), ("PR2", "PR3"), ("PR3", "PR4"), ("PR4", "PR5"),

    # --- Area N ---
    ("GA", "GA1"), ("GF", "GF1"), ("GF1", "GF2"), ("GE", "GE1"),
    ("GA", "CFA"), ("CFA", "GF"), ("GF", "GE"), ("GF", "GA"),

    # --- Area O ---
    ("AU", "AU1"),

    # --- Area P ---
    ("R", "R1"), ("R1", "R2"), ("R2", "R3"),

    # --- Area Q ---
    ("EBA", "EBA1"), ("EBB", "EBB1"), ("EBB1", "EBB2"),
    ("EBC", "EBC1"), ("EBC1", "EBC2"),
    ("EBA", "EBB"), ("EBB", "EBC"), ("EBC", "EBD"), ("EBD", "EBB"), ("EBC1", "EBB"),

    # --- Area R ---
    ("PTG", "PTG1"), ("PTF", "PTF1"), ("PTD", "PTD1"), ("PTD1", "PTD2"),
    ("PTA", "PTA1"), ("PTC", "PTC1"), ("PTC1", "PTC2"),
    ("PTB", "PTB1"), ("PTB1", "PTB2"),
    ("PTH", "PTG"), ("PTG", "PTC"), ("PTC", "PTB"), ("PTB", "PTA"),
    ("PTA", "PTC"), ("PTC", "PTF"), ("PTF", "PTE"), ("PTE", "PTD"),
    ("PTD", "PTC"), ("PTD1", "PTA"),

    # --- Area S ---
    ("PI", "PI1"), ("PI1", "PI2"), ("PG", "PG1"),
    ("PE", "PE1"), ("PE1", "PE2"), ("PF", "PF1"), ("PF1", "PF2"),
    ("PA", "PA1"), ("PA1", "PA2"), ("PB", "PB1"), ("PB1", "PB2"),
    ("PC", "PC1"), ("PD", "PD1"), ("PD1", "PD2"),
    ("PH", "PI"), ("PI", "PJ"), ("PJ", "PD"), ("PD", "PI"), ("PD", "PE"),
    ("PE", "PF"), ("PF", "PG"), ("PG", "PE"), ("PE", "PB"), ("PB", "PA"),
    ("PA", "PF"), ("PB", "PC"), ("PC", "PE"), ("PC", "PD"), ("PC", "PD1"),
    ("PD", "PI1"), ("PG", "PH"),

    # --- Area T ---
    ("MI", "MI1"), ("MG", "MG1"), ("MG1", "MG2"), ("MH", "MH1"), ("MH1", "MH2"),
    ("MF", "MF1"), ("MF1", "MF2"), ("ME", "ME1"), ("ME1", "ME2"),
    ("MC", "MC1"), ("MC1", "MC2"), ("MB", "MB1"), ("MB1", "MB2"), ("MA", "MA1"),
    ("MJ", "MI"), ("MJ", "MF"), ("MJ", "ME"), ("MI", "MG"), ("MI", "MF"),
    ("ME", "MD"), ("ME", "MF"), ("MF", "MC"), ("MF", "MD"), ("MD", "MC"),
    ("MG", "MH"), ("MG", "MF"), ("ME", "MA"), ("MA", "MB"), ("MC", "MH"),
    ("ME1", "MF1"), ("ME1", "MF"), ("MD", "MF1"), ("MG", "MF1"), ("MA", "MB1"), ("ME", "MF1"),

    # --- Area U ---
    ("LS", "LS1"), ("LS1", "LS2"),

    # --- Area V ---
    ("FU", "CFB"),

    # --- Area W ---
    ("GB", "GB1"), ("GJ", "GJ1"), ("GJ1", "GJ2"), ("GC", "GC1"), ("GC1", "GC2"),
    ("GI", "GI1"), ("GI1", "GI2"), ("GG", "GG1"), ("GG1", "GG2"), ("GH", "GH1"), ("GD", "GD1"),
    ("GB", "GJ"), ("GJ", "GC"), ("GC", "GG"), ("GC", "GI"), ("GI", "GJ"),
    ("GD", "GC"), ("GD", "GB"), ("GD", "GG"), ("GB", "GC"), ("GI", "GG"),
    ("GG", "GH"), ("GI", "CFC"), ("GG", "GC1"), ("GG", "GI1"),

    # --- Area X ---
    ("TC", "TC1"), ("TA", "TA1"), ("TA1", "TA2"), ("TA2", "TA3"),
    ("TD", "TD1"), ("TI", "TI1"), ("TI1", "TI2"), ("TH", "TH1"),
    ("TG", "TG1"), ("TG1", "TG2"), ("TF", "TF1"), ("TF1", "TF2"),
    ("TA", "TB"), ("TB", "TC"), ("TC", "TD"), ("TC", "TI"), ("TB", "TD"),
    ("TD", "TI"), ("TA", "TD"), ("TA", "TE"), ("TE", "TI"), ("TI", "TH"),
    ("TI", "TG"), ("TG", "TH"), ("TG", "TF"), ("TF", "TE"),

    # --- Keterhubungan Antararea ---
    ("POM", "KLI"),
    ("PKM", "MNI"),
    ("PKM", "R"),
    ("KLI", "KE"),
    ("KB2", "MNI"), ("KB2", "BK"),
    ("BK", "KEP"),
    ("TFM", "HA"), ("TFM", "HB"),
    ("KEP", "HE"),
    ("KEP", "SPF"),
    ("HA", "SPA"), ("HA", "SPB"), ("HB", "SPB"), ("HB", "SPC"),
    ("HD", "SPC"), ("HD", "SPE"), ("HF", "SPE"), ("HF", "SPF"),
    ("SPA", "IBA"), ("SPB", "IBB"), ("SPD", "IBB"), ("SPE", "IBB"), ("SPF", "IBC"),
    ("SPF", "AR"),
    ("IBA", "PSA"), ("IBB", "PSA"), ("IBC", "PSA"), ("IBC", "PSB"),
    ("IBC", "AR"),
    ("IBA", "GE"),
    ("PSA", "TIN"),
    ("PSA", "FA"),
    ("PSA", "GE"),
    ("AR", "FA"),
    ("FA", "TIN"),
    ("FA", "TF"), ("FB", "TF"),
    ("FB", "GF"),
    ("TIN", "GF"), ("TIN", "GE"),
    ("FB", "GH"), ("FB", "GD"),
    ("GF", "GD"),
    ("GF", "PR"), ("CFA", "PR"), ("GA", "PR"),
    ("PR", "GD"), ("PR", "GB"), ("PR1", "GB"),
    ("PR", "PA"), ("PR1", "PA"),
    ("PR", "PTB"), ("PR", "PTA"), ("PR1", "PTB"), ("PR1", "PTA"), ("PR", "PTD"),
    ("GE", "AU"), ("GF", "AU"), ("CFA", "AU"), ("GA", "AU"),
    ("AU", "R"),
    ("CH", "GE"),
    ("CH", "R"), ("MNI", "R"),
    ("R", "EBC"),
    ("AU", "EBC"), ("AU", "EBB"), ("AU", "EBB1"), ("AU", "EBA"),
    ("EBD", "PTH"), ("EBA", "PTD"),
    ("EBB", "GA"), ("EBA", "GA"),
    ("PTD", "GA"), ("PTA", "GA"),
    ("PTG", "PH"), ("PTC", "PH"), ("PTB", "PH"), ("PTB", "PG"),
    ("PTB", "PF"), ("PTB", "PA"), ("PTB1", "PF"),
    ("PJ", "MJ"), ("PJ", "ME"), ("PD", "ME"), ("PD", "ME1"), ("PC", "MA"),
    ("PB", "GB"), ("PA", "GB"), ("PC", "GB"), ("PC", "GJ"),
    ("MI", "LS"), ("MI", "LS1"),
    ("MA", "GJ"), ("MA", "GI"), ("MB1", "GI"), ("MB", "GI"), ("MB1", "CFC"), ("MB", "CFC"),
    ("PI", "LS"), ("PH", "LS"),
    ("MC", "CFB"), ("MB", "CFB"),
    ("PTG", "LS"), ("PTH", "LS"),
    ("EBC", "LS"),
    ("LS", "FU"),
    ("CFC", "TB"), ("CFC", "TA"), ("GG", "TA"), ("GH", "TA"), ("GH", "TF"),
]


# Lima alternatif himpunan pembeda (basis metrik) pada Tabel 1 artikel
RESOLVING_SET = {
    "W1": ["AB", "AD", "ADA1", "AG", "HE", "KC", "MC1", "PTE", "PTH", "TI"],
    "W2": ["AB4", "AD4", "BC1", "EBD", "HE1", "KC", "MC2", "PTE", "RS2", "TH1"],
    "W3": ["AC3", "AE3", "AG4", "ADA3", "HE1", "KC", "MC1", "PTE", "PTH", "TC1"],
    "W4": ["AE3", "AG2", "ADA3", "BC1", "HE", "KC", "MG2", "PTE", "PTH", "TC"],
    "W5": ["AB3", "AD", "ADA2", "BC1", "EBD", "HE1", "KC", "MC2", "PTE", "TH1"],
}


# ============================================================
# FUNGSI BANTU TAMPILAN
# ============================================================

def tampilkan(teks="", jeda=JEDA):
    """Mencetak teks lalu menunggu sejenak."""
    print(teks, flush=True)
    if jeda > 0:
        time.sleep(jeda)


def garis(karakter="-"):
    """Mencetak garis pembatas."""
    tampilkan(karakter * LEBAR, 0)


def judul(teks):
    """Mencetak judul bagian utama."""
    tampilkan("", 0)
    garis("=")
    tampilkan(f"  {teks}")
    garis("=")


def subjudul(teks):
    """Mencetak subjudul dengan garis bawah."""
    tampilkan(teks, 0)
    garis()


def baris(label, nilai, lebar_label=34):
    """Mencetak satu baris berformat 'label : nilai'."""
    tampilkan(f"  {label:<{lebar_label}}: {nilai}")


# ============================================================
# FUNGSI GRAF, BFS, REPRESENTASI METRIK, LP, DAN ILP
# ============================================================

def konstruksi_graf(daftar_simpul, daftar_sisi):
    """Membentuk graf tak berarah dan tak berbobot sebagai daftar ketetanggaan."""
    graf = {v: [] for v in daftar_simpul}
    for u, v in daftar_sisi:
        if v not in graf[u]:
            graf[u].append(v)
            graf[v].append(u)
    return graf


def hitung_jarak_bfs(graf, awal):
    """Menghitung jarak terpendek dari satu simpul ke semua simpul dengan BFS."""
    jarak = {v: -1 for v in graf}
    jarak[awal] = 0
    antrean = deque([awal])

    while antrean:
        sekarang = antrean.popleft()
        for tetangga in graf[sekarang]:
            if jarak[tetangga] == -1:
                jarak[tetangga] = jarak[sekarang] + 1
                antrean.append(tetangga)

    return jarak


def cari_lintasan_terpendek_bfs(graf, asal, tujuan):
    """Mencari satu lintasan terpendek antara simpul asal dan tujuan menggunakan BFS."""
    induk = {asal: None}
    antrean = deque([asal])

    while antrean:
        sekarang = antrean.popleft()
        if sekarang == tujuan:
            break
        for tetangga in graf[sekarang]:
            if tetangga not in induk:
                induk[tetangga] = sekarang
                antrean.append(tetangga)

    lintasan = []
    simpul = tujuan
    while simpul is not None:
        lintasan.append(simpul)
        simpul = induk[simpul]

    return list(reversed(lintasan))


def periksa_graf_terhubung(graf):
    """Memastikan graf terhubung sebagai syarat definisi dimensi metrik."""
    jarak = hitung_jarak_bfs(graf, next(iter(graf)))
    if -1 in jarak.values():
        raise ValueError("Graf tidak terhubung.")


def hitung_simpul_daun(graf):
    """Mengembalikan daftar simpul daun (pendant), yaitu simpul berderajat 1."""
    return [v for v, tetangga in graf.items() if len(tetangga) == 1]


def hitung_matriks_jarak(graf, daftar_simpul):
    """Menjalankan BFS dari setiap simpul untuk membentuk matriks jarak D."""
    return {v: hitung_jarak_bfs(graf, v) for v in daftar_simpul}


def hitung_diameter(matriks_jarak):
    """Menghitung diameter graf diam(G) = max d(u, v)."""
    return max(max(jarak_v.values()) for jarak_v in matriks_jarak.values())


def ekspor_matriks_ketetanggaan_csv(graf, daftar_simpul, nama_berkas="matriks_ketetanggaan.csv"):
    """Menyimpan matriks ketetanggaan 258 x 258 ke berkas CSV."""
    with open(nama_berkas, mode="w", newline="", encoding="utf-8") as berkas:
        penulis = csv.writer(berkas)
        penulis.writerow(["Simpul"] + daftar_simpul)
        for u in daftar_simpul:
            tetangga_u = set(graf[u])
            penulis.writerow([u] + [1 if v in tetangga_u else 0 for v in daftar_simpul])


def ekspor_daftar_sisi_csv(graf, daftar_simpul, nama_berkas="daftar_sisi.csv"):
    """Menyimpan daftar sisi unik (414 sisi) ke berkas CSV."""
    indeks = {v: i for i, v in enumerate(daftar_simpul)}
    with open(nama_berkas, mode="w", newline="", encoding="utf-8") as berkas:
        penulis = csv.writer(berkas)
        penulis.writerow(["simpul_asal", "simpul_tujuan"])
        for u in daftar_simpul:
            for v in graf[u]:
                if indeks[u] < indeks[v]:
                    penulis.writerow([u, v])


def hitung_metric_representation(daftar_simpul, matriks_jarak, resolving_set):
    """Membentuk vektor representasi metrik r(v | W) untuk setiap simpul v."""
    return {
        v: tuple(matriks_jarak[v][s] for s in resolving_set)
        for v in daftar_simpul
    }


def resolving_set_valid(metric_representation):
    """Memeriksa apakah seluruh simpul memiliki representasi metrik yang unik."""
    return len(set(metric_representation.values())) == len(metric_representation)


def kelompok_kembar_representasi(metric_representation):
    """Mengelompokkan simpul yang memiliki representasi metrik sama (jika tidak valid)."""
    kelompok = defaultdict(list)
    for v, r in metric_representation.items():
        kelompok[r].append(v)
    return [sorted(vs) for vs in kelompok.values() if len(vs) > 1]


def cetak_tabel_representasi(nama, resolving_set, representasi):
    """Mencetak tabel representasi metrik seluruh simpul terhadap suatu W."""
    lebar = [max(len(s), 2) for s in resolving_set]
    kolom = "  ".join(f"{s:>{w}}" for s, w in zip(resolving_set, lebar))

    tampilkan("", 0)
    subjudul(f"Representasi metrik terhadap {nama}")
    tampilkan(f"{'No':>4}  {'Simpul':<8}{kolom}", 0)
    garis()

    for i, v in enumerate(sorted(representasi), start=1):
        nama_simpul = v + ("*" if v in resolving_set else "")
        jarak_teks = "  ".join(f"{d:>{w}}" for d, w in zip(representasi[v], lebar))
        tampilkan(f"{i:>4}  {nama_simpul:<8}{jarak_teks}", JEDA_TABEL)

    garis()


def bentuk_resolving_neighborhood(daftar_simpul, matriks_jarak):
    """Membentuk himpunan resolving neighborhood R{u, v} unik sebagai bitmask."""
    n = len(daftar_simpul)
    D = np.array([[matriks_jarak[u][w] for w in daftar_simpul] for u in daftar_simpul])
    unik = set()

    for i in range(n - 1):
        pembeda = D[i] != D[i + 1:]
        bitmask = np.packbits(pembeda, axis=1, bitorder="little")
        unik.update(int.from_bytes(b.tobytes(), "little") for b in bitmask)

    return unik


def reduksi_resolving_neighborhood(daftar_penanda):
    """Membuang kendala R{u, v} redundan (superset) tanpa mengubah nilai optimum."""
    minimal = []
    for p in sorted(daftar_penanda, key=lambda x: x.bit_count()):
        if not any((q & p) == q for q in minimal):
            minimal.append(p)
    return minimal


def bentuk_matriks_kendala(n_simpul, daftar_penanda):
    """Membentuk matriks kendala sparse A (m x n) untuk model LP dan ILP."""
    m = len(daftar_penanda)
    indeks_baris, indeks_kolom = [], []

    for i, p in enumerate(daftar_penanda):
        for k in range(n_simpul):
            if (p >> k) & 1:
                indeks_baris.append(i)
                indeks_kolom.append(k)

    return csr_matrix(
        (np.ones(len(indeks_baris)), (indeks_baris, indeks_kolom)),
        shape=(m, n_simpul),
    )


def hitung_dimensi_metrik_fraksional_lp(A):
    """Menyelesaikan LP dimensi metrik fraksional: min sum g(v), A g >= 1, 0 <= g <= 1."""
    m, n = A.shape
    hasil = linprog(
        c=np.ones(n),
        A_ub=-A,
        b_ub=-np.ones(m),
        bounds=[(0, 1)] * n,
        method="highs",
    )
    if not hasil.success:
        raise RuntimeError(f"LP gagal diselesaikan: {hasil.message}")
    return float(hasil.fun)


def verifikasi_dimensi_metrik_ilp(A, daftar_simpul):
    """Menyelesaikan ILP dimensi metrik eksak: min sum x_v, A x >= 1, x_v in {0, 1}."""
    m, n = A.shape
    hasil = milp(
        c=np.ones(n),
        integrality=np.ones(n, dtype=int),
        bounds=Bounds(np.zeros(n), np.ones(n)),
        constraints=LinearConstraint(A, lb=np.ones(m), ub=np.inf),
    )
    if not hasil.success:
        raise RuntimeError(f"ILP gagal diselesaikan: {hasil.message}")

    dim_ilp = int(round(float(hasil.fun)))
    basis_ilp = [daftar_simpul[i] for i in range(n) if hasil.x[i] > 0.5]
    return dim_ilp, basis_ilp


# ============================================================
# PROGRAM UTAMA (MENGIKUTI 6 TAHAP ALUR PENELITIAN)
# ============================================================

def main():
    # --------------------------------------------------------
    # 1. KONSTRUKSI GRAF
    # --------------------------------------------------------
    judul("1. KONSTRUKSI GRAF KAWASAN KAMPUS")

    graf = konstruksi_graf(DAFTAR_SIMPUL, DAFTAR_SISI)
    periksa_graf_terhubung(graf)

    jumlah_simpul = len(graf)
    jumlah_sisi = sum(len(tetangga) for tetangga in graf.values()) // 2
    simpul_daun = hitung_simpul_daun(graf)

    baris("Jumlah simpul |V(G)|", jumlah_simpul)
    baris("Jumlah sisi |E(G)|", jumlah_sisi)
    baris("Keterhubungan", "Graf terhubung")
    baris("Jumlah simpul daun (pendant)", len(simpul_daun))

    if EKSPOR_DATA_CSV:
        ekspor_matriks_ketetanggaan_csv(graf, DAFTAR_SIMPUL)
        ekspor_daftar_sisi_csv(graf, DAFTAR_SIMPUL)
        baris("Ekspor CSV", "matriks_ketetanggaan.csv & daftar_sisi.csv")

    # --------------------------------------------------------
    # 2. PERHITUNGAN JARAK (BFS)
    # --------------------------------------------------------
    judul("2. PERHITUNGAN MATRIKS JARAK (BFS)")

    matriks_jarak = hitung_matriks_jarak(graf, DAFTAR_SIMPUL)
    diameter = hitung_diameter(matriks_jarak)
    jumlah_pasangan = jumlah_simpul * (jumlah_simpul - 1) // 2

    baris("Ukuran matriks jarak D", f"{jumlah_simpul} x {jumlah_simpul}")
    baris("Jumlah pasangan simpul C(n,2)", f"{jumlah_pasangan:,}")
    baris("Diameter graf diam(G)", diameter)

    # --------------------------------------------------------
    # 3. PENENTUAN BATAS ATAS (VALIDASI HIMPUNAN PEMBEDA)
    # --------------------------------------------------------
    judul("3. PENENTUAN BATAS ATAS (VALIDASI HIMPUNAN PEMBEDA)")

    representasi_semua = {}
    status_valid = {}
    nama_valid = []

    for nama, w_set in RESOLVING_SET.items():
        representasi_semua[nama] = hitung_metric_representation(
            DAFTAR_SIMPUL, matriks_jarak, w_set
        )
        status_valid[nama] = resolving_set_valid(representasi_semua[nama])
        if status_valid[nama]:
            nama_valid.append(nama)

    batas_atas = min(len(RESOLVING_SET[n]) for n in nama_valid) if nama_valid else None

    tampilkan(f"{'Set':<6}{'Ukuran':>7}{'Representasi unik':>22}   Status", 0)
    garis()
    for nama, w_set in RESOLVING_SET.items():
        jumlah_unik = len(set(representasi_semua[nama].values()))
        status_teks = "VALID" if status_valid[nama] else "TIDAK VALID"
        tampilkan(f"{nama:<6}{len(w_set):>7}{f'{jumlah_unik} / {jumlah_simpul}':>22}   {status_teks}")
    garis()

    subjudul("Daftar anggota himpunan pembeda (W1-W5)")
    for nama, w_set in RESOLVING_SET.items():
        baris(nama, ", ".join(w_set), 6)

    baris("Batas atas", f"dim(G) <= {batas_atas}" if batas_atas is not None else "Belum valid")

    if TAMPILKAN_DETAIL_REPRESENTASI:
        for nama, w_set in RESOLVING_SET.items():
            cetak_tabel_representasi(nama, w_set, representasi_semua[nama])
            if status_valid[nama]:
                tampilkan(f"Status {nama}: VALID. Semua {jumlah_simpul} representasi metrik unik.")
            else:
                tampilkan(f"Status {nama}: TIDAK VALID. Kelompok representasi sama:")
                for kelompok in kelompok_kembar_representasi(representasi_semua[nama]):
                    tampilkan("  " + ", ".join(kelompok), 0)

    # --------------------------------------------------------
    # 4. PENENTUAN BATAS BAWAH (DIMENSI METRIK FRAKSIONAL - LP)
    # --------------------------------------------------------
    judul("4. PENENTUAN BATAS BAWAH (DIMENSI METRIK FRAKSIONAL)")

    semua_r = bentuk_resolving_neighborhood(DAFTAR_SIMPUL, matriks_jarak)
    r_minimal = reduksi_resolving_neighborhood(semua_r)
    matriks_kendala = bentuk_matriks_kendala(jumlah_simpul, r_minimal)

    dim_fraksional = hitung_dimensi_metrik_fraksional_lp(matriks_kendala)
    batas_bawah = math.ceil(dim_fraksional - 1e-9)

    baris("Resolving neighborhood unik", f"{len(semua_r):,}")
    baris("Kendala setelah reduksi", len(r_minimal))
    baris("dim_f(G) (LP)", f"{dim_fraksional:.4f}")
    baris("Batas bawah", f"dim(G) >= {batas_bawah}")

    # --------------------------------------------------------
    # 5. VERIFIKASI DIMENSI METRIK (ILP)
    # --------------------------------------------------------
    judul("5. VERIFIKASI DIMENSI METRIK (ILP)")

    dim_ilp, basis_ilp = verifikasi_dimensi_metrik_ilp(matriks_kendala, DAFTAR_SIMPUL)
    rep_ilp = hitung_metric_representation(DAFTAR_SIMPUL, matriks_jarak, basis_ilp)
    ilp_valid = resolving_set_valid(rep_ilp)

    baris("Nilai optimum ILP", dim_ilp)
    baris("Contoh basis dari ILP", ", ".join(basis_ilp))
    baris("Validasi representasi basis ILP", "VALID" if ilp_valid else "TIDAK VALID")
    baris(
        "Status verifikasi",
        "TERVERIFIKASI (ILP = batas atas = batas bawah)"
        if dim_ilp == batas_atas == batas_bawah
        else "PERLU PEMERIKSAAN ULANG",
    )

    # --------------------------------------------------------
    # 6. PENENTUAN DIMENSI METRIK, BASIS METRIK, DAN ILUSTRASI
    # --------------------------------------------------------
    judul("6. DIMENSI METRIK, BASIS METRIK, DAN ILUSTRASI r(R | W1)")

    if batas_atas == batas_bawah == dim_ilp:
        dimensi_metrik = dim_ilp
        persentase = (dimensi_metrik / jumlah_simpul) * 100
        basis_valid = [RESOLVING_SET[n] for n in nama_valid if len(RESOLVING_SET[n]) == dimensi_metrik]
        simpul_prioritas = sorted(set.intersection(*(set(b) for b in basis_valid)))

        baris("Ketaksamaan batas", f"{batas_bawah} <= dim(G) <= {batas_atas}")
        baris("Dimensi metrik eksak dim(G)", dimensi_metrik)
        baris("Rasio titik sensor", f"{dimensi_metrik} / {jumlah_simpul} ({persentase:.2f}%)")
        baris("Simpul selalu muncul (W1-W5)", ", ".join(simpul_prioritas))

        tampilkan("", 0)
        subjudul("Lima alternatif basis metrik (Tabel 1)")
        for nama in nama_valid:
            if len(RESOLVING_SET[nama]) == dimensi_metrik:
                baris(nama, "{" + ", ".join(RESOLVING_SET[nama]) + "}", 6)

        tampilkan("", 0)
        subjudul("Ilustrasi representasi metrik Gedung Rektorat Lt. 1 (R) terhadap W1")
        vektor_r = []
        for sensor in RESOLVING_SET["W1"]:
            lintasan = cari_lintasan_terpendek_bfs(graf, "R", sensor)
            jarak = len(lintasan) - 1
            vektor_r.append(jarak)
            baris(f"d(R, {sensor})", f"{jarak}   (lintasan: {'-'.join(lintasan)})", 14)

        baris("r(R | W1)", str(tuple(vektor_r)), 14)
    else:
        tampilkan("  dim(G) belum dapat ditetapkan secara eksak.")


if __name__ == "__main__":
    main()
