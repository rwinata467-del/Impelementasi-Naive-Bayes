"""
Implementasi Algoritma Naive Bayes (Categorical) dari Nol
Studi kasus : Prediksi Investasi (Ya / Tidak) berdasarkan
              Umur, Status, Penghasilan, dan Hutang Konsumtif
Evaluasi    : Confusion Matrix, Akurasi, Presisi, Recall, F1-Score
Bahasa      : Python 3 (tanpa library tambahan)
Cara jalan  : python naive_bayes.py
"""
from collections import Counter, defaultdict
from itertools import product

# ======================================================
# 1. DATASET
# ======================================================
FITUR = ["Umur", "Status", "Penghasilan", "Hutang Konsumtif"]
NILAI_FITUR = [                       # nilai yang mungkin untuk tiap fitur
    ["Muda", "Paruh Baya", "Tua"],
    ["Lajang", "Menikah"],
    ["Tinggi", "Sedang", "Rendah"],
    ["Ya", "Tidak"],
]
KELAS = ["Ya", "Tidak"]               # label Investasi (positif = "Ya")

# Data latih: [Umur, Status, Penghasilan, Hutang Konsumtif, Investasi]
DATA = [
    ["Muda",       "Lajang",  "Sedang", "Ya",    "Tidak"],
    ["Muda",       "Lajang",  "Rendah", "Ya",    "Tidak"],
    ["Muda",       "Lajang",  "Rendah", "Tidak", "Ya"],
    ["Muda",       "Menikah", "Sedang", "Ya",    "Ya"],
    ["Muda",       "Menikah", "Rendah", "Ya",    "Tidak"],
    ["Paruh Baya", "Lajang",  "Tinggi", "Ya",    "Tidak"],
    ["Paruh Baya", "Lajang",  "Sedang", "Ya",    "Tidak"],
    ["Paruh Baya", "Lajang",  "Rendah", "Tidak", "Ya"],
    ["Paruh Baya", "Menikah", "Tinggi", "Ya",    "Ya"],
    ["Paruh Baya", "Menikah", "Sedang", "Ya",    "Ya"],
    ["Paruh Baya", "Menikah", "Sedang", "Tidak", "Ya"],
    ["Paruh Baya", "Menikah", "Rendah", "Ya",    "Ya"],
    ["Tua",        "Lajang",  "Tinggi", "Ya",    "Tidak"],
    ["Tua",        "Lajang",  "Tinggi", "Tidak", "Ya"],
    ["Tua",        "Lajang",  "Rendah", "Tidak", "Tidak"],
    ["Tua",        "Menikah", "Tinggi", "Ya",    "Ya"],
    ["Tua",        "Menikah", "Sedang", "Ya",    "Tidak"],
    ["Tua",        "Menikah", "Sedang", "Tidak", "Ya"],
    ["Tua",        "Menikah", "Rendah", "Ya",    "Tidak"],
]

# Data uji dari soal (Investasi = ??)
DATA_UJI = ["Paruh Baya", "Menikah", "Rendah", "Tidak"]


# ======================================================
# 2. KELAS NAIVE BAYES
# ======================================================
class NaiveBayes:
    def __init__(self, alpha=1):
        self.alpha = alpha   # Laplace smoothing (0 = tanpa smoothing)

    def fit(self, X, y):
        """Hitung jumlah tiap kelas dan jumlah kemunculan tiap nilai fitur."""
        self.jumlah_kelas = Counter(y)
        self.total = len(y)
        self.hitung = {c: defaultdict(Counter) for c in KELAS}
        for baris, label in zip(X, y):
            for i, nilai in enumerate(baris):
                self.hitung[label][i][nilai] += 1

    def prior(self, c):
        return self.jumlah_kelas[c] / self.total

    def pembilang_penyebut(self, c, i, nilai):
        atas = self.hitung[c][i][nilai] + self.alpha
        bawah = self.jumlah_kelas[c] + self.alpha * len(NILAI_FITUR[i])
        return atas, bawah

    def likelihood(self, c, i, nilai):
        """P(fitur_i = nilai | kelas c)."""
        atas, bawah = self.pembilang_penyebut(c, i, nilai)
        return atas / bawah if bawah else 0

    def hitung_probabilitas(self, baris):
        """Skor posterior tiap kelas, lalu dinormalisasi (jumlah = 100%)."""
        skor = {}
        for c in KELAS:
            p = self.prior(c)
            for i, nilai in enumerate(baris):
                p *= self.likelihood(c, i, nilai)
            skor[c] = p
        total = sum(skor.values())
        if total == 0:                       # jaga-jaga jika semua nol
            return {c: self.prior(c) for c in KELAS}
        return {c: s / total for c, s in skor.items()}

    def predict(self, baris):
        prob = self.hitung_probabilitas(baris)
        return max(KELAS, key=lambda c: prob[c])


# ======================================================
# 3. EVALUASI: CONFUSION MATRIX
# ======================================================
def confusion_matrix(y_asli, y_prediksi, positif="Ya", negatif="Tidak"):
    tp = tn = fp = fn = 0
    for a, p in zip(y_asli, y_prediksi):
        if a == positif and p == positif: tp += 1
        elif a == negatif and p == negatif: tn += 1
        elif a == negatif and p == positif: fp += 1
        else: fn += 1
    return tp, tn, fp, fn


def tampilkan_evaluasi(y_asli, y_prediksi):
    tp, tn, fp, fn = confusion_matrix(y_asli, y_prediksi)
    akurasi = (tp + tn) / (tp + tn + fp + fn)
    presisi = tp / (tp + fp) if (tp + fp) else 0
    recall = tp / (tp + fn) if (tp + fn) else 0
    f1 = 2 * presisi * recall / (presisi + recall) if (presisi + recall) else 0

    print("\n=== CONFUSION MATRIX (positif = Ya) ===")
    print("                 Prediksi Ya   Prediksi Tidak")
    print(f"Aktual Ya    |   {tp:^9}   |   {fn:^11}   |")
    print(f"Aktual Tidak |   {fp:^9}   |   {tn:^11}   |")
    print(f"\nTP={tp}  TN={tn}  FP={fp}  FN={fn}")
    print(f"Akurasi : {akurasi:.2%}")
    print(f"Presisi : {presisi:.2%}")
    print(f"Recall  : {recall:.2%}")
    print(f"F1-Score: {f1:.2%}")


def evaluasi_loo(X, y):
    """Leave-One-Out: tiap data diuji bergantian, dilatih dengan sisanya."""
    hasil = []
    for i in range(len(X)):
        m = NaiveBayes(model_alpha[0])
        m.fit(X[:i] + X[i + 1:], y[:i] + y[i + 1:])
        hasil.append(m.predict(X[i]))
    print("\n=== HASIL PENGUJIAN (Leave-One-Out) ===")
    for i, (a, p) in enumerate(zip(y, hasil), 1):
        print(f"Data {i:>2}: aktual={a:<5} prediksi={p:<5} {'OK' if a == p else 'SALAH'}")
    tampilkan_evaluasi(y, hasil)


# ======================================================
# 4. TAMPILAN PERHITUNGAN & INPUT
# ======================================================
def tampilkan_perhitungan(model, baris):
    """Tampilkan langkah perhitungan Naive Bayes (untuk laporan)."""
    print("\nData :", dict(zip(FITUR, baris)))
    print(f"(Laplace smoothing alpha = {model.alpha})\n")
    skor = {}
    for c in KELAS:
        print(f"Kelas Investasi = {c}")
        print(f"  P({c}) = {model.jumlah_kelas[c]}/{model.total} = {model.prior(c):.4f}")
        p = model.prior(c)
        for i, nilai in enumerate(baris):
            a, b = model.pembilang_penyebut(c, i, nilai)
            l = a / b if b else 0
            print(f"  P({FITUR[i]}={nilai} | {c}) = {a:g}/{b:g} = {l:.4f}")
            p *= l
        skor[c] = p
        print(f"  Skor {c} = {p:.6f}\n")
    prob = model.hitung_probabilitas(baris)
    for c in KELAS:
        print(f"P({c} | data) = {prob[c]:.2%}")
    print("HASIL PREDIKSI: Investasi =", model.predict(baris))


def pilih_nilai(nama, pilihan):
    while True:
        teks = input(f"  {nama} {pilihan}: ").strip()
        for n in pilihan:
            if teks.lower() == n.lower():
                return n
        print("  -> Input tidak valid, ketik salah satu pilihan di atas.")


def input_data_baru(dengan_label=False):
    data = [pilih_nilai(f, NILAI_FITUR[i]) for i, f in enumerate(FITUR)]
    if dengan_label:
        data.append(pilih_nilai("Investasi (label)", KELAS))
    return data


def prediksi_semua(model, X, y):
    """Isi semua 36 kombinasi: yang sudah berlabel dipakai apa adanya,
    yang belum (???) diprediksi oleh model."""
    diketahui = {tuple(x): l for x, l in zip(X, y)}
    print("\nNo | Umur       | Status  | Penghasilan | Hutang | Investasi")
    print("-" * 66)
    for no, kombinasi in enumerate(product(*NILAI_FITUR), 1):
        if kombinasi in diketahui:
            hasil = f"{diketahui[kombinasi]}  (data latih)"
        else:
            p = model.hitung_probabilitas(list(kombinasi))
            hasil = f"{model.predict(list(kombinasi))}  (prediksi, Ya={p['Ya']:.0%})"
        print(f"{no:>2} | {kombinasi[0]:<10} | {kombinasi[1]:<7} | {kombinasi[2]:<11} | "
              f"{kombinasi[3]:<6} | {hasil}")


# ======================================================
# 5. PROGRAM UTAMA (MENU INTERAKTIF)
# ======================================================
model_alpha = [1]   # nilai Laplace smoothing yang dipakai (bisa diubah di menu 7)

if __name__ == "__main__":
    X = [b[:-1] for b in DATA]
    y = [b[-1] for b in DATA]

    while True:
        model = NaiveBayes(model_alpha[0])
        model.fit(X, y)
        print("\n========== NAIVE BAYES - PREDIKSI INVESTASI ==========")
        print("1. Lihat dataset")
        print("2. Evaluasi model (Confusion Matrix)")
        print("3. Prediksi data uji soal (Paruh Baya, Menikah, Rendah, Tidak)")
        print("4. Prediksi data baru (input manual)")
        print("5. Prediksi semua kombinasi (isi tabel ???)")
        print("6. Tambah data latih baru")
        print(f"7. Ubah Laplace smoothing (sekarang: {model_alpha[0]})")
        print("0. Keluar")
        menu = input("Pilih menu: ").strip()

        if menu == "1":
            print("\n" + " | ".join(FITUR + ["Investasi"]))
            for i, b in enumerate(X, 1):
                print(f"{i:>2}. " + " | ".join(b) + f" | {y[i - 1]}")
        elif menu == "2":
            evaluasi_loo(X, y)
        elif menu == "3":
            tampilkan_perhitungan(model, DATA_UJI)
        elif menu == "4":
            print("\nMasukkan data yang ingin diprediksi:")
            tampilkan_perhitungan(model, input_data_baru())
        elif menu == "5":
            prediksi_semua(model, X, y)
        elif menu == "6":
            print("\nMasukkan data latih baru:")
            baris = input_data_baru(dengan_label=True)
            X.append(baris[:-1]); y.append(baris[-1])
            print(f"Data ditambahkan. Total data sekarang: {len(X)}")
        elif menu == "7":
            try:
                model_alpha[0] = float(input("Nilai alpha (0 = tanpa smoothing, 1 = Laplace): "))
                if model_alpha[0] == int(model_alpha[0]):
                    model_alpha[0] = int(model_alpha[0])
            except ValueError:
                print("Input harus angka.")
        elif menu == "0":
            print("Terima kasih!")
            break
        else:
            print("Menu tidak valid.")
