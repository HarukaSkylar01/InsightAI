# InsightAI

# InsightAI

Aplikasi web berbasis Streamlit dengan dua fitur klasifikasi teks:

1. **Deteksi AI Text**: menentukan apakah sebuah teks ditulis manusia (Human) atau kecerdasan buatan (AI).
2. **Deteksi Hoaks Politik**: menentukan apakah sebuah berita politik berbahasa Indonesia termasuk Fakta atau Hoaks, berdasarkan pola pada dataset.

Proyek ini dibuat untuk tugas kelompok mata kuliah Artificial Intelligence (AOL), BINUS University.

Aplikasi online: *(isi dengan link `.streamlit.app` setelah deploy)*

> InsightAI adalah alat bantu pemeriksaan awal, bukan pengganti verifikasi fakta. Hasilnya berasal dari pola kata yang dipelajari model, bukan dari pemeriksaan sumber berita.

## Anggota kelompok

- Gea Siesinia Herman
- Callista Navy Cahyarani
- Kesya Lovita Choirunnisa
- Pascal Anugrah Anabeladzani
- Muhammad Ridwan Sadad H

## Metode singkat

- Representasi teks: `TfidfVectorizer(max_features=10000, ngram_range=(1, 2), min_df=2, max_df=0.95)`.
- Model: `LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42)`.
- Vectorizer hanya dilatih (fit) pada data latih, lalu dipakai untuk mengubah data validasi dan uji.
- Vectorizer dan model disimpan terpisah di folder `models/` (format `joblib`).
- Aplikasi menampilkan hasil klasifikasi beserta persentase keyakinan model untuk tiap kelas.
- Permintaan di luar analisis (misalnya menyuruh InsightAI berpendapat atau menanyakan hal pribadi) ditolak dengan aturan kata kunci. Aturan ini bukan model ML, jadi kalimat yang tidak biasa masih bisa lolos.

## Dataset

Dataset tidak disertakan di repositori deploy ini karena ukurannya besar. Berikut sumber dan cara memperolehnya.

### 1. Dataset AI Text (dibuat sendiri)

| Keterangan | Isi |
|---|---|
| Label 0 (Human) | Paragraf pembuka artikel Wikipedia bahasa Indonesia, diambil acak lewat API Wikipedia |
| Label 1 (AI) | Paragraf tentang judul yang sama, ditulis oleh model Gemma lewat Google AI Studio |
| Panjang teks | Paragraf Wikipedia 80 sampai 220 kata; teks AI diminta sepanjang versi Wikipedia |
| Jumlah | 770 pasang = 1.540 teks, seimbang 50:50 |
| Pembagian | Acak 80:20, yaitu 1.232 data latih dan 308 data uji |
| Berkas | `data/ai_text.csv` (kolom `topic`, `title`, `model`, `label`, `word_count`, `text`) |

Dataset dibuat dengan skrip `dataset.py` (butuh API key Google AI Studio, yang diketik saat skrip berjalan dan tidak disimpan di kode):

```
py dataset.py --model gemma-4-26b-a4b-it --n 770
```

Teks Wikipedia berlisensi CC BY-SA 4.0. Gemma adalah model AI generatif, jadi pemakaiannya dicantumkan dalam Generative AI Use Declaration.

### 2. Indonesia Political Hoax Dataset (dataset publik)

- Sumber: Hidayati, N. N., Santosa, A., & Shaleha, S. (2025). *Indonesia Political Hoax Dataset*. Mendeley Data, V1. https://doi.org/10.17632/mzx5rd397v.1
- Isi: artikel berita politik berbahasa Indonesia, dari dataset Kaggle "Indonesian Fact and Hoax Political News" ditambah data dari berbagai portal berita daring.
- Berkas yang dipakai: `combined_train.csv`, `combined_val.csv`, `combined_test.csv` (kolom `cleaned` dan `label`).
- Jumlah: 14.381 data latih, 1.478 data validasi, 1.488 data uji.
- Arti label: halaman dataset tidak mendokumentasikan arah label. Dari isi datanya (label 1 memuat jauh lebih banyak format bantahan situs pemeriksa hoaks, label 0 lebih banyak gaya berita media), kelompok memperlakukan **kelas 1 = Hoaks** dan **kelas 0 = Fakta**. Ini kesimpulan dari data, bukan keterangan resmi pembuat dataset.

## Hasil evaluasi

| Fitur | Data uji | Akurasi | Confusion matrix |
|---|---|---|---|
| Deteksi AI Text | 308 | 98,05% | `[[152, 2], [4, 150]]` |
| Deteksi Hoaks Politik | 1.488 | 96,30% | `[[647, 41], [14, 786]]` |

Akurasi validasi Hoaks Politik: 95,94% (1.478 data).

## Keterbatasan

- Data AI Text hanya memuat satu sumber teks manusia (Wikipedia) dan satu model AI (Gemma). Akurasi yang tinggi bisa berarti model mengenali perbedaan gaya kedua sumber itu, dan belum tentu berlaku untuk teks dari model AI lain.
- Model hoaks mempelajari pola kata dari dataset, bukan memeriksa kebenaran klaim. Berita asli yang gayanya mirip hoaks bisa salah diklasifikasikan, begitu juga sebaliknya.
- Arah label dataset hoaks disimpulkan dari isi data (lihat bagian dataset).
- Penolakan permintaan di luar topik memakai daftar kata kunci, sehingga bisa meleset pada kalimat yang tidak biasa.

## Struktur folder

```
app.py                 aplikasi Streamlit, sekaligus kode training
dataset.py             skrip pembuat dataset AI Text (Wikipedia + Gemma)
requirements.txt       daftar paket
.streamlit/config.toml pengaturan warna tampilan
models/                vectorizer dan model hasil training (.joblib) serta metadata (.json)
data/                  dataset (tidak ada di repositori deploy)
```

## Cara menjalankan di komputer sendiri

1. Pasang paket:
   ```
   py -m pip install -r requirements.txt
   ```
2. (Opsional) Latih ulang kedua model. Letakkan dataset di folder `data/` dan di folder yang sama dengan `app.py`, lalu jalankan:
   ```
   py app.py train
   ```
3. Jalankan aplikasi:
   ```
   py -m streamlit run app.py
   ```
4. Buka `http://localhost:8501` di browser.

## Penggunaan AI generatif

- Gemma (Google): menghasilkan teks kelas AI pada dataset AI Text.
- Claude (Anthropic) dan Gemini (Google): membantu penyusunan kode, penjelasan konsep, dan penyuntingan teks. Seluruh hasilnya diperiksa dan diuji oleh anggota kelompok.
