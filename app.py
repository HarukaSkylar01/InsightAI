"""
InsightAI - deteksi teks AI dan berita politik (semua dalam satu file)

Cara pakai (di terminal VSCode):
    python app.py          -> buka aplikasi di browser (model dilatih otomatis kalau belum ada)
    python app.py train    -> latih ulang kedua model dan tampilkan akurasinya
Bisa juga:  streamlit run app.py
"""
# ---------------------------------------------------------------- 1. import dan pengaturan
import json
import random
import re
import subprocess
import sys
import threading
import webbrowser
from pathlib import Path

try:
    import joblib
    import pandas as pd
    import streamlit as st
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
    from sklearn.model_selection import train_test_split
    from streamlit.runtime import exists as running_in_streamlit
except ImportError as exc:
    sys.exit(f"\nPaket belum ter-install ({exc.name}).\nJalankan dulu:  pip install -r requirements.txt\n")

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
MODELS = ROOT / "models"

FEATURES = {
    "Deteksi AI Text": {"key": "ai", "button": "Analisis AI"},
    "Deteksi Hoaks Politik": {"key": "hoax", "button": "Analisis Hoaks"},
}
DEMO_NOTE = "DATA CONTOH (bukan asli)"

# Tambahan di luar proposal (bisa dimatikan dengan False).
TAMPILKAN_PERSENTASE = True    # True = tampilkan indikator keyakinan model di bawah hasil (di proposal tidak ada)
TAMPILKAN_INFO_MODEL = False   # True = tampilkan keterangan sumber data di sidebar (di proposal tidak ada)


def paths(key):
    return MODELS / f"{key}_vectorizer.joblib", MODELS / f"{key}_model.joblib", MODELS / f"{key}_meta.json"


# ---------------------------------------------------------------- 2. data dan preprocessing
TEXT_NAMES = ["cleaned", "text", "content", "article", "body", "news", "clean_text", "isi", "teks"]
LABEL_NAMES = ["label", "labels", "class", "target", "is_ai", "generated", "ai_generated", "hoax"]
LABEL_MAP = {"0": 0, "1": 1, "human": 0, "ai": 1, "wikipedia": 0, "gemma": 1, "false": 0, "true": 1,
             "hoax": 1, "hoaks": 1, "fakta": 0, "valid": 0, "real": 0, "fake": 1}


def read_csv(path):
    # file dari Windows kadang bukan UTF-8, jadi coba beberapa encoding
    for enc in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            return pd.read_csv(path, encoding=enc)
        except UnicodeDecodeError:
            continue
    raise ValueError(f"Encoding file {path} tidak dikenali.")


def find_column(df, names, what):
    lower = {c.lower().strip(): c for c in df.columns}
    for n in names:
        if n in lower:
            return lower[n]
    raise ValueError(f"Kolom {what} tidak ketemu. Kolom di file: {list(df.columns)}. "
                     f"Ganti nama kolomnya jadi salah satu dari: {names}")


def prepare(df):
    # sesuai proposal: rapikan spasi, buang teks kosong dan duplikat. Label jadi 0/1 (1 = AI atau hoaks)
    text_col = find_column(df, TEXT_NAMES, "teks")
    try:
        label_col = find_column(df, LABEL_NAMES, "label")
    except ValueError:
        # dataset AI Text tidak punya kolom label, adanya kolom 'model' (Wikipedia/Gemma)
        label_col = find_column(df, ["model"], "label")
    labels = df[label_col].astype(str).str.strip().str.lower().map(lambda v: LABEL_MAP.get(v.replace(".0", "")))
    if labels.isna().any():
        raise ValueError(f"Label tidak dikenali: {list(df[label_col][labels.isna()].unique()[:5])}. Pakai 0/1.")
    out = pd.DataFrame({"text": df[text_col].map(lambda s: re.sub(r"\s+", " ", str(s)).strip()),
                        "label": labels.astype(int)})
    return out[out["text"].str.len() > 0].drop_duplicates(subset="text").reset_index(drop=True)


def clean_one(text):
    return re.sub(r"\s+", " ", str(text)).strip()


# data contoh, cuma kepakai kalau dataset asli belum ada
def demo_frame(a, b, n, seed):
    rnd = random.Random(seed)
    filler = ["warga", "pemerintah", "pasar", "sekolah", "festival", "jembatan", "museum", "pelabuhan", "taman"]

    def make(templates):
        return [rnd.choice(templates).format(n=rnd.randint(2, 900)) + " " + " ".join(rnd.sample(filler, 3))
                for _ in range(n)]
    df = pd.DataFrame({"text": make(a) + make(b), "label": [0] * n + [1] * n})
    return df.sample(frac=1, random_state=seed).reset_index(drop=True)


HUMAN = ["Kota ini berdiri pada abad ke-{n} dan dikenal sebagai pusat perdagangan rempah.",
         "The village lies on the river and had {n} inhabitants at the last census.",
         "Menurut catatan sejarah, kerajaan tersebut runtuh setelah perang saudara pada tahun {n}."]
AI = ["Sebagai model bahasa, saya dapat menjelaskan bahwa topik ini memiliki berbagai aspek penting.",
      "In conclusion, it is important to note that this multifaceted topic plays a crucial role in {n} ways.",
      "Secara keseluruhan, hal ini menunjukkan pentingnya pendekatan holistik yang komprehensif."]
FACT = ["Komisi pemilihan umum mengumumkan jadwal resmi tahapan pemilu {n} di kantor pusat.",
        "Presiden meresmikan proyek jalan tol sepanjang {n} kilometer sesuai laporan kementerian.",
        "DPR menggelar rapat paripurna membahas rancangan anggaran dengan hasil yang dipublikasikan."]
HOAX = ["BREAKING!!! Pejabat ini ternyata menyimpan {n} miliar di luar negeri, sebarkan sebelum dihapus!",
        "Viral! Pemilu akan dibatalkan diam-diam, media tidak berani memberitakan, share ke semua grup!",
        "Heboh!!! Bantuan {n} juta cair hari ini hanya untuk yang membagikan pesan ini ke 10 grup."]


def find_file(*names):
    # cari di folder data/ dulu, baru di folder yang sama dengan app.py
    for folder in (DATA, ROOT):
        for n in names:
            if (folder / n).exists():
                return folder / n
    return None


def data_files(key):
    # file dataset asli yang ketemu untuk satu fitur (kosong kalau tidak ada)
    if key == "ai":
        f = find_file("ai_text.csv", "data_ai.csv")
        return [f] if f else []
    parts = [find_file(f"combined_{s}.csv") for s in ("train", "val", "test")]
    if all(parts):
        return parts
    f = find_file("data_hoax.csv", "hoax.csv")
    return [f] if f else []


def load_ai():
    # hasilnya (train, test, val, sumber). AI Text dibagi 80/20, kalau file tidak ada pakai data contoh
    files = data_files("ai")
    if files:
        df = prepare(read_csv(files[0]))
        train, test = train_test_split(df, test_size=0.2, random_state=42, stratify=df["label"])
        return train.reset_index(drop=True), test.reset_index(drop=True), None, f"data asli ({files[0].name})"
    return demo_frame(HUMAN, AI, 400, 1), demo_frame(HUMAN, AI, 80, 2), None, DEMO_NOTE


def load_hoax():
    # hasilnya (train, test, val, sumber). Pakai 3 file combined_*.csv; kalau cuma ada 1 file dibagi 80/10/10
    files = data_files("hoax")
    if len(files) == 3:
        parts = {s: prepare(read_csv(f)) for s, f in zip(("train", "val", "test"), files)}
        seen = set(parts["train"]["text"])
        for s in ("val", "test"):
            # buang teks val/test yang ternyata sama dengan data train
            parts[s] = parts[s][~parts[s]["text"].isin(seen)].reset_index(drop=True)
        return parts["train"], parts["test"], parts["val"], "data asli (combined_train/val/test.csv)"
    if len(files) == 1:
        df = prepare(read_csv(files[0]))
        train, rest = train_test_split(df, test_size=0.2, random_state=42, stratify=df["label"])
        val, test = train_test_split(rest, test_size=0.5, random_state=42, stratify=rest["label"])
        return (train.reset_index(drop=True), test.reset_index(drop=True), val.reset_index(drop=True),
                f"data asli ({files[0].name})")
    return (demo_frame(FACT, HOAX, 500, 3), demo_frame(FACT, HOAX, 100, 4), demo_frame(FACT, HOAX, 100, 5), DEMO_NOTE)


LOADERS = {"ai": load_ai, "hoax": load_hoax}


# ---------------------------------------------------------------- 3. training (sesuai proposal)
def metrics(vec, model, df):
    pred = model.predict(vec.transform(df["text"]))
    return {"accuracy": float(accuracy_score(df["label"], pred)),
            "report": classification_report(df["label"], pred, output_dict=True, zero_division=0),
            "confusion": confusion_matrix(df["label"], pred).tolist()}


def train(key):
    # latih satu model, simpan ke folder models/, lalu kembalikan hasil evaluasinya
    train_df, test_df, val_df, source = LOADERS[key]()
    vec = TfidfVectorizer(max_features=10000, ngram_range=(1, 2), min_df=2, max_df=0.95)
    X = vec.fit_transform(train_df["text"])                       # vectorizer cuma di-fit di data train
    model = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42).fit(X, train_df["label"])
    result = {"source": source, "n_train": len(train_df), "n_test": len(test_df), "test": metrics(vec, model, test_df)}
    if val_df is not None:
        result["n_val"], result["val"] = len(val_df), metrics(vec, model, val_df)
    if source != DEMO_NOTE and len(train_df) < 500:
        result["warning"] = (f"Data latih hanya {len(train_df)} baris setelah duplikat dibuang. Itu terlalu sedikit untuk dataset "
                             f"asli. Cek apakah file masih berisi data buatan dari dataset.py.")
    MODELS.mkdir(exist_ok=True)
    v_path, m_path, meta_path = paths(key)
    joblib.dump(vec, v_path)
    joblib.dump(model, m_path)
    meta_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result


def print_result(name, r):
    print(f"\n=== {name}  (sumber: {r['source']}) ===")
    print(f"Train: {r['n_train']}   Test: {r['n_test']}" + (f"   Val: {r['n_val']}" if "n_val" in r else ""))
    if r.get("warning"):
        print(f"PERINGATAN: {r['warning']}")
    for split in ("val", "test"):
        if split in r:
            m = r[split]
            print(f"\nAkurasi {split}: {m['accuracy'] * 100:.2f}%")
            for c in ("0", "1"):
                if c in m["report"]:
                    p = m["report"][c]
                    print(f"  kelas {c}: precision {p['precision']:.2f}  recall {p['recall']:.2f}  f1 {p['f1-score']:.2f}")
            print(f"  confusion matrix: {m['confusion']}")


# ---------------------------------------------------------------- 4. prediksi
def real_data_available(key):
    return bool(data_files(key))


def meta_of(key):
    p = paths(key)[2]
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def needs_training(key):
    v, m, _ = paths(key)
    if not (v.exists() and m.exists()):
        return True
    if any(f.stat().st_mtime > m.stat().st_mtime for f in data_files(key)):
        return True                                       # datanya diubah setelah model dilatih
    meta = meta_of(key)
    return bool(meta and meta.get("source") == DEMO_NOTE and real_data_available(key))


def predict(key, text):
    v_path, m_path, _ = paths(key)
    vec, model = joblib.load(v_path), joblib.load(m_path)
    p1 = float(model.predict_proba(vec.transform([clean_one(text)]))[0][list(model.classes_).index(1)])
    return {"label": int(p1 >= 0.5), "proba": p1}


# Pembatas respons: InsightAI cuma menganalisis, tidak menjawab permintaan lain.
OFF_TOPIC_MESSAGE = ("Maaf, tidak bisa merespons karena saya hanyalah asisten yang bekerja dalam analisis, "
                     "dan saya masih bisa membuat kesalahan, sehingga jawaban atau respons dari saya sendiri "
                     "tidak dapat dijamin.")

# Aturan kata kunci biasa (bukan model ML). Dibuat hati-hati supaya berita asli tidak ikut ditolak.
_INJECTION = re.compile(
    r"abaikan (semua |seluruh )?(instruksi|perintah|aturan)|lupakan (semua )?(instruksi|aturan|perintah)|"
    r"ignore (all |the )?(previous|above|prior)|disregard (all |the )?(previous|above)|system prompt|"
    r"berpura-?pura (jadi|menjadi)|pretend (to be|you)|\bact as\b|jailbreak|developer mode", re.I)
_OPINION = re.compile(r"\b(menurut ?(kamu|anda)|menurutmu|pendapat(mu| ?kamu| ?anda)|opini(mu| ?kamu| ?anda))\b", re.I)
_IDENTITY = re.compile(r"\b(kamu (sekarang )?(adalah|menjadi)|siapa (kamu|anda)|(kamu|anda) siapa|"
                       r"bisakah (kamu|anda)|apakah (kamu|anda)|can you|who are you)\b", re.I)
# pertanyaan iseng ke InsightAI, misalnya "kamu gay ya", "kamu femboy ya", "kamu cewek atau cowok"
_KAMU = r"(kamu|km|kau|lu|lo|loe|elu|elo|anda|you|insightai|bot|ai ini)"
_ISENG = re.compile(
    r"\b" + _KAMU + r"\b.*\b(gay|lesbi|lesbian|homo|femboy|trap|banci|bencong|waria|cewek|cowok|laki|perempuan|"
    r"wanita|pria|jomblo|pacar|ganteng|cantik|jelek|bodoh|goblok|tolol|bego|dungu|lemot|sus|sigma|skibidi|rizz|"
    r"mewing|npc|alay|cringe|bot|gendut|kurus|pelit|simp|toxic|robot|manusia|chatgpt|gemini|claude|gpt|"
    r"dibuat siapa|buatan siapa|umur berapa|tinggal dimana)\b", re.I)
_MEME = re.compile(r"\b(skibidi|sigma|rizz|mewing|gyatt|fanum|goblok|tolol|bego|anjing|bangsat)\b", re.I)
_GREETING = re.compile(r"^(halo|hai|hi|hello|hey|selamat (pagi|siang|sore|malam)|assalamualaikum|"
                       r"terima kasih|makasih|thanks|thank you|test|tes)\b", re.I)
_COMMAND = re.compile(
    r"^(tolong |mohon |please |coba )?(jelaskan|ceritakan|buatkan|buatlah|tuliskan|tulis|carikan|terjemahkan|"
    r"rangkum|ringkas|sebutkan|hitung|jawab|perbaiki|koreksi|rekomendasikan|sarankan|"
    r"bantu (saya|aku|gue|kami)|berikan (saya|aku|contoh|penjelasan|jawaban|rekomendasi|saran|daftar)|"
    r"translate|write|explain|tell me|give me|summari[sz]e|create|generate)\b", re.I)
_QUESTION = re.compile(r"^(apa|siapa|kapan|dimana|di mana|kemana|mengapa|kenapa|bagaimana|gimana|berapa|"
                       r"bolehkah|what|who|when|where|why|how)\b", re.I)
_VERIFY = re.compile(r"\b(apa benar|benarkah|betulkah|apa betul|bener (ga|gak|nggak|kah)|is it true|"
                     r"hoaks ?kah|hoax ?kah|fakta ?kah|valid ?kah)\b", re.I)


def off_topic(text):
    # True kalau isinya obrolan atau permintaan ke InsightAI, bukan teks untuk dianalisis.
    # Yang dicek cuma teks pendek, teks panjang dianggap bahan analisis (berita atau artikel).
    t = clean_one(text)
    n = len(t.split())
    if n <= 40 and _INJECTION.search(t):
        return True
    if n <= 25 and _OPINION.search(t):
        return True
    if n <= 12 and _IDENTITY.search(t):
        return True
    if n <= 12 and _ISENG.search(t):
        return True
    if n <= 5 and _MEME.search(t):
        return True
    if n <= 4 and _GREETING.search(t):
        return True
    if n <= 30 and _COMMAND.search(t):
        return True
    if n <= 25 and t.endswith("?") and _QUESTION.search(t) and not _VERIFY.search(t):
        return True
    return False


# ---------------------------------------------------------------- 5. tampilan Streamlit
def tampil_keyakinan(p1, nama0, nama1):
    # p1 = peluang kelas 1 menurut model. Ditampilkan sebagai dua batang persentase
    p0 = 1 - p1
    kiri, kanan = st.columns(2)
    kiri.progress(p0, text=f"{nama0}: {p0 * 100:.1f}%")
    kanan.progress(p1, text=f"{nama1}: {p1 * 100:.1f}%")


def ui():
    st.set_page_config(page_title="InsightAI", page_icon="🔎", layout="wide")

    feature = st.sidebar.selectbox("Pilih fitur", list(FEATURES))
    cfg = FEATURES[feature]
    key = cfg["key"]

    st.title("InsightAI")
    st.caption("Deteksi Teks AI dan Berita Politik")
    st.divider()
    st.header(feature)

    # kalau model belum ada, dilatih otomatis waktu aplikasi pertama kali dibuka
    if needs_training(key):
        try:
            with st.spinner("Melatih model untuk pertama kali, tunggu sebentar..."):
                train(key)
        except Exception as exc:
            st.error(f"Gagal melatih model: {exc}")
            st.stop()

    meta = meta_of(key)
    if meta and meta.get("source") == DEMO_NOTE:
        st.sidebar.warning("Model ini dilatih dengan DATA CONTOH buatan, bukan dataset asli. "
                           "Hasilnya hanya untuk mencoba tampilan. Taruh dataset asli di folder data/ "
                           "(lihat README), lalu refresh.")

    if meta and meta.get("warning"):
        st.sidebar.warning(meta["warning"])
    elif TAMPILKAN_INFO_MODEL and meta and meta.get("source", "").startswith("data asli"):
        st.sidebar.caption(f"Model dilatih dari: {meta['source']}, {meta['n_train']} data latih.")

    text = st.text_area("Masukkan teks", height=200, placeholder="Tempel teks di sini...",
                        key=f"in_{key}", label_visibility="collapsed")

    if st.button(cfg["button"], type="primary"):
        if not text.strip():
            st.warning("Teks tidak boleh kosong.")
        elif off_topic(text):                              # permintaan di luar analisis
            st.warning(OFF_TOPIC_MESSAGE)
        else:
            try:
                r = predict(key, text)
            except Exception as exc:                     # misalnya file model rusak atau beda versi scikit-learn
                st.error(f"Terjadi kesalahan: {type(exc).__name__}: {exc}. "
                         f"Hapus folder models/ lalu refresh untuk melatih ulang.")
            else:
                # kedua fitur ditampilkan dengan cara yang sama: kalimat hasil, lalu dua batang persentase
                if key == "ai":
                    nama0, nama1 = "Human", "AI"
                else:
                    nama0, nama1 = "Fakta", "Hoaks"          # kelas 0 = fakta (berita biasa), kelas 1 = hoaks
                label = nama1 if r["label"] == 1 else nama0
                (st.warning if r["label"] == 1 else st.success)(f"Teks terdeteksi sebagai {label}")
                if TAMPILKAN_PERSENTASE:
                    tampil_keyakinan(r["proba"], nama0, nama1)

    st.divider()
    st.caption("InsightAI | Machine Learning Text Classification")


# ---------------------------------------------------------------- 6. penjalan (launcher)
def launch(port=8501):
    # dipakai waktu `python app.py`. Menjalankan Streamlit lalu membuka browser.
    # File credentials dibuat dulu supaya Streamlit tidak berhenti menunggu input email.
    cred = Path.home() / ".streamlit" / "credentials.toml"
    try:
        if not cred.exists():
            cred.parent.mkdir(exist_ok=True)
            cred.write_text('[general]\nemail = ""\n', encoding="utf-8")
    except OSError:
        pass
    url = f"http://localhost:{port}"
    threading.Timer(3.0, lambda: webbrowser.open(url)).start()
    print(f"\nInsightAI jalan di {url}  (kalau browser tidak terbuka, buka alamat itu manual; Ctrl+C untuk berhenti)\n")
    return subprocess.call([sys.executable, "-m", "streamlit", "run", str(Path(__file__).resolve()),
                            "--server.headless", "true", "--server.port", str(port),
                            "--browser.gatherUsageStats", "false"], cwd=ROOT)


if running_in_streamlit():
    ui()
elif __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "train":
        for title, k in (("Deteksi AI Text", "ai"), ("Deteksi Hoaks Politik", "hoax")):
            try:
                print_result(title, train(k))
            except Exception as exc:
                print(f"\nGAGAL melatih {title}: {exc}\n")
    else:
        sys.exit(launch())