import re
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

def rapikan_teks(teks):
    teks = str(teks)
    teks = re.sub(r'http\S+|www\S+|@\w+', '', teks)
    teks = re.sub(r'\s+', ' ', teks).strip()
    return teks

def latih_dan_simpan(nama_file_csv, nama_model):
    data = pd.read_csv(nama_file_csv).dropna()
    data["teks_bersih"] = data["teks"].apply(rapikan_teks)

    X_latih, X_uji, y_latih, y_uji = train_test_split(
        data["teks_bersih"], data["label"], test_size=0.2, random_state=42
    )

    tfidf = TfidfVectorizer(max_features=10000, ngram_range=(1, 2), min_df=2, max_df=0.95)
    X_latih_angka = tfidf.fit_transform(X_latih)
    X_uji_angka = tfidf.transform(X_uji)

    model = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
    model.fit(X_latih_angka, y_latih)

    tebakan = model.predict(X_uji_angka)
    skor_akurasi = accuracy_score(y_uji, tebakan) * 100
    print(f"Model '{nama_model}' selesai dilatih! Akurasi ujian: {skor_akurasi:.2f}%")

    joblib.dump(tfidf, f"tfidf_{nama_model}.pkl")
    joblib.dump(model, f"model_{nama_model}.pkl")

if __name__ == "__main__":
    latih_dan_simpan("data_hoax.csv", "hoax")
    latih_dan_simpan("data_ai.csv", "ai")
