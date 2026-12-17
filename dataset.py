import argparse
import csv
import getpass
import json
import os
import re
import socket
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "data" / "ai_text.csv"
# Model sesuai proposal. Kalau namanya tidak dikenali kuncimu, jalankan --list-models lalu ubah daftar ini.
MODELS = ["gemma-4-31b-it", "gemma-4-26b-a4b-it"]
FIELDS = ["topic", "title", "model", "label", "word_count", "text"]
MIN_WORDS, MAX_WORDS = 80, 220
UA = "InsightAI-course-project/1.0 (student project)"


# ------------------------------------------------------------------ jaringan
def http_json(url, payload=None, headers=None, timeout=60):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    h = {"Content-Type": "application/json", "User-Agent": UA, **(headers or {})}
    with urllib.request.urlopen(urllib.request.Request(url, data=data, headers=h), timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def wiki_random(lang="id", k=20):
    """Ambil k artikel Wikipedia acak beserta paragraf pembukanya -> [(judul, teks)]."""
    q = {"action": "query", "format": "json", "generator": "random", "grnnamespace": 0, "grnlimit": k,
         "prop": "extracts", "exintro": 1, "explaintext": 1, "exlimit": "max"}
    data = http_json(f"https://{lang}.wikipedia.org/w/api.php?" + urllib.parse.urlencode(q))
    pages = data.get("query", {}).get("pages", {}).values()
    return [(p.get("title", ""), p.get("extract", "")) for p in pages]


_shown = {}


def gemma(model, prompt, key, tries=6):
    """Minta satu teks dari model Gemma. Menunggu otomatis kalau kena batas kecepatan (429)."""
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    body = {"contents": [{"parts": [{"text": prompt}]}]}
    for attempt in range(tries):
        try:
            data = http_json(url, body, {"x-goog-api-key": key}, timeout=180)
            parts = data["candidates"][0]["content"]["parts"]
            return "".join(p.get("text", "") for p in parts if not p.get("thought")).strip()
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "ignore")[:600]
            if e.code in (429, 500, 503) and attempt < tries - 1:
                wait = 10 * (attempt + 1)
                print(f"   (server sibuk/batas kecepatan, tunggu {wait} detik...)")
                if not _shown.get(e.code):                     # tampilkan alasan dari Google sekali saja
                    _shown[e.code] = True
                    try:
                        msg = json.loads(detail)["error"]["message"]
                    except Exception:
                        msg = detail
                    print(f"   [alasan dari Google, HTTP {e.code}] {msg[:400]}")
                time.sleep(wait)
                continue
            if e.code == 404:
                raise SystemExit(f"\nModel '{model}' tidak ditemukan. Jalankan:  python build_ai_dataset.py --list-models\n"
                                 f"lalu ubah daftar MODELS di build_ai_dataset.py.\n{detail}")
            if e.code in (400, 401, 403):
                raise SystemExit(f"\nAPI key ditolak atau tidak valid (HTTP {e.code}). Cek kuncimu.\n{detail}")
            raise
        except (KeyError, IndexError, ValueError):
            return ""                                          # jawaban kosong / diblokir
        except (TimeoutError, socket.timeout, urllib.error.URLError, ConnectionError, OSError) as e:
            wait = 5 * (attempt + 1)                           # koneksi lambat/putus: tunggu lalu coba lagi
            print(f"   (koneksi lambat/terputus: {type(e).__name__}; coba lagi dalam {wait} detik...)")
            time.sleep(wait)
    return ""                                                  # menyerah untuk topik ini; topik lain tetap lanjut


def list_models(key):
    data = http_json("https://generativelanguage.googleapis.com/v1beta/models?pageSize=200", None, {"x-goog-api-key": key})
    names = [m["name"].replace("models/", "") for m in data.get("models", [])
             if "generateContent" in m.get("supportedGenerationMethods", [])]
    gem = [n for n in names if "gemma" in n.lower()]
    print("Model Gemma yang bisa dipakai kuncimu:")
    print("\n".join("  " + n for n in gem) if gem else "  (tidak ada; coba kunci/akun lain)")


# ------------------------------------------------------------------ pembersihan
def words(t):
    return len(t.split())


def clean_wiki(text):
    """Rapikan paragraf Wikipedia, potong di akhir kalimat supaya <= MAX_WORDS. None kalau tidak layak."""
    t = re.sub(r"\s+", " ", text or "").strip()
    if not t or re.search(r"may refer to|dapat merujuk|disambiguation|halaman disambiguasi", t, re.I):
        return None
    if words(t) > MAX_WORDS:
        cut = " ".join(t.split()[:MAX_WORDS])
        end = max(cut.rfind(". "), cut.rfind("! "), cut.rfind("? "))
        t = cut[:end + 1] if end > 0 else cut
    return t if words(t) >= MIN_WORDS else None


def clean_ai(text):
    """Buang format markdown dan kalimat pembuka seperti 'Tentu, ini paragrafnya:'."""
    t = re.sub(r"[*#`_>]+", "", text or "")
    lines = [ln.strip() for ln in t.splitlines() if ln.strip()]
    if lines and (lines[0].endswith(":") or re.match(r"^(tentu|baik|berikut|ini adalah|sure|here)", lines[0], re.I)
                  and words(lines[0]) < 20):
        lines = lines[1:]
    return re.sub(r"\s+", " ", " ".join(lines)).strip()


# ------------------------------------------------------------------ pembuatan dataset
def prompt_for(title, n_words, lang):
    if lang == "id":
        return (f"Tulis satu paragraf pengantar bergaya ensiklopedia tentang \"{title}\" dalam bahasa Indonesia, "
                f"sekitar {n_words} kata. Langsung tulis paragrafnya saja dalam satu blok teks. "
                f"Jangan tulis rencana, analisis, draf, catatan, judul, daftar, atau kalimat pembuka.")
    return (f"Write one encyclopedia-style introductory paragraph about \"{title}\" in English, about {n_words} words. "
            f"Output only the paragraph as one block of text. Do not write plans, analysis, drafts, notes, titles, "
            f"lists, or any preamble.")


PLAN_RE = re.compile(r"^(topic|style|constraint|constraints|draft|note|notes|word count|target|language|format|task|"
                     r"requirement|requirements|output|final|plan|step|analysis|thinking|let me|okay|ok,|\d+[.)]|[-\u2022])", re.I)


def strip_preamble(lines):
    """Buang baris pembuka pendek seperti 'Tentu, ini paragrafnya:' di awal."""
    lines = [ln.strip() for ln in lines if ln.strip()]
    while len(lines) > 1 and words(lines[0]) < 20 and (
            lines[0].endswith(":") or re.match(r"^(tentu|baik|berikut|ini adalah|sure|here)", lines[0], re.I)):
        lines = lines[1:]
    return lines


def pick_answer(raw, target):
    """Ambil paragraf jawaban yang panjangnya wajar dan bukan rencana/draf model. None kalau tidak ada."""
    lo, hi = max(40, int(target * 0.5)), int(target * 1.6) + 10
    paras = [re.sub(r"\s+", " ", " ".join(strip_preamble(re.sub(r"[*#`_>]+", "", p).splitlines()))).strip()
             for p in re.split(r"\n\s*\n", raw or "")]
    ok = [p for p in paras if lo <= words(p) <= hi and not PLAN_RE.match(p)
          and not re.search(r"\b(Style|Topic|Constraint|Word count)\s*:", p)]
    return ok[-1] if ok else None


def read_done(path):
    if not path.exists():
        return set(), 0
    with open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    return {r["title"] for r in rows}, len(rows) // 2


def build(n, lang, sleep, key, out=OUT, wiki=wiki_random, ask=gemma, models=None):
    models = models or MODELS
    out.parent.mkdir(parents=True, exist_ok=True)
    seen, pairs = read_done(out)
    new_file = not out.exists() or out.stat().st_size == 0
    start_pairs, skipped, t0 = pairs, 0, time.time()
    print(f"Sudah ada {pairs} pasang. Target {n} pasang ({n * 2} baris).")
    with open(out, "a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        if new_file:
            w.writeheader()
        empty_batches = 0
        while pairs < n:
            try:
                batch = wiki(lang)
            except Exception as e:                             # Wikipedia lambat/putus sesaat
                print(f"   (gagal mengambil Wikipedia: {type(e).__name__}; coba lagi...)")
                time.sleep(5)
                empty_batches += 1
                if empty_batches >= 15:
                    raise SystemExit("Terlalu banyak kegagalan berturut-turut. Cek koneksi internetmu.")
                continue
            good = 0
            for title, extract in batch:
                if pairs >= n:
                    break
                human = clean_wiki(extract)
                if not human or title in seen:
                    continue
                model = models[pairs % len(models)]
                try:
                    raw = ask(model, prompt_for(title, words(human), lang), key)
                except Exception as e:                         # error tak terduga: lewati topik ini saja
                    print(f"   lewati '{title}' ({type(e).__name__})")
                    continue
                time.sleep(sleep)
                ai = pick_answer(raw, words(human))
                if not ai:
                    skipped += 1
                    print(f"   lewati '{title}' (jawaban model tidak berupa satu paragraf yang wajar; "
                          f"{words(raw)} kata)")
                    if skipped <= 3:
                        dbg = out.parent / "debug_respons_mentah.txt"
                        with open(dbg, "a", encoding="utf-8") as d:
                            d.write(f"=== {title} (target {words(human)} kata, model {model}) ===\n{raw}\n\n")
                    if skipped >= 25 and pairs == start_pairs:
                        raise SystemExit("\nHampir semua jawaban model ditolak (bukan paragraf yang wajar). "
                                         "Kirim isi data/debug_respons_mentah.txt ke Claude untuk dicek.")
                    continue
                w.writerow({"topic": title, "title": title, "model": "Wikipedia", "label": 0,
                            "word_count": words(human), "text": human})
                w.writerow({"topic": title, "title": title, "model": model, "label": 1,
                            "word_count": words(ai), "text": ai})
                f.flush()
                seen.add(title)
                pairs += 1
                good += 1
                done = pairs - start_pairs
                if done % 5 == 0 or pairs == n:
                    el = time.time() - t0
                    eta = el / done * (n - pairs) / 60
                    print(f"{pairs}/{n} pasang  (rata-rata {el / done:.0f} detik/pasang, sisa kira-kira {eta:.0f} menit)")
            empty_batches = 0 if good else empty_batches + 1
            if empty_batches >= 15:
                raise SystemExit("Terlalu banyak percobaan gagal berturut-turut. Cek koneksi internet dan model.")
    print(f"\nSelesai: {out}  ({pairs * 2} baris, seimbang 50:50)")
    return pairs


def main():
    ap = argparse.ArgumentParser(description="Bikin data/ai_text.csv (Wikipedia vs Gemma)")
    ap.add_argument("--n", type=int, default=1120, help="jumlah PASANG (default 1120 -> 2.240 baris)")
    ap.add_argument("--lang", default="id", choices=["id", "en"], help="bahasa Wikipedia dan teks AI (default id)")
    ap.add_argument("--sleep", type=float, default=4.0, help="jeda antar permintaan (detik) agar tidak kena batas")
    ap.add_argument("--model", help="pakai SATU model saja, mis. gemma-4-26b-a4b-it (biasanya lebih cepat)")
    ap.add_argument("--list-models", action="store_true", help="tampilkan model Gemma yang tersedia lalu keluar")
    args = ap.parse_args()
    key = os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY") or getpass.getpass(
        "Tempel API key Google AI Studio (ketikan tidak terlihat), lalu Enter: ").strip()
    if not key:
        sys.exit("API key kosong.")
    if args.list_models:
        return list_models(key)
    try:
        build(args.n, args.lang, args.sleep, key, models=[args.model] if args.model else None)
    except KeyboardInterrupt:
        print("\nDihentikan. Jalankan lagi perintah yang sama untuk melanjutkan.")


if __name__ == "__main__":
    main()