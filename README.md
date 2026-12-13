# cpu-llm-capacity-planning

Harness, data mentah, dan skrip analisis untuk studi empiris **penyajian LLM pada infrastruktur tanpa GPU**: penyetelan konkurensi (NUM_PARALLEL) dan perencanaan kapasitas di bawah sasaran layanan (SLO) *time-to-first-token* (TTFT).

Repositori ini merupakan materi pendukung reproduksibilitas untuk artikel *"Penyajian Model Bahasa Besar (LLM) pada Infrastruktur Tanpa GPU: Studi Empiris Penyetelan Konkurensi dan Perencanaan Kapasitas"* (naskah sedang disiapkan).

## Ringkasan

Banyak organisasi memiliki server **CPU** tanpa akselerator GPU. Studi ini mengukur:

1. **Laju decode satu permintaan** (*single-stream*) untuk lima model terbuka 2B–8B.
2. **Pengaruh satu parameter konkurensi runtime** (`NUM_PARALLEL`) terhadap throughput agregat dan latensi (sebelum vs sesudah).
3. **Titik jenuh (saturasi)** throughput pada 1–32 permintaan serentak, lalu menurunkannya menjadi aturan kapasitas pengguna serentak pada SLO TTFT tertentu.

Temuan inti: menaikkan `NUM_PARALLEL` dari 1 → 4 (tanpa menambah perangkat keras) menaikkan throughput 8 pengguna 3,1–3,4× dan memangkas TTFT ~5×; throughput mendatar tepat pada titik konkurensi = `NUM_PARALLEL`.

## Lingkungan uji

| Komponen | Spesifikasi |
|---|---|
| CPU | 2× Intel Xeon Gold 5218 (total 32 inti fisik / 64 utas), AVX-512 + AVX512_VNNI, tanpa AMX |
| GPU | — (tidak ada akselerator) |
| VM | 32 vCPU, 23 GiB RAM |
| Runtime | Ollama 0.30.11 (backend llama.cpp), gateway kompatibel-OpenAI (AnythingLLM) |
| Model | gemma2:2b, qwen2.5:3b, llama3.2:3b, phi4-mini (±3,8B), llama3.1:8b — seluruhnya kuantisasi 4-bit (Q4) |

## Struktur repositori

```
scripts/
  llmbench.py      # harness benchmark (pustaka standar Python, tanpa dependensi)
  make_figs.py     # membuat Gambar 1–5 dari CSV
  model_stats.py   # ringkasan statistik karakterisasi model
data/
  bench-before-np1.csv       # NUM_PARALLEL=1 (kondisi dasar)
  bench-after-np4.csv        # NUM_PARALLEL=4 (kondisi tersetel)
  bench-saturation-np4.csv   # sapuan 1–32, 3 ulangan
  bench-models-single.csv    # karakterisasi 5 model, c=1, 5 ulangan
  bench-models-llama32.csv   # karakterisasi llama3.2 (c=1)
figures/
  fig1..fig5 .png
```

## Cara reproduksi

**Prasyarat:** Python 3 (tanpa dependensi eksternal), Ollama berjalan lokal, model sudah di-`pull`.

Harness mengirim permintaan *streaming* langsung ke runtime lokal (`http://127.0.0.1:11434/api/generate`) dan mencatat per-batch: throughput agregat (tok/s), decode per-permintaan, TTFT, serta latensi p50/maksimum.

```
python3 scripts/llmbench.py <model1,model2,...> <c1,c2,...> [num_predict] [reps] [label]
```

Contoh yang menghasilkan masing-masing CSV:

```bash
# Kondisi dasar (server NUM_PARALLEL=1)
python3 scripts/llmbench.py llama3.1:8b,qwen2.5:3b 1,2,4,8 64 1 before-np1

# Kondisi tersetel (server NUM_PARALLEL=4)
python3 scripts/llmbench.py llama3.1:8b,qwen2.5:3b 1,2,4,8 64 1 after-np4

# Sapuan saturasi (3 ulangan)
python3 scripts/llmbench.py llama3.1:8b,qwen2.5:3b 1,2,4,8,16,32 64 3 saturation-np4

# Karakterisasi 5 model (c=1, 5 ulangan)
python3 scripts/llmbench.py gemma2:2b,qwen2.5:3b,phi4-mini,llama3.1:8b 1 64 5 models-single
```

> `num_predict` (panjang keluaran) mengatur beban decode per permintaan agar perbandingan adil; ini **terpisah** dari `NUM_PARALLEL` yang mengatur jumlah permintaan paralel di sisi runtime.

Membuat gambar dari CSV:

```bash
python3 scripts/make_figs.py     # periksa/atur path CSV di bagian atas skrip bila perlu
```

## Konfigurasi runtime (variabel lingkungan Ollama)

Kondisi **tersetel** menggunakan:

```
OLLAMA_NUM_PARALLEL=4        # tuas kapasitas utama (dasar = 1)
OLLAMA_NUM_THREADS=16
OLLAMA_KEEP_ALIVE=24h        # model tetap termuat (hindari cold start)
OLLAMA_MAX_LOADED_MODELS=3
OLLAMA_FLASH_ATTENTION=1
OLLAMA_KV_CACHE_TYPE=q8_0
OLLAMA_HOST=127.0.0.1        # hanya loopback (bukan 0.0.0.0) demi keamanan
```

## Kamus data (kolom CSV)

| Kolom | Arti |
|---|---|
| `model` | nama model |
| `concurrency` | jumlah permintaan serentak (c) |
| `num_predict` | panjang keluaran per permintaan (token) |
| `ok` / `fail` | jumlah permintaan sukses / gagal |
| `wall_s` | waktu dinding batch (detik) |
| `agg_tok_s` | throughput agregat (token/detik) |
| `per_req_tok_s` | laju decode rata-rata per permintaan (token/detik) |
| `ttft_s` | rata-rata time-to-first-token (detik) |
| `lat_p50_s` / `lat_max_s` | latensi median / maksimum (detik) |
| `rep` / `label` | indeks ulangan / label eksperimen |

## Lisensi

- **Kode** (`scripts/`): MIT License (lihat `LICENSE`).
- **Data & gambar** (`data/`, `figures/`): CC BY 4.0 — silakan dipakai ulang dengan atribusi.

## Sitasi

Naskah sedang disiapkan. Entri sitasi akan ditambahkan setelah terbit.
