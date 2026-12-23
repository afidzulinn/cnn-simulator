# Desain Sistem: Simulator CNN Interaktif (Dasar hingga Advanced)

**Tanggal:** 2026-12-23
**Workspace:** `c:\Users\omnia teknologi\Documents\simulator-nn`
**Bahasa UI:** Bahasa Indonesia yang ramah pemula, lugas, dan mudah dicerna — setiap istilah teknis ML (*Kernel, Stride, Padding, Dilation, ReLU, Pooling, Softmax, Backpropagation, Gradien, Receptive Field, Residual*) selalu didampingi penjelasan singkat dalam bahasa sehari-hari.

---

## 1. Tujuan & Latar Belakang

Pengguna sedang mempelajari algoritma **Convolutional Neural Network (CNN)** dan menginginkan simulator web interaktif berbahasa Indonesia—terinspirasi dari kejernihan visual *Simulator Konvolusi 2D* (klik sel matriks, jendela geser 3×3 berwarna, kernel berkode warna positif/nol/negatif, rincian perkalian elemen per langkah, tombol Prev/Auto-Play/Next)—namun diperluas secara progresif dari tingkat **dasar sampai advanced** agar pengguna benar-benar memahami cara kerja CNN secara matematis maupun arsitektural.

Pengguna secara khusus meminta **backend yang solid (Rust)** dan **frontend yang menarik**.

---

## 2. Goals, Non-Goals, dan Anti-Goals

### Goals
1. **4 Modul Belajar Progresif** dalam satu aplikasi web yang menyatu:
   - **Lab 1 — Dasar (Konvolusi 2D):** Grid input dapat diklik/ubah, kernel 3×3 (preset & edit manual), jendela geser interaktif, rincian perkalian tiap elemen per langkah, Prev/Auto-Play/Next, ditambah kontrol **Padding, Stride, Dilation** dan rumus ukuran output live.
   - **Lab 2 — Pipeline (Forward Pass Utuh):** Input (Grayscale 1-channel atau RGB 3-channel) → Multi-Filter Conv2D → Aktivasi (ReLU / Leaky ReLU) → Pooling (Max / Avg) → Flatten → Fully Connected + Softmax → Prediksi kelas. Klik/hover sel output melacak asal hitungan dan jendela sumber di layer sebelumnya.
   - **Lab 3 — Training & Backpropagation:** Pelatihan nyata di backend Rust dengan 2 mode: (a) **Belajar 1 Kernel** (MSE terhadap target feature map — transparansi penuh rumus gradien $\partial L/\partial K$, $\partial L/\partial b$, $\partial L/\partial X$ dan pembaruan $K_{\text{baru}} = K_{\text{lama}} - \eta \cdot \partial L/\partial K$), dan (b) **Mini-CNN Classifier** end-to-end (Conv2D → ReLU → MaxPool → Flatten → FC → Softmax + Cross-Entropy) pada mini-dataset pola 6×6 lengkap dengan kanvas uji gambar manual, kontrol *learning rate*, tombol 1-step & auto-train, dan grafik loss/akurasi live.
   - **Lab 4 — Arsitektur Modern & Receptive Field:**
     - **Receptive Field Explorer:** Tumpuk layer (Conv 3×3, Conv 5×5, Dilated Conv, MaxPool 2×2), klik 1 sel output untuk melihat *bounding box* receptive field teoretis + peta panas (*heatmap*) kontribusi efektif pada input + rumus bertahap.
     - **Efisiensi Konvolusi:** Perbandingan **Standard Conv vs 1×1 Pointwise Conv vs Depthwise Separable Conv** lengkap dengan simulasi tensor mini nyata dan hitungan eksak jumlah parameter & MACs (*Multiply-Accumulate*).
     - **Residual / Skip Connection ($y = \text{ReLU}(F(x) + x)$):** Visualisasi langkah-demi-langkah satu blok residual pada input 5×5 + grafik perbandingan aliran magnitudo gradien jaringan **Plain vs Residual** lintas kedalaman layer (*vanishing gradient*).
2. **Backend Rust yang Rapi & Terverifikasi:** Engine matematika CNN murni terpisah dari layer HTTP, validasi dimensi/parameter ketat (tidak *panic* untuk input tak valid), dan lulus *unit test* termasuk *numerical gradient check* untuk seluruh backpropagation.
3. **Frontend Menarik & Responsif:** Gaya terang bersih selaras screenshot referensi sebagai default + tombol ganti tema (*Light / Dark Studio*), animasi transisi mulus, angka rata kolom (`tabular-nums`), dan interaksi langsung tanpa tampilan awal yang kosong atau penuh sesak.

### Non-Goals
- Pelatihan dataset skala besar (MNIST penuh, CIFAR-10, ImageNet) atau akselerasi GPU/CUDA.
- Autentikasi pengguna, database persisten, atau penyimpanan akun/riwayat jangka panjang.
- Editor graf arsitektur bebas (*drag-and-drop DAG builder*) atau ekspor model ke ONNX/PyTorch.

### Anti-Goals
- **Angka palsu / simulasi statis:** Semua output konvolusi, gradien, pembaruan bobot, kurva loss, MACs, dan peta receptive field **wajib dihitung nyata** oleh engine Rust.
- **UI lag saat melangkah/hover:** Interaksi langkah demi langkah (Prev/Next/Auto-Play) dan *hover* sel tidak boleh terasa patah akibat HTTP roundtrip berulang.
- **Layar penuh jargon/rumus tanpa konteks:** Setiap lab harus langsung terbuka dalam preset siap pakai dengan visual bersih dan rincian rumus kontekstual.

---

## 3. Batasan Teknis (Constraints)

- **Lingkungan lokal:** Windows (`x86_64-pc-windows-msvc`), `rustc 1.100.0`, `cargo 1.100.0`, `node v24.18.0`.
- **ExecutionPolicy PowerShell:** `npm.ps1` terblokir di sistem pengguna; semua perintah npm dijalankan lewat `npm.cmd`.
- **Presisi numerik:** Engine Rust menggunakan `f64` untuk mencegah *drift* saat backpropagation dan memastikan *numerical gradient check* akurat (< `1e-5` relative error). Nilai `NaN`/`Inf` pada input ditolak pada batas validasi API.
- **Port & Serving:**
  - Backend Rust listen di `127.0.0.1:3001` (bisa diubah via env `PORT`), dengan CORS aktif untuk Vite dev server (`http://localhost:5173` / `127.0.0.1:5173`).
  - Jika direktori `../frontend/dist` (atau env `STATIC_DIR`) ada, server Rust juga langsung melayani aset statis frontend + fallback `index.html`, sehingga mode produksi cukup dijalankan lewat satu perintah `cargo run`.

---

## 4. Pendekatan yang Dipertimbangkan & Dipilih

1. **Dipilih — Rust HTTP Backend (`axum` + `serde` + `tower-http`) + Frontend `React + TypeScript + Vite`**
   - *Tradeoff:* Dua bahasa (Rust + TypeScript) dan perlu menjalankan server lokal + compile awal dependensi; latensi lokal ~1–3 ms diatasi dengan mengembalikan data langkah lengkap dalam satu respons setiap parameter berubah.
   - *Alasan dipilih:* Pengguna meminta backend yang bagus dengan Rust dan frontend yang menarik; `rustc`/`cargo` sudah terpasang siap pakai; pemisahan *pure engine* Rust dan UI React sangat bersih untuk keandalan numerik maupun kualitas antarmuka.
2. **Tidak dipilih — Rust WebAssembly (`WASM`) + React/TS/Vite**
   - Nol latensi HTTP, tetapi `wasm-pack` dan target `wasm32-unknown-unknown` belum terpasang di mesin pengguna serta tidak menghasilkan arsitektur server API terpisah.
3. **Tidak dipilih — Node.js TypeScript Backend + React/TS/Vite**
   - Satu bahasa dan iterasi awal cepat, tetapi pengguna memilih Rust untuk kekokohan arsitektur dan performa komputasi numerik.

---

## 5. Arsitektur & Kontrak Teknis

### 5.1 Struktur Direktori

```text
simulator-nn/
  backend/
    Cargo.toml
    src/
      main.rs             # Inisialisasi Axum, router, CORS, static file serving
      api.rs              # DTO request/response, validasi batas input, error JSON
      engine/
        mod.rs
        tensor.rs         # Helper Tensor2D/3D (C x H x W), validasi shape, padding
        conv2d.rs         # Conv2D (padding, stride, dilation) + detail langkah per sel
        layers.rs         # ReLU, LeakyReLU, MaxPool2D, AvgPool2D, Flatten, FC, Softmax
        pipeline.rs       # Eksekusi Forward Pass utuh + jejak sumber (traceback)
        training.rs       # Sesi training in-memory: Mode A (Kernel Match) & Mode B (Mini-CNN 6x6)
        modern.rs         # Receptive Field, Conv Efficiency (Std/1x1/Depthwise), Residual Block
  frontend/
    package.json
    tsconfig.json
    vite.config.ts
    index.html
    src/
      main.tsx
      App.tsx             # Header, navigasi 4 lab, toggle tema Light/Dark, status backend
      api/client.ts       # Klien HTTP bertipe ketat + penanganan error Bahasa Indonesia
      types/cnn.ts        # Tipe TypeScript selaras DTO backend Rust
      components/         # MatrixGrid, KernelGrid, BreakdownPanel, PlaybackBar, LossChart, FormulaBadge
      labs/
        BasicConvLab.tsx
        PipelineLab.tsx
        TrainingLab.tsx
        ModernLab.tsx
      styles/
        tokens.css        # Variabel warna Light (default) & Dark Studio, tipografi
        global.css        # Layout kartu, matriks, animasi sliding window, responsivitas
```

### 5.2 Kontrak Backend Rust (`backend/`)

**Dependensi minimal:** `axum`, `tokio` (`rt-multi-thread`, `macros`, `net`), `serde` (`derive`), `serde_json`, `tower-http` (`cors`, `fs`). Seluruh operasi CNN ditulis murni di `src/engine/` tanpa library ML eksternal.

**Format Error Terpadu:**
Input tidak valid (mis. `stride == 0`, `dilation == 0`, matriks tidak persegi/kosong, kernel efektif lebih besar dari input ter-padding, nilai `NaN`/`Inf`, atau `session_id` tidak ditemukan) mengembalikan HTTP `400` atau `404` dengan JSON:
```json
{ "code": "INVALID_DIMENSION", "error": "Ukuran kernel efektif (5×5) melebihi input ter-padding (4×4)." }
```

**Endpoint API:**

1. **`GET /api/health`**
   - Respons: `{ "status": "ok", "engine": "rust-cnn", "version": "0.1.0" }`.

2. **`POST /api/conv2d`** *(Lab 1 — Dasar)*
   - Request: `input` (`3×3`..`9×9`, default `5×5`), `kernel` (`3×3` atau `5×5`, default `3×3`), `bias` (`f64`, default `0.0`), `padding` (`0..=2`), `stride` (`1..=3`), `dilation` (`1..=2`).
   - Rumus validasi ukuran output:
     $$K_{\text{eff}} = (K - 1) \cdot D + 1, \quad H_{\text{out}} = \left\lfloor \frac{H + 2P - K_{\text{eff}}}{S} \right\rfloor + 1$$
     (berlaku simetris untuk $W_{\text{out}}$; wajib $H + 2P \ge K_{\text{eff}}$ dan $W + 2P \ge K_{\text{eff}}$).
   - Respons: `padded_input`, `output`, `output_shape`, `effective_kernel`, `formula_display` (substitusi angka konkret), dan `steps` (daftar seluruh posisi output `(out_row, out_col)` lengkap dengan daftar elemen perkalian `{ in_row, in_col, padded_row, padded_col, input_val, kernel_row, kernel_col, kernel_val, product, is_padding }`, `bias`, dan `total`). Mengirim seluruh `steps` sekaligus membuat tombol Prev/Next/Auto-Play & klik sel output di frontend berjalan instan 60fps tanpa HTTP call tambahan.

3. **`POST /api/pipeline/forward`** *(Lab 2 — Pipeline Forward Pass)*
   - Request:
     - `channels`: `Vec<Vec<Vec<f64>>>` (`1×6×6` Grayscale atau `3×6×6` RGB; menerima ukuran `4×4`..`8×8` yang seragam antar channel).
     - `filters`: `1..=4` filter, masing-masing `{ name, weights: [C][3][3], bias }`.
     - `padding` (`0..=1`), `stride` (`1..=2`).
     - `activation`: `"relu" | "leaky_relu"`, `leaky_alpha` (default `0.1`).
     - `pool_type`: `"max" | "avg"`, `pool_size` (`2`), `pool_stride` (`2`).
     - `fc_weights` & `fc_biases`: opsional; bila kosong, backend membangkitkan bobot klasifikasi preset deterministik yang terkalibrasi untuk 3 kelas intuitif (`Garis Vertikal`, `Garis Horizontal`, `Kotak / Pola Tengah`) sesuai panjang vektor flatten.
   - Respons:
     - Tensor per tahap: `input`, `conv_maps` (disertai rincian kontribusi per channel & bias), `activated_maps`, `pooled_maps` (disertai `source_windows` dan `argmax_coord` untuk MaxPool agar klik sel pooling menyorot jendela & nilai pemenang di layer aktivasi), `flattened` (disertai asal `(filter_idx, row, col)` tiap indeks), `logits`, `probabilities` (Softmax stabil secara numerik dengan pengurangan `max(logit)`), `class_labels`, `predicted_index`, serta ringkasan jumlah parameter & dimensi tiap layer.

4. **Training & Backpropagation** *(Lab 3 — Stateful in-memory)*
   - State disimpan di `Arc<RwLock<SessionStore>>` dengan batas maksimal **32 sesi** (eviksi sesi terlama saat penuh agar memori aman).
   - **Mode A (`kernel_match` — Belajar 1 Kernel):**
     - Input `5×5` + target feature map `3×3` yang dihasilkan dari *kernel rahasia* preset (`tepi_vertikal`, `tepi_horizontal`, `pertajam`, atau `deteksi_sudut`).
     - Parameter belajar: 1 kernel `3×3` + 1 bias `b` (diinisialisasi deterministik dengan PRNG kecil berbasis `seed`).
     - Loss: MSE $L = \frac{1}{9}\sum_{i,j}(\hat{y}_{i,j} - y_{i,j})^2$.
     - Menghitung eksak: `prediction` (`3×3`), `error_map` ($\hat{y} - y$), `d_out` ($\partial L/\partial \hat{y} = \frac{2}{9}(\hat{y} - y)$), `d_kernel` ($\partial L/\partial K$ lengkap dengan rincian kontribusi 9 posisi untuk tiap elemen kernel), `d_bias` ($\partial L/\partial b$), dan `d_input` ($\partial L/\partial X$, konvolusi penuh dengan kernel diputar 180°).
     - Pembaruan SGD: $K_{\text{baru}} = K_{\text{lama}} - \eta \cdot \frac{\partial L}{\partial K}$, $b_{\text{baru}} = b_{\text{lama}} - \eta \cdot \frac{\partial L}{\partial b}$. Menyimpan snapshot `kernel_before` dan `kernel_after` dari langkah terakhir agar UI dapat menampilkan persamaan update bobot secara eksplisit!
   - **Mode B (`classifier` — Mini-CNN Classifier End-to-End):**
     - Dataset mini bawaan: **12 sampel pola `6×6`** yang bersih dan representatif (4 kelas: `Vertikal`, `Horizontal`, `Kotak`, `Silang` — 3 variasi per kelas).
     - Arsitektur tetap yang transparan:
       `Input (1×6×6) → Conv2D (2 filter 3×3, valid, stride 1) → (2×4×4) → ReLU → MaxPool (2×2, stride 2) → (2×2×2) → Flatten (8) → FC (8→4) → Softmax + Cross-Entropy`.
     - Backpropagation analitik penuh per batch (seluruh 12 sampel per epoch):
       `Softmax+CE` ($\hat{p} - y$) → `FC` ($\partial L/\partial W_{fc}, \partial L/\partial b_{fc}, \partial L/\partial \text{flat}$) → `MaxPool` (alirkan gradien hanya ke posisi `argmax`) → `ReLU` (nolkan jika pre-aktivasi $\le 0$) → `Conv2D` ($\partial L/\partial K_f, \partial L/\partial b_f, \partial L/\partial X$).
     - Mengembalikan: `epoch`, `loss`, `accuracy`, `history` (daftar `{ epoch, loss, accuracy }`), `kernels`, `kernel_grads`, `kernel_before`, `fc_weights`, `fc_grads`, serta *trace* forward + backward untuk satu sampel pilihan (`sample_index`, default `0`).
   - Endpoints:
     - `POST /api/train/session` — buat/reset sesi (`mode`, `preset`, `learning_rate`, `seed`), langsung mengembalikan `session_id` dan status awal epoch 0 (beserta gradien awal sebelum update pertama).
     - `POST /api/train/step` — jalankan `steps` (`0..=50`; nilai `0` hanya mengganti sampel inspeksi tanpa mengubah bobot/epoch) langkah SGD dengan `learning_rate` aktif (`0.0001..=2.0`, opsional override) + `sample_index` opsional untuk inspeksi; mengembalikan state terbaru.
     - `POST /api/train/predict` — uji input gambar `6×6` buatan pengguna pada sesi `classifier` aktif, mengembalikan feature map, hasil pooling, logits, dan probabilitas 4 kelas.

5. **Arsitektur Modern & Receptive Field** *(Lab 4)*
   - **`POST /api/modern/receptive-field`**
     - Request: `input_size` (`7..=15`, default `9`), `layers` (`1..=6` layer, tiap layer `{ kind: "conv" | "maxpool", kernel_size, stride: 1|2, padding: 0|1|2, dilation }` — untuk `conv`: `kernel_size` `1|3|5` dan `dilation` `1|2|3`; untuk `maxpool`: `kernel_size` `2|3` dan `dilation` tetap `1`), `selected_cell: Option<(usize, usize)>` (default titik tengah output akhir).
     - Perhitungan:
       - Receptive field teoretis & jump per layer: $K_{\text{eff}} = (K-1)D + 1$, $RF_l = RF_{l-1} + (K_{\text{eff}} - 1) \cdot j_{l-1}$, $j_l = j_{l-1} \cdot S_l$.
       - Batas *bounding box* eksak untuk `selected_cell` dihitung lewat propagasi interval mundur per layer (`min_prev = min_cur * S - P`, `max_prev = max_cur * S + K_eff - 1 - P`, lalu di-*clamp* ke `[0, input_size - 1]`) agar akurat baik untuk kernel ganjil (`3×3`, `5×5`) maupun genap (`MaxPool 2×2`).
       - Peta kontribusi efektif (*Effective Receptive Field*): melakukan *backward pass* berbobot seragam (nilai 1 pada `selected_cell`, 0 di tempat lain) mundur melintasi seluruh tumpukan layer ke grid input, dinormalisasi ke `[0, 1]`, sehingga pengguna langsung melihat mengapa piksel tengah lebih dominan (berbentuk menyerupai Gaussian) dibanding tepi *bounding box*.
     - Respons: `layer_summaries` (ukuran output, `rf_size`, `jump`, teks rumus), `final_output_size`, `selected_cell`, `theoretical_bounds` (`min_row, max_row, min_col, max_col`), dan `effective_heatmap` (`H×W` nilai `0.0..=1.0`).
   - **`POST /api/modern/conv-compare`**
     - Request: `height` (`4..=64`, default `5`), `width` (`4..=64`, default `5`), `in_channels` (`1..=128`, default `3`), `out_channels` (`1..=256`, default `8`), `kernel_size` (`3` atau `5`, default `3`), serta `sample_input` opsional (`3×5×5` bawaan). Seluruh operasi memakai *same padding* sehingga ukuran spasial output selalu tetap `height × width`.
     - Respons:
       - Perbandingan analitik eksak (`params`, `macs`, `formula`, `param_reduction_pct`, `mac_reduction_pct`, `speedup_ratio`) untuk **Standard Conv**, **1×1 Pointwise Conv**, dan **Depthwise Separable Conv** (rincian Depthwise + Pointwise).
       - Simulasi numerik nyata pada tensor mini `3×5×5` (menggunakan filter deterministik bermakna): menampilkan output **Standard Conv**, **1×1 Pointwise**, serta 2 tahap **Depthwise** (per-channel) → **Pointwise** (penggabungan channel) agar pengguna melihat prosesnya secara konkret.
   - **`POST /api/modern/residual`**
     - Request: `input` (`5×5`), `depth` (`1..=12`, default `6`), `weight_scale` (`0.2..=1.5`, default `0.5`).
     - Respons:
       - Simulasi 1 blok residual nyata pada input `5×5`: `x`, `conv1_out`, `relu1_out`, `f_x` (`Conv2(ReLU(Conv1(x)))`), `skip_sum` ($F(x) + x$), `residual_out` ($\text{ReLU}(F(x) + x)$), dan `plain_out` ($\text{ReLU}(F(x))$) untuk perbandingan langsung.
       - Simulasi aliran gradien lintas `depth` blok: menghitung magnitudo gradien riil per layer dari output mundur ke input untuk jaringan **Plain** vs **Residual** pada `weight_scale` yang dipilih pengguna (secara langsung menunjukkan *vanishing gradient* saat `weight_scale < 1` pada Plain, sementara Residual tetap menjaga jalur gradien lewat identitas `+1`).

---

### 5.3 Desain Frontend & Pengalaman Belajar (`frontend/`)

- **Estetika & Tema (Keputusan perancang — karena pengguna meminta "menarik" tanpa memilih tema spesifik):**
  - Default **Light Clean Studio** selaras screenshot referensi: latar kanvas `#f8fafc`, kartu putih bersih dengan border halus, jendela aktif biru kobalt (`#2563eb`), sel kernel hijau pastel (positif) / putih (nol) / merah muda pastel (negatif), angka `tabular-nums`, tombol pill lembut.
  - Dilengkapi **toggle tema Light / Dark Studio** di header.
- **Pedoman Bahasa Edukatif (Wajib di Semua 4 Lab):**
  - **Tanpa jargon tanpa penjelasan:** Setiap istilah teknis yang muncul di kontrol atau judul langsung disertai arti singkat dalam bahasa sehari-hari (mis. *Padding (Bingkai 0 di pinggir)*, *Stride (Jarak lompat geseran)*, *Dilation (Jarak renggang kernel)*, *ReLU (Ubah angka negatif jadi 0)*, *Gradien (Arah & besar koreksi bobot)*).
  - **Narasi kontekstual "Apa yang sedang terjadi?":** Setiap lab menampilkan kotak penjelasan singkat (1–2 kalimat) yang ikut berubah sesuai langkah/parameter aktif (mis. menjelaskan kenapa hasil konvolusi bernilai `30`, kenapa sel MaxPool menang, kenapa loss turun setelah update bobot, atau mengapa gradien jaringan Plain mengecil sementara Residual bertahan).
  - **Analogi dulu, rumus menyusul:** Konsep diperkenalkan lewat intuisi sehari-hari sebelum menampilkan rumus matematis di kartu/bagian rumus.
  - **Pesan error ramah belajar:** Validasi input menjelaskan penyebab dan cara memperbaikinya dengan bahasa sederhana.
- **Tata Letak & Interaksi per Lab:**
  - **Header Persisten:** Judul *Simulator CNN*, status koneksi backend Rust (indikator kecil), toggle Light/Dark, dan 4 tab progresif (`1. Dasar Konvolusi`, `2. Pipeline Forward`, `3. Training & Backprop`, `4. Arsitektur Modern`).
  - **Lab 1 (Dasar):** Terbuka langsung dengan preset `Batas Vertikal` (5×5) & `Tepi Vertikal` (3×3), klik sel input (`0 ↔ 10`), edit angka kernel langsung, klik sel output untuk melompat ke langkah tersebut, panel `Rincian Perkalian Elemen`, bilah kontrol `< Sebelumnya` · `▷ Putar Otomatis` · `Berikutnya >`, preset Input & Kernel, serta strip parameter **Padding, Stride, Dilation** dengan rumus ukuran output yang langsung berubah.
  - **Lab 2 (Pipeline):** Mode `Grayscale (1-ch)` & `RGB (3-ch)` dengan preset pola + klik untuk edit piksel, pemilihan jumlah/preset filter, aktivasi (`ReLU` / `Leaky ReLU`), pooling (`Max` / `Average`), alur kartu berurutan dari Input sampai bar probabilitas Softmax. Mengklik sel mana pun di Conv/ReLU/Pool/Flatten menyorot sel sumber di layer sebelumnya dan menampilkan rincian hitungannya di bawah.
  - **Lab 3 (Training):** Switcher 2 mode (`Belajar 1 Kernel` & `Klasifikasi Mini-CNN`). Menampilkan matriks bobot & gradien berdampingan, persamaan visual $K_{\text{baru}} = K_{\text{lama}} - \eta \cdot \partial L/\partial K$, slider *learning rate*, tombol `1 Langkah`, `+10 Langkah`, `Latih Otomatis`, `Reset`, grafik SVG Loss (& Akurasi) live, serta kanvas 6×6 interaktif di mode Classifier untuk langsung menguji model hasil latihan.
  - **Lab 4 (Modern):** 3 sub-tab (`Receptive Field`, `1×1 & Depthwise Separable`, `Residual / Skip Connection`), masing-masing dilengkapi preset siap klik, visualisasi matriks/heatmap + grafik perbandingan, dan ringkasan intuisi singkat dalam Bahasa Indonesia.

---

## 6. Strategi Verifikasi

1. **Backend Rust (`cargo test`):**
   - Uji satuan Conv2D (valid, padding, stride, dilation, multi-channel), aktivasi, Max/Avg pooling, Softmax (termasuk angka logit ekstrem untuk stabilitas numerik).
   - **Numerical Gradient Checking** (selisih hingga pusat $\frac{L(\theta+\epsilon)-L(\theta-\epsilon)}{2\epsilon}$ vs gradien analitik) untuk kedua mode Training (`kernel_match` dan `classifier` end-to-end) dengan toleransi error relatif $< 10^{-5}$.
   - Uji konvergensi: memastikan loss turun signifikan dalam 25 langkah SGD pada Mode A dan Mode B.
   - Uji validasi API: memastikan dimensi tidak cocok, `stride = 0`, `dilation = 0`, `NaN`, dan sesi tak dikenal mengembalikan error terstruktur tanpa *panic*.
   - Uji modul Modern: formula Receptive Field, jumlah parameter & MACs, dan perilaku gradien Residual vs Plain.
2. **Frontend (`npm.cmd run build` & `tsc --noEmit`):**
   - Type-checking TypeScript nol error dan build produksi Vite sukses.
3. **Integrasi End-to-End:**
   - Menjalankan backend Rust + frontend dan memverifikasi seluruh 4 lab melalui browser (memastikan tidak ada console error, semua endpoint merespons benar, dan interaksi klik/auto-play/training berjalan mulus).

---

## 7. Yang Diserahkan ke Implementer (Builder)

- Pemilihan warna hex detail, jarak/padding CSS, durasi animasi transisi, dan tata letak responsif layar sempit (selama mempertahankan nuansa bersih seperti screenshot referensi pada mode terang).
- Nilai angka eksak untuk 12 pola sampel 6×6 bawaan di Lab 3 Mode B dan bobot FC preset di Lab 2 (selama kelas mudah dibedakan secara visual dan pelatihan Mode B konvergen mencapai akurasi $\ge 90\%$ dalam $\le 50$ epoch).
- Detail kecil penataan preset input/kernel tambahan dan *debounce* input slider di klien API.
