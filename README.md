# Simulator CNN Interaktif (Dasar hingga Advanced)

Aplikasi web edukasi berbahasa Indonesia untuk mempelajari algoritma **Convolutional Neural Network (CNN)** secara visual dan langkah demi langkah — ditenagai backend matematika murni **Rust (`axum`)** dan antarmuka interaktif **React + TypeScript + Vite**.

## 4 Tahap Belajar

1. **Dasar Konvolusi 2D** — Klik sel input (`0 ↔ 10`), edit kernel 3×3, geser jendela langkah demi langkah atau putar otomatis, lihat rincian perkalian tiap elemen, serta eksperimen **Padding, Stride, Dilation, dan Bias** dengan rumus ukuran output live.
2. **Pipeline Forward Pass Utuh** — Input Grayscale / RGB → Multi-Filter Conv2D → Aktivasi (ReLU / Leaky ReLU) → Pooling (Max / Avg) → Flatten → Fully Connected + Softmax. Klik sel mana pun untuk melacak asal perhitungannya.
3. **Training & Backpropagation** — Pelatihan nyata di backend Rust dalam 2 mode:
   - *Mode A (Belajar 1 Kernel)*: melihat langsung MSE Loss, gradien `dL/dK` & `dL/dX`, dan persamaan `K_baru = K_lama − η × dL/dK`.
   - *Mode B (Mini-CNN Classifier 6×6)*: backpropagation end-to-end (Softmax+CE → FC → MaxPool → ReLU → Conv2D) pada 12 pola 4 kelas, lengkap dengan kanvas gambar 6×6 untuk menguji model secara langsung.
4. **Arsitektur Modern & Receptive Field** —
   - *Receptive Field Explorer* (teoretis + heatmap *Effective Receptive Field*),
   - *1×1 & Depthwise Separable Conv* (perbandingan parameter, MACs, & simulasi tensor mini 3×5×5),
   - *Residual / Skip Connection (`F(x) + x`)* beserta grafik aliran gradien *Plain vs Residual*.

## Cara Menjalankan

### Opsi A — Satu Server (Paling Praktis, Produksi)

1. Build frontend terlebih dahulu (di Windows PowerShell, gunakan `npm.cmd` bila `npm.ps1` diblokir ExecutionPolicy):
   ```powershell
   cd frontend
   npm.cmd install
   npm.cmd run build
   ```
2. Jalankan backend Rust (otomatis mendeteksi & melayani `frontend/dist`):
   ```powershell
   cd ..\backend
   cargo run
   ```
3. Buka browser ke **http://127.0.0.1:3001**.

### Opsi B — Mode Development (Hot Reload)

Jalankan di dua terminal terpisah:
- Terminal 1 (Backend Rust di port `3001`):
  ```powershell
  cd backend
  cargo run
  ```
- Terminal 2 (Frontend Vite di port `5173`, otomatis proxy `/api` ke `3001`):
  ```powershell
  cd frontend
  npm.cmd run dev
  ```
Buka **http://localhost:5173**.

## Menjalankan Uji Otomatis

```powershell
# Backend Rust (termasuk numerical gradient check backpropagation & tes HTTP API)
cargo test --manifest-path backend/Cargo.toml

# Typecheck & build frontend
cd frontend
npx.cmd tsc --noEmit
npm.cmd run build
```
