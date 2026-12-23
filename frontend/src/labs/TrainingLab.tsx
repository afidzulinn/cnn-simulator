import { useCallback, useEffect, useRef, useState } from 'react';
import { api, ApiError } from '../api/client';
import type { PredictResult, TrainMode, TrainingSnapshot } from '../types/cnn';
import { FormulaCard } from '../components/FormulaCard';
import { LearningBanner } from '../components/LearningBanner';
import { LossChart } from '../components/LossChart';
import { formatNum, MatrixGrid } from '../components/MatrixGrid';

const KERNEL_PRESETS = [
  { key: 'tepi_vertikal', label: 'Tepi Vertikal' },
  { key: 'tepi_horizontal', label: 'Tepi Horizontal' },
  { key: 'pertajam', label: 'Pertajam' },
  { key: 'deteksi_sudut', label: 'Deteksi Sudut' },
];

const DRAW_PRESETS: Record<string, { label: string; grid: number[][] }> = {
  vertikal: {
    label: 'Vertikal',
    grid: [
      [0, 0, 1, 1, 0, 0],
      [0, 0, 1, 1, 0, 0],
      [0, 0, 1, 1, 0, 0],
      [0, 0, 1, 1, 0, 0],
      [0, 0, 1, 1, 0, 0],
      [0, 0, 1, 1, 0, 0],
    ],
  },
  horizontal: {
    label: 'Horizontal',
    grid: [
      [0, 0, 0, 0, 0, 0],
      [0, 0, 0, 0, 0, 0],
      [1, 1, 1, 1, 1, 1],
      [1, 1, 1, 1, 1, 1],
      [0, 0, 0, 0, 0, 0],
      [0, 0, 0, 0, 0, 0],
    ],
  },
  kotak: {
    label: 'Kotak',
    grid: [
      [0, 0, 0, 0, 0, 0],
      [0, 1, 1, 1, 1, 0],
      [0, 1, 0, 0, 1, 0],
      [0, 1, 0, 0, 1, 0],
      [0, 1, 1, 1, 1, 0],
      [0, 0, 0, 0, 0, 0],
    ],
  },
  silang: {
    label: 'Silang (X)',
    grid: [
      [1, 0, 0, 0, 0, 1],
      [0, 1, 0, 0, 1, 0],
      [0, 0, 1, 1, 0, 0],
      [0, 0, 1, 1, 0, 0],
      [0, 1, 0, 0, 1, 0],
      [1, 0, 0, 0, 0, 1],
    ],
  },
};

export function TrainingLab({ isActive = true }: { isActive?: boolean }) {
  const [mode, setMode] = useState<TrainMode>('kernel_match');
  const [preset, setPreset] = useState('tepi_vertikal');
  const [lr, setLr] = useState(0.002);
  const [snapshot, setSnapshot] = useState<TrainingSnapshot | null>(null);
  const [autoTrain, setAutoTrain] = useState(false);
  const [revealSecret, setRevealSecret] = useState(false);
  const [errorState, setErrorState] = useState<{ code: string; message: string } | null>(null);
  const [notice, setNotice] = useState<string | null>(null);

  // Mode B custom test canvas
  const [drawGrid, setDrawGrid] = useState<number[][]>(() =>
    DRAW_PRESETS.silang.grid.map((r) => [...r])
  );
  const [prediction, setPrediction] = useState<PredictResult | null>(null);

  const reqSeqRef = useRef(0);
  const isSteppingRef = useRef(false);

  useEffect(() => {
    if (!isActive) setAutoTrain(false);
  }, [isActive]);

  const startNewSession = useCallback(
    async (
      nextMode: TrainMode,
      nextPreset: string,
      nextLr: number,
      successNotice?: string
    ): Promise<boolean> => {
      const seq = ++reqSeqRef.current;
      isSteppingRef.current = false;
      setAutoTrain(false);
      setErrorState(null);
      setPrediction(null);
      try {
        const snap = await api.createTrainSession({
          mode: nextMode,
          preset: nextPreset,
          learning_rate: nextLr,
          seed: nextMode === 'kernel_match' ? 42 : 7,
        });
        if (seq !== reqSeqRef.current) return false;
        setSnapshot(snap);
        setNotice(successNotice ?? null);
        return true;
      } catch (err: unknown) {
        if (seq !== reqSeqRef.current) return false;
        setNotice(null);
        setErrorState(
          err instanceof ApiError
            ? { code: err.code, message: err.message }
            : { code: 'UNKNOWN', message: 'Gagal membuat sesi latihan.' }
        );
        return false;
      }
    },
    []
  );

  const recoverExpiredSession = useCallback(async () => {
    await startNewSession(
      mode,
      preset,
      lr,
      'Sesi latihan lama sudah kedaluwarsa (server mungkin restart). Sesi baru berhasil dibuat otomatis.'
    );
  }, [mode, preset, lr, startNewSession]);

  useEffect(() => {
    void startNewSession(mode, preset, lr);
    // Reset only on mode or preset change; lr updates on next step.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [mode, preset]);

  const runSteps = useCallback(
    async (steps: number, sampleIndex?: number) => {
      if (!snapshot || snapshot.mode !== mode || isSteppingRef.current) return;
      const seq = ++reqSeqRef.current;
      isSteppingRef.current = true;
      setErrorState(null);
      setNotice(null);
      try {
        const next = await api.trainStep({
          session_id: snapshot.session_id,
          steps,
          learning_rate: steps > 0 ? lr : undefined,
          sample_index: sampleIndex,
        });
        if (seq !== reqSeqRef.current) return;
        setSnapshot(next);
      } catch (err: unknown) {
        if (seq !== reqSeqRef.current) return;
        setAutoTrain(false);
        if (err instanceof ApiError && err.code === 'SESSION_NOT_FOUND') {
          isSteppingRef.current = false;
          await recoverExpiredSession();
          return;
        }
        setErrorState(
          err instanceof ApiError
            ? { code: err.code, message: err.message }
            : { code: 'UNKNOWN', message: 'Gagal menjalankan langkah latihan.' }
        );
      } finally {
        isSteppingRef.current = false;
      }
    },
    [snapshot, mode, lr, recoverExpiredSession]
  );

  useEffect(() => {
    if (!autoTrain || !isActive || !snapshot || snapshot.mode !== mode) return;
    const timer = window.setInterval(() => {
      if (!isSteppingRef.current) {
        void runSteps(mode === 'kernel_match' ? 1 : 2);
      }
    }, 320);
    return () => window.clearInterval(timer);
  }, [autoTrain, isActive, snapshot, mode, runSteps]);

  const sessionId = snapshot?.session_id ?? null;
  const snapshotEpoch = snapshot?.epoch ?? null;
  const snapshotMode = snapshot?.mode ?? null;

  useEffect(() => {
    if (!sessionId || snapshotMode !== 'classifier') return;
    let cancelled = false;
    api
      .trainPredict({ session_id: sessionId, input: drawGrid })
      .then((res) => {
        if (!cancelled) setPrediction(res);
      })
      .catch((err: unknown) => {
        if (cancelled) return;
        if (err instanceof ApiError && err.code === 'SESSION_NOT_FOUND') {
          void recoverExpiredSession();
          return;
        }
        if (err instanceof ApiError) {
          setErrorState({ code: err.code, message: err.message });
        }
      });
    return () => {
      cancelled = true;
    };
  }, [sessionId, snapshotEpoch, snapshotMode, drawGrid, recoverExpiredSession]);

  const switchMode = (next: TrainMode) => {
    if (next === mode) return;
    setAutoTrain(false);
    setSnapshot(null);
    setPrediction(null);
    setErrorState(null);
    setNotice(null);
    setLr(next === 'kernel_match' ? 0.002 : 0.15);
    setMode(next);
  };

  const activeSnap = snapshot && snapshot.mode === mode ? snapshot : null;
  const km = activeSnap?.kernel_match ?? null;
  const cls = activeSnap?.classifier ?? null;

  return (
    <div className="section-stack">
      <div className="lab-header">
        <h2 className="lab-title">Training & Backpropagation (Cara CNN Belajar)</h2>
        <p className="lab-desc">
          Di lab sebelumnya bobot kernel kita isi manual. Sekarang lihat bagaimana CNN{' '}
          <strong>mencari angka bobot terbaiknya sendiri</strong> menggunakan kesalahan (
          <strong>Loss</strong>) dan arah koreksi (<strong>Gradien</strong>).
        </p>
      </div>

      {/* Mode Switcher */}
      <div className="sub-tabs">
        <button
          type="button"
          className={`pill-btn ${mode === 'kernel_match' ? 'primary' : ''}`}
          onClick={() => switchMode('kernel_match')}
        >
          Mode A: Belajar 1 Kernel (Mulai di Sini)
        </button>
        <button
          type="button"
          className={`pill-btn ${mode === 'classifier' ? 'primary' : ''}`}
          onClick={() => switchMode('classifier')}
        >
          Mode B: Latih Mini-CNN Classifier (6×6 End-to-End)
        </button>
      </div>

      {notice && <div className="warn-banner">{notice}</div>}
      {errorState && (
        <div className="error-banner" role="alert">
          <span>{errorState.message}</span>
          {errorState.code === 'NUMERICAL_INSTABILITY' ? (
            <button
              type="button"
              className="pill-btn sm"
              onClick={() => {
                setLr(mode === 'kernel_match' ? 0.002 : 0.15);
                setErrorState(null);
              }}
            >
              Pakai Learning Rate Aman
            </button>
          ) : errorState.code === 'SESSION_NOT_FOUND' ? (
            <button
              type="button"
              className="pill-btn sm"
              onClick={() => void recoverExpiredSession()}
            >
              Buat Sesi Baru
            </button>
          ) : (
            <button
              type="button"
              className="pill-btn sm"
              onClick={() => setErrorState(null)}
            >
              Tutup
            </button>
          )}
        </div>
      )}

      {activeSnap && <LearningBanner text={activeSnap.insight} />}

      {/* Control Strip & Metrics */}
      {activeSnap && (
        <div className="card section-stack">
          <div
            style={{
              display: 'flex',
              flexWrap: 'wrap',
              justifyContent: 'space-between',
              alignItems: 'center',
              gap: 12,
            }}
          >
            <div className="metric-strip">
              <div className="metric-chip">
                <span>Epoch (Putaran)</span>
                <strong>{activeSnap.epoch}</strong>
              </div>
              <div className="metric-chip">
                <span>{mode === 'kernel_match' ? 'MSE Loss (Kesalahan)' : 'Cross-Entropy Loss'}</span>
                <strong>
                  {activeSnap.loss >= 10 ? activeSnap.loss.toFixed(1) : activeSnap.loss.toFixed(4)}
                </strong>
              </div>
              {activeSnap.accuracy !== null && (
                <div className="metric-chip">
                  <span>Akurasi Dataset</span>
                  <strong style={{ color: activeSnap.accuracy >= 0.9 ? '#16a34a' : undefined }}>
                    {(activeSnap.accuracy * 100).toFixed(0)}%
                  </strong>
                </div>
              )}
            </div>

            <div className="playback-row">
              <button type="button" className="pill-btn" onClick={() => void runSteps(1)}>
                +1 Langkah
              </button>
              <button type="button" className="pill-btn" onClick={() => void runSteps(10)}>
                +10 Langkah
              </button>
              <button
                type="button"
                className={`pill-btn ${autoTrain ? 'soft-active' : 'primary'}`}
                onClick={() => setAutoTrain((a) => !a)}
              >
                {autoTrain ? '❚❚ Jeda Latihan' : '▷ Latih Otomatis'}
              </button>
              <button
                type="button"
                className="pill-btn subtle"
                onClick={() => void startNewSession(mode, preset, lr)}
              >
                ↺ Reset Bobot
              </button>
            </div>
          </div>

          <div className="param-grid">
            <div className="param-box">
              <div className="param-head">
                <span className="param-name">Learning Rate (η) = {lr}</span>
                <span className="param-gloss">Besar langkah koreksi bobot</span>
              </div>
              <input
                type="range"
                min={mode === 'kernel_match' ? 0.0005 : 0.02}
                max={mode === 'kernel_match' ? 0.005 : 0.6}
                step={mode === 'kernel_match' ? 0.0005 : 0.02}
                value={Math.min(lr, mode === 'kernel_match' ? 0.005 : 0.6)}
                onChange={(e) => setLr(Number(e.target.value))}
              />
              <span className="muted" style={{ fontSize: 12 }}>
                Terlalu kecil → belajar lambat. Terlalu besar → bobot bisa melompat tak stabil.
              </span>
            </div>

            {mode === 'kernel_match' && (
              <div className="param-box">
                <div className="param-head">
                  <span className="param-name">Target Kernel Rahasia</span>
                  <span className="param-gloss">Pola yang sedang dipelajari</span>
                </div>
                <div className="sub-tabs">
                  {KERNEL_PRESETS.map((p) => (
                    <button
                      key={p.key}
                      type="button"
                      className={`pill-btn sm subtle ${preset === p.key ? 'active' : ''}`}
                      onClick={() => setPreset(p.key)}
                    >
                      {p.label}
                    </button>
                  ))}
                </div>
              </div>
            )}
          </div>
        </div>
      )}

      {/* MODE A: Kernel Match */}
      {km && activeSnap && (
        <>
          <div className="card section-stack">
            <strong>1. Langkah Maju (Forward Pass) & Hitung Kesalahan (Error)</strong>
            <div className="conv-equation-row">
              <MatrixGrid
                title="Input (5×5)"
                data={km.input}
                cellSize={38}
                fontSize={12}
                colorMode="input"
              />
              <span className="op-symbol">→</span>
              <MatrixGrid
                title="Prediksi Saat Ini (ŷ)"
                data={km.prediction}
                cellSize={46}
                fontSize={12}
                decimals={1}
                colorMode="output"
              />
              <span className="op-symbol">−</span>
              <MatrixGrid
                title="Target (y)"
                data={km.target_output}
                cellSize={46}
                fontSize={12}
                decimals={1}
                colorMode="output"
              />
              <span className="op-symbol">=</span>
              <MatrixGrid
                title="Error (ŷ − y)"
                subtitle="Makin dekat 0 makin tepat"
                data={km.error_map}
                cellSize={46}
                fontSize={12}
                decimals={1}
                colorMode="sign"
              />
            </div>
          </div>

          <div className="card section-stack">
            <div
              style={{
                display: 'flex',
                justifyContent: 'space-between',
                alignItems: 'center',
                flexWrap: 'wrap',
                gap: 8,
              }}
            >
              <div>
                <strong>2. Pembaruan Bobot (Backpropagation & SGD)</strong>
                <p className="muted" style={{ margin: '2px 0 0', fontSize: 13 }}>
                  {activeSnap.epoch === 0 ? (
                    <>
                      Belum ada pembaruan (Epoch 0). Tekan <strong>+1 Langkah</strong> untuk menerapkan{' '}
                      <span className="mono">K_baru = K_awal − {lr} × dL/dK</span>.
                    </>
                  ) : (
                    <>
                      Pembaruan terakhir (Epoch {activeSnap.epoch}):{' '}
                      <span className="mono">
                        K_baru = K_lama − {activeSnap.learning_rate} × dL/dK
                      </span>
                    </>
                  )}
                </p>
              </div>
              <button
                type="button"
                className="pill-btn sm subtle"
                onClick={() => setRevealSecret((r) => !r)}
              >
                {revealSecret ? 'Sembunyikan Kernel Rahasia' : 'Intip Kernel Rahasia'}
              </button>
            </div>

            <div className="conv-equation-row">
              {activeSnap.epoch === 0 ? (
                <>
                  <MatrixGrid
                    title="Kernel Awal (Epoch 0)"
                    subtitle={`Bias = ${formatNum(km.bias, 3)}`}
                    data={km.kernel}
                    cellSize={50}
                    fontSize={12}
                    decimals={2}
                    colorMode="sign"
                  />
                  <span className="op-symbol">·</span>
                  <MatrixGrid
                    title="Gradien Awal (dL/dK)"
                    subtitle="Akan dipakai di Langkah 1"
                    data={km.d_kernel}
                    cellSize={54}
                    fontSize={11}
                    decimals={1}
                    colorMode="sign"
                  />
                </>
              ) : (
                <>
                  <MatrixGrid
                    title="Kernel Sebelumnya (K_lama)"
                    data={km.kernel_before}
                    cellSize={50}
                    fontSize={12}
                    decimals={2}
                    colorMode="sign"
                  />
                  <span className="op-symbol">− {activeSnap.learning_rate} ×</span>
                  <MatrixGrid
                    title="Gradien Langkah Terakhir (dL/dK)"
                    subtitle="Arah koreksi tiap bobot"
                    data={km.d_kernel_last_step}
                    cellSize={54}
                    fontSize={11}
                    decimals={1}
                    colorMode="sign"
                  />
                  <span className="op-symbol">=</span>
                  <MatrixGrid
                    title="Kernel Saat Ini (K_baru)"
                    subtitle={`Bias = ${formatNum(km.bias, 3)}`}
                    data={km.kernel}
                    cellSize={50}
                    fontSize={12}
                    decimals={2}
                    colorMode="sign"
                  />
                </>
              )}
              {revealSecret && (
                <>
                  <span className="op-symbol">≈</span>
                  <MatrixGrid
                    title="Target Rahasia"
                    subtitle={km.preset_label}
                    data={km.target_kernel}
                    cellSize={50}
                    fontSize={13}
                    decimals={1}
                    colorMode="sign"
                  />
                </>
              )}
            </div>
          </div>

          <div className="two-col">
            <div className="card section-stack">
              <strong>3. Grafik Penurunan Loss</strong>
              <LossChart history={activeSnap.history} />
            </div>

            <div className="card section-stack">
              <strong>4. Gradien ke Input (dL/dX — 5×5)</strong>
              <p className="muted" style={{ margin: 0, fontSize: 13 }}>
                Dihitung dengan mengonvolusi gradien error terhadap kernel yang diputar 180°. Sinyal
                inilah yang diteruskan mundur jika ada layer Conv lain di belakangnya.
              </p>
              <div style={{ display: 'flex', justifyContent: 'center' }}>
                <MatrixGrid
                  data={km.d_input}
                  cellSize={40}
                  fontSize={11}
                  decimals={1}
                  colorMode="sign"
                />
              </div>
            </div>
          </div>

          <FormulaCard
            title="Analogi & Rumus Backpropagation Conv2D"
            formula="dL/dK[a,b] = Σ (dL/dY[r,c] × Input[r+a, c+b])   |   K_baru = K_lama − η × dL/dK"
          >
            <span>
              <strong>Analogi sederhana:</strong> Bayangkan sedang menebak arah turun bukit dalam
              kabut. <strong>Loss</strong> adalah ketinggian Anda, <strong>Gradien (dL/dK)</strong>{' '}
              adalah kemiringan tanah di bawah kaki, dan <strong>Learning Rate (η)</strong> adalah
              panjang langkah kaki Anda menuruni bukit menuju lembah kesalahan terkecil.
            </span>
          </FormulaCard>
        </>
      )}

      {/* MODE B: Mini-CNN Classifier */}
      {cls && activeSnap && (
        <>
          <div className="two-col">
            <div className="card section-stack">
              <strong>1. Evolusi Filter CNN (2 Filter 3×3)</strong>
              <p className="muted" style={{ margin: 0, fontSize: 13 }}>
                Perhatikan bobot kedua filter ini berubah bentuk dari acak menjadi pendeteksi pola
                secara otomatis selama pelatihan.
              </p>
              <div style={{ display: 'flex', flexWrap: 'wrap', gap: 16, justifyContent: 'center' }}>
                {cls.kernels.map((k, fIdx) => (
                  <div key={fIdx} style={{ display: 'flex', gap: 10, alignItems: 'center' }}>
                    <MatrixGrid
                      title={`Filter ${fIdx + 1}`}
                      subtitle={`bias ${formatNum(cls.conv_biases[fIdx], 2)}`}
                      data={k}
                      cellSize={44}
                      fontSize={11}
                      decimals={2}
                      colorMode="sign"
                    />
                    <MatrixGrid
                      title={`dL/dK${fIdx + 1}`}
                      subtitle="Gradien"
                      data={cls.d_kernels[fIdx]}
                      cellSize={42}
                      fontSize={10}
                      decimals={2}
                      colorMode="sign"
                    />
                  </div>
                ))}
              </div>
            </div>

            <div className="card section-stack">
              <strong>2. Kurva Belajar (Loss & Akurasi)</strong>
              <LossChart history={activeSnap.history} showAccuracy />
            </div>
          </div>

          {/* Dataset Sample Inspector */}
          <div className="card section-stack">
            <div>
              <strong>3. Inspeksi 12 Pola Latih (Klik Sampel Tanpa Mengubah Epoch)</strong>
              <p className="muted" style={{ margin: '2px 0 0', fontSize: 13 }}>
                Pilih salah satu sampel latih 6×6 untuk melihat aktivasi internal dan tebakan model
                pada epoch {activeSnap.epoch}.
              </p>
            </div>
            <div className="sub-tabs">
              {cls.dataset.map((item) => (
                <button
                  key={item.index}
                  type="button"
                  className={`pill-btn sm subtle ${
                    cls.sample_trace.sample_index === item.index ? 'active' : ''
                  }`}
                  onClick={() => void runSteps(0, item.index)}
                >
                  {item.label}
                </button>
              ))}
            </div>

            <div className="conv-equation-row">
              <MatrixGrid
                title={`Sampel: ${cls.sample_trace.true_label}`}
                subtitle={`Prediksi: ${cls.sample_trace.predicted_label}`}
                data={cls.sample_trace.input}
                cellSize={30}
                fontSize={11}
                colorMode="input"
              />
              <span className="op-symbol">→</span>
              {cls.sample_trace.relu_maps.map((m, i) => (
                <MatrixGrid
                  key={i}
                  title={`ReLU Filter ${i + 1}`}
                  data={m}
                  cellSize={34}
                  fontSize={10}
                  decimals={1}
                  colorMode="output"
                />
              ))}
              <span className="op-symbol">→</span>
              {cls.sample_trace.pool_maps.map((m, i) => (
                <MatrixGrid
                  key={i}
                  title={`MaxPool ${i + 1}`}
                  data={m}
                  cellSize={38}
                  fontSize={11}
                  decimals={1}
                  colorMode="output"
                />
              ))}
            </div>
          </div>

          {/* Interactive 6x6 Test Scratchpad */}
          <div className="card section-stack">
            <div>
              <strong>4. Kanvas Uji 6×6 — Gambar Pola Sendiri & Uji Modelmu!</strong>
              <p className="muted" style={{ margin: '2px 0 0', fontSize: 13 }}>
                Klik sel untuk menggambar (0 ↔ 1) atau pakai preset cepat, lalu lihat apakah Mini-CNN
                yang baru dilatih berhasil menebak bentuk gambar Anda.
              </p>
            </div>

            <div className="two-col" style={{ alignItems: 'center' }}>
              <div className="section-stack" style={{ alignItems: 'center' }}>
                <MatrixGrid
                  title="Gambar Uji Anda (6×6)"
                  subtitle="Klik kotak untuk menggambar"
                  data={drawGrid}
                  cellSize={38}
                  fontSize={12}
                  colorMode="input"
                  onCellClick={(r, c) =>
                    setDrawGrid((prev) =>
                      prev.map((row, ri) =>
                        row.map((v, ci) => (ri === r && ci === c ? (v > 0 ? 0 : 1) : v))
                      )
                    )
                  }
                />
                <div className="sub-tabs" style={{ justifyContent: 'center' }}>
                  {Object.entries(DRAW_PRESETS).map(([k, p]) => (
                    <button
                      key={k}
                      type="button"
                      className="pill-btn sm subtle"
                      onClick={() => setDrawGrid(p.grid.map((r) => [...r]))}
                    >
                      {p.label}
                    </button>
                  ))}
                  <button
                    type="button"
                    className="pill-btn sm subtle"
                    onClick={() => setDrawGrid(Array.from({ length: 6 }, () => Array(6).fill(0)))}
                  >
                    Bersihkan
                  </button>
                </div>
              </div>

              {prediction && (
                <div className="section-stack">
                  <LearningBanner badge="Hasil Uji" text={prediction.insight} />
                  {prediction.class_labels.map((label, idx) => {
                    const pct = prediction.probabilities[idx] * 100;
                    const win = idx === prediction.predicted_class;
                    return (
                      <div key={label} className="prob-bar-row">
                        <div
                          style={{
                            display: 'flex',
                            justifyContent: 'space-between',
                            fontSize: 13.5,
                            fontWeight: win ? 700 : 500,
                          }}
                        >
                          <span>
                            {win ? '★ ' : ''}
                            {label}
                          </span>
                          <span className="mono">{pct.toFixed(1)}%</span>
                        </div>
                        <div className="prob-bar-track">
                          <div
                            className={`prob-bar-fill ${win ? 'winner' : ''}`}
                            style={{ width: `${Math.max(2, pct)}%` }}
                          />
                        </div>
                      </div>
                    );
                  })}
                </div>
              )}
            </div>
          </div>

          <FormulaCard
            title="Alur Backpropagation End-to-End di Mini-CNN Ini"
            formula="Softmax+CE (p − y) → FC (dW = dZ·flatᵀ) → MaxPool (hanya ke sel argmax) → ReLU (0 jika ≤ 0) → Conv2D (dK & dX)"
          >
            <span>
              <strong>Kenapa akurasi naik?</strong> Ketika model salah menebak (mis. gambar{' '}
              <em>Silang</em> dikira <em>Kotak</em>), gradien memberi sinyal negatif ke jalur yang
              salah dan sinyal positif ke jalur yang benar — mengalir mundur dari Softmax melewati
              MaxPool (hanya lewat sel pemenang!) hingga mengukir ulang bentuk kedua kernel 3×3.
            </span>
          </FormulaCard>
        </>
      )}
    </div>
  );
}
