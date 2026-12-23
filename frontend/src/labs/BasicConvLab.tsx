import { useEffect, useMemo, useState } from 'react';
import { api, ApiError } from '../api/client';
import type { Conv2DResult } from '../types/cnn';
import { FormulaCard } from '../components/FormulaCard';
import { LearningBanner } from '../components/LearningBanner';
import { formatNum, MatrixGrid } from '../components/MatrixGrid';

const INPUT_PRESETS: Record<string, { label: string; grid: number[][] }> = {
  batas_vertikal: {
    label: 'Batas Vertikal',
    grid: [
      [10, 10, 10, 0, 0],
      [10, 10, 10, 0, 0],
      [10, 10, 10, 0, 0],
      [10, 10, 10, 0, 0],
      [10, 10, 10, 0, 0],
    ],
  },
  batas_horizontal: {
    label: 'Batas Horizontal',
    grid: [
      [10, 10, 10, 10, 10],
      [10, 10, 10, 10, 10],
      [10, 10, 10, 10, 10],
      [0, 0, 0, 0, 0],
      [0, 0, 0, 0, 0],
    ],
  },
  kotak_tengah: {
    label: 'Kotak di Tengah',
    grid: [
      [0, 0, 0, 0, 0],
      [0, 10, 10, 10, 0],
      [0, 10, 10, 10, 0],
      [0, 10, 10, 10, 0],
      [0, 0, 0, 0, 0],
    ],
  },
  diagonal: {
    label: 'Garis Diagonal',
    grid: [
      [10, 10, 0, 0, 0],
      [0, 10, 10, 0, 0],
      [0, 0, 10, 10, 0],
      [0, 0, 0, 10, 10],
      [0, 0, 0, 0, 10],
    ],
  },
};

const KERNEL_PRESETS: Record<string, { label: string; hint: string; grid: number[][] }> = {
  tepi_vertikal: {
    label: 'Tepi Vertikal',
    hint: 'Menyala jika kiri terang & kanan gelap',
    grid: [
      [1, 0, -1],
      [1, 0, -1],
      [1, 0, -1],
    ],
  },
  tepi_horizontal: {
    label: 'Tepi Horizontal',
    hint: 'Menyala jika atas terang & bawah gelap',
    grid: [
      [1, 1, 1],
      [0, 0, 0],
      [-1, -1, -1],
    ],
  },
  pertajam: {
    label: 'Pertajam',
    hint: 'Menonjolkan perbedaan titik tengah dengan sekelilingnya',
    grid: [
      [0, -1, 0],
      [-1, 5, -1],
      [0, -1, 0],
    ],
  },
  identitas: {
    label: 'Identitas',
    hint: 'Menyalin nilai tengah apa adanya',
    grid: [
      [0, 0, 0],
      [0, 1, 0],
      [0, 0, 0],
    ],
  },
};

export function BasicConvLab({ isActive = true }: { isActive?: boolean }) {
  const [inputPresetKey, setInputPresetKey] = useState('batas_vertikal');
  const [kernelPresetKey, setKernelPresetKey] = useState('tepi_vertikal');
  const [input, setInput] = useState<number[][]>(() =>
    INPUT_PRESETS.batas_vertikal.grid.map((r) => [...r])
  );
  const [kernel, setKernel] = useState<number[][]>(() =>
    KERNEL_PRESETS.tepi_vertikal.grid.map((r) => [...r])
  );
  const [padding, setPadding] = useState(0);
  const [stride, setStride] = useState(1);
  const [dilation, setDilation] = useState(1);
  const [bias, setBias] = useState(0);

  const [result, setResult] = useState<Conv2DResult | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [stepIndex, setStepIndex] = useState(0);
  const [playing, setPlaying] = useState(false);

  useEffect(() => {
    let cancelled = false;
    api
      .conv2d({ input, kernel, bias, padding, stride, dilation })
      .then((res) => {
        if (cancelled) return;
        setResult(res);
        setError(null);
        setStepIndex((prev) => Math.min(prev, Math.max(0, res.steps.length - 1)));
      })
      .catch((err: unknown) => {
        if (cancelled) return;
        setPlaying(false);
        setResult(null);
        setError(err instanceof ApiError ? err.message : 'Gagal menghitung konvolusi.');
      });
    return () => {
      cancelled = true;
    };
  }, [input, kernel, bias, padding, stride, dilation]);

  useEffect(() => {
    if (!isActive) setPlaying(false);
  }, [isActive]);

  useEffect(() => {
    if (!playing || !isActive || !result || result.steps.length <= 1) return;
    const timer = window.setInterval(() => {
      setStepIndex((prev) => (prev + 1) % result.steps.length);
    }, 900);
    return () => window.clearInterval(timer);
  }, [playing, isActive, result]);

  const activeStep = result?.steps[Math.min(stepIndex, (result?.steps.length ?? 1) - 1)] ?? null;
  const activePad = result
    ? Math.max(0, Math.floor((result.padded_input.length - input.length) / 2))
    : 0;

  const windowCells = useMemo(() => {
    const set = new Set<string>();
    if (!activeStep) return set;
    for (const t of activeStep.terms) {
      set.add(`${t.padded_row},${t.padded_col}`);
    }
    return set;
  }, [activeStep]);

  const handleToggleInputCell = (paddedRow: number, paddedCol: number) => {
    const r = paddedRow - activePad;
    const c = paddedCol - activePad;
    if (r < 0 || r >= input.length || c < 0 || c >= input[0].length) return;
    setInputPresetKey('custom');
    setInput((prev) =>
      prev.map((row, ri) =>
        row.map((val, ci) => (ri === r && ci === c ? (val === 0 ? 10 : 0) : val))
      )
    );
  };

  const handleKernelChange = (r: number, c: number, val: number) => {
    setKernelPresetKey('custom');
    setKernel((prev) => prev.map((row, ri) => row.map((v, ci) => (ri === r && ci === c ? val : v))));
  };

  const handleOutputClick = (outRow: number, outCol: number) => {
    if (!result) return;
    const found = result.steps.find((s) => s.out_row === outRow && s.out_col === outCol);
    if (found) {
      setPlaying(false);
      setStepIndex(found.step_index);
    }
  };

  const totalSteps = result?.steps.length ?? 0;

  return (
    <div className="section-stack">
      <div className="lab-header">
        <h2 className="lab-title">Simulator Konvolusi 2D (Dasar)</h2>
        <p className="lab-desc">
          Bayangkan <strong>Kernel</strong> seperti kaca pembesar berpola 3×3 yang digeser di atas gambar{' '}
          <strong>Input</strong> untuk mencari bentuk tertentu (garis tegak, garis datar, atau sudut).
        </p>
      </div>

      {error && (
        <div className="error-banner" role="alert">
          <span>{error}</span>
          <button
            type="button"
            className="pill-btn sm"
            onClick={() => {
              setPadding(0);
              setStride(1);
              setDilation(1);
            }}
          >
            Kembalikan Default
          </button>
        </div>
      )}

      {activeStep && <LearningBanner text={activeStep.insight} />}

      {/* Main visual card matching reference screenshot */}
      <div className="card section-stack">
        <div className="conv-equation-row">
          <MatrixGrid
            title={
              activePad > 0
                ? `Input (${input.length}×${input[0].length} + Padding ${activePad})`
                : `Input (${input.length}×${input[0].length})`
            }
            subtitle="Klik sel gambar: 0 ↔ 10"
            data={result?.padded_input ?? input}
            cellSize={activePad >= 2 ? 36 : 44}
            fontSize={activePad >= 2 ? 12 : 14}
            colorMode="input"
            paddingBorder={activePad}
            windowCells={windowCells}
            onCellClick={handleToggleInputCell}
          />

          <span className="op-symbol" aria-hidden="true">
            *
          </span>

          <MatrixGrid
            title={`Kernel (${kernel.length}×${kernel[0].length})`}
            subtitle={
              kernelPresetKey === 'custom'
                ? 'Kernel buatan sendiri (ketik angka)'
                : `${KERNEL_PRESETS[kernelPresetKey].label} · bisa diedit`
            }
            data={kernel}
            cellSize={50}
            fontSize={15}
            colorMode="sign"
            editable
            onCellChange={handleKernelChange}
          />

          <span className="op-symbol" aria-hidden="true">
            =
          </span>

          <MatrixGrid
            title={
              result
                ? `Output / Feature Map (${result.output_shape[0]}×${result.output_shape[1]})`
                : 'Output'
            }
            subtitle="Klik sel: lompat ke langkah"
            data={result?.output ?? [[0]]}
            cellSize={result && result.output_shape[0] >= 5 ? 40 : 48}
            fontSize={result && result.output_shape[0] >= 5 ? 12 : 14}
            colorMode="output"
            selectedCell={activeStep ? [activeStep.out_row, activeStep.out_col] : null}
            onCellClick={handleOutputClick}
          />
        </div>

        {/* Rincian Perkalian Elemen */}
        {activeStep && result && (
          <div className="card-subtle">
            <div
              style={{
                display: 'flex',
                justifyContent: 'space-between',
                alignItems: 'center',
                flexWrap: 'wrap',
                gap: 8,
                marginBottom: 12,
              }}
            >
              <strong>Rincian Perkalian Elemen</strong>
              <span className="status-pill">
                Langkah {activeStep.step_index + 1} / {totalSteps} · Output[{activeStep.out_row},{' '}
                {activeStep.out_col}]
              </span>
            </div>

            <div className="breakdown-grid">
              {activeStep.terms.map((t, idx) => (
                <div
                  key={idx}
                  className={`breakdown-item ${t.is_padding ? 'pad-term' : ''}`}
                  title={t.is_padding ? 'Berasal dari bingkai Padding (bernilai 0)' : undefined}
                >
                  <span>
                    {formatNum(t.input_val, 1)} × ({formatNum(t.kernel_val, 1)})
                    {t.is_padding ? ' [P]' : ''}
                  </span>
                  <strong>= {formatNum(t.product, 1)}</strong>
                </div>
              ))}
            </div>

            <div className="breakdown-footer">
              <span className="muted" style={{ fontSize: 13 }}>
                Jumlah seluruh {activeStep.terms.length} perkalian
                {bias !== 0 ? ` + bias (${bias})` : ''} (padding {padding}, stride {stride},
                dilation {dilation})
              </span>
              <span className="total-value">Total = {formatNum(activeStep.total, 2)}</span>
            </div>
          </div>
        )}

        {/* Playback Controls */}
        <div className="playback-row">
          <button
            type="button"
            className="pill-btn"
            disabled={!result || totalSteps <= 1}
            onClick={() => {
              setPlaying(false);
              setStepIndex((prev) => (prev - 1 + totalSteps) % totalSteps);
            }}
          >
            ‹ Sebelumnya
          </button>
          <button
            type="button"
            className={`pill-btn ${playing ? 'soft-active' : 'primary'}`}
            disabled={!result || totalSteps <= 1}
            onClick={() => setPlaying((p) => !p)}
          >
            {playing ? '❚❚ Jeda' : '▷ Putar Otomatis'}
          </button>
          <button
            type="button"
            className="pill-btn"
            disabled={!result || totalSteps <= 1}
            onClick={() => {
              setPlaying(false);
              setStepIndex((prev) => (prev + 1) % totalSteps);
            }}
          >
            Berikutnya ›
          </button>
        </div>

        {/* Presets */}
        <div className="section-stack" style={{ gap: 10 }}>
          <div className="preset-row">
            <span className="preset-label">Preset Input</span>
            {Object.entries(INPUT_PRESETS).map(([key, item]) => (
              <button
                key={key}
                type="button"
                className={`pill-btn sm subtle ${inputPresetKey === key ? 'active' : ''}`}
                onClick={() => {
                  setInputPresetKey(key);
                  setInput(item.grid.map((r) => [...r]));
                }}
              >
                {item.label}
              </button>
            ))}
          </div>

          <div className="preset-row">
            <span className="preset-label">Preset Kernel</span>
            {Object.entries(KERNEL_PRESETS).map(([key, item]) => (
              <button
                key={key}
                type="button"
                className={`pill-btn sm subtle ${kernelPresetKey === key ? 'active' : ''}`}
                title={item.hint}
                onClick={() => {
                  setKernelPresetKey(key);
                  setKernel(item.grid.map((r) => [...r]));
                }}
              >
                {item.label}
              </button>
            ))}
          </div>
        </div>
      </div>

      {/* Hyperparameter Lab: Padding, Stride, Dilation, Bias */}
      <div className="card section-stack">
        <div>
          <strong style={{ fontSize: 16 }}>Eksperimen Pengaturan Geseran (Hyperparameter)</strong>
          <p className="muted" style={{ margin: '2px 0 0', fontSize: 13.5 }}>
            Coba ubah nilai di bawah untuk melihat bagaimana ukuran <em>Feature Map</em> berubah
            secara otomatis.
          </p>
        </div>

        <div className="param-grid">
          <div className="param-box">
            <div className="param-head">
              <span className="param-name">Padding = {padding}</span>
              <span className="param-gloss">Bingkai angka 0 di pinggir</span>
            </div>
            <div className="sub-tabs">
              {[0, 1, 2].map((p) => (
                <button
                  key={p}
                  type="button"
                  className={`pill-btn sm subtle ${padding === p ? 'active' : ''}`}
                  onClick={() => setPadding(p)}
                >
                  {p === 0 ? '0 (Valid)' : p === 1 ? '1 (Same 3×3)' : '2 (Lebar)'}
                </button>
              ))}
            </div>
          </div>

          <div className="param-box">
            <div className="param-head">
              <span className="param-name">Stride = {stride}</span>
              <span className="param-gloss">Jarak lompat tiap geseran</span>
            </div>
            <div className="sub-tabs">
              {[1, 2, 3].map((s) => (
                <button
                  key={s}
                  type="button"
                  className={`pill-btn sm subtle ${stride === s ? 'active' : ''}`}
                  onClick={() => setStride(s)}
                >
                  {s} sel
                </button>
              ))}
            </div>
          </div>

          <div className="param-box">
            <div className="param-head">
              <span className="param-name">Dilation = {dilation}</span>
              <span className="param-gloss">Renggang antar-titik kernel</span>
            </div>
            <div className="sub-tabs">
              {[1, 2].map((d) => (
                <button
                  key={d}
                  type="button"
                  className={`pill-btn sm subtle ${dilation === d ? 'active' : ''}`}
                  onClick={() => setDilation(d)}
                >
                  {d === 1 ? '1 (Rapat)' : '2 (Berjarak · jangkau 5×5)'}
                </button>
              ))}
            </div>
          </div>

          <div className="param-box">
            <div className="param-head">
              <span className="param-name">Bias = {bias}</span>
              <span className="param-gloss">Angka tambahan akhir</span>
            </div>
            <input
              type="range"
              min={-10}
              max={10}
              step={1}
              value={bias}
              onChange={(e) => setBias(Number(e.target.value))}
            />
          </div>
        </div>

        <FormulaCard
          title="Rumus Ukuran Output Konvolusi 2D (Aktif Real-Time)"
          formula={result?.formula_display}
          defaultOpen
        >
          <span>
            <strong>Intuisi:</strong> Menambah <strong>Padding</strong> menjaga ukuran gambar tidak
            cepat menyusut; memperbesar <strong>Stride</strong> memperkecil output karena jendela
            melompat lebih jauh; memperbesar <strong>Dilation</strong> memperluas area pandang tanpa
            menambah bobot baru.
          </span>
        </FormulaCard>
      </div>
    </div>
  );
}
