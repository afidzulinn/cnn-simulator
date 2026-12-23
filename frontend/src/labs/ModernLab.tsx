import { useEffect, useState } from 'react';
import { api, ApiError } from '../api/client';
import type {
  ConvCompareResult,
  GradientDepthPoint,
  ReceptiveFieldResult,
  ResidualResult,
  RfLayerSpec,
} from '../types/cnn';
import { FormulaCard } from '../components/FormulaCard';
import { LearningBanner } from '../components/LearningBanner';
import { formatNum, MatrixGrid } from '../components/MatrixGrid';

type SubTab = 'rf' | 'efficiency' | 'residual';

const RF_PRESETS: { label: string; inputSize: number; layers: RfLayerSpec[] }[] = [
  {
    label: 'Conv 3×3 + MaxPool 2×2 + Conv 3×3',
    inputSize: 9,
    layers: [
      { kind: 'conv', kernel_size: 3, stride: 1, padding: 1, dilation: 1 },
      { kind: 'maxpool', kernel_size: 2, stride: 2, padding: 0, dilation: 1 },
      { kind: 'conv', kernel_size: 3, stride: 1, padding: 1, dilation: 1 },
    ],
  },
  {
    label: '2× Conv 3×3 (Setara 5×5)',
    inputSize: 9,
    layers: [
      { kind: 'conv', kernel_size: 3, stride: 1, padding: 1, dilation: 1 },
      { kind: 'conv', kernel_size: 3, stride: 1, padding: 1, dilation: 1 },
    ],
  },
  {
    label: 'Dilated Conv (d=1 lalu d=2)',
    inputSize: 11,
    layers: [
      { kind: 'conv', kernel_size: 3, stride: 1, padding: 1, dilation: 1 },
      { kind: 'conv', kernel_size: 3, stride: 1, padding: 2, dilation: 2 },
    ],
  },
];

function GradientFlowChart({ data }: { data: GradientDepthPoint[] }) {
  const width = 520;
  const height = 200;
  const padL = 52;
  const padR = 20;
  const padT = 18;
  const padB = 32;
  const plotW = width - padL - padR;
  const plotH = height - padT - padB;

  const maxVal = Math.max(
    ...data.flatMap((d) => [d.plain_grad, d.residual_grad]),
    1.2
  );
  const xOf = (idx: number) =>
    data.length <= 1 ? padL + plotW / 2 : padL + (idx / (data.length - 1)) * plotW;
  const yOf = (val: number) => padT + (1 - Math.min(val / maxVal, 1)) * plotH;

  const plainPath = data
    .map((d, i) => `${i === 0 ? 'M' : 'L'} ${xOf(i).toFixed(1)} ${yOf(d.plain_grad).toFixed(1)}`)
    .join(' ');
  const residPath = data
    .map((d, i) => `${i === 0 ? 'M' : 'L'} ${xOf(i).toFixed(1)} ${yOf(d.residual_grad).toFixed(1)}`)
    .join(' ');

  return (
    <div style={{ width: '100%', overflowX: 'auto' }}>
      <svg
        viewBox={`0 0 ${width} ${height}`}
        style={{ width: '100%', maxHeight: 220, display: 'block' }}
        role="img"
        aria-label="Perbandingan aliran gradien Plain vs Residual lintas layer"
      >
        {[0, 0.5, 1].map((frac) => {
          const y = padT + frac * plotH;
          const v = maxVal * (1 - frac);
          return (
            <g key={frac}>
              <line
                x1={padL}
                y1={y}
                x2={width - padR}
                y2={y}
                stroke="var(--border)"
                strokeDasharray="3 3"
              />
              <text
                x={padL - 8}
                y={y + 4}
                textAnchor="end"
                fontSize="10"
                fill="var(--text-muted)"
                fontFamily="var(--font-mono)"
              >
                {v >= 10 ? v.toFixed(0) : v.toFixed(2)}
              </text>
            </g>
          );
        })}

        {data.map((d, i) => (
          <text
            key={d.layer}
            x={xOf(i)}
            y={height - 10}
            textAnchor="middle"
            fontSize="10"
            fill="var(--text-muted)"
            fontFamily="var(--font-mono)"
          >
            L{d.layer}
          </text>
        ))}

        <path
          d={plainPath}
          fill="none"
          stroke="#e11d48"
          strokeWidth="2.5"
          strokeDasharray="6 3"
          strokeLinecap="round"
        />
        <path
          d={residPath}
          fill="none"
          stroke="#2563eb"
          strokeWidth="2.8"
          strokeLinecap="round"
        />

        {data.map((d, i) => (
          <g key={d.layer}>
            <circle cx={xOf(i)} cy={yOf(d.plain_grad)} r="3.5" fill="#e11d48" />
            <circle cx={xOf(i)} cy={yOf(d.residual_grad)} r="4" fill="#2563eb" />
          </g>
        ))}
      </svg>
      <div style={{ display: 'flex', gap: 18, justifyContent: 'center', fontSize: 12.5, marginTop: 4 }}>
        <span style={{ color: '#2563eb', fontWeight: 700 }}>● Residual (dengan Skip +x)</span>
        <span style={{ color: '#e11d48', fontWeight: 700 }}>┄ Plain (tanpa Skip)</span>
      </div>
    </div>
  );
}

const DEFAULT_RESIDUAL_INPUT = [
  [0, 0, 5, 0, 0],
  [0, 5, 5, 5, 0],
  [5, 5, 10, 5, 5],
  [0, 5, 5, 5, 0],
  [0, 0, 5, 0, 0],
];

export function ModernLab() {
  const [subTab, setSubTab] = useState<SubTab>('rf');

  // --- Sub-tab 1: Receptive Field ---
  const [rfInputSize, setRfInputSize] = useState(9);
  const [rfLayers, setRfLayers] = useState<RfLayerSpec[]>(() =>
    RF_PRESETS[0].layers.map((l) => ({ ...l }))
  );
  const [rfSelectedCell, setRfSelectedCell] = useState<[number, number] | null>([1, 1]);
  const [rfResult, setRfResult] = useState<ReceptiveFieldResult | null>(null);
  const [rfError, setRfError] = useState<string | null>(null);

  // --- Sub-tab 2: Conv Efficiency ---
  const [cmpSize, setCmpSize] = useState(16);
  const [cmpCin, setCmpCin] = useState(16);
  const [cmpCout, setCmpCout] = useState(32);
  const [cmpKernel, setCmpKernel] = useState<3 | 5>(3);
  const [cmpResult, setCmpResult] = useState<ConvCompareResult | null>(null);
  const [cmpError, setCmpError] = useState<string | null>(null);

  // --- Sub-tab 3: Residual ---
  const [resInput, setResInput] = useState<number[][]>(() =>
    DEFAULT_RESIDUAL_INPUT.map((r) => [...r])
  );
  const [resDepth, setResDepth] = useState(8);
  const [resScale, setResScale] = useState(0.5);
  const [resResult, setResResult] = useState<ResidualResult | null>(null);
  const [resError, setResError] = useState<string | null>(null);

  useEffect(() => {
    if (subTab !== 'rf') return;
    let cancelled = false;
    api
      .receptiveField({
        input_size: rfInputSize,
        layers: rfLayers,
        selected_cell: rfSelectedCell,
      })
      .then((res) => {
        if (cancelled) return;
        setRfResult(res);
        setRfError(null);
      })
      .catch((err: unknown) => {
        if (cancelled) return;
        setRfResult(null);
        setRfError(err instanceof ApiError ? err.message : 'Gagal menghitung Receptive Field.');
      });
    return () => {
      cancelled = true;
    };
  }, [subTab, rfInputSize, rfLayers, rfSelectedCell]);

  useEffect(() => {
    if (subTab !== 'efficiency') return;
    let cancelled = false;
    api
      .convCompare({
        height: cmpSize,
        width: cmpSize,
        in_channels: cmpCin,
        out_channels: cmpCout,
        kernel_size: cmpKernel,
      })
      .then((res) => {
        if (cancelled) return;
        setCmpResult(res);
        setCmpError(null);
      })
      .catch((err: unknown) => {
        if (cancelled) return;
        setCmpResult(null);
        setCmpError(err instanceof ApiError ? err.message : 'Gagal menghitung perbandingan konvolusi.');
      });
    return () => {
      cancelled = true;
    };
  }, [subTab, cmpSize, cmpCin, cmpCout, cmpKernel]);

  useEffect(() => {
    if (subTab !== 'residual') return;
    let cancelled = false;
    api
      .residual({ input: resInput, depth: resDepth, weight_scale: resScale })
      .then((res) => {
        if (cancelled) return;
        setResResult(res);
        setResError(null);
      })
      .catch((err: unknown) => {
        if (cancelled) return;
        setResResult(null);
        setResError(err instanceof ApiError ? err.message : 'Gagal menghitung blok Residual.');
      });
    return () => {
      cancelled = true;
    };
  }, [subTab, resInput, resDepth, resScale]);

  const addRfLayer = (spec: RfLayerSpec) => {
    if (rfLayers.length >= 6) return;
    setRfLayers((prev) => [...prev, spec]);
  };

  const removeRfLayer = (idx: number) => {
    if (rfLayers.length <= 1) return;
    setRfLayers((prev) => prev.filter((_, i) => i !== idx));
  };

  const rfOutputGrid = rfResult
    ? Array.from({ length: rfResult.final_output_size }, (_, r) =>
        Array.from({ length: rfResult.final_output_size }, (_, c) =>
          rfResult.selected_cell[0] === r && rfResult.selected_cell[1] === c ? 1 : 0
        )
      )
    : [[1]];

  return (
    <div className="section-stack">
      <div className="lab-header">
        <h2 className="lab-title">Arsitektur CNN Modern & Receptive Field</h2>
        <p className="lab-desc">
          Pahami tiga ide besar yang membuat CNN modern (seperti <strong>VGG</strong>,{' '}
          <strong>MobileNet</strong>, dan <strong>ResNet</strong>) jauh lebih akurat, hemat energi,
          dan bisa ditumpuk sangat dalam.
        </p>
      </div>

      <div className="sub-tabs">
        <button
          type="button"
          className={`pill-btn ${subTab === 'rf' ? 'primary' : ''}`}
          onClick={() => setSubTab('rf')}
        >
          1. Receptive Field (Area Pandang)
        </button>
        <button
          type="button"
          className={`pill-btn ${subTab === 'efficiency' ? 'primary' : ''}`}
          onClick={() => setSubTab('efficiency')}
        >
          2. 1×1 & Depthwise Separable (MobileNet)
        </button>
        <button
          type="button"
          className={`pill-btn ${subTab === 'residual' ? 'primary' : ''}`}
          onClick={() => setSubTab('residual')}
        >
          3. Residual / Skip Connection (ResNet)
        </button>
      </div>

      {/* ===== SUB-TAB 1: RECEPTIVE FIELD ===== */}
      {subTab === 'rf' && (
        <div className="section-stack">
          {rfError && <div className="error-banner">{rfError}</div>}
          {rfResult && <LearningBanner text={rfResult.insight} />}

          <div className="card section-stack">
            <div className="preset-row">
              <span className="preset-label">Preset Arsitektur</span>
              {RF_PRESETS.map((p) => (
                <button
                  key={p.label}
                  type="button"
                  className="pill-btn sm subtle"
                  onClick={() => {
                    setRfInputSize(p.inputSize);
                    setRfLayers(p.layers.map((l) => ({ ...l })));
                    setRfSelectedCell(null);
                  }}
                >
                  {p.label}
                </button>
              ))}
            </div>

            <div className="param-grid">
              <div className="param-box">
                <div className="param-head">
                  <span className="param-name">Ukuran Gambar Input: {rfInputSize}×{rfInputSize}</span>
                  <span className="param-gloss">Grid piksel asal</span>
                </div>
                <input
                  type="range"
                  min={7}
                  max={15}
                  step={2}
                  value={rfInputSize}
                  onChange={(e) => setRfInputSize(Number(e.target.value))}
                />
              </div>

              <div className="param-box">
                <div className="param-head">
                  <span className="param-name">Tambah Layer ({rfLayers.length}/6)</span>
                  <span className="param-gloss">Tumpuk untuk perluas area pandang</span>
                </div>
                <div className="sub-tabs">
                  <button
                    type="button"
                    className="pill-btn sm subtle"
                    disabled={rfLayers.length >= 6}
                    onClick={() =>
                      addRfLayer({ kind: 'conv', kernel_size: 3, stride: 1, padding: 1, dilation: 1 })
                    }
                  >
                    + Conv 3×3
                  </button>
                  <button
                    type="button"
                    className="pill-btn sm subtle"
                    disabled={rfLayers.length >= 6}
                    onClick={() =>
                      addRfLayer({ kind: 'conv', kernel_size: 3, stride: 1, padding: 2, dilation: 2 })
                    }
                  >
                    + Dilated 3×3 (d=2)
                  </button>
                  <button
                    type="button"
                    className="pill-btn sm subtle"
                    disabled={rfLayers.length >= 6}
                    onClick={() =>
                      addRfLayer({ kind: 'maxpool', kernel_size: 2, stride: 2, padding: 0, dilation: 1 })
                    }
                  >
                    + MaxPool 2×2
                  </button>
                  <button
                    type="button"
                    className="pill-btn sm subtle"
                    disabled={rfLayers.length >= 6}
                    onClick={() =>
                      addRfLayer({ kind: 'conv', kernel_size: 5, stride: 1, padding: 2, dilation: 1 })
                    }
                  >
                    + Conv 5×5
                  </button>
                </div>
              </div>
            </div>

            {/* Active layer chips */}
            <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8, alignItems: 'center' }}>
              <span className="preset-label">Tumpukan Layer</span>
              {rfLayers.map((l, idx) => (
                <span key={idx} className="status-pill" style={{ gap: 8 }}>
                  <strong>L{idx + 1}:</strong>{' '}
                  {l.kind === 'maxpool'
                    ? `MaxPool ${l.kernel_size}×${l.kernel_size} (s=${l.stride})`
                    : l.dilation > 1
                      ? `Dilated Conv ${l.kernel_size}×${l.kernel_size} (d=${l.dilation})`
                      : `Conv ${l.kernel_size}×${l.kernel_size} (p=${l.padding})`}
                  {rfLayers.length > 1 && (
                    <button
                      type="button"
                      aria-label={`Hapus layer ${idx + 1}`}
                      onClick={() => removeRfLayer(idx)}
                      style={{
                        border: 'none',
                        background: 'transparent',
                        color: 'var(--err-text)',
                        cursor: 'pointer',
                        fontWeight: 800,
                        padding: '0 2px',
                      }}
                    >
                      ×
                    </button>
                  )}
                </span>
              ))}
            </div>

            {rfResult && (
              <div className="conv-equation-row">
                <MatrixGrid
                  title={`Area Pandang di Input (${rfResult.input_size}×${rfResult.input_size})`}
                  subtitle="Biru pekat = pengaruh paling kuat (Effective RF) · Garis biru = batas teoretis"
                  data={rfResult.effective_heatmap}
                  cellSize={rfResult.input_size >= 13 ? 28 : 34}
                  fontSize={10}
                  decimals={2}
                  colorMode="heat"
                  bounds={rfResult.theoretical_bounds}
                />

                <span className="op-symbol">←</span>

                <MatrixGrid
                  title={`Output Akhir (${rfResult.final_output_size}×${rfResult.final_output_size})`}
                  subtitle="Klik sel mana pun untuk menggeser neuron yang diamati"
                  data={rfOutputGrid}
                  cellSize={rfResult.final_output_size >= 10 ? 30 : 44}
                  fontSize={12}
                  colorMode="output"
                  selectedCell={rfResult.selected_cell}
                  onCellClick={(r, c) => setRfSelectedCell([r, c])}
                />
              </div>
            )}

            {rfResult && (
              <FormulaCard
                title="Rincian Pertumbuhan Receptive Field per Layer"
                formula="RF_baru = RF_lama + (K_efektif − 1) × Jump_lama   |   Jump_baru = Jump_lama × Stride"
                defaultOpen
              >
                <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
                  {rfResult.layer_summaries.map((s) => (
                    <div
                      key={s.layer_index}
                      style={{
                        display: 'flex',
                        justifyContent: 'space-between',
                        flexWrap: 'wrap',
                        gap: 8,
                        padding: '6px 10px',
                        borderRadius: 8,
                        background: 'var(--surface-muted)',
                      }}
                    >
                      <strong>
                        L{s.layer_index}. {s.label} → peta {s.output_size}×{s.output_size}
                      </strong>
                      <span className="mono">{s.formula}</span>
                    </div>
                  ))}
                </div>
              </FormulaCard>
            )}
          </div>
        </div>
      )}

      {/* ===== SUB-TAB 2: 1x1 & DEPTHWISE SEPARABLE ===== */}
      {subTab === 'efficiency' && (
        <div className="section-stack">
          {cmpError && <div className="error-banner">{cmpError}</div>}
          {cmpResult && <LearningBanner text={cmpResult.insight} />}

          <div className="card section-stack">
            <div className="param-grid">
              <div className="param-box">
                <div className="param-head">
                  <span className="param-name">Ukuran Peta: {cmpSize}×{cmpSize}</span>
                  <span className="param-gloss">Tinggi × Lebar</span>
                </div>
                <input
                  type="range"
                  min={4}
                  max={32}
                  step={4}
                  value={cmpSize}
                  onChange={(e) => setCmpSize(Number(e.target.value))}
                />
              </div>

              <div className="param-box">
                <div className="param-head">
                  <span className="param-name">Channel Input (C_in) = {cmpCin}</span>
                  <span className="param-gloss">Lapis fitur masuk</span>
                </div>
                <input
                  type="range"
                  min={3}
                  max={64}
                  step={1}
                  value={cmpCin}
                  onChange={(e) => setCmpCin(Number(e.target.value))}
                />
              </div>

              <div className="param-box">
                <div className="param-head">
                  <span className="param-name">Channel Output (C_out) = {cmpCout}</span>
                  <span className="param-gloss">Jumlah filter keluar</span>
                </div>
                <input
                  type="range"
                  min={4}
                  max={128}
                  step={4}
                  value={cmpCout}
                  onChange={(e) => setCmpCout(Number(e.target.value))}
                />
              </div>

              <div className="param-box">
                <div className="param-head">
                  <span className="param-name">Ukuran Kernel = {cmpKernel}×{cmpKernel}</span>
                  <span className="param-gloss">Filter spasial</span>
                </div>
                <div className="sub-tabs">
                  <button
                    type="button"
                    className={`pill-btn sm subtle ${cmpKernel === 3 ? 'active' : ''}`}
                    onClick={() => setCmpKernel(3)}
                  >
                    3×3
                  </button>
                  <button
                    type="button"
                    className={`pill-btn sm subtle ${cmpKernel === 5 ? 'active' : ''}`}
                    onClick={() => setCmpKernel(5)}
                  >
                    5×5
                  </button>
                </div>
              </div>
            </div>

            {cmpResult && (
              <>
                <div className="three-col">
                  {[cmpResult.standard, cmpResult.pointwise_1x1, cmpResult.depthwise_separable].map(
                    (variant, idx) => {
                      const pctOfStd = Math.max(
                        3,
                        (variant.macs / Math.max(1, cmpResult.standard.macs)) * 100
                      );
                      return (
                        <div key={variant.name} className="card-subtle section-stack" style={{ gap: 10 }}>
                          <div>
                            <strong>{variant.name}</strong>
                            <p className="muted" style={{ margin: '4px 0 0', fontSize: 12.5 }}>
                              {variant.subtitle}
                            </p>
                          </div>

                          <div className="metric-strip">
                            <div className="metric-chip">
                              <span>Parameter (Bobot)</span>
                              <strong>{variant.params.toLocaleString('id-ID')}</strong>
                            </div>
                            <div className="metric-chip">
                              <span>Operasi (MACs)</span>
                              <strong>{variant.macs.toLocaleString('id-ID')}</strong>
                            </div>
                          </div>

                          <div className="prob-bar-row">
                            <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 12 }}>
                              <span>Beban Komputasi</span>
                              <span className="mono">
                                {idx === 0
                                  ? '100% (Baseline)'
                                  : `Hemat ${variant.mac_reduction_pct.toFixed(1)}% (${variant.speedup_ratio.toFixed(1)}× lebih ringan)`}
                              </span>
                            </div>
                            <div className="prob-bar-track">
                              <div
                                className={`prob-bar-fill ${idx > 0 ? 'winner' : ''}`}
                                style={{ width: `${pctOfStd}%` }}
                              />
                            </div>
                          </div>

                          <div className="formula-code" style={{ fontSize: 11.5 }}>
                            Param: {variant.formula_params}
                            <br />
                            MACs: {variant.formula_macs}
                          </div>
                        </div>
                      );
                    }
                  )}
                </div>

                {/* Real 3x5x5 Walkthrough */}
                <div className="card-subtle section-stack">
                  <div>
                    <strong>Simulasi Nyata pada Tensor Mini RGB (3×5×5)</strong>
                    <p className="muted" style={{ margin: '2px 0 0', fontSize: 13 }}>
                      Bandingkan langsung pada input RGB 3×5×5 yang sama: <strong>Standard Conv</strong>{' '}
                      memakai 1 kernel 3D penuh sekaligus, sedangkan <strong>Depthwise Separable</strong>{' '}
                      memecahnya menjadi saringan per-channel + penggabungan <strong>1×1 Pointwise</strong>.
                    </p>
                  </div>

                  <div className="conv-equation-row">
                    {cmpResult.sample_demo.input_channels.map((ch, cIdx) => (
                      <MatrixGrid
                        key={`in-${cIdx}`}
                        title={`Input ${['Merah (R)', 'Hijau (G)', 'Biru (B)'][cIdx]}`}
                        data={ch}
                        cellSize={28}
                        fontSize={10}
                        colorMode="input"
                      />
                    ))}
                    <span className="op-symbol">→</span>
                    <MatrixGrid
                      title="Standard Conv 3D"
                      subtitle="Kernel 3×3×3 penuh"
                      data={cmpResult.sample_demo.standard_out}
                      cellSize={34}
                      fontSize={10}
                      decimals={1}
                      colorMode="output"
                    />
                  </div>

                  <div className="conv-equation-row">
                    {cmpResult.sample_demo.depthwise_maps.map((m, cIdx) => (
                      <MatrixGrid
                        key={cIdx}
                        title={`Depthwise Ch ${cIdx + 1}`}
                        subtitle={['Saring R', 'Saring G', 'Saring B'][cIdx]}
                        data={m}
                        cellSize={32}
                        fontSize={10}
                        decimals={1}
                        colorMode="output"
                      />
                    ))}
                    <span className="op-symbol">→ 1×1 →</span>
                    <MatrixGrid
                      title="Output Separable"
                      subtitle="Hasil gabungan 1×1"
                      data={cmpResult.sample_demo.separable_out}
                      cellSize={36}
                      fontSize={10}
                      decimals={1}
                      colorMode="output"
                    />
                    <span className="op-symbol">|</span>
                    <MatrixGrid
                      title="1×1 Murni (Tanpa 3×3)"
                      subtitle="Hanya campur channel"
                      data={cmpResult.sample_demo.pointwise_1x1_out}
                      cellSize={36}
                      fontSize={10}
                      decimals={1}
                      colorMode="output"
                    />
                  </div>
                </div>
              </>
            )}
          </div>
        </div>
      )}

      {/* ===== SUB-TAB 3: RESIDUAL / SKIP CONNECTION ===== */}
      {subTab === 'residual' && (
        <div className="section-stack">
          {resError && <div className="error-banner">{resError}</div>}
          {resResult && <LearningBanner text={resResult.insight} />}

          <div className="card section-stack">
            <div className="param-grid">
              <div className="param-box">
                <div className="param-head">
                  <span className="param-name">Kedalaman Jaringan: {resDepth} Blok</span>
                  <span className="param-gloss">Makin dalam, sinyal makin jauh</span>
                </div>
                <input
                  type="range"
                  min={2}
                  max={12}
                  step={1}
                  value={resDepth}
                  onChange={(e) => setResDepth(Number(e.target.value))}
                />
              </div>

              <div className="param-box">
                <div className="param-head">
                  <span className="param-name">Skala Bobot per Blok = {formatNum(resScale, 2)}</span>
                  <span className="param-gloss">&lt; 1 memicu vanishing gradient</span>
                </div>
                <input
                  type="range"
                  min={0.2}
                  max={1.4}
                  step={0.1}
                  value={resScale}
                  onChange={(e) => setResScale(Number(e.target.value))}
                />
              </div>
            </div>

            {resResult && (
              <>
                <div>
                  <strong>1. Alur Satu Blok Residual: y = ReLU(F(x) + x)</strong>
                  <p className="muted" style={{ margin: '2px 0 0', fontSize: 13 }}>
                    Klik sel Input (x) untuk mengubah nilainya (0 ↔ 5) dan lihat perbedaan output{' '}
                    <strong>dengan jalur pintas (+x)</strong> vs <strong>tanpa jalur pintas</strong>.
                  </p>
                </div>

                <div className="conv-equation-row">
                  <MatrixGrid
                    title="Input Asli (x)"
                    subtitle="Klik sel: 0 ↔ 5"
                    data={resResult.input}
                    cellSize={38}
                    fontSize={11}
                    colorMode="input"
                    onCellClick={(r, c) =>
                      setResInput((prev) =>
                        prev.map((row, ri) =>
                          row.map((v, ci) => (ri === r && ci === c ? (v > 0 ? 0 : 5) : v))
                        )
                      )
                    }
                  />
                  <span className="op-symbol">→</span>
                  <MatrixGrid
                    title="Cabang Utama F(x)"
                    subtitle="Conv1 → ReLU → Conv2"
                    data={resResult.f_x}
                    cellSize={38}
                    fontSize={10}
                    decimals={1}
                    colorMode="sign"
                  />
                  <span className="op-symbol">+ x =</span>
                  <MatrixGrid
                    title="Output Residual"
                    subtitle="ReLU(F(x) + x) · informasi x utuh"
                    data={resResult.residual_out}
                    cellSize={38}
                    fontSize={10}
                    decimals={1}
                    colorMode="output"
                  />
                  <span className="op-symbol">vs</span>
                  <MatrixGrid
                    title="Output Plain"
                    subtitle="ReLU(F(x)) · sinyal mudah melemah"
                    data={resResult.plain_out}
                    cellSize={38}
                    fontSize={10}
                    decimals={1}
                    colorMode="output"
                  />
                </div>

                <div className="card-subtle section-stack">
                  <div>
                    <strong>2. Perbandingan Kekuatan Gradien dari Layer Terakhir ke Layer 1</strong>
                    <p className="muted" style={{ margin: '2px 0 0', fontSize: 13 }}>
                      Layer kanan (L{resDepth}) paling dekat ke Loss; Layer kiri (L1) paling dekat ke
                      gambar input. Lihat betapa cepat garis merah (<em>Plain</em>) jatuh ke nol
                      dibanding garis biru (<em>Residual</em>)!
                    </p>
                  </div>
                  <GradientFlowChart data={resResult.gradient_flow} />
                </div>

                <FormulaCard
                  title="Kenapa '+ x' Memecahkan Masalah Vanishing Gradient?"
                  formula="y = F(x) + x   ⟹   dy/dx = dF/dx + 1   (selalu ada '+ 1' yang menjaga gradien tetap hidup!)"
                >
                  <span>
                    <strong>Analogi jalan tol:</strong> Di jaringan biasa (<em>Plain</em>), sinyal
                    belajar harus dikalikan bobot di setiap gerbang layer — kalau tiap gerbang
                    mengalikan 0.5 sebanyak 8 kali, sisanya tinggal 0.0039 (hampir hilang). Dengan{' '}
                    <strong>Skip Connection (+ x)</strong>, ada jalur tol langsung bergradien{' '}
                    <strong>+1</strong> sehingga layer paling awal tetap bisa belajar dengan cepat!
                  </span>
                </FormulaCard>
              </>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
