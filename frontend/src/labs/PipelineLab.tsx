import { useEffect, useMemo, useState } from 'react';
import { api, ApiError } from '../api/client';
import type { ActivationKind, FilterSpec, PipelineResult, PoolKind } from '../types/cnn';
import { FormulaCard } from '../components/FormulaCard';
import { LearningBanner } from '../components/LearningBanner';
import { formatNum, MatrixGrid } from '../components/MatrixGrid';

type InputPresetKey = 'vertikal' | 'horizontal' | 'kotak';

function makeGrayPreset(key: InputPresetKey): number[][][] {
  const g = Array.from({ length: 6 }, () => Array(6).fill(0));
  if (key === 'vertikal') {
    for (let r = 0; r < 6; r++) for (let c = 0; c < 3; c++) g[r][c] = 10;
  } else if (key === 'horizontal') {
    for (let r = 0; r < 3; r++) for (let c = 0; c < 6; c++) g[r][c] = 10;
  } else {
    for (let r = 1; r <= 4; r++) for (let c = 1; c <= 4; c++) g[r][c] = 10;
  }
  return [g];
}

function makeRgbPreset(key: InputPresetKey): number[][][] {
  const r = Array.from({ length: 6 }, () => Array(6).fill(0));
  const g = Array.from({ length: 6 }, () => Array(6).fill(0));
  const b = Array.from({ length: 6 }, () => Array(6).fill(0));
  if (key === 'vertikal') {
    for (let i = 0; i < 6; i++) {
      for (let j = 0; j < 3; j++) {
        r[i][j] = 10;
        g[i][j] = 4;
      }
      b[i][4] = 2;
    }
  } else if (key === 'horizontal') {
    for (let i = 0; i < 3; i++) {
      for (let j = 0; j < 6; j++) {
        g[i][j] = 10;
        r[i][j] = 4;
      }
    }
    for (let j = 0; j < 6; j++) b[4][j] = 2;
  } else {
    for (let i = 1; i <= 4; i++) {
      for (let j = 1; j <= 4; j++) {
        r[i][j] = 8;
        g[i][j] = 8;
        b[i][j] = 10;
      }
    }
  }
  return [r, g, b];
}

const BASE_KERNELS: { id: string; name: string; kernel: number[][] }[] = [
  {
    id: 'vert',
    name: 'Tepi Vertikal',
    kernel: [
      [1, 0, -1],
      [1, 0, -1],
      [1, 0, -1],
    ],
  },
  {
    id: 'horiz',
    name: 'Tepi Horizontal',
    kernel: [
      [1, 1, 1],
      [0, 0, 0],
      [-1, -1, -1],
    ],
  },
  {
    id: 'box',
    name: 'Pusat / Kotak',
    kernel: [
      [-0.5, -0.5, -0.5],
      [-0.5, 4, -0.5],
      [-0.5, -0.5, -0.5],
    ],
  },
];

type Selection =
  | { stage: 'conv'; filterIdx: number; row: number; col: number }
  | { stage: 'pool'; filterIdx: number; row: number; col: number }
  | { stage: 'flatten'; index: number }
  | null;

const CHANNEL_LABELS = ['Merah (R)', 'Hijau (G)', 'Biru (B)'];

export function PipelineLab() {
  const [colorMode, setColorMode] = useState<'gray' | 'rgb'>('gray');
  const [presetKey, setPresetKey] = useState<InputPresetKey>('vertikal');
  const [channels, setChannels] = useState<number[][][]>(() => makeGrayPreset('vertikal'));
  const [activeFilterIds, setActiveFilterIds] = useState<string[]>(['vert', 'horiz', 'box']);
  const [padding, setPadding] = useState(0);
  const [activation, setActivation] = useState<ActivationKind>('relu');
  const [poolType, setPoolType] = useState<PoolKind>('max');
  const [selection, setSelection] = useState<Selection>({
    stage: 'pool',
    filterIdx: 0,
    row: 0,
    col: 0,
  });

  const [result, setResult] = useState<PipelineResult | null>(null);
  const [error, setError] = useState<string | null>(null);

  const filters: FilterSpec[] = useMemo(() => {
    const chCount = channels.length;
    return BASE_KERNELS.filter((k) => activeFilterIds.includes(k.id)).map((item) => ({
      name: item.name,
      weights: Array.from({ length: chCount }, (_, cIdx) =>
        item.kernel.map((row) =>
          row.map((v) => (chCount === 3 ? Number((v * (cIdx === 0 ? 0.6 : cIdx === 1 ? 0.3 : 0.1)).toFixed(2)) : v))
        )
      ),
      bias: 0,
    }));
  }, [activeFilterIds, channels.length]);

  useEffect(() => {
    let cancelled = false;
    api
      .pipelineForward({
        channels,
        filters,
        padding,
        stride: 1,
        activation,
        leaky_alpha: 0.1,
        pool_type: poolType,
        pool_size: 2,
        pool_stride: 2,
      })
      .then((res) => {
        if (cancelled) return;
        setResult(res);
        setError(null);
      })
      .catch((err: unknown) => {
        if (cancelled) return;
        setResult(null);
        setError(err instanceof ApiError ? err.message : 'Gagal menjalankan pipeline CNN.');
      });
    return () => {
      cancelled = true;
    };
  }, [channels, filters, padding, activation, poolType]);

  const switchMode = (nextMode: 'gray' | 'rgb') => {
    setColorMode(nextMode);
    setChannels(nextMode === 'gray' ? makeGrayPreset(presetKey) : makeRgbPreset(presetKey));
    setSelection({ stage: 'pool', filterIdx: 0, row: 0, col: 0 });
  };

  const applyPreset = (key: InputPresetKey) => {
    setPresetKey(key);
    setChannels(colorMode === 'gray' ? makeGrayPreset(key) : makeRgbPreset(key));
  };

  const togglePixel = (chIdx: number, r: number, c: number) => {
    setChannels((prev) =>
      prev.map((ch, ci) =>
        ci !== chIdx
          ? ch
          : ch.map((row, ri) =>
              row.map((val, colIdx) => (ri === r && colIdx === c ? (val > 0 ? 0 : 10) : val))
            )
      )
    );
  };

  const toggleFilter = (id: string) => {
    setActiveFilterIds((prev) => {
      if (prev.includes(id)) {
        if (prev.length <= 1) return prev; // minimal 1 filter
        return prev.filter((x) => x !== id);
      }
      return [...prev, id];
    });
    setSelection({ stage: 'pool', filterIdx: 0, row: 0, col: 0 });
  };

  // Derive upstream highlights from active selection
  const trace = useMemo(() => {
    if (!result || !selection) {
      return {
        inputWindow: undefined as Set<string> | undefined,
        actWindowFilter: -1,
        actWindow: undefined as Set<string> | undefined,
        argmaxFilter: -1,
        argmaxCoord: null as [number, number] | null,
        selectedPool: null as { f: number; r: number; c: number } | null,
        selectedConv: null as { f: number; r: number; c: number } | null,
        explanation: result?.summary ?? '',
      };
    }

    if (selection.stage === 'conv') {
      const f = Math.min(selection.filterIdx, result.conv_maps.length - 1);
      const r = Math.min(selection.row, result.conv_maps[f].length - 1);
      const c = Math.min(selection.col, result.conv_maps[f][0].length - 1);
      const win = new Set<string>();
      for (let kr = 0; kr < 3; kr++) {
        for (let kc = 0; kc < 3; kc++) {
          win.add(`${r + kr},${c + kc}`);
        }
      }
      const chVals = result.conv_channel_contributions[f].map((m) => m[r][c]);
      const val = result.conv_maps[f][r][c];
      const rgbNote =
        chVals.length === 3
          ? ` (R: ${formatNum(chVals[0], 1)} + G: ${formatNum(chVals[1], 1)} + B: ${formatNum(chVals[2], 1)})`
          : '';
      return {
        inputWindow: win,
        actWindowFilter: -1,
        actWindow: undefined,
        argmaxFilter: -1,
        argmaxCoord: null,
        selectedPool: null,
        selectedConv: { f, r, c },
        explanation: `Melacak Conv2D "${result.filter_names[f]}" di posisi [${r}, ${c}] = ${formatNum(val, 1)}${rgbNote}. Kotak biru di Input adalah jendela 3×3 yang dikalikan dengan filter ini.`,
      };
    }

    let poolF = 0;
    let poolR = 0;
    let poolC = 0;
    let fromFlatIdx: number | null = null;
    if (selection.stage === 'flatten') {
      const origin = result.flatten_origins[Math.min(selection.index, result.flatten_origins.length - 1)];
      if (origin) {
        poolF = origin.filter_idx;
        poolR = origin.row;
        poolC = origin.col;
        fromFlatIdx = origin.index;
      }
    } else {
      poolF = Math.min(selection.filterIdx, result.pooled_maps.length - 1);
      poolR = Math.min(selection.row, result.pooled_maps[poolF].length - 1);
      poolC = Math.min(selection.col, result.pooled_maps[poolF][0].length - 1);
    }

    const cellTrace = result.pooled_traces[poolF]?.[poolR]?.[poolC];
    const actWin = new Set<string>();
    if (cellTrace) {
      for (const [rr, cc] of cellTrace.source_window) {
        actWin.add(`${rr},${cc}`);
      }
    }
    const modeDesc =
      poolType === 'max' && cellTrace?.argmax_coord
        ? `nilai tertinggi (pemenang ditandai bingkai hijau di [${cellTrace.argmax_coord[0]}, ${cellTrace.argmax_coord[1]}])`
        : 'rata-rata keempat sel dalam kotak 2×2';
    const prefix = fromFlatIdx !== null ? `Flatten[${fromFlatIdx}] berasal dari ` : '';
    return {
      inputWindow: undefined,
      actWindowFilter: poolF,
      actWindow: actWin,
      argmaxFilter: poolF,
      argmaxCoord: cellTrace?.argmax_coord ?? null,
      selectedPool: { f: poolF, r: poolR, c: poolC },
      selectedConv: null,
      explanation: `${prefix}Pooling "${result.filter_names[poolF]}" [${poolR}, ${poolC}] = ${formatNum(cellTrace?.value ?? 0, 2)}, yaitu ${modeDesc} dari layer Aktivasi.`,
    };
  }, [result, selection, poolType]);

  const activePad = result
    ? Math.max(0, Math.floor((result.padded_input[0].length - channels[0].length) / 2))
    : 0;

  return (
    <div className="section-stack">
      <div className="lab-header">
        <h2 className="lab-title">Pipeline CNN Utuh — Forward Pass End-to-End</h2>
        <p className="lab-desc">
          Ikuti perjalanan gambar dari <strong>Input (Grayscale / RGB)</strong> sampai keluar{' '}
          <strong>Prediksi Kelas</strong>. Klik sel mana pun di <em>Conv2D</em>, <em>Pooling</em>,
          atau <em>Flatten</em> untuk melacak asal angkanya!
        </p>
      </div>

      {error && <div className="error-banner">{error}</div>}
      {result && <LearningBanner text={trace.explanation || result.summary} />}

      {/* Controls */}
      <div className="card section-stack">
        <div className="param-grid">
          <div className="param-box">
            <div className="param-head">
              <span className="param-name">Format Gambar</span>
              <span className="param-gloss">1 lapis vs 3 lapis warna</span>
            </div>
            <div className="sub-tabs">
              <button
                type="button"
                className={`pill-btn sm subtle ${colorMode === 'gray' ? 'active' : ''}`}
                onClick={() => switchMode('gray')}
              >
                Grayscale (1 ch)
              </button>
              <button
                type="button"
                className={`pill-btn sm subtle ${colorMode === 'rgb' ? 'active' : ''}`}
                onClick={() => switchMode('rgb')}
              >
                RGB Warna (3 ch)
              </button>
            </div>
          </div>

          <div className="param-box">
            <div className="param-head">
              <span className="param-name">Pola Input 6×6</span>
              <span className="param-gloss">Atau klik sel di bawah</span>
            </div>
            <div className="sub-tabs">
              {(
                [
                  ['vertikal', 'Garis Vertikal'],
                  ['horizontal', 'Garis Horizontal'],
                  ['kotak', 'Kotak Tengah'],
                ] as const
              ).map(([k, label]) => (
                <button
                  key={k}
                  type="button"
                  className={`pill-btn sm subtle ${presetKey === k ? 'active' : ''}`}
                  onClick={() => applyPreset(k)}
                >
                  {label}
                </button>
              ))}
            </div>
          </div>

          <div className="param-box">
            <div className="param-head">
              <span className="param-name">Aktivasi</span>
              <span className="param-gloss">Penyaring angka negatif</span>
            </div>
            <div className="sub-tabs">
              <button
                type="button"
                className={`pill-btn sm subtle ${activation === 'relu' ? 'active' : ''}`}
                onClick={() => setActivation('relu')}
              >
                ReLU (negatif → 0)
              </button>
              <button
                type="button"
                className={`pill-btn sm subtle ${activation === 'leaky_relu' ? 'active' : ''}`}
                onClick={() => setActivation('leaky_relu')}
              >
                Leaky ReLU (×0.1)
              </button>
            </div>
          </div>

          <div className="param-box">
            <div className="param-head">
              <span className="param-name">Pooling & Padding</span>
              <span className="param-gloss">Peringkas ukuran peta</span>
            </div>
            <div className="sub-tabs">
              <button
                type="button"
                className={`pill-btn sm subtle ${poolType === 'max' ? 'active' : ''}`}
                onClick={() => setPoolType('max')}
              >
                MaxPool 2×2
              </button>
              <button
                type="button"
                className={`pill-btn sm subtle ${poolType === 'avg' ? 'active' : ''}`}
                onClick={() => setPoolType('avg')}
              >
                AvgPool 2×2
              </button>
              <button
                type="button"
                className={`pill-btn sm subtle ${padding === 1 ? 'active' : ''}`}
                onClick={() => setPadding((p) => (p === 0 ? 1 : 0))}
              >
                Padding: {padding}
              </button>
            </div>
          </div>
        </div>

        <div className="preset-row">
          <span className="preset-label">Filter Aktif</span>
          {BASE_KERNELS.map((k) => (
            <button
              key={k.id}
              type="button"
              className={`pill-btn sm subtle ${activeFilterIds.includes(k.id) ? 'active' : ''}`}
              onClick={() => toggleFilter(k.id)}
            >
              {activeFilterIds.includes(k.id) ? '✓ ' : '+ '}
              {k.name}
            </button>
          ))}
        </div>
      </div>

      {/* Connected Stage-by-Stage Visualizer */}
      {result && (
        <>
          <div className="pipeline-flow">
            {/* Stage 1: Input */}
            <div className="stage-card">
              <span className="stage-badge">1. Input ({channels.length}×6×6)</span>
              <span className="muted" style={{ fontSize: 12 }}>
                Klik piksel untuk mengubah 0 ↔ 10
              </span>
              <div style={{ display: 'flex', flexWrap: 'wrap', gap: 10, justifyContent: 'center' }}>
                {result.padded_input.map((ch, cIdx) => (
                  <MatrixGrid
                    key={cIdx}
                    title={channels.length === 3 ? CHANNEL_LABELS[cIdx] : 'Matriks Gambar'}
                    data={ch}
                    cellSize={channels.length === 3 ? 28 : 34}
                    fontSize={11}
                    colorMode="input"
                    paddingBorder={activePad}
                    windowCells={trace.inputWindow}
                    onCellClick={(r, c) => {
                      const ir = r - activePad;
                      const ic = c - activePad;
                      if (ir >= 0 && ir < 6 && ic >= 0 && ic < 6) {
                        togglePixel(cIdx, ir, ic);
                      }
                    }}
                  />
                ))}
              </div>
            </div>

            {/* Stage 2: Conv2D */}
            <div className="stage-card">
              <span className="stage-badge">2. Conv2D ({result.conv_maps.length} Filter)</span>
              <span className="muted" style={{ fontSize: 12 }}>
                Klik sel untuk sorot jendela 3×3 di Input
              </span>
              <div style={{ display: 'flex', flexWrap: 'wrap', gap: 10, justifyContent: 'center' }}>
                {result.conv_maps.map((map, fIdx) => (
                  <MatrixGrid
                    key={fIdx}
                    title={result.filter_names[fIdx]}
                    data={map}
                    cellSize={34}
                    fontSize={11}
                    decimals={1}
                    colorMode="output"
                    selectedCell={
                      trace.selectedConv?.f === fIdx
                        ? [trace.selectedConv.r, trace.selectedConv.c]
                        : null
                    }
                    onCellClick={(r, c) => setSelection({ stage: 'conv', filterIdx: fIdx, row: r, col: c })}
                  />
                ))}
              </div>
            </div>

            {/* Stage 3: Activation */}
            <div className="stage-card">
              <span className="stage-badge">
                3. {activation === 'relu' ? 'ReLU' : 'Leaky ReLU'}
              </span>
              <span className="muted" style={{ fontSize: 12 }}>
                Angka negatif disaring; kotak biru = sumber Pooling terpilih
              </span>
              <div style={{ display: 'flex', flexWrap: 'wrap', gap: 10, justifyContent: 'center' }}>
                {result.activated_maps.map((map, fIdx) => (
                  <MatrixGrid
                    key={fIdx}
                    title={result.filter_names[fIdx]}
                    data={map}
                    cellSize={34}
                    fontSize={11}
                    decimals={1}
                    colorMode="output"
                    windowCells={trace.actWindowFilter === fIdx ? trace.actWindow : undefined}
                    argmaxCell={trace.argmaxFilter === fIdx ? trace.argmaxCoord : null}
                  />
                ))}
              </div>
            </div>

            {/* Stage 4: Pooling */}
            <div className="stage-card">
              <span className="stage-badge">
                4. {poolType === 'max' ? 'MaxPool 2×2' : 'AvgPool 2×2'}
              </span>
              <span className="muted" style={{ fontSize: 12 }}>
                Klik sel untuk melacak kotak asalnya di Aktivasi
              </span>
              <div style={{ display: 'flex', flexWrap: 'wrap', gap: 10, justifyContent: 'center' }}>
                {result.pooled_maps.map((map, fIdx) => (
                  <MatrixGrid
                    key={fIdx}
                    title={result.filter_names[fIdx]}
                    data={map}
                    cellSize={40}
                    fontSize={12}
                    decimals={1}
                    colorMode="output"
                    selectedCell={
                      trace.selectedPool?.f === fIdx
                        ? [trace.selectedPool.r, trace.selectedPool.c]
                        : null
                    }
                    onCellClick={(r, c) => setSelection({ stage: 'pool', filterIdx: fIdx, row: r, col: c })}
                  />
                ))}
              </div>
            </div>
          </div>

          {/* Stage 5 & 6: Flatten + FC & Softmax */}
          <div className="two-col">
            <div className="card section-stack">
              <div>
                <span className="stage-badge">5. Flatten ({result.flattened.length} Fitur)</span>
                <p className="muted" style={{ margin: '6px 0 0', fontSize: 13 }}>
                  Semua kotak Pooling dijejerkan jadi satu baris angka. Klik angka mana pun untuk
                  melihat asalnya di tahap Pooling.
                </p>
              </div>
              <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6 }}>
                {result.flatten_origins.map((item) => {
                  const isSel =
                    selection?.stage === 'flatten' && selection.index === item.index;
                  return (
                    <button
                      key={item.index}
                      type="button"
                      className={`pill-btn sm mono ${isSel ? 'active' : 'subtle'}`}
                      title={`Filter ${result.filter_names[item.filter_idx]} [${item.row}, ${item.col}]`}
                      onClick={() => setSelection({ stage: 'flatten', index: item.index })}
                    >
                      f{item.index}: {formatNum(item.value, 1)}
                    </button>
                  );
                })}
              </div>
            </div>

            <div className="card section-stack">
              <div>
                <span className="stage-badge">6. Fully Connected + Softmax (Prediksi)</span>
                <p className="muted" style={{ margin: '6px 0 0', fontSize: 13 }}>
                  Skor mentah (<em>Logit</em>) tiap kelas diubah oleh <strong>Softmax</strong>{' '}
                  menjadi peluang yang totalnya 100%.
                </p>
              </div>
              <div className="section-stack" style={{ gap: 10 }}>
                {result.class_labels.map((label, idx) => {
                  const prob = result.probabilities[idx] * 100;
                  const isWin = idx === result.predicted_index;
                  return (
                    <div key={label} className="prob-bar-row">
                      <div
                        style={{
                          display: 'flex',
                          justifyContent: 'space-between',
                          fontSize: 13.5,
                          fontWeight: isWin ? 700 : 500,
                        }}
                      >
                        <span>
                          {isWin ? '★ ' : ''}
                          {label}
                        </span>
                        <span className="mono">
                          Logit {formatNum(result.logits[idx], 2)} ·{' '}
                          <strong>{prob.toFixed(1)}%</strong>
                        </span>
                      </div>
                      <div className="prob-bar-track">
                        <div
                          className={`prob-bar-fill ${isWin ? 'winner' : ''}`}
                          style={{ width: `${Math.max(2, prob)}%` }}
                        />
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>
          </div>

          {/* Layer stats & beginner explanation */}
          <FormulaCard title="Ringkasan Ukuran Tensor & Jumlah Parameter Tiap Tahap">
            <div style={{ overflowX: 'auto' }}>
              <table
                style={{
                  width: '100%',
                  borderCollapse: 'collapse',
                  fontSize: 13,
                }}
              >
                <thead>
                  <tr style={{ borderBottom: '1px solid var(--border)', textAlign: 'left' }}>
                    <th style={{ padding: '6px 8px' }}>Tahap</th>
                    <th style={{ padding: '6px 8px' }}>Bentuk Data</th>
                    <th style={{ padding: '6px 8px' }}>Parameter</th>
                    <th style={{ padding: '6px 8px' }}>Fungsi dalam Bahasa Sederhana</th>
                  </tr>
                </thead>
                <tbody>
                  {result.layer_stats.map((st) => (
                    <tr key={st.stage} style={{ borderBottom: '1px solid var(--border)' }}>
                      <td style={{ padding: '6px 8px', fontWeight: 700 }}>{st.stage}</td>
                      <td style={{ padding: '6px 8px' }} className="mono">
                        {st.shape}
                      </td>
                      <td style={{ padding: '6px 8px' }} className="mono">
                        {st.params}
                      </td>
                      <td style={{ padding: '6px 8px' }}>{st.explanation}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </FormulaCard>
        </>
      )}
    </div>
  );
}
