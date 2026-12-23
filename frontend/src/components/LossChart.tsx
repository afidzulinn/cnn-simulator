import type { HistoryPoint } from '../types/cnn';

interface LossChartProps {
  history: HistoryPoint[];
  showAccuracy?: boolean;
}

export function LossChart({ history, showAccuracy = false }: LossChartProps) {
  const width = 520;
  const height = 190;
  const padL = 48;
  const padR = showAccuracy ? 46 : 16;
  const padT = 16;
  const padB = 30;
  const plotW = width - padL - padR;
  const plotH = height - padT - padB;

  if (history.length === 0) {
    return (
      <div className="card-subtle muted" style={{ textAlign: 'center', fontSize: 13 }}>
        Belum ada riwayat pelatihan.
      </div>
    );
  }

  const maxLoss = Math.max(...history.map((h) => h.loss), 0.01);
  const minEpoch = history[0].epoch;
  const maxEpoch = Math.max(history[history.length - 1].epoch, minEpoch + 1);

  const xOf = (epoch: number) =>
    padL + ((epoch - minEpoch) / (maxEpoch - minEpoch)) * plotW;
  const yLoss = (loss: number) =>
    padT + (1 - Math.min(loss / maxLoss, 1)) * plotH;
  const yAcc = (acc: number) => padT + (1 - Math.max(0, Math.min(1, acc))) * plotH;

  const lossPath = history
    .map((pt, i) => `${i === 0 ? 'M' : 'L'} ${xOf(pt.epoch).toFixed(1)} ${yLoss(pt.loss).toFixed(1)}`)
    .join(' ');

  const accPoints = showAccuracy
    ? history.filter((pt): pt is HistoryPoint & { accuracy: number } => pt.accuracy !== null)
    : [];
  const accPath = accPoints
    .map((pt, i) => `${i === 0 ? 'M' : 'L'} ${xOf(pt.epoch).toFixed(1)} ${yAcc(pt.accuracy).toFixed(1)}`)
    .join(' ');

  const last = history[history.length - 1];

  return (
    <div style={{ width: '100%', overflowX: 'auto' }}>
      <svg
        viewBox={`0 0 ${width} ${height}`}
        style={{ width: '100%', maxHeight: 210, display: 'block' }}
        role="img"
        aria-label="Grafik perubahan Loss selama pelatihan"
      >
        {/* Horizontal grid lines */}
        {[0, 0.5, 1].map((frac) => {
          const y = padT + frac * plotH;
          const labelVal = maxLoss * (1 - frac);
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
                x={padL - 6}
                y={y + 4}
                textAnchor="end"
                fontSize="10"
                fill="var(--text-muted)"
                fontFamily="var(--font-mono)"
              >
                {labelVal >= 10 ? labelVal.toFixed(0) : labelVal.toFixed(2)}
              </text>
              {showAccuracy && (
                <text
                  x={width - padR + 6}
                  y={y + 4}
                  textAnchor="start"
                  fontSize="10"
                  fill="#16a34a"
                  fontFamily="var(--font-mono)"
                >
                  {Math.round((1 - frac) * 100)}%
                </text>
              )}
            </g>
          );
        })}

        {/* Axes labels */}
        <text
          x={padL + plotW / 2}
          y={height - 6}
          textAnchor="middle"
          fontSize="11"
          fill="var(--text-muted)"
        >
          Epoch ({minEpoch} → {last.epoch})
        </text>

        {/* Loss curve */}
        <path
          d={lossPath}
          fill="none"
          stroke="var(--accent)"
          strokeWidth="2.5"
          strokeLinecap="round"
          strokeLinejoin="round"
        />
        <circle
          cx={xOf(last.epoch)}
          cy={yLoss(last.loss)}
          r="4"
          fill="var(--accent)"
        />

        {/* Accuracy curve */}
        {accPath && (
          <>
            <path
              d={accPath}
              fill="none"
              stroke="#16a34a"
              strokeWidth="2"
              strokeDasharray="5 3"
              strokeLinecap="round"
            />
            {last.accuracy !== null && (
              <circle
                cx={xOf(last.epoch)}
                cy={yAcc(last.accuracy)}
                r="3.5"
                fill="#16a34a"
              />
            )}
          </>
        )}
      </svg>

      <div style={{ display: 'flex', gap: 16, fontSize: 12, marginTop: 4, justifyContent: 'center' }}>
        <span style={{ color: 'var(--accent)', fontWeight: 600 }}>● Loss (semakin rendah semakin baik)</span>
        {showAccuracy && (
          <span style={{ color: '#16a34a', fontWeight: 600 }}>┄ Akurasi (%)</span>
        )}
      </div>
    </div>
  );
}
