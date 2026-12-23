import { useEffect, useState, type CSSProperties } from 'react';

export type MatrixColorMode = 'input' | 'sign' | 'output' | 'heat' | 'plain';

export interface MatrixGridProps {
  title?: string;
  subtitle?: string;
  data: number[][];
  cellSize?: number;
  fontSize?: number;
  decimals?: number;
  colorMode?: MatrixColorMode;
  paddingBorder?: number;
  windowCells?: Set<string>;
  selectedCell?: [number, number] | null;
  argmaxCell?: [number, number] | null;
  bounds?: { min_row: number; max_row: number; min_col: number; max_col: number } | null;
  editable?: boolean;
  onCellClick?: (row: number, col: number) => void;
  onCellChange?: (row: number, col: number, value: number) => void;
}

export function formatNum(v: number, decimals = 0): string {
  const clean = Math.abs(v) < 1e-9 ? 0 : v;
  if (decimals === 0 && Number.isInteger(Math.round(clean * 100) / 100)) {
    return String(Math.round(clean));
  }
  return Number(clean.toFixed(decimals)).toString();
}

function EditableCell({
  value,
  label,
  onCommit,
}: {
  value: number;
  label: string;
  onCommit: (next: number) => void;
}) {
  const [draft, setDraft] = useState(String(value));
  const [focused, setFocused] = useState(false);

  useEffect(() => {
    if (!focused) {
      setDraft(String(value));
    }
  }, [value, focused]);

  return (
    <input
      className="cell-input"
      type="text"
      inputMode="decimal"
      aria-label={label}
      value={draft}
      onFocus={() => setFocused(true)}
      onChange={(e) => {
        const raw = e.target.value;
        setDraft(raw);
        if (raw === '' || raw === '-' || raw === '.' || raw === '-.') {
          return;
        }
        const parsed = Number(raw);
        if (Number.isFinite(parsed)) {
          onCommit(parsed);
        }
      }}
      onBlur={() => {
        setFocused(false);
        const parsed = Number(draft);
        if (Number.isFinite(parsed) && draft.trim() !== '') {
          onCommit(parsed);
          setDraft(String(parsed));
        } else {
          setDraft(String(value));
        }
      }}
    />
  );
}

export function MatrixGrid({
  title,
  subtitle,
  data,
  cellSize = 46,
  fontSize = 14,
  decimals = 0,
  colorMode = 'plain',
  paddingBorder = 0,
  windowCells,
  selectedCell,
  argmaxCell,
  bounds,
  editable = false,
  onCellClick,
  onCellChange,
}: MatrixGridProps) {
  const rows = data.length;
  const cols = data[0]?.length ?? 0;

  return (
    <div className="matrix-wrap">
      {title && <div className="matrix-title">{title}</div>}
      <div
        className="matrix-frame"
        style={{
          gridTemplateColumns: `repeat(${cols}, ${cellSize}px)`,
        }}
      >
        {data.map((rowVals, r) =>
          rowVals.map((val, c) => {
            const key = `${r},${c}`;
            const isPad =
              paddingBorder > 0 &&
              (r < paddingBorder ||
                r >= rows - paddingBorder ||
                c < paddingBorder ||
                c >= cols - paddingBorder);
            const inWindow = windowCells?.has(key) ?? false;
            const isSelected = selectedCell?.[0] === r && selectedCell?.[1] === c;
            const isArgmax = argmaxCell?.[0] === r && argmaxCell?.[1] === c;
            const inBounds =
              bounds != null &&
              r >= bounds.min_row &&
              r <= bounds.max_row &&
              c >= bounds.min_col &&
              c <= bounds.max_col;

            const classes = ['matrix-cell'];
            if (onCellClick && !editable) classes.push('clickable');
            if (isPad) {
              classes.push('is-padding');
            } else if (colorMode === 'input' && val > 0) {
              classes.push('high-val');
            } else if (colorMode === 'sign') {
              if (val > 1e-9) classes.push('sign-pos');
              else if (val < -1e-9) classes.push('sign-neg');
              else classes.push('sign-zero');
            } else if (colorMode === 'output') {
              if (val > 1e-9) classes.push('out-pos');
              else if (val < -1e-9) classes.push('out-neg');
              else classes.push('sign-zero');
            }

            if (inWindow) classes.push('in-window');
            if (isSelected) classes.push('selected');
            if (isArgmax) classes.push('argmax-win');
            if (inBounds) classes.push('rf-bound');

            const style: CSSProperties = {
              width: cellSize,
              height: cellSize,
              fontSize,
            };

            if (colorMode === 'heat' && !isPad) {
              const clamped = Math.max(0, Math.min(1, val));
              if (clamped > 0.001) {
                style.background = `rgba(37, 99, 235, ${(0.12 + clamped * 0.78).toFixed(2)})`;
                style.color = clamped > 0.52 ? '#ffffff' : 'var(--text)';
                style.borderColor = clamped > 0.52 ? '#1d4ed8' : 'var(--accent-soft-border)';
              }
            }

            const tooltip = `Baris ${r}, Kolom ${c}${isPad ? ' (Padding 0)' : ''}: ${formatNum(val, Math.max(decimals, 2))}`;

            if (editable && onCellChange) {
              return (
                <div key={key} className={classes.join(' ')} style={style} title={tooltip}>
                  <EditableCell
                    value={Number.isFinite(val) ? val : 0}
                    label={`Sel baris ${r} kolom ${c}`}
                    onCommit={(next) => onCellChange(r, c, next)}
                  />
                </div>
              );
            }

            if (onCellClick) {
              return (
                <button
                  key={key}
                  type="button"
                  className={classes.join(' ')}
                  style={style}
                  title={tooltip}
                  aria-label={tooltip}
                  onClick={() => onCellClick(r, c)}
                >
                  <span>{formatNum(val, decimals)}</span>
                </button>
              );
            }

            return (
              <div key={key} className={classes.join(' ')} style={style} title={tooltip}>
                <span>{formatNum(val, decimals)}</span>
              </div>
            );
          })
        )}
      </div>
      {subtitle && <div className="matrix-subtitle">{subtitle}</div>}
    </div>
  );
}
