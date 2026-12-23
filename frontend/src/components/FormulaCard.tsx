import { useState, type ReactNode } from 'react';

interface FormulaCardProps {
  title: string;
  formula?: string;
  defaultOpen?: boolean;
  children: ReactNode;
}

export function FormulaCard({
  title,
  formula,
  defaultOpen = false,
  children,
}: FormulaCardProps) {
  const [open, setOpen] = useState(defaultOpen);
  return (
    <div className="formula-card">
      <button
        type="button"
        className="formula-toggle"
        onClick={() => setOpen((prev) => !prev)}
        aria-expanded={open}
      >
        <span>{title}</span>
        <span className="muted">{open ? '▲ Sembunyikan' : '▼ Lihat Penjelasan & Rumus'}</span>
      </button>
      {open && (
        <div className="formula-body">
          {children}
          {formula && <div className="formula-code">{formula}</div>}
        </div>
      )}
    </div>
  );
}
