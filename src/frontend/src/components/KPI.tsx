import React from 'react'

export function KPI({ label, value, percent = false }: { label: string; value?: number | null; percent?: boolean }) {
  const display =
    value === undefined || value === null || Number.isNaN(value)
      ? 'N/A'
      : percent
      ? `${(value * 100).toFixed(2)}%`
      : value.toFixed(3)

  return (
    <div style={{ border: '1px solid #ddd', borderRadius: 8, padding: 12 }}>
      <div style={{ fontSize: 12, color: '#666' }}>{label}</div>
      <div style={{ fontSize: 22, fontWeight: 600 }}>{display}</div>
    </div>
  )
}


