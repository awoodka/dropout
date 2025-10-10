import React from 'react'
import { LineChart, Line, XAxis, YAxis, Tooltip, Legend, ResponsiveContainer } from 'recharts'

export function LossChart({ data }: { data: Array<{ epoch: number; train_loss?: number; val_loss?: number }> }) {
  const rows = data?.map((d) => ({ ...d, epochLabel: d.epoch })) ?? []

  return (
    <div style={{ border: '1px solid #ddd', borderRadius: 8, padding: 12 }}>
      <div style={{ marginBottom: 8, fontWeight: 600 }}>Training vs Validation Loss</div>
      <ResponsiveContainer width="100%" height={300}>
        <LineChart data={rows}>
          <XAxis 
            dataKey="epochLabel" 
            tick={{ fontSize: 12 }}
            interval="preserveStartEnd"
            minTickGap={5}
          />
          <YAxis 
            tick={{ fontSize: 12 }}
            tickFormatter={(value) => value.toFixed(3)}
          />
          <Tooltip 
            formatter={(value: number, name: string) => [
              value?.toFixed(6) ?? 'N/A',
              name
            ]}
            labelFormatter={(label) => `Epoch: ${label}`}
          />
          <Legend />
          <Line 
            type="monotone" 
            dataKey="train_loss" 
            name="Train Loss" 
            stroke="#1f77b4" 
            dot={false} 
            strokeWidth={2}
          />
          <Line 
            type="monotone" 
            dataKey="val_loss" 
            name="Val Loss" 
            stroke="#ff7f0e" 
            dot={false} 
            strokeWidth={2}
          />
        </LineChart>
      </ResponsiveContainer>
    </div>
  )
}


