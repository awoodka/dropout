import React from 'react'
import { ScatterChart, Scatter, XAxis, YAxis, Tooltip, Legend, ResponsiveContainer, ReferenceLine } from 'recharts'

export function ScatterEval({ data }: { data: Array<{ actual?: number; predicted?: number }> }) {
  const rows = data?.map((d, i) => ({ x: d.actual, y: d.predicted, i })) ?? []

  return (
    <div style={{ border: '1px solid #ddd', borderRadius: 8, padding: 12 }}>
      <div style={{ marginBottom: 8, fontWeight: 600 }}>Predicted vs Actual</div>
      <ResponsiveContainer width="100%" height={300}>
        <ScatterChart>
          <XAxis 
            dataKey="x" 
            name="Actual" 
            tick={{ fontSize: 12 }}
            tickFormatter={(value) => value.toFixed(3)}
          />
          <YAxis 
            dataKey="y" 
            name="Predicted" 
            tick={{ fontSize: 12 }}
            tickFormatter={(value) => value.toFixed(3)}
          />
          <Tooltip 
            cursor={{ strokeDasharray: '3 3' }}
            formatter={(value: number, name: string) => [
              value?.toFixed(4) ?? 'N/A',
              name
            ]}
          />
          <Legend />
          <ReferenceLine segment={[{ x: -10, y: -10 }, { x: 10, y: 10 }]} stroke="#aaa" strokeDasharray="5 5" />
          <Scatter name="Eval" data={rows} fill="#2ca02c" />
        </ScatterChart>
      </ResponsiveContainer>
    </div>
  )
}


