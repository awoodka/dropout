import React from 'react'
import { LineChart, Line, XAxis, YAxis, Tooltip, Legend, ResponsiveContainer } from 'recharts'

export function CumulativeVsBenchmark({ data }: { data: Array<{ date: string; cumulative_return?: number; benchmark_return?: number }> }) {
  const rows = data?.map((row) => ({
    ...row,
    // Format date for cleaner display
    formatted_date: new Date(row.date).toLocaleDateString('en-US', { 
      month: 'short', 
      day: 'numeric' 
    })
  })) ?? []

  return (
    <div style={{ border: '1px solid #ddd', borderRadius: 8, padding: 12 }}>
      <div style={{ marginBottom: 8, fontWeight: 600 }}>Cumulative Return vs Benchmark</div>
      <ResponsiveContainer width="100%" height={300}>
        <LineChart data={rows}>
          <XAxis 
            dataKey="formatted_date" 
            tick={{ fontSize: 12 }}
            interval="preserveStartEnd"
            minTickGap={30}
          />
          <YAxis 
            tick={{ fontSize: 12 }}
            tickFormatter={(value) => value.toFixed(2)}
          />
          <Tooltip 
            formatter={(value: number, name: string) => [
              value?.toFixed(4) ?? 'N/A',
              name
            ]}
            labelFormatter={(label) => `Date: ${label}`}
          />
          <Legend />
          <Line 
            type="monotone" 
            dataKey="cumulative_return" 
            name="Model" 
            stroke="#17becf" 
            dot={false} 
            strokeWidth={2}
          />
          <Line 
            type="monotone" 
            dataKey="benchmark_return" 
            name="Benchmark" 
            stroke="#8c564b" 
            dot={false} 
            strokeWidth={2}
          />
        </LineChart>
      </ResponsiveContainer>
    </div>
  )
}


