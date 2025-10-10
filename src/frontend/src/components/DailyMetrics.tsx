import React, { useMemo } from 'react'
import { LineChart, Line, XAxis, YAxis, Tooltip, Legend, ResponsiveContainer } from 'recharts'

export function DailyMetrics({ data }: { data: Array<{ date: string; mae?: number; directional_accuracy?: number }> }) {
  const rows = data ?? []

  // Calculate cumulative metrics
  const cumulativeData = useMemo(() => {
    let cumulativeMae = 0
    let correctPredictions = 0
    let totalPredictions = 0

    return rows.map((row, index) => {
      if (row.mae !== undefined) {
        cumulativeMae += row.mae
      }
      
      if (row.directional_accuracy !== undefined) {
        if (row.directional_accuracy > 0.5) { // Assuming 1.0 means correct, 0.0 means wrong
          correctPredictions++
        }
        totalPredictions++
      }

      const avgMae = totalPredictions > 0 ? cumulativeMae / (index + 1) : 0
      const cumulativeAccuracy = totalPredictions > 0 ? correctPredictions / totalPredictions : 0

      return {
        ...row,
        cumulative_mae: avgMae,
        cumulative_accuracy: cumulativeAccuracy,
        // Format date for cleaner display
        formatted_date: new Date(row.date).toLocaleDateString('en-US', { 
          month: 'short', 
          day: 'numeric' 
        })
      }
    })
  }, [rows])

  return (
    <div style={{ border: '1px solid #ddd', borderRadius: 8, padding: 12 }}>
      <div style={{ marginBottom: 8, fontWeight: 600 }}>Cumulative MAE & Directional Accuracy</div>
      <ResponsiveContainer width="100%" height={300}>
        <LineChart data={cumulativeData}>
          <XAxis 
            dataKey="formatted_date" 
            tick={{ fontSize: 12 }}
            interval="preserveStartEnd"
            minTickGap={30}
          />
          <YAxis 
            tick={{ fontSize: 12 }}
            domain={[0, 1]}
            tickFormatter={(value) => value.toFixed(2)}
          />
          <Tooltip 
            formatter={(value: number, name: string) => [
              name === 'Cumulative MAE' ? value.toFixed(4) : value.toFixed(3),
              name
            ]}
            labelFormatter={(label) => `Date: ${label}`}
          />
          <Legend />
          <Line 
            type="monotone" 
            dataKey="cumulative_mae" 
            name="Cumulative MAE" 
            stroke="#d62728" 
            dot={false} 
            strokeWidth={2}
          />
          <Line 
            type="monotone" 
            dataKey="cumulative_accuracy" 
            name="Cumulative Accuracy" 
            stroke="#9467bd" 
            dot={false} 
            strokeWidth={2}
          />
        </LineChart>
      </ResponsiveContainer>
    </div>
  )
}


