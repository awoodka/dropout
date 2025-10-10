import { render, screen } from '@testing-library/react'
import { describe, it, expect } from 'vitest'
import DailyMetrics from '../DailyMetrics'

describe('DailyMetrics Component', () => {
  const mockDailyData = [
    { date: '2024-01-01', mae: 0.02, directional_accuracy: 0.65 },
    { date: '2024-01-02', mae: 0.018, directional_accuracy: 0.7 },
    { date: '2024-01-03', mae: 0.021, directional_accuracy: 0.68 },
  ]

  it('renders daily metrics chart with valid data', () => {
    render(<DailyMetrics data={mockDailyData} />)
    
    expect(screen.getByText('Daily MAE & Directional Accuracy')).toBeInTheDocument()
    // Check that the chart container is rendered
    expect(screen.getByRole('img', { hidden: true })).toBeInTheDocument()
  })

  it('renders N/A message when data is empty', () => {
    render(<DailyMetrics data={[]} />)
    
    expect(screen.getByText('Daily MAE & Directional Accuracy')).toBeInTheDocument()
    expect(screen.getByText('N/A')).toBeInTheDocument()
  })

  it('renders N/A message when data is null', () => {
    render(<DailyMetrics data={null as any} />)
    
    expect(screen.getByText('Daily MAE & Directional Accuracy')).toBeInTheDocument()
    expect(screen.getByText('N/A')).toBeInTheDocument()
  })
})
