import { render, screen } from '@testing-library/react'
import { describe, it, expect } from 'vitest'
import CumulativeVsBenchmark from '../CumulativeVsBenchmark'

describe('CumulativeVsBenchmark Component', () => {
  const mockDailyData = [
    { date: '2024-01-01', cumulative_return: 0.02, benchmark_return: 0.015 },
    { date: '2024-01-02', cumulative_return: 0.035, benchmark_return: 0.025 },
    { date: '2024-01-03', cumulative_return: 0.05, benchmark_return: 0.032 },
  ]

  it('renders cumulative vs benchmark chart with valid data', () => {
    render(<CumulativeVsBenchmark data={mockDailyData} />)
    
    expect(screen.getByText('Cumulative Return vs Benchmark')).toBeInTheDocument()
    // Check that the chart container is rendered
    expect(screen.getByRole('img', { hidden: true })).toBeInTheDocument()
  })

  it('renders N/A message when data is empty', () => {
    render(<CumulativeVsBenchmark data={[]} />)
    
    expect(screen.getByText('Cumulative Return vs Benchmark')).toBeInTheDocument()
    expect(screen.getByText('N/A')).toBeInTheDocument()
  })

  it('renders N/A message when data is null', () => {
    render(<CumulativeVsBenchmark data={null as any} />)
    
    expect(screen.getByText('Cumulative Return vs Benchmark')).toBeInTheDocument()
    expect(screen.getByText('N/A')).toBeInTheDocument()
  })
})
