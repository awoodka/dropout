import { render, screen } from '@testing-library/react'
import { describe, it, expect } from 'vitest'
import ScatterEval from '../ScatterEval'

describe('ScatterEval Component', () => {
  const mockEvalData = [
    { actual: 0.1, predicted: 0.12 },
    { actual: -0.05, predicted: -0.03 },
    { actual: 0.08, predicted: 0.09 },
  ]

  it('renders scatter plot with valid data', () => {
    render(<ScatterEval data={mockEvalData} />)
    
    expect(screen.getByText('Predicted vs Actual Returns')).toBeInTheDocument()
    // Check that the chart container is rendered
    expect(screen.getByRole('img', { hidden: true })).toBeInTheDocument()
  })

  it('renders N/A message when data is empty', () => {
    render(<ScatterEval data={[]} />)
    
    expect(screen.getByText('Predicted vs Actual Returns')).toBeInTheDocument()
    expect(screen.getByText('N/A')).toBeInTheDocument()
  })

  it('renders N/A message when data is null', () => {
    render(<ScatterEval data={null as any} />)
    
    expect(screen.getByText('Predicted vs Actual Returns')).toBeInTheDocument()
    expect(screen.getByText('N/A')).toBeInTheDocument()
  })
})
