import { render, screen } from '@testing-library/react'
import { describe, it, expect } from 'vitest'
import LossChart from '../LossChart'

describe('LossChart Component', () => {
  const mockHistoryData = [
    { epoch: 1, train_loss: 0.5, val_loss: 0.6 },
    { epoch: 2, train_loss: 0.4, val_loss: 0.5 },
    { epoch: 3, train_loss: 0.3, val_loss: 0.4 },
  ]

  it('renders loss chart with valid data', () => {
    render(<LossChart data={mockHistoryData} />)
    
    expect(screen.getByText('Training vs Validation Loss')).toBeInTheDocument()
    // Check that the chart container is rendered
    expect(screen.getByRole('img', { hidden: true })).toBeInTheDocument()
  })

  it('renders N/A message when data is empty', () => {
    render(<LossChart data={[]} />)
    
    expect(screen.getByText('Training vs Validation Loss')).toBeInTheDocument()
    expect(screen.getByText('N/A')).toBeInTheDocument()
  })

  it('renders N/A message when data is null', () => {
    render(<LossChart data={null as any} />)
    
    expect(screen.getByText('Training vs Validation Loss')).toBeInTheDocument()
    expect(screen.getByText('N/A')).toBeInTheDocument()
  })
})
