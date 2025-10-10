import { render, screen } from '@testing-library/react'
import { describe, it, expect } from 'vitest'
import KPI from '../KPI'

describe('KPI Component', () => {
  it('renders KPI card with valid data', () => {
    render(
      <KPI 
        title="Test KPI" 
        value="75.5%" 
        subtitle="Test subtitle" 
      />
    )
    
    expect(screen.getByText('Test KPI')).toBeInTheDocument()
    expect(screen.getByText('75.5%')).toBeInTheDocument()
    expect(screen.getByText('Test subtitle')).toBeInTheDocument()
  })

  it('renders N/A when value is null', () => {
    render(
      <KPI 
        title="Test KPI" 
        value={null} 
        subtitle="Test subtitle" 
      />
    )
    
    expect(screen.getByText('Test KPI')).toBeInTheDocument()
    expect(screen.getByText('N/A')).toBeInTheDocument()
    expect(screen.getByText('Test subtitle')).toBeInTheDocument()
  })

  it('renders N/A when value is undefined', () => {
    render(
      <KPI 
        title="Test KPI" 
        value={undefined} 
        subtitle="Test subtitle" 
      />
    )
    
    expect(screen.getByText('Test KPI')).toBeInTheDocument()
    expect(screen.getByText('N/A')).toBeInTheDocument()
    expect(screen.getByText('Test subtitle')).toBeInTheDocument()
  })
})
