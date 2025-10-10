import { describe, it, expect, vi } from 'vitest'
import { 
  getExperiments, 
  getRuns, 
  getHistory, 
  getEvalPredictions, 
  getDailyMetrics, 
  getSummary 
} from '../api'

// Mock axios
vi.mock('axios', () => ({
  default: {
    get: vi.fn()
  }
}))

describe('API Service', () => {
  it('should have getExperiments function', () => {
    expect(typeof getExperiments).toBe('function')
  })

  it('should have getRuns function', () => {
    expect(typeof getRuns).toBe('function')
  })

  it('should have getHistory function', () => {
    expect(typeof getHistory).toBe('function')
  })

  it('should have getEvalPredictions function', () => {
    expect(typeof getEvalPredictions).toBe('function')
  })

  it('should have getDailyMetrics function', () => {
    expect(typeof getDailyMetrics).toBe('function')
  })

  it('should have getSummary function', () => {
    expect(typeof getSummary).toBe('function')
  })
})
