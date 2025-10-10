import React, { useEffect, useMemo, useState } from 'react'
import { api } from './services/api'
import { KPI } from './components/KPI'
import { LossChart } from './components/LossChart'
import { ScatterEval } from './components/ScatterEval'
import { DailyMetrics } from './components/DailyMetrics'
import { CumulativeVsBenchmark } from './components/CumulativeVsBenchmark'

type Experiment = { id: string; name: string }
type Run = { id: string; path: string; created_at?: string }

export default function App() {
  const [experiments, setExperiments] = useState<Experiment[]>([])
  const [runs, setRuns] = useState<Run[]>([])
  const [expId, setExpId] = useState<string>('v1')
  const [runId, setRunId] = useState<string>('')

  const [summary, setSummary] = useState<any>(null)
  const [history, setHistory] = useState<any[]>([])
  const [evalPoints, setEvalPoints] = useState<any[]>([])
  const [daily, setDaily] = useState<any[]>([])

  useEffect(() => {
    api.listExperiments().then(setExperiments)
  }, [])

  useEffect(() => {
    if (!expId) return
    api.listRuns(expId).then((rs) => {
      setRuns(rs)
      if (rs.length) setRunId(rs[0].id)
    })
  }, [expId])

  useEffect(() => {
    if (!expId || !runId) return
    ;(async () => {
      const [s, h, e, d] = await Promise.all([
        api.getSummary(expId, runId),
        api.getHistory(expId, runId),
        api.getEvalPredictions(expId, runId),
        api.getDaily(expId, runId),
      ])
      setSummary(s)
      setHistory(h)
      setEvalPoints(e)
      setDaily(d)
    })()
  }, [expId, runId])

  return (
    <div style={{ padding: 16, fontFamily: 'Inter, system-ui, sans-serif' }}>
      <header style={{ display: 'flex', gap: 16, alignItems: 'center', marginBottom: 16 }}>
        <h2 style={{ margin: 0 }}>Model Dashboard v1</h2>
        <div>
          <label>Experiment:&nbsp;</label>
          <select value={expId} onChange={(e) => setExpId(e.target.value)}>
            {experiments.map((e) => (
              <option key={e.id} value={e.id}>
                {e.name}
              </option>
            ))}
          </select>
        </div>
        <div>
          <label>Run:&nbsp;</label>
          <select value={runId} onChange={(e) => setRunId(e.target.value)}>
            {runs.map((r) => (
              <option key={r.id} value={r.id}>
                {r.id}
              </option>
            ))}
          </select>
        </div>
      </header>

      <section style={{ display: 'grid', gridTemplateColumns: 'repeat(3, 1fr)', gap: 12 }}>
        <KPI label="30d Directional Accuracy" value={summary?.directional_accuracy_30d} />
        <KPI label="90d Sharpe" value={summary?.sharpe_90d} />
        <KPI label="Cumulative Return" value={summary?.cumulative_return} percent />
      </section>

      <section style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 12, marginTop: 16 }}>
        <LossChart data={history} />
        <ScatterEval data={evalPoints} />
      </section>

      <section style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 12, marginTop: 16 }}>
        <DailyMetrics data={daily} />
        <CumulativeVsBenchmark data={daily} />
      </section>
    </div>
  )
}


