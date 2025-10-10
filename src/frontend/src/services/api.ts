const BASE_URL = 'http://localhost:8000/api'

async function get(path: string) {
  const resp = await fetch(`${BASE_URL}${path}`, { cache: 'no-store' })
  if (!resp.ok) throw new Error(`API ${path} failed: ${resp.status}`)
  return resp.json()
}

export const api = {
  listExperiments: () => get('/experiments'),
  listRuns: (expId: string) => get(`/experiments/${expId}/runs`),
  getHistory: (expId: string, runId: string) => get(`/experiments/${expId}/runs/${runId}/history`),
  getEvalPredictions: (expId: string, runId: string) => get(`/experiments/${expId}/runs/${runId}/eval_predictions`),
  getDaily: (expId: string, runId: string) => get(`/experiments/${expId}/runs/${runId}/daily`),
  getSummary: (expId: string, runId: string) => get(`/experiments/${expId}/runs/${runId}/summary`),
}


