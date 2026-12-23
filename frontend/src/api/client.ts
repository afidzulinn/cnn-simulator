import type {
  ApiErrorPayload,
  Conv2DRequest,
  Conv2DResult,
  ConvCompareRequest,
  ConvCompareResult,
  CreateSessionRequest,
  HealthResponse,
  PipelineRequest,
  PipelineResult,
  PredictRequest,
  PredictResult,
  ReceptiveFieldRequest,
  ReceptiveFieldResult,
  ResidualRequest,
  ResidualResult,
  StepRequest,
  TrainingSnapshot,
} from '../types/cnn';

export class ApiError extends Error {
  code: string;
  status: number;

  constructor(code: string, message: string, status: number) {
    super(message);
    this.code = code;
    this.status = status;
  }
}

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(url, {
      headers: { 'Content-Type': 'application/json' },
      ...init,
    });
  } catch {
    throw new ApiError(
      'NETWORK_ERROR',
      'Tidak bisa terhubung ke server Rust backend (http://127.0.0.1:3001). Pastikan `cargo run` sudah dijalankan.',
      0
    );
  }

  const text = await res.text();
  let parsed: unknown = null;
  try {
    parsed = text ? JSON.parse(text) : null;
  } catch {
    parsed = null;
  }

  if (!res.ok) {
    const err = parsed as ApiErrorPayload | null;
    throw new ApiError(
      err?.code ?? 'HTTP_ERROR',
      err?.error ?? `Terjadi kesalahan pada server (HTTP ${res.status}).`,
      res.status
    );
  }

  return parsed as T;
}

export const api = {
  health: () => requestJson<HealthResponse>('/api/health'),
  conv2d: (payload: Conv2DRequest) =>
    requestJson<Conv2DResult>('/api/conv2d', { method: 'POST', body: JSON.stringify(payload) }),
  pipelineForward: (payload: PipelineRequest) =>
    requestJson<PipelineResult>('/api/pipeline/forward', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  createTrainSession: (payload: CreateSessionRequest) =>
    requestJson<TrainingSnapshot>('/api/train/session', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  trainStep: (payload: StepRequest) =>
    requestJson<TrainingSnapshot>('/api/train/step', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  trainPredict: (payload: PredictRequest) =>
    requestJson<PredictResult>('/api/train/predict', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  receptiveField: (payload: ReceptiveFieldRequest) =>
    requestJson<ReceptiveFieldResult>('/api/modern/receptive-field', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  convCompare: (payload: ConvCompareRequest) =>
    requestJson<ConvCompareResult>('/api/modern/conv-compare', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  residual: (payload: ResidualRequest) =>
    requestJson<ResidualResult>('/api/modern/residual', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
};
