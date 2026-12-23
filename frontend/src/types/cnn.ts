export interface ApiErrorPayload {
  code: string;
  error: string;
}

export interface HealthResponse {
  status: string;
  engine: string;
  version: string;
}

// Lab 1: Basic Conv2D
export interface Conv2DRequest {
  input: number[][];
  kernel: number[][];
  bias?: number;
  padding?: number;
  stride?: number;
  dilation?: number;
}

export interface ConvTerm {
  in_row: number | null;
  in_col: number | null;
  padded_row: number;
  padded_col: number;
  input_val: number;
  kernel_row: number;
  kernel_col: number;
  kernel_val: number;
  product: number;
  is_padding: boolean;
}

export interface ConvStep {
  step_index: number;
  out_row: number;
  out_col: number;
  terms: ConvTerm[];
  bias: number;
  total: number;
  insight: string;
}

export interface Conv2DResult {
  padded_input: number[][];
  output: number[][];
  output_shape: [number, number];
  effective_kernel: number;
  formula_display: string;
  steps: ConvStep[];
}

// Lab 2: Forward Pipeline
export type ActivationKind = 'relu' | 'leaky_relu';
export type PoolKind = 'max' | 'avg';

export interface FilterSpec {
  name: string;
  weights: number[][][];
  bias: number;
}

export interface PipelineRequest {
  channels: number[][][];
  filters: FilterSpec[];
  padding: number;
  stride: number;
  activation: ActivationKind;
  leaky_alpha?: number;
  pool_type: PoolKind;
  pool_size?: number;
  pool_stride?: number;
}

export interface PoolCellTrace {
  out_row: number;
  out_col: number;
  source_window: [number, number][];
  argmax_coord: [number, number] | null;
  value: number;
}

export interface FlattenOrigin {
  index: number;
  filter_idx: number;
  row: number;
  col: number;
  value: number;
}

export interface LayerStat {
  stage: string;
  shape: string;
  params: number;
  explanation: string;
}

export interface PipelineResult {
  input: number[][][];
  padded_input: number[][][];
  filter_names: string[];
  conv_maps: number[][][];
  conv_channel_contributions: number[][][][];
  activated_maps: number[][][];
  pooled_maps: number[][][];
  pooled_traces: PoolCellTrace[][][];
  flattened: number[];
  flatten_origins: FlattenOrigin[];
  fc_weights: number[][];
  fc_biases: number[];
  logits: number[];
  probabilities: number[];
  class_labels: string[];
  predicted_index: number;
  layer_stats: LayerStat[];
  summary: string;
}

// Lab 3: Training & Backprop
export type TrainMode = 'kernel_match' | 'classifier';

export interface CreateSessionRequest {
  mode: TrainMode;
  preset?: string;
  learning_rate?: number;
  seed?: number;
}

export interface StepRequest {
  session_id: string;
  steps: number;
  learning_rate?: number;
  sample_index?: number;
}

export interface PredictRequest {
  session_id: string;
  input: number[][];
}

export interface HistoryPoint {
  epoch: number;
  loss: number;
  accuracy: number | null;
}

export interface KernelMatchView {
  preset: string;
  preset_label: string;
  input: number[][];
  target_kernel: number[][];
  target_output: number[][];
  kernel: number[][];
  kernel_before: number[][];
  bias: number;
  bias_before: number;
  prediction: number[][];
  error_map: number[][];
  d_out: number[][];
  d_kernel: number[][];
  d_kernel_last_step: number[][];
  d_bias: number;
  d_input: number[][];
}

export interface SamplePreview {
  index: number;
  label: string;
  class_idx: number;
  input: number[][];
}

export interface SampleTrace {
  sample_index: number;
  true_class: number;
  true_label: string;
  predicted_class: number;
  predicted_label: string;
  input: number[][];
  conv_maps: number[][][];
  relu_maps: number[][][];
  pool_maps: number[][][];
  probabilities: number[];
  d_input: number[][];
}

export interface ClassifierView {
  class_labels: string[];
  kernels: number[][][];
  kernels_before: number[][][];
  conv_biases: number[];
  d_kernels: number[][][];
  d_kernels_last_step: number[][][];
  fc_weights: number[][];
  fc_biases: number[];
  d_fc_weights: number[][];
  dataset: SamplePreview[];
  sample_trace: SampleTrace;
}

export interface TrainingSnapshot {
  session_id: string;
  mode: TrainMode;
  epoch: number;
  learning_rate: number;
  loss: number;
  accuracy: number | null;
  history: HistoryPoint[];
  insight: string;
  kernel_match: KernelMatchView | null;
  classifier: ClassifierView | null;
}

export interface PredictResult {
  input: number[][];
  conv_maps: number[][][];
  relu_maps: number[][][];
  pool_maps: number[][][];
  logits: number[];
  probabilities: number[];
  class_labels: string[];
  predicted_class: number;
  predicted_label: string;
  insight: string;
}

// Lab 4: Modern CNN
export type RfLayerKind = 'conv' | 'maxpool';

export interface RfLayerSpec {
  kind: RfLayerKind;
  kernel_size: number;
  stride: number;
  padding: number;
  dilation: number;
}

export interface ReceptiveFieldRequest {
  input_size: number;
  layers: RfLayerSpec[];
  selected_cell?: [number, number] | null;
}

export interface Bounds {
  min_row: number;
  max_row: number;
  min_col: number;
  max_col: number;
}

export interface RfLayerSummary {
  layer_index: number;
  label: string;
  output_size: number;
  effective_kernel: number;
  rf_size: number;
  jump: number;
  formula: string;
}

export interface ReceptiveFieldResult {
  input_size: number;
  final_output_size: number;
  selected_cell: [number, number];
  layer_summaries: RfLayerSummary[];
  theoretical_bounds: Bounds;
  effective_heatmap: number[][];
  insight: string;
}

export interface ConvCompareRequest {
  height: number;
  width: number;
  in_channels: number;
  out_channels: number;
  kernel_size: number;
}

export interface ConvVariantCost {
  name: string;
  subtitle: string;
  params: number;
  macs: number;
  formula_params: string;
  formula_macs: string;
  param_reduction_pct: number;
  mac_reduction_pct: number;
  speedup_ratio: number;
}

export interface ConvSampleDemo {
  input_channels: number[][][];
  standard_out: number[][];
  pointwise_1x1_out: number[][];
  depthwise_maps: number[][][];
  separable_out: number[][];
}

export interface ConvCompareResult {
  standard: ConvVariantCost;
  pointwise_1x1: ConvVariantCost;
  depthwise_separable: ConvVariantCost;
  sample_demo: ConvSampleDemo;
  insight: string;
}

export interface ResidualRequest {
  input: number[][];
  depth: number;
  weight_scale: number;
}

export interface GradientDepthPoint {
  layer: number;
  plain_grad: number;
  residual_grad: number;
}

export interface ResidualResult {
  input: number[][];
  conv1_out: number[][];
  relu1_out: number[][];
  f_x: number[][];
  skip_sum: number[][];
  residual_out: number[][];
  plain_out: number[][];
  gradient_flow: GradientDepthPoint[];
  insight: string;
}
