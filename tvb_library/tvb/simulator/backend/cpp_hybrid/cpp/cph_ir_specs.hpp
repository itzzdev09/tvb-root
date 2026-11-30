#pragma once
// Pure C++17 declarative IR specification structs for TVB cpp_hybrid v2.
// Zero Python / nanobind dependencies.

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "../cph_rng.hpp"
#include "cph_enums.hpp"
#include "cph_equations.hpp"

namespace cph::ir {

struct NoiseSpec {
  NoiseKind kind = NoiseKind::None;
  RngKind rng_kind = RngKind::NumPyMT19937;
  uint64_t seed = 42u;
  bool has_mt_state = false;
  cph::NumPyMT19937State mt_state{};
  double ntau = 0.0;                 // coloured OU correlation time (ms); 0 = white
  std::vector<float> nsig;           // scalar (1), per-svar (n_svar), or full (n_svar*n_nodes*n_modes)
  EquationSpec mul_equation{};       // Multiplicative b(x); default Linear(1, 0)
  std::vector<double> init_eta;      // optional pre-configured coloured _eta (from Noise.configure_coloured)
};

struct VoiTerm {
  VoiOp op = VoiOp::Select;
  int a = 0;
  int b = 0;
};

struct ChannelSpec {
  std::vector<int> src_cvars;
  int tgt_cvar = 0;
  float target_scale = 1.0f;
  int tgt_state_cvar = -1;
};

struct StimSpec {
  StimTarget target = StimTarget::CouplingSlot;
  std::vector<int> target_indices;
  std::vector<float> spatial_weights;
  std::vector<float> discrete_temporal;
  uint64_t discrete_step_offset = 0u;
  bool continuous_time = false;
  bool use_analytic_temporal = false;
  EquationSpec temporal_eq{};
  double stim_dt = 0.0;
  double stim_t0 = 0.0;
};

struct LocalSourceTerm {
  LocalSourceKind kind = LocalSourceKind::StateVar;
  int svar_a = 0;
  int svar_b = -1;
};

struct LocalCouplingSpec {
  std::vector<float> weights;
  std::vector<int32_t> indices;
  std::vector<int32_t> indptr;
  std::vector<LocalSourceTerm> sources;
};

struct SurfaceRegionMapSpec {
  int n_rois = 0;
  int n_vertices = 0;
  std::vector<int32_t> region_mapping;
};

struct SubnetSpec {
  std::string name;
  std::string model_name;
  int model_id = -1;
  int n_nodes = 0;
  int n_modes = 1;
  double dt = 0.1;
  IntegratorKind integrator = IntegratorKind::Heun;
  std::vector<float> params;       // size n_parm (uniform) or n_nodes * n_parm
  std::vector<float> derived_data; // optional packed runtime derived matrices
  std::vector<float> sv_lo;        // optional: size 0 or n_svar (NaN = unbounded)
  std::vector<float> sv_hi;        // optional: size 0 or n_svar (NaN = unbounded)
  std::vector<int> clamp_idx;      // optional clamped state-variable indices
  std::vector<float> clamp_val;    // size clamp_idx.size() * n_nodes * n_modes
  std::vector<VoiTerm> voi_specs;  // empty => Select(0..n_svar-1)
  std::vector<StimSpec> stimuli;
  std::vector<int32_t> node_indices;  // optional global node mapping
  LocalCouplingSpec local_coupling;
  SurfaceRegionMapSpec surface_map;
  NoiseSpec noise;
  std::vector<uint8_t> state_variable_mask;  // optional length n_svar; 1 = integrated, 0 = non-integrated
  int min_horizon = 0;                       // optional minimum history horizon (0 = auto from max_idelay)
};

struct ProjectionSpec {
  std::string name;
  int src_subnet = 0;
  int tgt_subnet = 0;
  std::vector<float> weights;
  std::vector<int32_t> indices;
  std::vector<int32_t> indptr;
  std::vector<int32_t> idelays;
  std::vector<ChannelSpec> channels;
  CouplingKind coupling_kind = CouplingKind::Linear;
  std::vector<float> coupling_params;
  float scale = 1.0f;
  std::vector<float> mode_map;  // optional: size src_modes * tgt_modes
  SpaceKind src_history_space = SpaceKind::Node;
  SpaceKind tgt_state_space = SpaceKind::Node;
  SpaceKind csr_row_space = SpaceKind::Node;
  SpaceKind csr_col_space = SpaceKind::Node;
  SpaceKind broadcast_space = SpaceKind::Node;
};

struct NetworkSpec {
  std::vector<SubnetSpec> subnets;
  std::vector<ProjectionSpec> projections;
  CouplingStageMode coupling_schedule = CouplingStageMode::OncePerStep;
  ScientificProfile profile = ScientificProfile::HybridLegacy;
};

struct MonitorSpec {
  MonitorKind kind = MonitorKind::TemporalAverage;
  MonitorScope scope = MonitorScope::Global;
  int subnet_idx = 0;
  double period = 1.0;
  std::vector<int> voi_indices;  // empty => all observed VOIs
  SampleMode sample_mode = SampleMode::WindowAverage;
  ModeReduction mode_reduction = ModeReduction::Sum;
  double t0_offset = 0.0;
  int spatial_rows = 0;
  int spatial_cols = 0;
  std::vector<float> spatial_mean;  // (spatial_rows, spatial_cols) row-major
  bool post_step = true;            // AfferentCoupling*: true = post-step (classic), false = pre-step total_c (hybrid)
  bool classic_truncate_period = false;  // int(period / dt) truncation for classic Projection/EEG/MEG/iEEG
  bool hybrid_legacy_timestamps = false; // float64(float32(dt)) legacy timestamp quantization
  std::vector<float> gain;          // row-major (n_sensors, n_src_nodes) for Projection/EEG/MEG/iEEG
  int n_sensors = 0;
  std::vector<float> ref_vec;       // EEG reference subtraction vector, length n_sensors
  std::vector<uint8_t> usable_sensors;  // optional length n_sensors; 0 = unusable row zeroed
  NoiseSpec obsnoise;               // optional observation noise for Projection/EEG/MEG/iEEG
  std::vector<double> hrf_kernel;   // pre-sampled HRF kernel weights matching TVB Bold._stock
  int interim_istep = 0;            // 4 ms interim steps for Bold/BoldRegionROI; 0 = auto max(1, iround(4.0/dt))
  bool hrf_first_order = false;     // true for FirstOrderVolterra: (dot - 1.0) * hrf_k1_v0
  double hrf_k1_v0 = 1.0;
  std::vector<int32_t> roi_mapping; // length n_src_nodes, values in [0, n_rois) for BoldRegionROI
  int n_rois = 0;
  std::vector<double> bw_params;    // optional 10 Balloon-Windkessel params; empty = nominal defaults
  double bw_drive_baseline = 0.0;   // BalloonWindkessel drive baseline (observation units)
  double bw_drive_scale = 1.0;      // BalloonWindkessel drive scale (s^-2 per observation unit)
};

}  // namespace cph::ir
