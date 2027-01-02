package gate

import (
	"encoding/json"
	"fmt"
	"sort"
	"strings"

	"github.com/DavidSche/raven-onnxruntime/vision/vlm"
)

type m31ProfileReport struct {
	Model struct {
		ArtifactID           string `json:"artifact_id"`
		GraphContractVersion string `json:"graph_contract_version"`
	} `json:"model"`
	RuntimeFingerprint struct {
		Policy             string `json:"policy"`
		Variant            string `json:"variant"`
		ActivationDType    string `json:"activation_dtype"`
		Provider           string `json:"provider"`
		VisionProvider     string `json:"vision_provider"`
		EmbedProvider      string `json:"embed_provider"`
		DecoderProvider    string `json:"decoder_provider"`
		MaskProvider       string `json:"mask_provider"`
		StrictEP           bool   `json:"strict_ep"`
		CUDAInitialized    bool   `json:"cuda_initialized"`
		ORTReportedVersion string `json:"ort_reported_version"`
	} `json:"runtime_fingerprint"`
	EPAssignment struct {
		Sessions map[string]vlm.SessionEPStats `json:"sessions"`
	} `json:"ep_assignment"`
}

type executionJSON struct {
	Policy               string `json:"policy"`
	Provider             string `json:"provider"`
	ORTReportedVersion   string `json:"ort_reported_version"`
	CUDAInitialized      bool   `json:"cuda_initialized"`
	StrictEP             bool   `json:"strict_ep"`
	VisionProvider       string `json:"vision_provider"`
	EmbedProvider        string `json:"embed_provider"`
	DecoderProvider      string `json:"decoder_provider"`
	MaskProvider         string `json:"mask_provider"`
	MaskDecodeChunkSize  int    `json:"mask_decode_chunk_size"`
	FallbackReason       string `json:"fallback_reason"`
	ModelArtifactID      string `json:"model_artifact_id"`
	GraphContractVersion string `json:"graph_contract_version"`
	Variant              string `json:"variant"`
	ActivationDType      string `json:"activation_dtype"`
}

func (e executionJSON) info() vlm.ExecutionInfo {
	return vlm.ExecutionInfo{
		Policy:               vlm.ExecutionPolicy(e.Policy),
		Provider:             e.Provider,
		ORTReportedVersion:   e.ORTReportedVersion,
		CUDAInitialized:      e.CUDAInitialized,
		StrictEP:             e.StrictEP,
		VisionProvider:       e.VisionProvider,
		EmbedProvider:        e.EmbedProvider,
		DecoderProvider:      e.DecoderProvider,
		MaskProvider:         e.MaskProvider,
		MaskDecodeChunkSize:  e.MaskDecodeChunkSize,
		FallbackReason:       e.FallbackReason,
		ModelArtifactID:      e.ModelArtifactID,
		GraphContractVersion: e.GraphContractVersion,
		Variant:              e.Variant,
		ActivationDType:      e.ActivationDType,
	}
}

func baseExecutionInfo() vlm.ExecutionInfo {
	return vlm.ExecutionInfo{
		Policy:               vlm.ExecutionRequireGPU,
		Provider:             "cuda",
		ORTReportedVersion:   "1.32.0",
		CUDAInitialized:      true,
		StrictEP:             true,
		VisionProvider:       "cuda",
		EmbedProvider:        "cpu",
		DecoderProvider:      "cuda",
		MaskProvider:         vlm.MaskDecodeProviderCPU,
		MaskDecodeChunkSize:  256,
		FallbackReason:       "",
		ModelArtifactID:      "fixture-artifact",
		GraphContractVersion: "3",
		Variant:              "fp16",
		ActivationDType:      "float16",
	}
}

type executionCaseSpec struct {
	name              string
	wantValid         bool
	wantErrorContains string
	mutate            func(*vlm.ExecutionInfo)
}

func syntheticExecutionSpecs() []executionCaseSpec {
	return []executionCaseSpec{
		{name: "synthetic_require_gpu_valid", wantValid: true},
		{
			name:      "synthetic_require_gpu_mask_cuda_valid",
			wantValid: true,
			mutate: func(info *vlm.ExecutionInfo) {
				info.MaskProvider = vlm.MaskDecodeProviderCUDA
				info.MaskDecodeChunkSize = 1
			},
		},
		{
			name:      "synthetic_auto_cuda_valid",
			wantValid: true,
			mutate: func(info *vlm.ExecutionInfo) {
				info.Policy = vlm.ExecutionAuto
			},
		},
		{
			name:      "synthetic_cpu_only_valid",
			wantValid: true,
			mutate: func(info *vlm.ExecutionInfo) {
				info.Policy = vlm.ExecutionCPUOnly
				info.Provider = "cpu"
				info.CUDAInitialized = false
				info.StrictEP = false
				info.VisionProvider = "cpu"
				info.EmbedProvider = "cpu"
				info.DecoderProvider = "cpu"
				info.MaskProvider = vlm.MaskDecodeProviderCPU
			},
		},
		{
			name:      "synthetic_auto_cpu_fallback_valid",
			wantValid: true,
			mutate: func(info *vlm.ExecutionInfo) {
				info.Policy = vlm.ExecutionAuto
				info.Provider = "cpu"
				info.CUDAInitialized = false
				info.StrictEP = false
				info.VisionProvider = "cpu"
				info.EmbedProvider = "cpu"
				info.DecoderProvider = "cpu"
				info.MaskProvider = vlm.MaskDecodeProviderCPU
				info.FallbackReason = "CUDA execution provider unavailable"
			},
		},
		{
			name:              "synthetic_require_gpu_cpu_provider_rejected",
			wantValid:         false,
			wantErrorContains: "require_gpu requires provider cuda",
			mutate: func(info *vlm.ExecutionInfo) {
				info.Provider = "cpu"
				info.CUDAInitialized = false
				info.StrictEP = false
				info.VisionProvider = "cpu"
				info.EmbedProvider = "cpu"
				info.DecoderProvider = "cpu"
				info.MaskProvider = ""
			},
		},
		{
			name:              "synthetic_require_gpu_strict_false_rejected",
			wantValid:         false,
			wantErrorContains: "strict_ep=true",
			mutate: func(info *vlm.ExecutionInfo) {
				info.StrictEP = false
			},
		},
		{
			name:              "synthetic_require_gpu_fallback_reason_rejected",
			wantValid:         false,
			wantErrorContains: "without fallback",
			mutate: func(info *vlm.ExecutionInfo) {
				info.FallbackReason = "unexpected fallback"
			},
		},
		{
			name:              "synthetic_require_gpu_vision_cpu_rejected",
			wantValid:         false,
			wantErrorContains: "vision_provider",
			mutate: func(info *vlm.ExecutionInfo) {
				info.VisionProvider = "cpu"
			},
		},
		{
			name:              "synthetic_auto_cpu_fallback_missing_reason_rejected",
			wantValid:         false,
			wantErrorContains: "fallback_reason",
			mutate: func(info *vlm.ExecutionInfo) {
				info.Policy = vlm.ExecutionAuto
				info.Provider = "cpu"
				info.CUDAInitialized = false
				info.StrictEP = false
				info.VisionProvider = "cpu"
				info.EmbedProvider = "cpu"
				info.DecoderProvider = "cpu"
				info.MaskProvider = vlm.MaskDecodeProviderCPU
			},
		},
		{
			name:              "synthetic_auto_cpu_fallback_mask_cuda_rejected",
			wantValid:         false,
			wantErrorContains: "mask_provider cuda",
			mutate: func(info *vlm.ExecutionInfo) {
				info.Policy = vlm.ExecutionAuto
				info.Provider = "cpu"
				info.CUDAInitialized = false
				info.StrictEP = false
				info.VisionProvider = "cpu"
				info.EmbedProvider = "cpu"
				info.DecoderProvider = "cpu"
				info.FallbackReason = "CUDA execution provider unavailable"
				info.MaskProvider = vlm.MaskDecodeProviderCUDA
			},
		},
		{
			name:              "synthetic_auto_cuda_fallback_reason_rejected",
			wantValid:         false,
			wantErrorContains: "without fallback",
			mutate: func(info *vlm.ExecutionInfo) {
				info.Policy = vlm.ExecutionAuto
				info.FallbackReason = "unexpected fallback"
			},
		},
		{
			name:              "synthetic_cpu_only_cuda_initialized_rejected",
			wantValid:         false,
			wantErrorContains: "cuda_initialized",
			mutate: func(info *vlm.ExecutionInfo) {
				info.Policy = vlm.ExecutionCPUOnly
				info.Provider = "cpu"
				info.CUDAInitialized = true
				info.StrictEP = false
				info.VisionProvider = "cpu"
				info.EmbedProvider = "cpu"
				info.DecoderProvider = "cpu"
				info.MaskProvider = ""
			},
		},
		{
			name:              "synthetic_cpu_only_cuda_provider_rejected",
			wantValid:         false,
			wantErrorContains: "cpu_only requires provider cpu",
			mutate: func(info *vlm.ExecutionInfo) {
				info.Policy = vlm.ExecutionCPUOnly
			},
		},
		{
			name:              "synthetic_cpu_only_mask_cuda_rejected",
			wantValid:         false,
			wantErrorContains: "mask_provider cuda",
			mutate: func(info *vlm.ExecutionInfo) {
				info.Policy = vlm.ExecutionCPUOnly
				info.Provider = "cpu"
				info.CUDAInitialized = false
				info.StrictEP = false
				info.VisionProvider = "cpu"
				info.EmbedProvider = "cpu"
				info.DecoderProvider = "cpu"
				info.MaskProvider = vlm.MaskDecodeProviderCUDA
			},
		},
		{
			name:              "synthetic_unknown_policy_rejected",
			wantValid:         false,
			wantErrorContains: "execution policy",
			mutate: func(info *vlm.ExecutionInfo) {
				info.Policy = "turbo"
			},
		},
		{
			name:              "synthetic_unknown_provider_rejected",
			wantValid:         false,
			wantErrorContains: "execution provider",
			mutate: func(info *vlm.ExecutionInfo) {
				info.Provider = "rocm"
			},
		},
		{
			name:              "synthetic_unknown_mask_provider_rejected",
			wantValid:         false,
			wantErrorContains: "mask_provider",
			mutate: func(info *vlm.ExecutionInfo) {
				info.MaskProvider = "metal"
			},
		},
		{
			name:              "synthetic_invalid_ort_version_rejected",
			wantValid:         false,
			wantErrorContains: "ort_reported_version",
			mutate: func(info *vlm.ExecutionInfo) {
				info.ORTReportedVersion = "1.x"
			},
		},
		{
			name:              "synthetic_unsupported_graph_contract_rejected",
			wantValid:         false,
			wantErrorContains: "graph_contract_version",
			mutate: func(info *vlm.ExecutionInfo) {
				info.GraphContractVersion = "5"
			},
		},
		{
			name:              "synthetic_missing_artifact_id_rejected",
			wantValid:         false,
			wantErrorContains: "model_artifact_id",
			mutate: func(info *vlm.ExecutionInfo) {
				info.ModelArtifactID = ""
			},
		},
	}
}

func buildExecutionSection(m31Raw, m35Raw, m37Raw []byte) (ExecutionSection, error) {
	var sec ExecutionSection
	var m31 m31ProfileReport
	if err := json.Unmarshal(m31Raw, &m31); err != nil {
		return sec, fmt.Errorf("parse m31 cross-task profile: %w", err)
	}
	var m35 struct {
		CUDA struct {
			Execution executionJSON `json:"execution"`
		} `json:"cuda"`
		CPUBaseline struct {
			Execution executionJSON `json:"execution"`
		} `json:"cpu_baseline"`
	}
	if err := json.Unmarshal(m35Raw, &m35); err != nil {
		return sec, fmt.Errorf("parse m35 cuda L5 report: %w", err)
	}
	var m37 struct {
		CUDA struct {
			Execution executionJSON `json:"execution"`
		} `json:"cuda"`
	}
	if err := json.Unmarshal(m37Raw, &m37); err != nil {
		return sec, fmt.Errorf("parse m37 benchmark report: %w", err)
	}
	m31Info := vlm.ExecutionInfo{
		Policy:               vlm.ExecutionPolicy(m31.RuntimeFingerprint.Policy),
		Provider:             m31.RuntimeFingerprint.Provider,
		ORTReportedVersion:   m31.RuntimeFingerprint.ORTReportedVersion,
		CUDAInitialized:      m31.RuntimeFingerprint.CUDAInitialized,
		StrictEP:             m31.RuntimeFingerprint.StrictEP,
		VisionProvider:       m31.RuntimeFingerprint.VisionProvider,
		EmbedProvider:        m31.RuntimeFingerprint.EmbedProvider,
		DecoderProvider:      m31.RuntimeFingerprint.DecoderProvider,
		MaskProvider:         m31.RuntimeFingerprint.MaskProvider,
		FallbackReason:       "",
		ModelArtifactID:      m31.Model.ArtifactID,
		GraphContractVersion: m31.Model.GraphContractVersion,
		Variant:              m31.RuntimeFingerprint.Variant,
		ActivationDType:      m31.RuntimeFingerprint.ActivationDType,
	}
	type frozenInfoCase struct {
		name string
		info vlm.ExecutionInfo
	}
	frozen := []frozenInfoCase{
		{name: "frozen_m31_wevisone_2b_require_gpu", info: m31Info},
		{name: "frozen_m35_qwen3vl_4b_cuda_require_gpu", info: m35.CUDA.Execution.info()},
		{name: "frozen_m35_qwen3vl_4b_cpu_only", info: m35.CPUBaseline.Execution.info()},
		{name: "frozen_m37_qwen3vl_4b_require_gpu", info: m37.CUDA.Execution.info()},
	}
	for _, fc := range frozen {
		err := ValidateExecution(fc.info)
		sec.Cases = append(sec.Cases, ExecutionCase{
			Name:         fc.name,
			Policy:       string(fc.info.Policy),
			Provider:     fc.info.Provider,
			MaskProvider: fc.info.MaskProvider,
			WantValid:    true,
			GotValid:     err == nil,
			Passed:       err == nil,
		})
		sec.Total++
		if err == nil {
			sec.Passed++
		}
	}
	for _, tc := range syntheticExecutionSpecs() {
		info := baseExecutionInfo()
		if tc.mutate != nil {
			tc.mutate(&info)
		}
		err := ValidateExecution(info)
		gotValid := err == nil
		passed := gotValid == tc.wantValid
		if !tc.wantValid && tc.wantErrorContains != "" {
			if err == nil || !strings.Contains(err.Error(), tc.wantErrorContains) {
				passed = false
			}
		}
		sec.Cases = append(sec.Cases, ExecutionCase{
			Name:              tc.name,
			Policy:            string(info.Policy),
			Provider:          info.Provider,
			MaskProvider:      info.MaskProvider,
			WantValid:         tc.wantValid,
			GotValid:          gotValid,
			WantErrorContains: tc.wantErrorContains,
			Passed:            passed,
		})
		sec.Total++
		if passed {
			sec.Passed++
		}
	}
	return sec, nil
}

func cloneEPStats(in vlm.SessionEPStats) vlm.SessionEPStats {
	out := vlm.SessionEPStats{
		Session:    in.Session,
		Recorded:   in.Recorded,
		TotalNodes: in.TotalNodes,
		Error:      in.Error,
	}
	if in.Providers != nil {
		out.Providers = make([]vlm.ProviderNodeStats, len(in.Providers))
		for i, p := range in.Providers {
			out.Providers[i] = vlm.ProviderNodeStats{
				EPName:        p.EPName,
				SubgraphCount: p.SubgraphCount,
				NodeCount:     p.NodeCount,
				OpCounts:      make(map[string]int, len(p.OpCounts)),
			}
			for op, count := range p.OpCounts {
				out.Providers[i].OpCounts[op] = count
			}
		}
	}
	return out
}

func baseEPStats() vlm.SessionEPStats {
	return vlm.SessionEPStats{
		Session:  "decoder",
		Recorded: true,
		Providers: []vlm.ProviderNodeStats{
			{
				EPName:        "CPUExecutionProvider",
				SubgraphCount: 2,
				NodeCount:     2,
				OpCounts:      map[string]int{"Gather": 2},
			},
			{
				EPName:        "CUDAExecutionProvider",
				SubgraphCount: 3,
				NodeCount:     3,
				OpCounts:      map[string]int{"Add": 1, "MatMul": 2},
			},
		},
		TotalNodes: 5,
	}
}

type epCaseSpec struct {
	name              string
	entryName         string
	wantValid         bool
	wantErrorContains string
	mutate            func(*vlm.SessionEPStats)
}

func syntheticEPSpecs() []epCaseSpec {
	return []epCaseSpec{
		{name: "synthetic_ep_recorded_valid", wantValid: true},
		{
			name:      "synthetic_ep_unrecorded_valid",
			wantValid: true,
			mutate: func(st *vlm.SessionEPStats) {
				st.Session = "mask_decoder"
				st.Recorded = false
				st.Providers = nil
				st.TotalNodes = 0
				st.Error = "session did not record EP graph assignment"
			},
		},
		{
			name:              "synthetic_ep_unrecorded_with_providers_rejected",
			wantValid:         false,
			wantErrorContains: "unrecorded session",
			mutate: func(st *vlm.SessionEPStats) {
				st.Session = "mask_decoder"
				st.Recorded = false
				st.TotalNodes = 0
				st.Error = "not recorded"
			},
		},
		{
			name:              "synthetic_ep_unrecorded_without_error_rejected",
			wantValid:         false,
			wantErrorContains: "error detail",
			mutate: func(st *vlm.SessionEPStats) {
				st.Session = "mask_decoder"
				st.Recorded = false
				st.Providers = nil
				st.TotalNodes = 0
				st.Error = ""
			},
		},
		{
			name:              "synthetic_ep_recorded_with_error_rejected",
			wantValid:         false,
			wantErrorContains: "must not carry error",
			mutate: func(st *vlm.SessionEPStats) {
				st.Error = "stale error"
			},
		},
		{
			name:              "synthetic_ep_recorded_no_providers_rejected",
			wantValid:         false,
			wantErrorContains: "has no providers",
			mutate: func(st *vlm.SessionEPStats) {
				st.Providers = nil
			},
		},
		{
			name:              "synthetic_ep_unsorted_providers_rejected",
			wantValid:         false,
			wantErrorContains: "not sorted",
			mutate: func(st *vlm.SessionEPStats) {
				st.Providers[0], st.Providers[1] = st.Providers[1], st.Providers[0]
			},
		},
		{
			name:              "synthetic_ep_duplicate_provider_rejected",
			wantValid:         false,
			wantErrorContains: "duplicate provider",
			mutate: func(st *vlm.SessionEPStats) {
				st.Providers[1] = vlm.ProviderNodeStats{
					EPName:        "CPUExecutionProvider",
					SubgraphCount: 3,
					NodeCount:     3,
					OpCounts:      map[string]int{"Add": 1, "MatMul": 2},
				}
			},
		},
		{
			name:              "synthetic_ep_invalid_provider_name_rejected",
			wantValid:         false,
			wantErrorContains: "ExecutionProvider",
			mutate: func(st *vlm.SessionEPStats) {
				st.Providers[0].EPName = "CUDA"
			},
		},
		{
			name:              "synthetic_ep_total_nodes_mismatch_rejected",
			wantValid:         false,
			wantErrorContains: "total_nodes",
			mutate: func(st *vlm.SessionEPStats) {
				st.TotalNodes = 4
			},
		},
		{
			name:              "synthetic_ep_op_counts_mismatch_rejected",
			wantValid:         false,
			wantErrorContains: "op_counts",
			mutate: func(st *vlm.SessionEPStats) {
				st.Providers[1].NodeCount = 3
				st.Providers[1].OpCounts = map[string]int{"Add": 2}
				st.TotalNodes = 5
			},
		},
		{
			name:              "synthetic_ep_nonpositive_op_count_rejected",
			wantValid:         false,
			wantErrorContains: "positive",
			mutate: func(st *vlm.SessionEPStats) {
				st.Providers[0].NodeCount = 1
				st.Providers[0].OpCounts = map[string]int{"Gather": 0}
				st.Providers[1].NodeCount = 4
				st.Providers[1].OpCounts = map[string]int{"Add": 4}
				st.TotalNodes = 5
			},
		},
		{
			name:              "synthetic_ep_zero_node_count_rejected",
			wantValid:         false,
			wantErrorContains: "node_count",
			mutate: func(st *vlm.SessionEPStats) {
				st.Providers[0].NodeCount = 0
				st.Providers[0].OpCounts = map[string]int{"Gather": 1}
			},
		},
		{
			name:              "synthetic_ep_session_name_mismatch_rejected",
			entryName:         "wrong_name",
			wantValid:         false,
			wantErrorContains: "session name",
		},
	}
}

func buildEPSection(m31Raw []byte) (EPSection, error) {
	var sec EPSection
	var m31 m31ProfileReport
	if err := json.Unmarshal(m31Raw, &m31); err != nil {
		return sec, fmt.Errorf("parse m31 cross task profile: %w", err)
	}
	sessions := m31.EPAssignment.Sessions
	expectedNames := []string{"decoder", "embed", "mask_decoder", "vision"}
	actualNames := make([]string, 0, len(sessions))
	for name := range sessions {
		actualNames = append(actualNames, name)
	}
	sort.Strings(actualNames)
	consistent := len(actualNames) == len(expectedNames)
	if consistent {
		for i, name := range expectedNames {
			if actualNames[i] != name {
				consistent = false
				break
			}
		}
	}
	sec.Sessions = make([]EPSessionSummary, 0, len(expectedNames))
	for _, name := range expectedNames {
		st, ok := sessions[name]
		summary := EPSessionSummary{
			Session:   name,
			Providers: make([]string, 0),
		}
		if ok {
			err := ValidateEPSession(name, st)
			summary.Recorded = st.Recorded
			summary.TotalNodes = st.TotalNodes
			for _, provider := range st.Providers {
				summary.Providers = append(summary.Providers, provider.EPName)
			}
			summary.Passed = err == nil
			if name == "decoder" && (!hasProvider(st, "CPUExecutionProvider") || !hasProvider(st, "CUDAExecutionProvider")) {
				consistent = false
			}
			if name == "vision" && (len(st.Providers) != 1 || !hasProvider(st, "CUDAExecutionProvider")) {
				consistent = false
			}
			if name == "embed" && (len(st.Providers) != 1 || !hasProvider(st, "CPUExecutionProvider")) {
				consistent = false
			}
			if name == "mask_decoder" && (st.Recorded || !strings.Contains(st.Error, "record_ep_graph_assignment_info")) {
				consistent = false
			}
			if !st.Recorded && name != "mask_decoder" {
				consistent = false
			}
		} else {
			summary.Passed = false
			consistent = false
		}
		sec.Sessions = append(sec.Sessions, summary)
		sec.Total++
		if summary.Passed {
			sec.Passed++
		}
	}
	sec.Consistency = consistent
	sec.Total++
	if consistent {
		sec.Passed++
	}
	for _, tc := range syntheticEPSpecs() {
		stats := baseEPStats()
		if tc.mutate != nil {
			tc.mutate(&stats)
		}
		entryName := tc.entryName
		if entryName == "" {
			entryName = stats.Session
		}
		err := ValidateEPSession(entryName, cloneEPStats(stats))
		gotValid := err == nil
		passed := gotValid == tc.wantValid
		if !tc.wantValid && tc.wantErrorContains != "" {
			if err == nil || !strings.Contains(err.Error(), tc.wantErrorContains) {
				passed = false
			}
		}
		sec.Cases = append(sec.Cases, EPCase{
			Name:              tc.name,
			WantValid:         tc.wantValid,
			GotValid:          gotValid,
			WantErrorContains: tc.wantErrorContains,
			Passed:            passed,
		})
		sec.Total++
		if passed {
			sec.Passed++
		}
	}
	return sec, nil
}

func hasProvider(st vlm.SessionEPStats, want string) bool {
	for _, provider := range st.Providers {
		if provider.EPName == want {
			return true
		}
	}
	return false
}

func buildGraphContractSection() GraphContractSection {
	sec := GraphContractSection{}
	for _, version := range []int{0, 1, 2, 3, 4, 5} {
		want := version == vlm.SupportedGraphContractVersion || version == vlm.DynamicKVGraphContractVersion
		got := vlm.IsSupportedGraphContractVersion(version)
		passed := got == want
		sec.Cases = append(sec.Cases, GraphContractCase{
			Version: version,
			Want:    want,
			Got:     got,
			Passed:  passed,
		})
		sec.Total++
		if passed {
			sec.Passed++
		}
	}
	return sec
}

func buildAPIContractSection() APIContractSection {
	actual := RuntimeConstants{
		ExecutionAuto:          string(vlm.ExecutionAuto),
		ExecutionRequireGPU:    string(vlm.ExecutionRequireGPU),
		ExecutionCPUOnly:       string(vlm.ExecutionCPUOnly),
		MaskDecodeProviderCPU:  vlm.MaskDecodeProviderCPU,
		MaskDecodeProviderCUDA: vlm.MaskDecodeProviderCUDA,
		SupportedGraphContract: vlm.SupportedGraphContractVersion,
		DynamicKVGraphContract: vlm.DynamicKVGraphContractVersion,
	}
	expected := RuntimeConstants{
		ExecutionAuto:          "auto",
		ExecutionRequireGPU:    "require_gpu",
		ExecutionCPUOnly:       "cpu_only",
		MaskDecodeProviderCPU:  "cpu",
		MaskDecodeProviderCUDA: "cuda",
		SupportedGraphContract: 3,
		DynamicKVGraphContract: 4,
	}
	sec := APIContractSection{
		Constants:       actual,
		ConstantsPassed: actual == expected,
		Lifecycle:       make([]LifecycleCase, 0, 5),
	}
	addLifecycle := func(name string, passed bool) {
		sec.Lifecycle = append(sec.Lifecycle, LifecycleCase{Name: name, Passed: passed})
		sec.Total++
		if passed {
			sec.Passed++
		}
	}
	sec.Total++
	if sec.ConstantsPassed {
		sec.Passed++
	}

	var nilEngine *vlm.Engine
	addLifecycle("nil_engine_execution_info_zero", nilEngine.ExecutionInfo() == (vlm.ExecutionInfo{}))
	addLifecycle("nil_engine_mask_cuda_certified_false", !nilEngine.MaskCUDAcertified())
	nilStats := nilEngine.EPAssignmentStats()
	addLifecycle("nil_engine_ep_assignment_stats_empty_non_nil", nilStats != nil && len(nilStats) == 0)
	nilDestroyErr1 := nilEngine.Destroy()
	nilDestroyErr2 := nilEngine.Destroy()
	addLifecycle("nil_engine_destroy_nil_idempotent", nilDestroyErr1 == nil && nilDestroyErr2 == nil)

	zeroEngine := &vlm.Engine{}
	destroyErr1 := zeroEngine.Destroy()
	destroyErr2 := zeroEngine.Destroy()
	zeroStats := zeroEngine.EPAssignmentStats()
	zeroLifecycle := destroyErr1 == nil && destroyErr2 == nil &&
		zeroEngine.ExecutionInfo() == (vlm.ExecutionInfo{}) &&
		zeroStats != nil && len(zeroStats) == 0 &&
		!zeroEngine.MaskCUDAcertified()
	addLifecycle("zero_engine_destroy_idempotent_and_info_stable", zeroLifecycle)
	return sec
}
