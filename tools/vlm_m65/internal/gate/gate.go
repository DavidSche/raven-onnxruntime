package gate

import (
	"fmt"
	"strings"

	"github.com/DavidSche/raven-onnxruntime/vision/vlm"
)

type configCaseSpec struct {
	name              string
	wantValid         bool
	wantErrorContains string
	configure         func(*vlm.Config)
}

func configCaseSpecs() []configCaseSpec {
	return []configCaseSpec{
		{name: "default_config_valid", wantValid: true, configure: func(cfg *vlm.Config) {
			*cfg = vlm.DefaultConfig()
		}},
		{name: "zero_config_valid", wantValid: true},
		{
			name:      "policy_auto_mask_empty_valid",
			wantValid: true,
			configure: func(cfg *vlm.Config) {
				cfg.Policy = vlm.ExecutionAuto
			},
		},
		{
			name:      "policy_require_gpu_mask_cpu_valid",
			wantValid: true,
			configure: func(cfg *vlm.Config) {
				cfg.Policy = vlm.ExecutionRequireGPU
				cfg.MaskDecodeProvider = vlm.MaskDecodeProviderCPU
			},
		},
		{
			name:      "policy_require_gpu_mask_cuda_valid",
			wantValid: true,
			configure: func(cfg *vlm.Config) {
				cfg.Policy = vlm.ExecutionRequireGPU
				cfg.MaskDecodeProvider = vlm.MaskDecodeProviderCUDA
			},
		},
		{
			name:      "policy_cpu_only_mask_empty_valid",
			wantValid: true,
			configure: func(cfg *vlm.Config) {
				cfg.Policy = vlm.ExecutionCPUOnly
			},
		},
		{
			name:      "policy_cpu_only_mask_cpu_valid",
			wantValid: true,
			configure: func(cfg *vlm.Config) {
				cfg.Policy = vlm.ExecutionCPUOnly
				cfg.MaskDecodeProvider = vlm.MaskDecodeProviderCPU
			},
		},
		{
			name:              "policy_cpu_only_mask_cuda_rejected",
			wantValid:         false,
			wantErrorContains: "incompatible with ExecutionCPUOnly",
			configure: func(cfg *vlm.Config) {
				cfg.Policy = vlm.ExecutionCPUOnly
				cfg.MaskDecodeProvider = vlm.MaskDecodeProviderCUDA
			},
		},
		{
			name:      "empty_policy_mask_cuda_valid",
			wantValid: true,
			configure: func(cfg *vlm.Config) {
				cfg.MaskDecodeProvider = vlm.MaskDecodeProviderCUDA
			},
		},
		{
			name:              "unknown_policy_rejected",
			wantValid:         false,
			wantErrorContains: "unknown execution policy",
			configure: func(cfg *vlm.Config) {
				cfg.Policy = "turbo"
			},
		},
		{
			name:              "unknown_mask_provider_rejected",
			wantValid:         false,
			wantErrorContains: "unknown MaskDecodeProvider",
			configure: func(cfg *vlm.Config) {
				cfg.MaskDecodeProvider = "metal"
			},
		},
		{
			name:              "negative_num_threads_rejected",
			wantValid:         false,
			wantErrorContains: "NumThreads must be >= 0",
			configure: func(cfg *vlm.Config) {
				cfg.NumThreads = -1
			},
		},
		{
			name:              "negative_prefill_chunk_rejected",
			wantValid:         false,
			wantErrorContains: "PrefillChunkTokens must be >= 0",
			configure: func(cfg *vlm.Config) {
				cfg.PrefillChunkTokens = -1
			},
		},
		{
			name:              "negative_mask_chunk_rejected",
			wantValid:         false,
			wantErrorContains: "MaskDecodeChunkSize must be >= 0",
			configure: func(cfg *vlm.Config) {
				cfg.MaskDecodeChunkSize = -1
			},
		},
		{
			name:              "negative_mask_threads_rejected",
			wantValid:         false,
			wantErrorContains: "MaskDecodeThreads must be >= 0",
			configure: func(cfg *vlm.Config) {
				cfg.MaskDecodeThreads = -1
			},
		},
		{
			name:              "negative_safety_limits_rejected",
			wantValid:         false,
			wantErrorContains: "safety limits must be >= 0",
			configure: func(cfg *vlm.Config) {
				cfg.MaxImagePixels = -1
			},
		},
	}
}

func buildConfigValidation() ConfigValidationSection {
	sec := ConfigValidationSection{}
	for _, tc := range configCaseSpecs() {
		var cfg vlm.Config
		if tc.configure != nil {
			tc.configure(&cfg)
		}
		err := cfg.Validate()
		gotValid := err == nil
		passed := gotValid == tc.wantValid
		if !tc.wantValid && tc.wantErrorContains != "" {
			if err == nil || !strings.Contains(err.Error(), tc.wantErrorContains) {
				passed = false
			}
		}
		sec.Cases = append(sec.Cases, ConfigCase{
			Name:          tc.name,
			Policy:        string(cfg.Policy),
			MaskProvider:  cfg.MaskDecodeProvider,
			WantValid:     tc.wantValid,
			GotValid:      gotValid,
			ErrorContains: tc.wantErrorContains,
			Passed:        passed,
		})
		sec.Total++
		if passed {
			sec.Passed++
		}
	}
	return sec
}

// BuildReport recomputes the complete phase65 pure-Go runtime contract gate.
// Any failed check is returned as an error so the runner never freezes a
// report with a failing gate.
func BuildReport(repoRoot, generatedAt string) (*Report, error) {
	sources, fixtureRaw, raws, err := buildSources(repoRoot)
	if err != nil {
		return nil, err
	}
	rep := &Report{
		SchemaVersion: ReportSchema,
		Tool:          ReportTool,
		GeneratedAt:   generatedAt,
		Sources:       sources,
	}
	rep.ConfigValidation = buildConfigValidation()
	rep.ManifestChecks, err = buildManifestValidation(fixtureRaw)
	if err != nil {
		return nil, err
	}
	rep.ORTCompatMatrix, err = buildCompatMatrix(raws[M5ORTMatrixRel])
	if err != nil {
		return nil, err
	}
	rep.RuntimeCompat = buildSyntheticCompat()
	rep.ExecutionPolicy, err = buildExecutionSection(raws[M31CrossTaskProfileRel], raws[M35CUDAL5ReportRel], raws[M37BenchmarkReportRel])
	if err != nil {
		return nil, err
	}
	rep.EPAssignment, err = buildEPSection(raws[M31CrossTaskProfileRel])
	if err != nil {
		return nil, err
	}
	rep.GraphContract = buildGraphContractSection()
	rep.APIContract = buildAPIContractSection()

	rep.Summary = Summary{
		Sections: 8,
		TotalChecks: rep.ConfigValidation.Total +
			rep.ManifestChecks.Total +
			rep.ORTCompatMatrix.Total +
			rep.RuntimeCompat.Total +
			rep.ExecutionPolicy.Total +
			rep.EPAssignment.Total +
			rep.GraphContract.Total +
			rep.APIContract.Total,
		PassedChecks: rep.ConfigValidation.Passed +
			rep.ManifestChecks.Passed +
			rep.ORTCompatMatrix.Passed +
			rep.RuntimeCompat.Passed +
			rep.ExecutionPolicy.Passed +
			rep.EPAssignment.Passed +
			rep.GraphContract.Passed +
			rep.APIContract.Passed,
	}
	rep.Summary.AllPassed = rep.Summary.TotalChecks == rep.Summary.PassedChecks
	if !rep.Summary.AllPassed {
		return rep, fmt.Errorf("runtime contract gate failed: %d/%d checks passed", rep.Summary.PassedChecks, rep.Summary.TotalChecks)
	}
	return rep, nil
}
