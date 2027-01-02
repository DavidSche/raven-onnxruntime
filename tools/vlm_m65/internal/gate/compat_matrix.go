package gate

import (
	"encoding/json"
	"fmt"
	"strings"
)

type m5ORTMatrixReport struct {
	Schema   string `json:"schema"`
	Manifest struct {
		MinORTVersion string `json:"min_ort_version"`
		ORTApiVersion *int   `json:"ort_api_version"`
	} `json:"manifest"`
	Entries []struct {
		DLL                string `json:"dll"`
		ReportedVersion    string `json:"reported_version"`
		ReportedAPIVersion *int   `json:"reported_api_version"`
		VLMCompat          struct {
			Expected string `json:"expected"`
			Passed   *bool  `json:"passed"`
		} `json:"vlm_compat"`
	} `json:"entries"`
	Summary struct {
		Total          *int `json:"total"`
		Passed         *int `json:"passed"`
		Allow          *int `json:"allow"`
		RejectBelowMin *int `json:"reject_below_min"`
	} `json:"summary"`
}

func buildCompatMatrix(raw []byte) (CompatMatrixSection, error) {
	var sec CompatMatrixSection
	var rep m5ORTMatrixReport
	if err := json.Unmarshal(raw, &rep); err != nil {
		return sec, fmt.Errorf("parse m5 ort dll matrix: %w", err)
	}
	if rep.Schema != expectedM5MatrixSchema {
		return sec, fmt.Errorf("m5 ort dll matrix schema=%q want %q", rep.Schema, expectedM5MatrixSchema)
	}
	if rep.Manifest.ORTApiVersion == nil {
		return sec, fmt.Errorf("m5 ort dll matrix missing manifest.ort_api_version")
	}
	if rep.Manifest.MinORTVersion == "" {
		return sec, fmt.Errorf("m5 ort dll matrix missing manifest.min_ort_version")
	}
	if len(rep.Entries) == 0 {
		return sec, fmt.Errorf("m5 ort dll matrix has no entries")
	}
	sec.ManifestMinORTVersion = rep.Manifest.MinORTVersion
	sec.ManifestORTApiVersion = *rep.Manifest.ORTApiVersion
	sec.Entries = make([]CompatMatrixEntry, 0, len(rep.Entries))
	allOutcomes := true
	frozenPassed := 0
	frozenAllow := 0
	frozenReject := 0
	for _, entry := range rep.Entries {
		if entry.ReportedAPIVersion == nil {
			return sec, fmt.Errorf("m5 matrix entry %q missing reported_api_version", entry.DLL)
		}
		if entry.VLMCompat.Passed == nil {
			return sec, fmt.Errorf("m5 matrix entry %q missing vlm_compat.passed", entry.DLL)
		}
		if entry.VLMCompat.Expected != compatAllow && entry.VLMCompat.Expected != compatRejectBelowMin {
			return sec, fmt.Errorf("m5 matrix entry %q unexpected expected=%q", entry.DLL, entry.VLMCompat.Expected)
		}
		outcome, err := EvaluateVersionAndAPI(
			rep.Manifest.MinORTVersion,
			*rep.Manifest.ORTApiVersion,
			entry.ReportedVersion,
			*entry.ReportedAPIVersion,
		)
		if err != nil {
			return sec, fmt.Errorf("m5 matrix entry %q: %w", entry.DLL, err)
		}
		consistent := outcome == entry.VLMCompat.Expected
		if !consistent {
			allOutcomes = false
		}
		if *entry.VLMCompat.Passed {
			frozenPassed++
		}
		switch entry.VLMCompat.Expected {
		case compatAllow:
			frozenAllow++
		case compatRejectBelowMin:
			frozenReject++
		}
		sec.Entries = append(sec.Entries, CompatMatrixEntry{
			DLL:                entry.DLL,
			ReportedVersion:    entry.ReportedVersion,
			ReportedAPIVersion: *entry.ReportedAPIVersion,
			FrozenExpected:     entry.VLMCompat.Expected,
			EvaluatedOutcome:   outcome,
			FrozenPassed:       *entry.VLMCompat.Passed,
			Passed:             consistent && *entry.VLMCompat.Passed,
		})
	}
	if rep.Summary.Total == nil || rep.Summary.Passed == nil || rep.Summary.Allow == nil || rep.Summary.RejectBelowMin == nil {
		return sec, fmt.Errorf("m5 ort dll matrix missing summary counts")
	}
	summaryConsistent := *rep.Summary.Total == len(rep.Entries) &&
		*rep.Summary.Passed == frozenPassed &&
		*rep.Summary.Allow == frozenAllow &&
		*rep.Summary.RejectBelowMin == frozenReject
	sec.SummaryConsistent = summaryConsistent
	sec.EntryOutcomesAllConsistent = allOutcomes
	sec.Total = len(sec.Entries) + 2
	for _, entry := range sec.Entries {
		if entry.Passed {
			sec.Passed++
		}
	}
	if allOutcomes {
		sec.Passed++
	}
	if summaryConsistent {
		sec.Passed++
	}
	return sec, nil
}

func baseCompatSpec() CompatSpec {
	return CompatSpec{
		MinORTVersion:            "1.32.0",
		ORTApiVersion:            32,
		Platforms:                []string{"windows-x64"},
		EPSVerified:              []string{"cpu", "cuda"},
		EPSIntended:              []string{"cuda", "cpu"},
		EPSM0ProbeVerified:       []string{"cuda"},
		StrictEPFallbackDisabled: true,
	}
}

func baseRuntimeDescriptor() RuntimeDescriptor {
	return RuntimeDescriptor{
		ORTVersion:    "1.32.0",
		ORTApiVersion: 32,
		Platform:      "windows-x64",
	}
}

type compatCaseSpec struct {
	name              string
	wantValid         bool
	wantErrorContains string
	mutate            func(*CompatSpec, *RuntimeDescriptor)
}

func compatCaseSpecs() []compatCaseSpec {
	return []compatCaseSpec{
		{name: "valid_2b_baseline", wantValid: true},
		{
			name:      "valid_4b_no_m0_probe",
			wantValid: true,
			mutate: func(spec *CompatSpec, _ *RuntimeDescriptor) {
				spec.EPSM0ProbeVerified = nil
			},
		},
		{
			name:      "newer_patch_allowed",
			wantValid: true,
			mutate: func(_ *CompatSpec, runtime *RuntimeDescriptor) {
				runtime.ORTVersion = "1.32.1"
			},
		},
		{
			name:              "older_ort_version_rejected",
			wantValid:         false,
			wantErrorContains: "older than manifest min_ort_version",
			mutate: func(_ *CompatSpec, runtime *RuntimeDescriptor) {
				runtime.ORTVersion = "1.31.1"
				runtime.ORTApiVersion = 31
			},
		},
		{
			name:              "same_version_lower_api_rejected",
			wantValid:         false,
			wantErrorContains: "below manifest ort_api_version",
			mutate: func(_ *CompatSpec, runtime *RuntimeDescriptor) {
				runtime.ORTApiVersion = 31
			},
		},
		{
			name:              "platform_mismatch_rejected",
			wantValid:         false,
			wantErrorContains: "does not include current platform",
			mutate: func(_ *CompatSpec, runtime *RuntimeDescriptor) {
				runtime.Platform = "linux-x64"
			},
		},
		{
			name:              "empty_platforms_rejected",
			wantValid:         false,
			wantErrorContains: "platforms is empty",
			mutate: func(spec *CompatSpec, _ *RuntimeDescriptor) {
				spec.Platforms = nil
			},
		},
		{
			name:              "invalid_min_version_rejected",
			wantValid:         false,
			wantErrorContains: "invalid runtime_compat.min_ort_version",
			mutate: func(spec *CompatSpec, _ *RuntimeDescriptor) {
				spec.MinORTVersion = "1.2.x"
			},
		},
		{
			name:              "strict_fallback_disabled_false_rejected",
			wantValid:         false,
			wantErrorContains: "strict_ep_fallback_disabled must be true",
			mutate: func(spec *CompatSpec, _ *RuntimeDescriptor) {
				spec.StrictEPFallbackDisabled = false
			},
		},
		{
			name:              "eps_verified_empty_rejected",
			wantValid:         false,
			wantErrorContains: "eps_verified is empty",
			mutate: func(spec *CompatSpec, _ *RuntimeDescriptor) {
				spec.EPSVerified = nil
			},
		},
		{
			name:              "eps_verified_unknown_provider_rejected",
			wantValid:         false,
			wantErrorContains: "contains unsupported provider",
			mutate: func(spec *CompatSpec, _ *RuntimeDescriptor) {
				spec.EPSVerified = []string{"cuda", "directml"}
			},
		},
		{
			name:              "eps_verified_duplicate_rejected",
			wantValid:         false,
			wantErrorContains: "contains duplicate provider",
			mutate: func(spec *CompatSpec, _ *RuntimeDescriptor) {
				spec.EPSVerified = []string{"cpu", "cpu"}
			},
		},
		{
			name:              "eps_verified_not_intended_rejected",
			wantValid:         false,
			wantErrorContains: "is not listed in runtime_compat.eps_intended",
			mutate: func(spec *CompatSpec, _ *RuntimeDescriptor) {
				spec.EPSIntended = []string{"cuda"}
			},
		},
		{
			name:              "m0_probe_not_verified_rejected",
			wantValid:         false,
			wantErrorContains: "eps_m0_probe_verified provider",
			mutate: func(spec *CompatSpec, _ *RuntimeDescriptor) {
				spec.EPSVerified = []string{"cpu"}
				spec.EPSIntended = []string{"cpu"}
				spec.EPSM0ProbeVerified = []string{"cuda"}
			},
		},
		{
			name:              "api_requirement_above_supported_rejected",
			wantValid:         false,
			wantErrorContains: "exceeds runtime supported ORT API version",
			mutate: func(spec *CompatSpec, _ *RuntimeDescriptor) {
				spec.ORTApiVersion = maxORTAPIVersion + 1
			},
		},
		{
			name:              "invalid_runtime_version_rejected",
			wantValid:         false,
			wantErrorContains: "invalid runtime ORT version",
			mutate: func(_ *CompatSpec, runtime *RuntimeDescriptor) {
				runtime.ORTVersion = "1.x"
			},
		},
	}
}

func buildSyntheticCompat() SyntheticCompatSection {
	sec := SyntheticCompatSection{}
	specs := compatCaseSpecs()
	sec.Cases = make([]CompatCase, 0, len(specs))
	for _, tc := range specs {
		spec := baseCompatSpec()
		runtime := baseRuntimeDescriptor()
		if tc.mutate != nil {
			tc.mutate(&spec, &runtime)
		}
		err := EvaluateRuntimeCompat(spec, runtime)
		gotValid := err == nil
		passed := gotValid == tc.wantValid
		if !tc.wantValid && tc.wantErrorContains != "" {
			if err == nil || !strings.Contains(err.Error(), tc.wantErrorContains) {
				passed = false
			}
		}
		sec.Cases = append(sec.Cases, CompatCase{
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
	return sec
}
