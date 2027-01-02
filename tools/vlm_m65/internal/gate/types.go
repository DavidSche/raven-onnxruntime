package gate

const (
	// ReportSchema identifies the frozen phase65 runtime contract gate report.
	ReportSchema = "m65-vlm-runtime-contract-v1"
	// ReportTool identifies the runner that writes the frozen report.
	ReportTool = "tools/vlm_m65/runtimecontract"

	ManifestFixtureRel     = "tools/vlm_m65/fixtures/runtime_manifest_fixture.json"
	M5ORTMatrixRel         = "tools/vlm_m5/out/m5_ort_dll_matrix.json"
	M31CrossTaskProfileRel = "tools/vlm_m31/out/cross_task_profile.json"
	M35CUDAL5ReportRel     = "tools/vlm_m35/out/cuda-report-fp16-L5-e2e.json"
	M37BenchmarkReportRel  = "tools/vlm_m37/out/benchmark-report-fp16.json"

	expectedM5MatrixSchema = "m5-ort-dll-matrix-v1"
	maxORTAPIVersion       = 32
)

// FileRef binds one input artifact by repository-relative path, size and hash.
type FileRef struct {
	Path   string `json:"path"`
	Bytes  int64  `json:"bytes"`
	SHA256 string `json:"sha256"`
}

// Report is the frozen pure-Go runtime contract evidence report.
type Report struct {
	SchemaVersion    string                    `json:"schema_version"`
	Tool             string                    `json:"tool"`
	GeneratedAt      string                    `json:"generated_at"`
	Sources          []FileRef                 `json:"sources"`
	ConfigValidation ConfigValidationSection   `json:"config_validation"`
	ManifestChecks   ManifestValidationSection `json:"manifest_checks"`
	ORTCompatMatrix  CompatMatrixSection       `json:"ort_compat_matrix"`
	RuntimeCompat    SyntheticCompatSection    `json:"runtime_compat"`
	ExecutionPolicy  ExecutionSection          `json:"execution_policy"`
	EPAssignment     EPSection                 `json:"ep_assignment"`
	GraphContract    GraphContractSection      `json:"graph_contract"`
	APIContract      APIContractSection        `json:"api_contract"`
	Summary          Summary                   `json:"summary"`
}

// Summary counts all checks across every section.
type Summary struct {
	Sections     int  `json:"sections"`
	TotalChecks  int  `json:"total_checks"`
	PassedChecks int  `json:"passed_checks"`
	AllPassed    bool `json:"all_passed"`
}

// ConfigValidationSection checks production vlm.Config.Validate behavior.
type ConfigValidationSection struct {
	Total  int          `json:"total"`
	Passed int          `json:"passed"`
	Cases  []ConfigCase `json:"cases"`
}

// ConfigCase records one execution-policy / mask-provider validation case.
type ConfigCase struct {
	Name          string `json:"name"`
	Policy        string `json:"policy"`
	MaskProvider  string `json:"mask_provider"`
	WantValid     bool   `json:"want_valid"`
	GotValid      bool   `json:"got_valid"`
	ErrorContains string `json:"error_contains,omitempty"`
	Passed        bool   `json:"passed"`
}

// ManifestValidationSection checks production manifest runtime_compat and file
// table validation through vlm.New with a synthetic fixture manifest. All
// cases stop at the pure-Go OnnxRuntimeLibPath guard once the manifest passes,
// so no ORT library or GPU is required.
type ManifestValidationSection struct {
	Total    int            `json:"total"`
	Passed   int            `json:"passed"`
	Baseline ManifestCase   `json:"baseline"`
	Cases    []ManifestCase `json:"cases"`
}

// ManifestCase records one fixture manifest mutation outcome.
type ManifestCase struct {
	Name              string `json:"name"`
	Mutation          string `json:"mutation"`
	WantOutcome       string `json:"want_outcome"`
	WantErrorContains string `json:"want_error_contains,omitempty"`
	GotOutcome        string `json:"got_outcome"`
	Passed            bool   `json:"passed"`
}

// CompatMatrixSection recomputes the frozen ORT multi-DLL compatibility matrix
// outcomes from manifest min_ort_version / ort_api_version.
type CompatMatrixSection struct {
	Total                      int                 `json:"total"`
	Passed                     int                 `json:"passed"`
	ManifestMinORTVersion      string              `json:"manifest_min_ort_version"`
	ManifestORTApiVersion      int                 `json:"manifest_ort_api_version"`
	Entries                    []CompatMatrixEntry `json:"entries"`
	SummaryConsistent          bool                `json:"summary_consistent"`
	EntryOutcomesAllConsistent bool                `json:"entry_outcomes_all_consistent"`
}

// CompatMatrixEntry records one frozen ORT DLL entry and recomputed outcome.
type CompatMatrixEntry struct {
	DLL                string `json:"dll"`
	ReportedVersion    string `json:"reported_version"`
	ReportedAPIVersion int    `json:"reported_api_version"`
	FrozenExpected     string `json:"frozen_expected"`
	EvaluatedOutcome   string `json:"evaluated_outcome"`
	FrozenPassed       bool   `json:"frozen_passed"`
	Passed             bool   `json:"passed"`
}

// SyntheticCompatSection checks the pure-Go runtime_compat evaluator across
// version, API, platform, EP declaration and strict-fallback contract cases.
type SyntheticCompatSection struct {
	Total  int          `json:"total"`
	Passed int          `json:"passed"`
	Cases  []CompatCase `json:"cases"`
}

// CompatCase records one runtime compatibility evaluator case.
type CompatCase struct {
	Name              string `json:"name"`
	WantValid         bool   `json:"want_valid"`
	GotValid          bool   `json:"got_valid"`
	WantErrorContains string `json:"want_error_contains,omitempty"`
	Passed            bool   `json:"passed"`
}

// ExecutionSection validates ExecutionInfo policy/EP invariants on frozen
// reports plus synthetic negative and positive states.
type ExecutionSection struct {
	Total  int             `json:"total"`
	Passed int             `json:"passed"`
	Cases  []ExecutionCase `json:"cases"`
}

// ExecutionCase records one execution-policy validation result.
type ExecutionCase struct {
	Name              string `json:"name"`
	Policy            string `json:"policy"`
	Provider          string `json:"provider"`
	MaskProvider      string `json:"mask_provider,omitempty"`
	WantValid         bool   `json:"want_valid"`
	GotValid          bool   `json:"got_valid"`
	WantErrorContains string `json:"want_error_contains,omitempty"`
	Passed            bool   `json:"passed"`
}

// EPSection validates EP assignment snapshot semantics on the frozen m31
// report plus synthetic malformed snapshots.
type EPSection struct {
	Total       int                `json:"total"`
	Passed      int                `json:"passed"`
	Sessions    []EPSessionSummary `json:"sessions"`
	Consistency bool               `json:"frozen_snapshot_consistent"`
	Cases       []EPCase           `json:"cases"`
}

// EPSessionSummary records one frozen m31 session summary.
type EPSessionSummary struct {
	Session    string   `json:"session"`
	Recorded   bool     `json:"recorded"`
	Providers  []string `json:"providers"`
	TotalNodes int      `json:"total_nodes"`
	Passed     bool     `json:"passed"`
}

// EPCase records one synthetic EP snapshot validation case.
type EPCase struct {
	Name              string `json:"name"`
	WantValid         bool   `json:"want_valid"`
	GotValid          bool   `json:"got_valid"`
	WantErrorContains string `json:"want_error_contains,omitempty"`
	Passed            bool   `json:"passed"`
}

// GraphContractSection checks runtime-supported graph contract versions.
type GraphContractSection struct {
	Total  int                 `json:"total"`
	Passed int                 `json:"passed"`
	Cases  []GraphContractCase `json:"cases"`
}

// GraphContractCase records one graph contract version support decision.
type GraphContractCase struct {
	Version int  `json:"version"`
	Want    bool `json:"want"`
	Got     bool `json:"got"`
	Passed  bool `json:"passed"`
}

// RuntimeConstants records exported runtime contract constants from vision/vlm.
type RuntimeConstants struct {
	ExecutionAuto          string `json:"execution_auto"`
	ExecutionRequireGPU    string `json:"execution_require_gpu"`
	ExecutionCPUOnly       string `json:"execution_cpu_only"`
	MaskDecodeProviderCPU  string `json:"mask_decode_provider_cpu"`
	MaskDecodeProviderCUDA string `json:"mask_decode_provider_cuda"`
	SupportedGraphContract int    `json:"supported_graph_contract"`
	DynamicKVGraphContract int    `json:"dynamic_kv_graph_contract"`
}

// APIContractSection checks exported constants and nil/zero Engine lifecycle
// safety without loading ORT.
type APIContractSection struct {
	Total           int              `json:"total"`
	Passed          int              `json:"passed"`
	Constants       RuntimeConstants `json:"constants"`
	ConstantsPassed bool             `json:"constants_passed"`
	Lifecycle       []LifecycleCase  `json:"lifecycle"`
}

// LifecycleCase records one pure-Go Engine lifecycle assertion.
type LifecycleCase struct {
	Name   string `json:"name"`
	Passed bool   `json:"passed"`
}
