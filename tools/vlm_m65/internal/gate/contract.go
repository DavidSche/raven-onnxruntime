package gate

import (
	"fmt"
	"strconv"
	"strings"

	"github.com/DavidSche/raven-onnxruntime/vision/vlm"
)

const (
	compatAllow          = "allow"
	compatRejectBelowMin = "reject_below_min"
	compatRejectAPIBelow = "reject_api_below"
)

// CompatSpec mirrors the manifest runtime_compat block that governs runtime
// compatibility and execution-provider declarations.
type CompatSpec struct {
	MinORTVersion            string
	ORTApiVersion            int
	Platforms                []string
	EPSVerified              []string
	EPSIntended              []string
	EPSM0ProbeVerified       []string
	StrictEPFallbackDisabled bool
}

// RuntimeDescriptor describes the loaded ONNX Runtime and host platform.
type RuntimeDescriptor struct {
	ORTVersion    string
	ORTApiVersion int
	Platform      string
}

// parseSemverLikeRuntime mirrors vision/vlm.parseSemver so the contract gate
// agrees with the production manifest loader (major.minor[.patch], optional
// pre-release suffix ignored on the patch component).
func parseSemverLikeRuntime(text string) ([3]int, error) {
	var out [3]int
	parts := strings.Split(strings.TrimSpace(text), ".")
	if len(parts) < 2 || len(parts) > 3 {
		return out, fmt.Errorf("expected major.minor[.patch]")
	}
	for i, part := range parts {
		if i == 2 {
			if idx := strings.IndexAny(part, "-+"); idx >= 0 {
				part = part[:idx]
			}
		}
		if part == "" {
			return out, fmt.Errorf("empty component")
		}
		n, err := strconv.Atoi(part)
		if err != nil || n < 0 {
			return out, fmt.Errorf("invalid component %q", part)
		}
		out[i] = n
	}
	return out, nil
}

func compareSemver(a, b [3]int) int {
	for i := 0; i < 3; i++ {
		if a[i] < b[i] {
			return -1
		}
		if a[i] > b[i] {
			return 1
		}
	}
	return 0
}

// EvaluateVersionAndAPI recomputes the ORT DLL compatibility decision from
// manifest min_ort_version / ort_api_version and the runtime reported values.
func EvaluateVersionAndAPI(minORT string, requiredAPI int, reportedVersion string, reportedAPI int) (string, error) {
	minVer, err := parseSemverLikeRuntime(minORT)
	if err != nil {
		return "", fmt.Errorf("invalid runtime_compat.min_ort_version %q: %w", minORT, err)
	}
	if requiredAPI <= 0 {
		return "", fmt.Errorf("runtime_compat.ort_api_version must be positive, got %d", requiredAPI)
	}
	if requiredAPI > maxORTAPIVersion {
		return "", fmt.Errorf("runtime_compat.ort_api_version %d exceeds runtime supported ORT API version %d", requiredAPI, maxORTAPIVersion)
	}
	reportedVer, err := parseSemverLikeRuntime(reportedVersion)
	if err != nil {
		return "", fmt.Errorf("invalid runtime ORT version %q: %w", reportedVersion, err)
	}
	if compareSemver(reportedVer, minVer) < 0 {
		return compatRejectBelowMin, nil
	}
	if reportedAPI < requiredAPI {
		return compatRejectAPIBelow, nil
	}
	return compatAllow, nil
}

// EvaluateRuntimeCompat applies the full runtime compatibility contract:
// strict runtime_compat declaration validation plus the loaded runtime version,
// API version and platform checks.
func EvaluateRuntimeCompat(spec CompatSpec, runtime RuntimeDescriptor) error {
	minVer, err := parseSemverLikeRuntime(spec.MinORTVersion)
	if err != nil {
		return fmt.Errorf("vlm: invalid runtime_compat.min_ort_version %q: %w", spec.MinORTVersion, err)
	}
	if spec.ORTApiVersion <= 0 {
		return fmt.Errorf("vlm: runtime_compat.ort_api_version must be positive, got %d", spec.ORTApiVersion)
	}
	if spec.ORTApiVersion > maxORTAPIVersion {
		return fmt.Errorf("vlm: runtime_compat.ort_api_version %d exceeds runtime supported ORT API version %d", spec.ORTApiVersion, maxORTAPIVersion)
	}
	if len(spec.Platforms) == 0 {
		return fmt.Errorf("vlm: runtime_compat.platforms is empty")
	}
	if !containsString(spec.Platforms, runtime.Platform) {
		return fmt.Errorf("vlm: manifest runtime_compat.platforms %v does not include current platform %q", spec.Platforms, runtime.Platform)
	}
	if !spec.StrictEPFallbackDisabled {
		return fmt.Errorf("vlm: manifest runtime_compat.strict_ep_fallback_disabled must be true for VLM artifacts")
	}
	if err := validateProviderList("eps_verified", spec.EPSVerified, true); err != nil {
		return err
	}
	if err := validateProviderList("eps_intended", spec.EPSIntended, false); err != nil {
		return err
	}
	if err := validateProviderList("eps_m0_probe_verified", spec.EPSM0ProbeVerified, false); err != nil {
		return err
	}
	if len(spec.EPSIntended) > 0 {
		for _, provider := range spec.EPSVerified {
			if !containsString(spec.EPSIntended, provider) {
				return fmt.Errorf("vlm: runtime_compat.eps_verified provider %q is not listed in runtime_compat.eps_intended", provider)
			}
		}
	}
	for _, provider := range spec.EPSM0ProbeVerified {
		if !containsString(spec.EPSVerified, provider) {
			return fmt.Errorf("vlm: runtime_compat.eps_m0_probe_verified provider %q is not listed in runtime_compat.eps_verified", provider)
		}
	}
	reportedVer, err := parseSemverLikeRuntime(runtime.ORTVersion)
	if err != nil {
		return fmt.Errorf("vlm: invalid runtime ORT version %q: %w", runtime.ORTVersion, err)
	}
	if compareSemver(reportedVer, minVer) < 0 {
		return fmt.Errorf("vlm: ONNX Runtime %s is older than manifest min_ort_version %s", runtime.ORTVersion, spec.MinORTVersion)
	}
	if runtime.ORTApiVersion < spec.ORTApiVersion {
		return fmt.Errorf("vlm: runtime ORT API version %d is below manifest ort_api_version %d", runtime.ORTApiVersion, spec.ORTApiVersion)
	}
	return nil
}

func validateProviderList(field string, providers []string, required bool) error {
	if required && len(providers) == 0 {
		return fmt.Errorf("vlm: runtime_compat.%s is empty", field)
	}
	seen := make(map[string]struct{}, len(providers))
	for _, provider := range providers {
		if provider != "cpu" && provider != "cuda" {
			return fmt.Errorf("vlm: runtime_compat.%s contains unsupported provider %q", field, provider)
		}
		if _, ok := seen[provider]; ok {
			return fmt.Errorf("vlm: runtime_compat.%s contains duplicate provider %q", field, provider)
		}
		seen[provider] = struct{}{}
	}
	return nil
}

func containsString(values []string, want string) bool {
	for _, value := range values {
		if value == want {
			return true
		}
	}
	return false
}

func isProvider(value string) bool {
	return value == "cpu" || value == "cuda"
}

// ValidateExecution checks the ExecutionInfo policy/EP invariants from the
// runtime compatibility contract without requiring an ORT-backed engine.
func ValidateExecution(info vlm.ExecutionInfo) error {
	switch info.Policy {
	case vlm.ExecutionAuto, vlm.ExecutionRequireGPU, vlm.ExecutionCPUOnly:
	default:
		return fmt.Errorf("execution policy %q is unknown", info.Policy)
	}
	if !isProvider(info.Provider) {
		return fmt.Errorf("execution provider %q is not cpu or cuda", info.Provider)
	}
	if !isProvider(info.VisionProvider) {
		return fmt.Errorf("vision_provider %q is not cpu or cuda", info.VisionProvider)
	}
	if !isProvider(info.EmbedProvider) {
		return fmt.Errorf("embed_provider %q is not cpu or cuda", info.EmbedProvider)
	}
	if !isProvider(info.DecoderProvider) {
		return fmt.Errorf("decoder_provider %q is not cpu or cuda", info.DecoderProvider)
	}
	if info.MaskProvider != "" && info.MaskProvider != vlm.MaskDecodeProviderCPU && info.MaskProvider != vlm.MaskDecodeProviderCUDA {
		return fmt.Errorf("mask_provider %q is not empty, cpu or cuda", info.MaskProvider)
	}
	if _, err := parseSemverLikeRuntime(info.ORTReportedVersion); err != nil {
		return fmt.Errorf("ort_reported_version %q is invalid: %w", info.ORTReportedVersion, err)
	}
	if strings.TrimSpace(info.ModelArtifactID) == "" {
		return fmt.Errorf("model_artifact_id is empty")
	}
	if strings.TrimSpace(info.Variant) == "" {
		return fmt.Errorf("variant is empty")
	}
	if strings.TrimSpace(info.ActivationDType) == "" {
		return fmt.Errorf("activation_dtype is empty")
	}
	version, err := strconv.Atoi(info.GraphContractVersion)
	if err != nil || !vlm.IsSupportedGraphContractVersion(version) {
		return fmt.Errorf("graph_contract_version %q is not supported", info.GraphContractVersion)
	}
	if info.Provider == "cpu" && info.CUDAInitialized {
		return fmt.Errorf("cuda_initialized must be false when provider is cpu")
	}
	if info.StrictEP && (info.Provider != "cuda" || !info.CUDAInitialized || info.FallbackReason != "") {
		return fmt.Errorf("strict_ep requires a CUDA provider without fallback")
	}
	if info.FallbackReason != "" && (info.Policy != vlm.ExecutionAuto || info.Provider != "cpu") {
		return fmt.Errorf("fallback_reason is only valid for auto CPU fallback")
	}
	switch info.Policy {
	case vlm.ExecutionRequireGPU:
		if info.Provider != "cuda" {
			return fmt.Errorf("require_gpu requires provider cuda, got %q", info.Provider)
		}
		if !info.CUDAInitialized {
			return fmt.Errorf("require_gpu requires cuda_initialized=true")
		}
		if !info.StrictEP {
			return fmt.Errorf("require_gpu requires strict_ep=true")
		}
		if info.FallbackReason != "" {
			return fmt.Errorf("require_gpu must not report fallback_reason")
		}
		if info.VisionProvider != "cuda" || info.DecoderProvider != "cuda" {
			return fmt.Errorf("require_gpu requires vision_provider and decoder_provider cuda")
		}
	case vlm.ExecutionCPUOnly:
		if info.Provider != "cpu" {
			return fmt.Errorf("cpu_only requires provider cpu, got %q", info.Provider)
		}
		if info.CUDAInitialized {
			return fmt.Errorf("cpu_only requires cuda_initialized=false")
		}
		if info.StrictEP {
			return fmt.Errorf("cpu_only requires strict_ep=false")
		}
		if info.FallbackReason != "" {
			return fmt.Errorf("cpu_only must not report fallback_reason")
		}
		if info.VisionProvider != "cpu" || info.EmbedProvider != "cpu" || info.DecoderProvider != "cpu" {
			return fmt.Errorf("cpu_only requires all session providers cpu")
		}
		if info.MaskProvider == vlm.MaskDecodeProviderCUDA {
			return fmt.Errorf("cpu_only is incompatible with mask_provider cuda")
		}
	case vlm.ExecutionAuto:
		if info.Provider == "cuda" {
			if !info.CUDAInitialized {
				return fmt.Errorf("auto CUDA provider requires cuda_initialized=true")
			}
			if !info.StrictEP {
				return fmt.Errorf("auto CUDA provider requires strict_ep=true")
			}
			if info.FallbackReason != "" {
				return fmt.Errorf("auto CUDA provider must not report fallback_reason")
			}
			if info.VisionProvider != "cuda" || info.DecoderProvider != "cuda" {
				return fmt.Errorf("auto CUDA provider requires vision_provider and decoder_provider cuda")
			}
		} else {
			if info.CUDAInitialized || info.StrictEP {
				return fmt.Errorf("auto CPU fallback requires cuda_initialized=false and strict_ep=false")
			}
			if strings.TrimSpace(info.FallbackReason) == "" {
				return fmt.Errorf("auto CPU fallback requires a non-empty fallback_reason")
			}
			if info.VisionProvider != "cpu" || info.EmbedProvider != "cpu" || info.DecoderProvider != "cpu" {
				return fmt.Errorf("auto CPU fallback requires all session providers cpu")
			}
			if info.MaskProvider == vlm.MaskDecodeProviderCUDA {
				return fmt.Errorf("auto CPU fallback is incompatible with mask_provider cuda")
			}
		}
	}
	if info.MaskProvider == vlm.MaskDecodeProviderCUDA && (info.Provider != "cuda" || !info.CUDAInitialized) {
		return fmt.Errorf("mask_provider cuda requires an initialized CUDA provider")
	}
	return nil
}

// ValidateEPSession checks one ORT EP graph-assignment snapshot entry.
func ValidateEPSession(name string, stats vlm.SessionEPStats) error {
	if name == "" || stats.Session != name {
		return fmt.Errorf("session name %q does not match entry session %q", name, stats.Session)
	}
	if !stats.Recorded {
		if len(stats.Providers) != 0 {
			return fmt.Errorf("unrecorded session %q must not list providers", name)
		}
		if stats.TotalNodes != 0 {
			return fmt.Errorf("unrecorded session %q must have total_nodes=0", name)
		}
		if strings.TrimSpace(stats.Error) == "" {
			return fmt.Errorf("unrecorded session %q must include error detail", name)
		}
		return nil
	}
	if strings.TrimSpace(stats.Error) != "" {
		return fmt.Errorf("recorded session %q must not carry error detail", name)
	}
	if len(stats.Providers) == 0 {
		return fmt.Errorf("recorded session %q has no providers", name)
	}
	if stats.TotalNodes <= 0 {
		return fmt.Errorf("recorded session %q has non-positive total_nodes=%d", name, stats.TotalNodes)
	}
	total := 0
	for i, provider := range stats.Providers {
		if provider.EPName == "" || !strings.HasSuffix(provider.EPName, "ExecutionProvider") {
			return fmt.Errorf("session %q provider %q name must end with ExecutionProvider", name, provider.EPName)
		}
		if i > 0 {
			prev := stats.Providers[i-1].EPName
			if provider.EPName == prev {
				return fmt.Errorf("session %q has duplicate provider %q", name, provider.EPName)
			}
			if provider.EPName < prev {
				return fmt.Errorf("session %q providers are not sorted: %q before %q", name, prev, provider.EPName)
			}
		}
		if provider.SubgraphCount <= 0 {
			return fmt.Errorf("session %q provider %q has non-positive subgraph_count=%d", name, provider.EPName, provider.SubgraphCount)
		}
		if provider.NodeCount <= 0 {
			return fmt.Errorf("session %q provider %q has non-positive node_count=%d", name, provider.EPName, provider.NodeCount)
		}
		if len(provider.OpCounts) == 0 {
			return fmt.Errorf("session %q provider %q has empty op_counts", name, provider.EPName)
		}
		opTotal := 0
		for op, count := range provider.OpCounts {
			if strings.TrimSpace(op) == "" {
				return fmt.Errorf("session %q provider %q has empty op name", name, provider.EPName)
			}
			if count <= 0 {
				return fmt.Errorf("session %q provider %q op %q count must be positive, got %d", name, provider.EPName, op, count)
			}
			opTotal += count
		}
		if opTotal != provider.NodeCount {
			return fmt.Errorf("session %q provider %q op_counts sum %d != node_count %d", name, provider.EPName, opTotal, provider.NodeCount)
		}
		total += provider.NodeCount
	}
	if total != stats.TotalNodes {
		return fmt.Errorf("session %q providers node sum %d != total_nodes %d", name, total, stats.TotalNodes)
	}
	return nil
}
