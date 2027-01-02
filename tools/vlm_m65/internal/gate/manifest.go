package gate

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"github.com/DavidSche/raven-onnxruntime/vision/vlm"
)

const (
	outcomeManifestPassed   = "manifest_passed_ort_guard"
	outcomeManifestRejected = "manifest_rejected"
	outcomeUnexpected       = "unexpected_success"
)

var fixtureFileRels = []string{
	"fp32/vision.onnx",
	"fp32/embed_tokens.onnx",
	"fp32/decoder.onnx",
	"tokenizer.json",
	"fp32/mask_decoder.onnx",
}

func dummyFixtureFile(rel string) []byte {
	return []byte("vlm_m65_fixture_file:" + rel + "\n")
}

func writeFixtureFiles(dir string) error {
	for _, rel := range fixtureFileRels {
		abs := filepath.Join(dir, filepath.FromSlash(rel))
		if err := os.MkdirAll(filepath.Dir(abs), 0o755); err != nil {
			return fmt.Errorf("create dir for %s: %w", rel, err)
		}
		if err := os.WriteFile(abs, dummyFixtureFile(rel), 0o644); err != nil {
			return fmt.Errorf("write %s: %w", rel, err)
		}
	}
	return nil
}

func objectField(m map[string]any, key string) (map[string]any, error) {
	raw, ok := m[key]
	if !ok {
		return nil, fmt.Errorf("missing object %q", key)
	}
	obj, ok := raw.(map[string]any)
	if !ok {
		return nil, fmt.Errorf("field %q is not an object", key)
	}
	return obj, nil
}

func manifestFilesObject(m map[string]any) (map[string]any, error) {
	vlmObj, err := objectField(m, "vlm")
	if err != nil {
		return nil, err
	}
	return objectField(vlmObj, "files")
}

func setRuntimeCompatField(m map[string]any, key string, value any) error {
	vlmObj, err := objectField(m, "vlm")
	if err != nil {
		return err
	}
	rc, err := objectField(vlmObj, "runtime_compat")
	if err != nil {
		return err
	}
	rc[key] = value
	return nil
}

func mutateDecoderFile(dir string, fn func(path string, raw []byte) ([]byte, error)) error {
	rel := "fp32/decoder.onnx"
	abs := filepath.Join(dir, filepath.FromSlash(rel))
	raw, err := os.ReadFile(abs)
	if err != nil {
		return err
	}
	mutated, err := fn(abs, raw)
	if err != nil {
		return err
	}
	if mutated == nil {
		return os.Remove(abs)
	}
	return os.WriteFile(abs, mutated, 0o644)
}

type manifestCaseSpec struct {
	name              string
	mutation          string
	wantOutcome       string
	wantErrorContains string
	skipHash          bool
	mutateManifest    func(map[string]any) error
	mutateFiles       func(string) error
}

func manifestCaseSpecs() []manifestCaseSpec {
	return []manifestCaseSpec{
		{
			name:        "baseline_fixture_manifest_passes_to_ort_guard",
			mutation:    "none (fixture manifest and all five listed files valid)",
			wantOutcome: outcomeManifestPassed,
		},
		{
			name:              "min_ort_version_invalid",
			mutation:          "vlm.runtime_compat.min_ort_version=1.2.x",
			wantOutcome:       outcomeManifestRejected,
			wantErrorContains: "invalid runtime_compat.min_ort_version",
			mutateManifest: func(m map[string]any) error {
				return setRuntimeCompatField(m, "min_ort_version", "1.2.x")
			},
		},
		{
			name:              "ort_api_version_zero",
			mutation:          "vlm.runtime_compat.ort_api_version=0",
			wantOutcome:       outcomeManifestRejected,
			wantErrorContains: "ort_api_version must be positive",
			mutateManifest: func(m map[string]any) error {
				return setRuntimeCompatField(m, "ort_api_version", 0)
			},
		},
		{
			name:              "platforms_empty",
			mutation:          "vlm.runtime_compat.platforms=[]",
			wantOutcome:       outcomeManifestRejected,
			wantErrorContains: "runtime_compat.platforms is empty",
			mutateManifest: func(m map[string]any) error {
				return setRuntimeCompatField(m, "platforms", []any{})
			},
		},
		{
			name:              "platform_not_current",
			mutation:          "vlm.runtime_compat.platforms=[plan9-mips]",
			wantOutcome:       outcomeManifestRejected,
			wantErrorContains: "does not include current platform",
			mutateManifest: func(m map[string]any) error {
				return setRuntimeCompatField(m, "platforms", []any{"plan9-mips"})
			},
		},
		{
			name:              "strict_ep_fallback_disabled_false",
			mutation:          "vlm.runtime_compat.strict_ep_fallback_disabled=false",
			wantOutcome:       outcomeManifestRejected,
			wantErrorContains: "strict_ep_fallback_disabled must be true",
			mutateManifest: func(m map[string]any) error {
				return setRuntimeCompatField(m, "strict_ep_fallback_disabled", false)
			},
		},
		{
			name:              "required_file_not_listed",
			mutation:          "remove fp32/decoder.onnx from vlm.files",
			wantOutcome:       outcomeManifestRejected,
			wantErrorContains: `does not list required file "fp32/decoder.onnx"`,
			mutateManifest: func(m map[string]any) error {
				files, err := manifestFilesObject(m)
				if err != nil {
					return err
				}
				delete(files, "fp32/decoder.onnx")
				return nil
			},
		},
		{
			name:              "file_sha256_not_hex",
			mutation:          `vlm.files["fp32/decoder.onnx"].sha256="not-a-sha256"`,
			wantOutcome:       outcomeManifestRejected,
			wantErrorContains: "is not a 64-char hex digest",
			mutateManifest: func(m map[string]any) error {
				files, err := manifestFilesObject(m)
				if err != nil {
					return err
				}
				entry, err := objectField(files, "fp32/decoder.onnx")
				if err != nil {
					return err
				}
				entry["sha256"] = "not-a-sha256"
				return nil
			},
		},
		{
			name:              "file_missing",
			mutation:          "delete fp32/decoder.onnx from model dir",
			wantOutcome:       outcomeManifestRejected,
			wantErrorContains: `manifest file "fp32/decoder.onnx"`,
			mutateFiles: func(dir string) error {
				return mutateDecoderFile(dir, func(_ string, _ []byte) ([]byte, error) {
					return nil, nil
				})
			},
		},
		{
			name:              "file_size_mismatch",
			mutation:          "append one byte to fp32/decoder.onnx",
			wantOutcome:       outcomeManifestRejected,
			wantErrorContains: "size mismatch",
			mutateFiles: func(dir string) error {
				return mutateDecoderFile(dir, func(_ string, raw []byte) ([]byte, error) {
					return append(raw, 'x'), nil
				})
			},
		},
		{
			name:              "file_sha256_mismatch",
			mutation:          "flip first byte of fp32/decoder.onnx (same size)",
			wantOutcome:       outcomeManifestRejected,
			wantErrorContains: "sha256 mismatch",
			mutateFiles: func(dir string) error {
				return mutateDecoderFile(dir, func(_ string, raw []byte) ([]byte, error) {
					out := append([]byte(nil), raw...)
					out[0] ^= 0xff
					return out, nil
				})
			},
		},
		{
			name:        "skip_hash_corrupted_sha_passes_to_ort_guard",
			mutation:    "flip byte with SkipFileHashVerify=true",
			wantOutcome: outcomeManifestPassed,
			skipHash:    true,
			mutateFiles: func(dir string) error {
				return mutateDecoderFile(dir, func(_ string, raw []byte) ([]byte, error) {
					out := append([]byte(nil), raw...)
					out[0] ^= 0xff
					return out, nil
				})
			},
		},
		{
			name:              "skip_hash_still_checks_size",
			mutation:          "append byte with SkipFileHashVerify=true",
			wantOutcome:       outcomeManifestRejected,
			wantErrorContains: "size mismatch",
			skipHash:          true,
			mutateFiles: func(dir string) error {
				return mutateDecoderFile(dir, func(_ string, raw []byte) ([]byte, error) {
					return append(raw, 'x'), nil
				})
			},
		},
	}
}

func classifyManifestError(err error) string {
	if err == nil {
		return outcomeUnexpected
	}
	if strings.Contains(err.Error(), "OnnxRuntimeLibPath must not be empty") {
		return outcomeManifestPassed
	}
	return outcomeManifestRejected
}

func runManifestCase(fixtureRaw []byte, spec manifestCaseSpec) (ManifestCase, error) {
	out := ManifestCase{
		Name:              spec.name,
		Mutation:          spec.mutation,
		WantOutcome:       spec.wantOutcome,
		WantErrorContains: spec.wantErrorContains,
	}
	var m map[string]any
	if err := json.Unmarshal(fixtureRaw, &m); err != nil {
		return out, fmt.Errorf("parse fixture manifest: %w", err)
	}
	if spec.mutateManifest != nil {
		if err := spec.mutateManifest(m); err != nil {
			return out, fmt.Errorf("%s: mutate manifest: %w", spec.name, err)
		}
	}
	manifestRaw, err := json.MarshalIndent(m, "", "  ")
	if err != nil {
		return out, fmt.Errorf("%s: encode manifest: %w", spec.name, err)
	}
	dir, err := os.MkdirTemp("", "vlm-m65-manifest-*")
	if err != nil {
		return out, fmt.Errorf("%s: create temp dir: %w", spec.name, err)
	}
	defer func() { _ = os.RemoveAll(dir) }()
	if err := writeFixtureFiles(dir); err != nil {
		return out, fmt.Errorf("%s: write fixture files: %w", spec.name, err)
	}
	if spec.mutateFiles != nil {
		if err := spec.mutateFiles(dir); err != nil {
			return out, fmt.Errorf("%s: mutate fixture files: %w", spec.name, err)
		}
	}
	if err := os.WriteFile(filepath.Join(dir, "manifest.json"), manifestRaw, 0o644); err != nil {
		return out, fmt.Errorf("%s: write manifest: %w", spec.name, err)
	}
	cfg := vlm.Config{
		ModelDir:           dir,
		OnnxRuntimeLibPath: "",
		SkipFileHashVerify: spec.skipHash,
	}
	_, newErr := vlm.New(cfg)
	out.GotOutcome = classifyManifestError(newErr)
	out.Passed = out.GotOutcome == spec.wantOutcome
	if out.GotOutcome == outcomeManifestRejected && spec.wantErrorContains != "" {
		if newErr == nil || !strings.Contains(newErr.Error(), spec.wantErrorContains) {
			out.Passed = false
		}
	}
	return out, nil
}

func buildManifestValidation(fixtureRaw []byte) (ManifestValidationSection, error) {
	sec := ManifestValidationSection{}
	specs := manifestCaseSpecs()
	if len(specs) == 0 {
		return sec, fmt.Errorf("manifest cases are empty")
	}
	baseline, err := runManifestCase(fixtureRaw, specs[0])
	if err != nil {
		return sec, err
	}
	sec.Baseline = baseline
	sec.Total = 1
	if baseline.Passed {
		sec.Passed++
	}
	sec.Cases = make([]ManifestCase, 0, len(specs)-1)
	for _, spec := range specs[1:] {
		result, err := runManifestCase(fixtureRaw, spec)
		if err != nil {
			return sec, err
		}
		sec.Cases = append(sec.Cases, result)
		sec.Total++
		if result.Passed {
			sec.Passed++
		}
	}
	return sec, nil
}
