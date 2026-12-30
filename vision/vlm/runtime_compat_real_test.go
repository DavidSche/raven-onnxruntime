package vlm_test

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/DavidSche/raven-onnxruntime/vision/vlm"
)

// TestRealModelRuntimeCompatRejectBelowMinORT exercises the manifest
// runtime_compat.min_ort_version gate against the real model manifest. It is
// opt-in because loading a DLL older than the manifest minimum is expected to
// fail; the ORT DLL compatibility matrix script sets
// RAVEN_VLM_EXPECT_RUNTIME_REJECT=1 only for such DLLs.
func TestRealModelRuntimeCompatRejectBelowMinORT(t *testing.T) {
	if os.Getenv("RAVEN_VLM_EXPECT_RUNTIME_REJECT") != "1" {
		t.Skip("set RAVEN_VLM_EXPECT_RUNTIME_REJECT=1 when running against an ONNX Runtime older than manifest min_ort_version")
	}
	cfg := realModelConfig(t)
	// The version gate runs before session setup. Use an intentionally missing
	// CUDA provider library so a regression in the version check fails fast
	// with a clearly different error instead of loading model sessions.
	cfg.Policy = vlm.ExecutionRequireGPU
	cfg.CUDAProviderLibPath = filepath.Join(t.TempDir(), "missing_cuda_provider.dll")
	cfg.SkipFileHashVerify = true
	engine, err := vlm.New(cfg)
	if err == nil {
		_ = engine.Destroy()
		t.Fatal("vlm.New unexpectedly succeeded with ONNX Runtime older than manifest min_ort_version")
	}
	msg := err.Error()
	if !strings.Contains(msg, "vlm: ONNX Runtime ") || !strings.Contains(msg, " is older than manifest min_ort_version ") {
		t.Fatalf("vlm.New error=%q does not match runtime compatibility rejection contract", msg)
	}
	t.Logf("expected runtime compatibility rejection: %v", err)
}
