package modelpath

import (
	"os"
	"path/filepath"
	"testing"
)

func TestModelsRootOverrideAndModelPathClean(t *testing.T) {
	custom := filepath.Join(t.TempDir(), "models-root", "..", "models-root")
	t.Setenv("RAVEN_MODELS_DIR", custom)
	if got := ModelsRoot(); got != custom {
		t.Fatalf("ModelsRoot()=%q want %q", got, custom)
	}
	got := ModelPath("vlm", "wevisone-vl-2b-onnx", "manifest.json")
	want := filepath.Clean(filepath.Join(custom, "vlm", "wevisone-vl-2b-onnx", "manifest.json"))
	if got != want {
		t.Fatalf("ModelPath()=%q want %q", got, want)
	}

	t.Setenv("RAVEN_MODELS_DIR", "")
	wantDefault := filepath.Join(RepoRoot(), "models")
	if got := ModelsRoot(); got != wantDefault {
		t.Fatalf("default ModelsRoot()=%q want %q", got, wantDefault)
	}
	if _, err := os.Stat(RepoRoot()); err != nil {
		t.Fatalf("RepoRoot()=%q is not accessible: %v", RepoRoot(), err)
	}
}

func TestModelPathCleansRelativeParts(t *testing.T) {
	root := filepath.Join(t.TempDir(), "models")
	t.Setenv("RAVEN_MODELS_DIR", root)
	got := ModelPath("yolo26", "..", "yolo26", YOLO26SegFile)
	want := filepath.Clean(filepath.Join(root, "yolo26", YOLO26SegFile))
	if got != want {
		t.Fatalf("ModelPath()=%q want %q", got, want)
	}
}
