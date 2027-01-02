package realcap

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
)

func repoRoot(t *testing.T) string {
	t.Helper()
	dir, err := os.Getwd()
	if err != nil {
		t.Fatal(err)
	}
	for {
		if _, err := os.Stat(filepath.Join(dir, "go.mod")); err == nil {
			return dir
		}
		parent := filepath.Dir(dir)
		if parent == dir {
			t.Fatal("go.mod not found")
		}
		dir = parent
	}
}

func loadRealSources(t *testing.T) (envelope, fixtures, gt []byte) {
	t.Helper()
	root := repoRoot(t)
	paths := []string{
		filepath.Join(root, "tools/vlm_m5/out/m7_capability_envelope.json"),
		filepath.Join(root, "tools/vlm_m5/capability/fixtures.json"),
		filepath.Join(root, "tools/vlm_m63/fixtures/real_capability_gt.json"),
	}
	raws := make([][]byte, len(paths))
	for i, p := range paths {
		b, err := os.ReadFile(p)
		if err != nil {
			t.Skipf("frozen source missing: %v", err)
		}
		raws[i] = b
	}
	return raws[0], raws[1], raws[2]
}

func TestEvaluateRealCapabilitySources(t *testing.T) {
	env, fx, gt := loadRealSources(t)
	r, err := Evaluate(env, fx, gt)
	if err != nil {
		t.Fatal(err)
	}
	if r.Summary.Cases != 17 || len(r.Cases) != 17 {
		t.Fatalf("cases=%d/%d want 17", r.Summary.Cases, len(r.Cases))
	}
	wantTasks := map[string]int{"counting": 5, "detection": 2, "ocr": 4, "referring": 5, "segmentation": 1}
	if !reflect.DeepEqual(r.Summary.TaskCounts, wantTasks) {
		t.Fatalf("task_counts=%v want %v", r.Summary.TaskCounts, wantTasks)
	}
	if r.Summary.SyntaxOKRate != 12.0/17.0 {
		t.Fatalf("syntax_ok_rate=%v want 12/17", r.Summary.SyntaxOKRate)
	}
	if r.Summary.OCRCases != 4 || r.Summary.OCRExactRate != 1 || r.Summary.OCRMeanCER != 0 {
		t.Fatalf("ocr summary=%+v", r.Summary)
	}
	if r.WordMetrics.OCRWordCases != 4 || len(r.WordMetrics.Cases) != 4 || r.WordMetrics.OCRWordExactRate != 1 || r.WordMetrics.OCRWordMeanWER != 0 {
		t.Fatalf("word metrics=%+v", r.WordMetrics)
	}
	for _, c := range r.WordMetrics.Cases {
		if !c.Exact || c.EditDistance != 0 || c.WER != 0 || c.GTWordCount == 0 || c.GTWordCount != c.PredWordCount {
			t.Fatalf("word case invalid: %+v", c)
		}
	}
	box := r.Summary.BoxMetrics[0]
	if box.TP != 11 || box.FP != 25 || box.FN != 0 {
		t.Fatalf("box 0.5 tp=%d fp=%d fn=%d", box.TP, box.FP, box.FN)
	}
	if r.Summary.CountCases != 13 || r.Summary.CountExactRate != 10.0/13.0 || r.Summary.CountMAE != 3.0/13.0 {
		t.Fatalf("count metrics=%+v", r.Summary)
	}
	if r.Summary.CoordinateTokenMatches != 6 || r.Summary.CoordinateTokenTotal != 144 {
		t.Fatalf("coordinate metrics=%+v", r.Summary)
	}
}

func TestEvaluateRejectsMutations(t *testing.T) {
	env, fx, gt := loadRealSources(t)
	sha := func(raw []byte) string {
		sum := sha256.Sum256(raw)
		return hex.EncodeToString(sum[:])
	}
	badFX := bytes.Replace(fx, []byte(`m5-capability-fixtures-v1`), []byte(`wrong`), 1)
	gtBadFX := bytes.Replace(gt, []byte(sha(fx)), []byte(sha(badFX)), 1)
	badEnv := bytes.Replace(env, []byte(`m5-capability-v1`), []byte(`wrong`), 1)
	gtBadEnv := bytes.Replace(gt, []byte(sha(env)), []byte(sha(badEnv)), 1)
	cases := []struct {
		name         string
		env, fx, gt  []byte
		wantContains string
	}{
		{"unknown gt field", env, fx, bytes.Replace(gt, []byte(`"schema_version"`), []byte(`"unknown": 1, "schema_version"`), 1), "unknown field"},
		{"bad gt schema", env, fx, bytes.Replace(gt, []byte(`m63-vlm-real-capability-gt-v1`), []byte(`wrong`), 1), "schema_version"},
		{"bad envelope hash", append(append([]byte(nil), env...), '\n'), fx, gt, "envelope sha256"},
		{"bad fixtures schema", env, badFX, gtBadFX, "fixtures schema_version"},
		{"bad envelope schema", badEnv, fx, gtBadEnv, "envelope header"},
		{"duplicate gt case", env, fx, bytes.Replace(gt, []byte(`"id": "count/count_1"`), []byte(`"id": "count/count_0"`), 1), "duplicate gt case"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if _, err := Evaluate(tc.env, tc.fx, tc.gt); err == nil || !strings.Contains(err.Error(), tc.wantContains) {
				t.Fatalf("Evaluate error=%v want contains %q", err, tc.wantContains)
			}
		})
	}
}

func TestDecodeGTRejectsTrailingData(t *testing.T) {
	_, _, gt := loadRealSources(t)
	if _, err := DecodeGT(append(append([]byte(nil), gt...), []byte("{}")...)); err == nil {
		t.Fatal("expected trailing data error")
	}
}
