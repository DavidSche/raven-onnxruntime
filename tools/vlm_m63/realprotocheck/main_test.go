package main

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/DavidSche/raven-onnxruntime/tools/vlm_m63/internal/realcap"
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

func readRealEvidence(t *testing.T) (root string, env, fx, gt, rep []byte) {
	t.Helper()
	root = repoRoot(t)
	rels := []string{envelopeRelPath, fixturesRelPath, gtRelPath, reportRelPath}
	raws := make([][]byte, len(rels))
	for i, rel := range rels {
		b, err := os.ReadFile(filepath.Join(root, filepath.FromSlash(rel)))
		if err != nil {
			t.Skipf("frozen evidence missing: %v", err)
		}
		raws[i] = b
	}
	return root, raws[0], raws[1], raws[2], raws[3]
}

func writeTempRepo(t *testing.T, env, fx, gt, rep []byte) string {
	t.Helper()
	dir := t.TempDir()
	files := map[string][]byte{
		envelopeRelPath: env,
		fixturesRelPath: fx,
		gtRelPath:       gt,
		reportRelPath:   rep,
	}
	for rel, raw := range files {
		path := filepath.Join(dir, filepath.FromSlash(rel))
		if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(path, raw, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	return dir
}

func TestValidateRealFrozenEvidence(t *testing.T) {
	root, _, _, _, _ := readRealEvidence(t)
	stats, err := validateRepo(root)
	if err != nil {
		t.Fatal(err)
	}
	if stats.Cases != 17 || stats.Tasks != 5 || stats.CountCases != 13 || stats.OCRCases != 4 || stats.OCRWordCases != 4 {
		t.Fatalf("unexpected stats: %+v", stats)
	}
	if stats.BoxTP05 != 11 || stats.BoxFP05 != 25 || stats.BoxFN05 != 0 || stats.OCRBoxTP05 != 4 {
		t.Fatalf("unexpected box stats: %+v", stats)
	}
	if stats.SyntaxOKRate != 12.0/17.0 || stats.OBJCountExactRate != 16.0/17.0 || stats.CountMAE != 3.0/13.0 {
		t.Fatalf("unexpected rates: %+v", stats)
	}
}

func TestValidateRepoRejectsMutatedFrozenFile(t *testing.T) {
	_, env, fx, gt, rep := readRealEvidence(t)
	tests := []struct {
		name             string
		env, fx, gt, rep []byte
	}{
		{"report_append", env, fx, gt, append(append([]byte(nil), rep...), '\n')},
		{"report_same_length", env, fx, gt, bytes.Replace(rep, []byte(`"cases": 17`), []byte(`"cases": 16`), 1)},
		{"gt_append", env, fx, append(append([]byte(nil), gt...), '\n'), rep},
		{"envelope_byte", bytes.Replace(env, []byte(`"pass": 27`), []byte(`"pass": 26`), 1), fx, gt, rep},
		{"fixtures_byte", env, bytes.Replace(fx, []byte(`"ocr_normal"`), []byte(`"ocr_normaX"`), 1), gt, rep},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			dir := writeTempRepo(t, tc.env, tc.fx, tc.gt, tc.rep)
			if _, err := validateRepo(dir); err == nil {
				t.Fatal("expected mutation rejection")
			}
		})
	}
}

func TestValidateEvidenceRejectsSemanticMutations(t *testing.T) {
	_, env, fx, gt, repRaw := readRealEvidence(t)
	base, err := decodeReport(repRaw)
	if err != nil {
		t.Fatal(err)
	}
	marshal := func(r realcap.ReportFile) []byte {
		var b bytes.Buffer
		enc := json.NewEncoder(&b)
		enc.SetEscapeHTML(false)
		enc.SetIndent("", "  ")
		if err := enc.Encode(r); err != nil {
			t.Fatal(err)
		}
		return b.Bytes()
	}
	mutations := []struct {
		name   string
		mutate func(*realcap.ReportFile)
	}{
		{"summary_cases", func(r *realcap.ReportFile) { r.Summary.Cases++ }},
		{"summary_syntax_rate", func(r *realcap.ReportFile) { r.Summary.SyntaxOKRate = 1 }},
		{"box_tp", func(r *realcap.ReportFile) { r.Summary.BoxMetrics[0].TP++ }},
		{"word_wer", func(r *realcap.ReportFile) { r.WordMetrics.OCRWordMeanWER = 0.1 }},
		{"word_case_id", func(r *realcap.ReportFile) { r.WordMetrics.Cases[0].ID = "ocr/fake" }},
		{"case_pred_count", func(r *realcap.ReportFile) { r.Cases[0].PredCount++ }},
		{"config_threshold", func(r *realcap.ReportFile) { r.Config.BoxIoUThresholds[0] = 0.4 }},
		{"bad_generated_at", func(r *realcap.ReportFile) { r.GeneratedAt = "not-a-time" }},
	}
	for _, tc := range mutations {
		t.Run(tc.name, func(t *testing.T) {
			m := base
			tc.mutate(&m)
			if _, err := validateEvidence(env, fx, gt, marshal(m)); err == nil {
				t.Fatal("expected semantic mutation rejection")
			}
		})
	}
	t.Run("trailing_data", func(t *testing.T) {
		if _, err := validateEvidence(env, fx, gt, append(append([]byte(nil), repRaw...), []byte("{}")...)); err == nil {
			t.Fatal("expected trailing data rejection")
		}
	})
	t.Run("malformed_json", func(t *testing.T) {
		if _, err := validateEvidence(env, fx, gt, []byte("{")); err == nil {
			t.Fatal("expected malformed JSON rejection")
		}
	})
	t.Run("mutated_gt_source", func(t *testing.T) {
		mutatedGT := bytes.Replace(gt, []byte(`"boundary/boundary_blank"`), []byte(`"boundary/boundary_blank2"`), 1)
		if _, err := validateEvidence(env, fx, mutatedGT, repRaw); err == nil {
			t.Fatal("expected mutated source rejection")
		}
	})
}

func TestRunExitCodes(t *testing.T) {
	root, _, _, _, _ := readRealEvidence(t)
	var stdout, stderr bytes.Buffer
	if code := run([]string{"-repo-root", root}, &stdout, &stderr); code != 0 {
		t.Fatalf("valid run exit=%d stderr=%s", code, stderr.String())
	}
	if !strings.Contains(stdout.String(), "vlm63realprotocheck: OK cases=17") || !strings.Contains(stdout.String(), "ocr_word_cases=4") {
		t.Fatalf("stdout=%q", stdout.String())
	}
	if code := run([]string{"-repo-root", t.TempDir()}, &stdout, &stderr); code != 1 {
		t.Fatalf("missing evidence exit=%d want 1", code)
	}
	if code := run([]string{"-unknown"}, &stdout, &stderr); code != 2 {
		t.Fatalf("unknown flag exit=%d want 2", code)
	}
	if code := run([]string{"extra"}, &stdout, &stderr); code != 2 {
		t.Fatalf("extra arg exit=%d want 2", code)
	}
}
