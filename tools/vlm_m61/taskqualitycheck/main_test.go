package main

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func repoRootForTest(t *testing.T) string {
	t.Helper()
	root := filepath.Join("..", "..", "..")
	if _, err := os.Stat(filepath.Join(root, "go.mod")); err != nil {
		t.Fatalf("resolve repo root %q: %v", root, err)
	}
	return root
}

func readTestFile(t *testing.T, root, rel string) []byte {
	t.Helper()
	raw, err := os.ReadFile(filepath.Join(root, filepath.FromSlash(rel)))
	if err != nil {
		t.Fatalf("read %s: %v", rel, err)
	}
	return raw
}

func mustMarshalJSON(t *testing.T, v any) []byte {
	t.Helper()
	raw, err := json.Marshal(v)
	if err != nil {
		t.Fatalf("marshal mutated report: %v", err)
	}
	return raw
}

func TestRunRepositoryTaskQualityGate(t *testing.T) {
	root := repoRootForTest(t)
	sum, err := run(root)
	if err != nil {
		t.Fatalf("run: %v", err)
	}
	if sum.CapabilityCases != expectedCapabilityCases || sum.CapabilityPass != expectedCapabilityPass || sum.CapabilityVerified != 15 {
		t.Fatalf("unexpected capability summary: %+v", sum)
	}
	if sum.MaskCases != expectedMaskCases || sum.MaskInstances != expectedMaskInstances {
		t.Fatalf("unexpected mask summary: %+v", sum)
	}
	if sum.MaskMeanIoU < maskMinMeanIoU || sum.MaskMeanBoundary < maskMinMeanBoundaryF1 || sum.MaskMeanMAE > maskMaxMeanMAE {
		t.Fatalf("mask metrics below quality floors: %+v", sum)
	}
}

func TestLoadManifestBindingAbsentFallsBackToCanonicalTasks(t *testing.T) {
	b, err := loadManifestBinding(t.TempDir())
	if err != nil {
		t.Fatalf("loadManifestBinding: %v", err)
	}
	if b.present {
		t.Fatalf("expected absent manifest binding")
	}
	if !equalStrings(b.tasks, canonicalVerifiedTasks) {
		t.Fatalf("tasks=%v, want %v", b.tasks, canonicalVerifiedTasks)
	}
}

func TestValidateFrozenFileDetectsHashAndSizeMismatch(t *testing.T) {
	if err := validateFrozenFile("sample", []byte("abc"), sha256Hex([]byte("abc")), 3); err != nil {
		t.Fatalf("valid sample rejected: %v", err)
	}
	if err := validateFrozenFile("sample", []byte("abc"), sha256Hex([]byte("abc")), 4); err == nil {
		t.Fatalf("size mismatch accepted")
	}
	if err := validateFrozenFile("sample", []byte("abc"), sha256Hex([]byte("abd")), 3); err == nil {
		t.Fatalf("hash mismatch accepted")
	}
}

func TestValidateLFTextFileAcceptsLineEndingVariants(t *testing.T) {
	lf := []byte("{\n  \"a\": 1\n}\n")
	want := sha256Hex(lf)
	if err := validateLFTextFile("sample", lf, want); err != nil {
		t.Fatalf("LF sample rejected: %v", err)
	}
	crlf := []byte("{\r\n  \"a\": 1\r\n}\r\n")
	if err := validateLFTextFile("sample", crlf, want); err != nil {
		t.Fatalf("CRLF sample rejected: %v", err)
	}
	if err := validateLFTextFile("sample", []byte("{\n  \"a\": 2\n}\n"), want); err == nil {
		t.Fatalf("modified LF sample accepted")
	}
}

func TestDecodeSingleJSONRejectsTrailingData(t *testing.T) {
	var dst map[string]any
	if err := decodeSingleJSON([]byte(`{"a":1} {"b":2}`), &dst); err == nil {
		t.Fatalf("trailing JSON accepted")
	}
	if err := decodeSingleJSON([]byte(`{"a":1}`), &dst); err != nil {
		t.Fatalf("single JSON rejected: %v", err)
	}
}

func TestCapabilityReportMutationsRejected(t *testing.T) {
	root := repoRootForTest(t)
	raw := readTestFile(t, root, capabilityReportPath)
	fxRaw := readTestFile(t, root, capabilityFixturesRel)
	if _, err := validateCapabilityReport(raw, fxRaw, root, canonicalVerifiedTasks); err != nil {
		t.Fatalf("baseline capability report rejected: %v", err)
	}
	parse := func() capReport {
		var rep capReport
		if err := json.Unmarshal(raw, &rep); err != nil {
			t.Fatalf("unmarshal capability report: %v", err)
		}
		return rep
	}
	tests := []struct {
		name   string
		mutate func(*capReport)
		want   string
	}{
		{
			name: "summary pass count",
			mutate: func(rep *capReport) {
				rep.Summary.Pass--
			},
			want: "summary",
		},
		{
			name: "response syntax flag",
			mutate: func(rep *capReport) {
				found := false
				for i := range rep.Cases {
					if rep.Cases[i].ID == expectedCapabilityFail {
						rep.Cases[i].ResponseSyntaxOK = !rep.Cases[i].ResponseSyntaxOK
						found = true
					}
				}
				if !found {
					t.Fatal("count/count_0 case not found")
				}
			},
			want: "response_syntax_ok",
		},
		{
			name: "manifest verified flag",
			mutate: func(rep *capReport) {
				for i := range rep.Cases {
					if rep.Cases[i].Category == "ocr" {
						rep.Cases[i].ManifestVerified = !rep.Cases[i].ManifestVerified
						return
					}
				}
				t.Fatal("ocr case not found")
			},
			want: "manifest_verified",
		},
		{
			name: "runtime variant",
			mutate: func(rep *capReport) {
				rep.Runtime.Variant = "fp32"
			},
			want: "runtime",
		},
		{
			name: "notes honesty",
			mutate: func(rep *capReport) {
				rep.Notes = []string{"all good"}
			},
			want: "notes",
		},
		{
			name: "protocol check tampered",
			mutate: func(rep *capReport) {
				rep.Protocol[0].Pass = false
			},
			want: "protocol_checks",
		},
		{
			name: "failure sample tampered",
			mutate: func(rep *capReport) {
				if len(rep.FailureSamples) == 0 {
					t.Fatal("expected at least one failure sample")
				}
				rep.FailureSamples[0].Reason = "rewritten reason"
			},
			want: "failure_samples",
		},
		{
			name: "target iou tampered",
			mutate: func(rep *capReport) {
				for i := range rep.Cases {
					if rep.Cases[i].Category == "referring" && rep.Cases[i].TargetIoU != nil {
						v := *rep.Cases[i].TargetIoU + 0.01
						rep.Cases[i].TargetIoU = &v
						return
					}
				}
				t.Fatal("referring case with target_iou not found")
			},
			want: "target_iou",
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			rep := parse()
			tc.mutate(&rep)
			if _, err := validateCapabilityReport(mustMarshalJSON(t, rep), fxRaw, root, canonicalVerifiedTasks); err == nil {
				t.Fatalf("mutated capability report accepted")
			} else if !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("error %q does not mention %q", err, tc.want)
			}
		})
	}
	t.Run("fixture manifest hash", func(t *testing.T) {
		if _, err := validateCapabilityReport(raw, []byte("{}"), root, canonicalVerifiedTasks); err == nil {
			t.Fatalf("tampered capability fixture manifest accepted")
		}
	})
}

func TestMaskReportMutationsRejected(t *testing.T) {
	root := repoRootForTest(t)
	raw := readTestFile(t, root, maskReportPath)
	fxRaw := readTestFile(t, root, maskFixturesRel)
	if _, err := validateMaskReport(raw, fxRaw, root, canonicalVerifiedTasks); err != nil {
		t.Fatalf("baseline mask report rejected: %v", err)
	}
	parse := func() maskReport {
		var rep maskReport
		if err := json.Unmarshal(raw, &rep); err != nil {
			t.Fatalf("unmarshal mask report: %v", err)
		}
		return rep
	}
	tests := []struct {
		name   string
		mutate func(*maskReport)
		want   string
	}{
		{
			name: "record pass flag",
			mutate: func(rep *maskReport) {
				rep.Summary.Records[0].Pass = false
			},
			want: "pass=",
		},
		{
			name: "record pass reason",
			mutate: func(rep *maskReport) {
				rep.Summary.Records[0].PassReason = "rewritten"
			},
			want: "pass_reason",
		},
		{
			name: "record metrics iou",
			mutate: func(rep *maskReport) {
				if rep.Summary.Records[0].Metrics == nil {
					t.Fatal("record 1 metrics nil")
				}
				m := *rep.Summary.Records[0].Metrics
				m.IoU += 0.01
				rep.Summary.Records[0].Metrics = &m
			},
			want: "iou",
		},
		{
			name: "record instances tp",
			mutate: func(rep *maskReport) {
				if rep.Summary.Records[0].Instances == nil {
					t.Fatal("record 1 instances nil")
				}
				rep.Summary.Records[0].Instances.TP = 0
			},
			want: "instances",
		},
		{
			name: "record manifest verified",
			mutate: func(rep *maskReport) {
				rep.Summary.Records[0].ManifestVerified = false
			},
			want: "manifest_verified",
		},
		{
			name: "record threshold",
			mutate: func(rep *maskReport) {
				rep.Summary.Records[0].Threshold = 0.9
			},
			want: "thresholds",
		},
		{
			name: "record missing prediction file",
			mutate: func(rep *maskReport) {
				rep.Summary.Records[0].PredFile = "mask_eval_masks/does_not_exist.png"
			},
			want: "load prediction mask",
		},
		{
			name: "summary mean iou",
			mutate: func(rep *maskReport) {
				rep.Summary.IoU.Mean -= 0.1
			},
			want: "summary",
		},
		{
			name: "by_task dropped",
			mutate: func(rep *maskReport) {
				delete(rep.ByTask, "matting")
			},
			want: "by_task",
		},
		{
			name: "runtime mask decoder",
			mutate: func(rep *maskReport) {
				rep.Runtime.MaskDecoder = false
			},
			want: "runtime",
		},
		{
			name: "notes honesty",
			mutate: func(rep *maskReport) {
				rep.Notes = []string{"results are good"}
			},
			want: "notes",
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			rep := parse()
			tc.mutate(&rep)
			if _, err := validateMaskReport(mustMarshalJSON(t, rep), fxRaw, root, canonicalVerifiedTasks); err == nil {
				t.Fatalf("mutated mask report accepted")
			} else if !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("error %q does not mention %q", err, tc.want)
			}
		})
	}
	t.Run("fixture manifest hash", func(t *testing.T) {
		if _, err := validateMaskReport(raw, []byte("{}"), root, canonicalVerifiedTasks); err == nil {
			t.Fatalf("tampered mask fixture manifest accepted")
		}
	})
}
