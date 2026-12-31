// Command qwen3vl4bprofilecheck validates the frozen Phase 39 Qwen3-VL-4B
// FP16 long-context profiler and memory-cliff report in pure Go (no Python,
// ONNX or ORT dependency) and optionally binds it to the unchanged published
// 4B manifest.
package main

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"os"
	"strings"

	"github.com/DavidSche/raven-onnxruntime/tools/vlm_m39/internal/profilereport"
)

const (
	sourceDecoderSHA     = "fbeaa4a7fa493fea9c58c89c814fa1c07345288b3541726da43864d1905f636e"
	sourceDecoderBytes   = 765660
	sourceDecoderDataSHA = "40b4528e8b106332adb14aa0602715e2eabea3991785852a78decee58ba89cf7"
	sourceDecoderDataLen = 8044544000

	phase34ReportSHA   = "c1eb99ec3dbdf4aafa49d35e3972a7b8f83b07a20df3baa2bd42b792bd807cff"
	phase34ReportBytes = 211798
	phase35ReportSHA   = "671b352fc28c3cbb63c23a6f2b136549e7a95f67d5df5ff39dacd1c85c9e4306"
	phase35ReportBytes = 6688
)

type manifestFile struct {
	SHA256 string `json:"sha256"`
	Bytes  int64  `json:"bytes"`
}

type manifestReport struct {
	SHA256 string `json:"sha256"`
	Bytes  int64  `json:"bytes"`
	Pass   bool   `json:"pass"`
}

type manifestGraph struct {
	Vision  string `json:"vision"`
	Embed   string `json:"embed"`
	Decoder string `json:"decoder"`
}

type manifestDoc struct {
	ModelVersion string `json:"model_version"`
	VLM          struct {
		ModelFamily          string `json:"model_family"`
		ModelRevision        string `json:"model_revision"`
		WeightsSHA256        string `json:"weights_sha256"`
		GraphContractVersion int    `json:"graph_contract_version"`
		Quantization         struct {
			ActiveVariant string              `json:"active_variant"`
			Variants      map[string]struct{} `json:"variants"`
		} `json:"quantization"`
		Graphs struct {
			Variants map[string]manifestGraph `json:"variants"`
		} `json:"graphs"`
		Validation struct {
			ThresholdVersion string                    `json:"threshold_version"`
			Reports          map[string]manifestReport `json:"reports"`
		} `json:"validation"`
		Files map[string]manifestFile `json:"files"`
	} `json:"vlm"`
}

func main() {
	reportPath := flag.String("report", profilereport.DefaultProfileReportPath, "frozen Phase 39 profile report path")
	expectedSHA := flag.String("expected-sha256", "", "expected report SHA-256 (optional but recommended)")
	manifestPath := flag.String("manifest", "", "published Qwen3-VL-4B manifest path (optional)")
	expectedManifestSHA := flag.String("expected-manifest-sha256", "", "expected manifest SHA-256 (requires -manifest)")
	flag.Parse()
	if err := run(*reportPath, *expectedSHA, *manifestPath, *expectedManifestSHA); err != nil {
		fmt.Fprintf(os.Stderr, "qwen3vl4bprofilecheck: %v\n", err)
		os.Exit(1)
	}
}

func run(reportPath, expectedSHA, manifestPath, expectedManifestSHA string) error {
	raw, err := os.ReadFile(reportPath)
	if err != nil {
		return fmt.Errorf("read report: %w", err)
	}
	sha := sha256Hex(raw)
	if expectedSHA != "" && sha != expectedSHA {
		return fmt.Errorf("report sha256=%s want %s", sha, expectedSHA)
	}
	if expectedManifestSHA != "" && strings.TrimSpace(manifestPath) == "" {
		return errors.New("-expected-manifest-sha256 requires -manifest")
	}
	rep, err := profilereport.DecodeReport(raw)
	if err != nil {
		return err
	}
	if err := profilereport.ValidateReport(rep); err != nil {
		return err
	}
	fmt.Printf("OK schema=%s report_sha256=%s bytes=%d pass=%v profile_cases=%d cliff_cases=%d root_cause=%v max_prompt=%d attention_share=%.4f-%.4f cliff_edge=%d slow_over_baseline=%.3f shared_spill=%v\n",
		rep.Schema, sha, len(raw), rep.Pass, len(rep.ProfileCases), len(rep.CliffCases),
		rep.Analysis.RootCauseConfirmed, rep.Analysis.MaxPromptTokensTested,
		rep.Analysis.AttentionDurationShareMin, rep.Analysis.AttentionDurationShareMax,
		rep.Analysis.MemoryCliffEdgeRepeat, rep.Analysis.MemoryCliffSlowOverBaseline,
		rep.Analysis.SharedAdapterSpillObserved)
	if strings.TrimSpace(manifestPath) != "" {
		mraw, err := os.ReadFile(manifestPath)
		if err != nil {
			return fmt.Errorf("read manifest: %w", err)
		}
		mSHA := sha256Hex(mraw)
		if expectedManifestSHA != "" && mSHA != expectedManifestSHA {
			return fmt.Errorf("manifest sha256=%s want %s", mSHA, expectedManifestSHA)
		}
		if len(mraw) != profilereport.ManifestBytes {
			return fmt.Errorf("manifest bytes=%d want %d", len(mraw), profilereport.ManifestBytes)
		}
		if mSHA != profilereport.ManifestSHA256 {
			return fmt.Errorf("manifest sha256=%s want %s", mSHA, profilereport.ManifestSHA256)
		}
		var m manifestDoc
		if err := json.Unmarshal(mraw, &m); err != nil {
			return fmt.Errorf("parse manifest: %w", err)
		}
		if err := bindManifest(&m); err != nil {
			return err
		}
		fmt.Printf("BOUND manifest_sha256=%s model_version=%s active_variant=fp16\n", mSHA, m.ModelVersion)
	}
	return nil
}

func bindManifest(m *manifestDoc) error {
	if m.ModelVersion != profilereport.ExpectedManifestVer {
		return fmt.Errorf("manifest model_version=%q want %q", m.ModelVersion, profilereport.ExpectedManifestVer)
	}
	v := &m.VLM
	if v.ModelFamily != profilereport.ModelFamily || v.ModelRevision != profilereport.ModelRevision ||
		v.WeightsSHA256 != profilereport.WeightsSHA256 || v.GraphContractVersion != 3 ||
		v.Validation.ThresholdVersion != profilereport.ThresholdVersion {
		return errors.New("manifest model metadata mismatch")
	}
	if v.Quantization.ActiveVariant != "fp16" {
		return fmt.Errorf("manifest active_variant=%q want fp16", v.Quantization.ActiveVariant)
	}
	if len(v.Quantization.Variants) != 1 {
		return fmt.Errorf("manifest quantization variants changed: %d entries", len(v.Quantization.Variants))
	}
	if _, ok := v.Quantization.Variants["fp16"]; !ok {
		return errors.New("manifest quantization variants missing fp16")
	}
	if len(v.Graphs.Variants) != 1 {
		return fmt.Errorf("manifest graph variants changed: %d entries", len(v.Graphs.Variants))
	}
	g, ok := v.Graphs.Variants["fp16"]
	if !ok || g.Vision != "fp16/vision.onnx" || g.Embed != "fp16/embed_tokens.onnx" || g.Decoder != "fp16/decoder.onnx" {
		return fmt.Errorf("manifest fp16 graph paths mismatch: %+v", g)
	}
	if len(v.Validation.Reports) != 2 {
		return fmt.Errorf("manifest validation reports changed: %d entries", len(v.Validation.Reports))
	}
	rep34, ok1 := v.Validation.Reports["fp16_L5_e2e"]
	rep35, ok2 := v.Validation.Reports["fp16_L5_e2e_cuda"]
	if !ok1 || !ok2 || rep34.SHA256 != phase34ReportSHA || rep34.Bytes != phase34ReportBytes || !rep34.Pass ||
		rep35.SHA256 != phase35ReportSHA || rep35.Bytes != phase35ReportBytes || !rep35.Pass {
		return errors.New("manifest frozen Phase 34/35 validation report digests mismatch")
	}
	wantFiles := []string{
		"config.json", "tokenizer.json", "tokenizer_config.json", "preprocessor_config.json",
		"processor_config.json", "chat_template.json", "chat_template.jinja", "generation_config.json",
		"fp16/vision.onnx", "fp16/vision.onnx.data", "fp16/embed_tokens.onnx", "fp16/embed_tokens.onnx.data",
		"fp16/decoder.onnx", "fp16/decoder.onnx.data", "export_record_fp16.json",
		"validation-report-fp16-L5-e2e.json", "debug_record_fp16.json",
		"validation-report-fp16-cuda-L5-e2e.json",
	}
	if len(v.Files) != len(wantFiles) {
		return fmt.Errorf("manifest files count=%d want %d", len(v.Files), len(wantFiles))
	}
	for _, f := range wantFiles {
		if _, ok := v.Files[f]; !ok {
			return fmt.Errorf("manifest missing frozen file %q", f)
		}
	}
	for f := range v.Files {
		if strings.HasPrefix(f, "int4/") || strings.HasPrefix(f, "int8/") || strings.HasPrefix(f, "fp32/") {
			return fmt.Errorf("manifest contains unpublished quantized file %q", f)
		}
		if !contains(wantFiles, f) {
			return fmt.Errorf("manifest contains unexpected file %q", f)
		}
	}
	dec := v.Files["fp16/decoder.onnx"]
	decData := v.Files["fp16/decoder.onnx.data"]
	if dec.SHA256 != sourceDecoderSHA || dec.Bytes != sourceDecoderBytes || decData.SHA256 != sourceDecoderDataSHA || decData.Bytes != sourceDecoderDataLen {
		return errors.New("manifest fp16 decoder digests mismatch")
	}
	return nil
}

func contains(xs []string, s string) bool {
	for _, x := range xs {
		if x == s {
			return true
		}
	}
	return false
}

func sha256Hex(b []byte) string {
	sum := sha256.Sum256(b)
	return hex.EncodeToString(sum[:])
}
