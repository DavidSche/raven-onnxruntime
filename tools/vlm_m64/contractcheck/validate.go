package main

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"reflect"
	"time"

	"github.com/DavidSche/raven-onnxruntime/tools/vlm_m64/internal/parity"
)

const (
	reportRelPath       = "tools/vlm_m64/out/vlm_contract_parity.json"
	tokenizerGoldenRel  = "tools/vlm_m64/fixtures/tokenizer_golden.json"
	tokenizerFuzzRel    = "tools/vlm_m64/fixtures/tokenizer_fuzz.json"
	imageprocGoldenRel  = "tools/vlm_m64/fixtures/imageproc_golden.json"
	preprocessEdgesRel  = "tools/vlm_m64/fixtures/preprocess_edges.json"
	m1GoldenRel         = "tools/vlm_m1/fixtures/m1_golden.json"
	m1ManifestPromptRel = "tools/vlm_m1/fixtures/m1_manifest_prompt_fixture.json"
	synthTokenizerRel   = "vision/vlm/tokenizer/testdata/tokenizer.json"
	synthGoldenRel      = "vision/vlm/tokenizer/testdata/golden.json"
	realTokenizerRel    = "models/vlm/wevisone-vl-2b-onnx/tokenizer.json"

	frozenTokenizerGoldenBytes  = 157024
	frozenTokenizerGoldenSHA256 = "227cabdc3f969544ee9e389ff5e506222d4cf95551d97e604e4fad8e2310d84b"
	frozenTokenizerFuzzBytes    = 192936
	frozenTokenizerFuzzSHA256   = "db15860c03ab5074d126ee1ab73b5256d26833e96256c066e85d024f0c85fe0d"
	frozenImageprocGoldenBytes  = 9948
	frozenImageprocGoldenSHA256 = "6ee68dff6dc20322a17f913d02d39e530e48bfde559031cb3cff0e1b40f1871e"
	frozenPreprocessEdgesBytes  = 2041
	frozenPreprocessEdgesSHA256 = "37567144b52b58b31eafd0145f98f7fe92e12048d3a549372bffeac6495f097d"
	frozenM1GoldenBytes         = 336271
	frozenM1GoldenSHA256        = "16dd06cf8b35a63db94f93872d6180fb27b95f97d9bca548b81640efdf6af99a"
	frozenM1ManifestBytes       = 172896
	frozenM1ManifestSHA256      = "91ab8629d76bad170618d76fba8913286f45001e6e0451bf00e90d96017f0d5f"
	frozenSynthTokenizersBytes  = 6657
	frozenSynthTokenizersSHA256 = "d36d55575fe48bfe70de3f630f9e7440697a0ccd792d4da1b743fc3c5273e687"
	frozenSynthGoldenBytes      = 6601
	frozenSynthGoldenSHA256     = "153b2b33ab66c6c9d89bb5b4eb9d09c47ae006bdd677aeed5885fc148bd0f6c5"
	frozenRealTokenizerBytes    = 11607393
	frozenRealTokenizerSHA256   = "3bb172429b952469b51c64783f52fa01c26d1b30f1f31a4693e385a43f9cfc5e"
	frozenReportBytes           = 3446
	frozenReportSHA256          = "7f3b98bf4ae0b68d34e30afbfe60ea1118961f0cc61fa0bc44189b0be00fc7a9"

	expectedM1LegacyCases   = 10
	expectedM1ManifestCases = 10
	expectedBicubicCases    = 14
	expectedSmartGolden     = 14
	expectedSmartEdges      = 9
	expectedSmartPassed     = 23
	expectedCNNCases        = 7
	maxFrozenFileBytes      = 64 << 20
)

type validationStats struct {
	TokenizerAddedTokens   int
	TokenizerGoldenCases   int
	TokenizerFuzzCases     int
	SyntheticCases         int
	M1LegacyCases          int
	M1ManifestCases        int
	BicubicCases           int
	SmartGoldenCases       int
	SmartEdgeCases         int
	SmartPassed            int
	CNNCases               int
	RealTokenizerRechecked bool
}

type frozenFileSpec struct {
	rel   string
	bytes int64
	sha   string
}

func validateRepo(repoRoot string) (validationStats, error) {
	var stats validationStats
	specs := []frozenFileSpec{
		{tokenizerGoldenRel, frozenTokenizerGoldenBytes, frozenTokenizerGoldenSHA256},
		{tokenizerFuzzRel, frozenTokenizerFuzzBytes, frozenTokenizerFuzzSHA256},
		{imageprocGoldenRel, frozenImageprocGoldenBytes, frozenImageprocGoldenSHA256},
		{preprocessEdgesRel, frozenPreprocessEdgesBytes, frozenPreprocessEdgesSHA256},
		{m1GoldenRel, frozenM1GoldenBytes, frozenM1GoldenSHA256},
		{m1ManifestPromptRel, frozenM1ManifestBytes, frozenM1ManifestSHA256},
		{synthTokenizerRel, frozenSynthTokenizersBytes, frozenSynthTokenizersSHA256},
		{synthGoldenRel, frozenSynthGoldenBytes, frozenSynthGoldenSHA256},
	}
	for _, spec := range specs {
		if _, _, err := readFrozenFile(repoRoot, spec.rel, spec.bytes, spec.sha); err != nil {
			return stats, err
		}
	}
	repRaw, _, err := readFrozenFile(repoRoot, reportRelPath, frozenReportBytes, frozenReportSHA256)
	if err != nil {
		return stats, err
	}
	return validateEvidence(repoRoot, repRaw)
}

func expectedSources() parity.Sources {
	return parity.Sources{
		RealTokenizer:      parity.FileRef{Path: realTokenizerRel, Bytes: frozenRealTokenizerBytes, SHA256: frozenRealTokenizerSHA256},
		TokenizerGolden:    parity.FileRef{Path: tokenizerGoldenRel, Bytes: frozenTokenizerGoldenBytes, SHA256: frozenTokenizerGoldenSHA256},
		TokenizerFuzz:      parity.FileRef{Path: tokenizerFuzzRel, Bytes: frozenTokenizerFuzzBytes, SHA256: frozenTokenizerFuzzSHA256},
		ImageprocGolden:    parity.FileRef{Path: imageprocGoldenRel, Bytes: frozenImageprocGoldenBytes, SHA256: frozenImageprocGoldenSHA256},
		PreprocessEdges:    parity.FileRef{Path: preprocessEdgesRel, Bytes: frozenPreprocessEdgesBytes, SHA256: frozenPreprocessEdgesSHA256},
		M1Golden:           parity.FileRef{Path: m1GoldenRel, Bytes: frozenM1GoldenBytes, SHA256: frozenM1GoldenSHA256},
		M1ManifestPrompt:   parity.FileRef{Path: m1ManifestPromptRel, Bytes: frozenM1ManifestBytes, SHA256: frozenM1ManifestSHA256},
		SyntheticTokenizer: parity.FileRef{Path: synthTokenizerRel, Bytes: frozenSynthTokenizersBytes, SHA256: frozenSynthTokenizersSHA256},
		SyntheticGolden:    parity.FileRef{Path: synthGoldenRel, Bytes: frozenSynthGoldenBytes, SHA256: frozenSynthGoldenSHA256},
	}
}

func expectedRealTokenizerCheck() parity.TokenizerCheck {
	return parity.TokenizerCheck{
		VocabSize:         151643,
		BaseVocabMaxID:    151642,
		AddedTokenCount:   1036,
		SpecialAddedCount: 8,
		AddedFailures:     0,
		AddedTokenChecks:  1036,
		GoldenCases:       69,
		FuzzSeed:          20261222,
		FuzzCases:         1500,
		Mismatches:        0,
	}
}

func expectedSyntheticTokenizerCheck() parity.TokenizerSyntheticCheck {
	return parity.TokenizerSyntheticCheck{
		VocabSize:         262,
		AddedTokenCount:   4,
		SpecialAddedCount: 2,
		AddedTokenChecks:  4,
		GoldenCases:       15,
		DecodeCases:       10,
		Mismatches:        0,
	}
}

func validateEvidence(repoRoot string, reportRaw []byte) (validationStats, error) {
	var stats validationStats
	rep, err := decodeReport(reportRaw)
	if err != nil {
		return stats, fmt.Errorf("report: %w", err)
	}
	if rep.SchemaVersion != parity.ReportSchema {
		return stats, fmt.Errorf("report schema_version=%q want %q", rep.SchemaVersion, parity.ReportSchema)
	}
	if rep.Tool != parity.ReportTool {
		return stats, fmt.Errorf("report tool=%q want %q", rep.Tool, parity.ReportTool)
	}
	if _, err := time.Parse(time.RFC3339, rep.GeneratedAt); err != nil {
		return stats, fmt.Errorf("report generated_at %q is not RFC3339: %w", rep.GeneratedAt, err)
	}
	if want := expectedSources(); !reflect.DeepEqual(rep.Sources, want) {
		return stats, fmt.Errorf("report sources mismatch: %+v", rep.Sources)
	}
	if want := expectedRealTokenizerCheck(); !reflect.DeepEqual(rep.Tokenizer.Real, want) {
		return stats, fmt.Errorf("report tokenizer.real mismatch: %+v", rep.Tokenizer.Real)
	}

	synth, err := parity.EvaluateSyntheticTokenizer(repoRoot)
	if err != nil {
		return stats, fmt.Errorf("recompute synthetic tokenizer: %w", err)
	}
	if want := expectedSyntheticTokenizerCheck(); !reflect.DeepEqual(synth, want) {
		return stats, fmt.Errorf("synthetic tokenizer result=%+v want %+v", synth, want)
	}
	if !reflect.DeepEqual(rep.Tokenizer.Synthetic, synth) {
		return stats, fmt.Errorf("report tokenizer.synthetic=%+v want recomputed %+v", rep.Tokenizer.Synthetic, synth)
	}

	pre, err := parity.EvaluatePreprocess(repoRoot)
	if err != nil {
		return stats, fmt.Errorf("recompute preprocess: %w", err)
	}
	if !reflect.DeepEqual(rep.Preprocess, pre) {
		return stats, fmt.Errorf("report preprocess mismatch: got %+v want recomputed %+v", rep.Preprocess, pre)
	}
	if err := validatePreprocessShape(pre); err != nil {
		return stats, err
	}

	rechecked := false
	realPath := filepath.Join(repoRoot, filepath.FromSlash(realTokenizerRel))
	if _, err := os.Stat(realPath); err == nil {
		if _, _, err := readFrozenFile(repoRoot, realTokenizerRel, frozenRealTokenizerBytes, frozenRealTokenizerSHA256); err != nil {
			return stats, err
		}
		real, err := parity.EvaluateRealTokenizer(repoRoot, realPath)
		if err != nil {
			return stats, fmt.Errorf("recompute real tokenizer parity: %w", err)
		}
		if !reflect.DeepEqual(rep.Tokenizer.Real, real) {
			return stats, fmt.Errorf("report tokenizer.real=%+v want recomputed %+v", rep.Tokenizer.Real, real)
		}
		rechecked = true
	} else if !errors.Is(err, os.ErrNotExist) {
		return stats, fmt.Errorf("stat real tokenizer: %w", err)
	}

	stats = validationStats{
		TokenizerAddedTokens:   rep.Tokenizer.Real.AddedTokenChecks,
		TokenizerGoldenCases:   rep.Tokenizer.Real.GoldenCases,
		TokenizerFuzzCases:     rep.Tokenizer.Real.FuzzCases,
		SyntheticCases:         rep.Tokenizer.Synthetic.GoldenCases,
		M1LegacyCases:          rep.Preprocess.M1LegacyProcess.Cases,
		M1ManifestCases:        rep.Preprocess.M1ManifestProcess.Cases,
		BicubicCases:           rep.Preprocess.BicubicResize.Cases,
		SmartGoldenCases:       rep.Preprocess.SmartResize.GoldenCases,
		SmartEdgeCases:         rep.Preprocess.SmartResize.EdgeCases,
		SmartPassed:            rep.Preprocess.SmartResize.Passed,
		CNNCases:               rep.Preprocess.CNN.Cases,
		RealTokenizerRechecked: rechecked,
	}
	return stats, nil
}

func validatePreprocessShape(pre parity.PreprocessSection) error {
	if pre.M1LegacyProcess.Cases != expectedM1LegacyCases || pre.M1LegacyProcess.Passed != expectedM1LegacyCases {
		return fmt.Errorf("m1 legacy process cases=%d passed=%d want %d", pre.M1LegacyProcess.Cases, pre.M1LegacyProcess.Passed, expectedM1LegacyCases)
	}
	if pre.M1ManifestProcess.Cases != expectedM1ManifestCases || pre.M1ManifestProcess.Passed != expectedM1ManifestCases {
		return fmt.Errorf("m1 manifest process cases=%d passed=%d want %d", pre.M1ManifestProcess.Cases, pre.M1ManifestProcess.Passed, expectedM1ManifestCases)
	}
	if pre.BicubicResize.Cases != expectedBicubicCases || pre.BicubicResize.Passed != expectedBicubicCases {
		return fmt.Errorf("bicubic resize cases=%d passed=%d want %d", pre.BicubicResize.Cases, pre.BicubicResize.Passed, expectedBicubicCases)
	}
	if pre.SmartResize.GoldenCases != expectedSmartGolden || pre.SmartResize.EdgeCases != expectedSmartEdges ||
		pre.SmartResize.Passed != expectedSmartPassed {
		return fmt.Errorf("smart resize golden=%d edges=%d passed=%d want %d/%d/%d",
			pre.SmartResize.GoldenCases, pre.SmartResize.EdgeCases, pre.SmartResize.Passed,
			expectedSmartGolden, expectedSmartEdges, expectedSmartPassed)
	}
	if pre.CNN.Cases != expectedCNNCases || pre.CNN.Passed != expectedCNNCases {
		return fmt.Errorf("cnn cases=%d passed=%d want %d", pre.CNN.Cases, pre.CNN.Passed, expectedCNNCases)
	}
	if pre.CNN.OfficialContractSHA256 != "81aa4b361feef89ee82793e759b45a5e5f82d703420dec7ff66570d309d34864" {
		return fmt.Errorf("cnn official_contract_sha256=%s", pre.CNN.OfficialContractSHA256)
	}
	for name, digest := range map[string]string{
		"m1_legacy_process":   pre.M1LegacyProcess.DigestSHA256,
		"m1_manifest_process": pre.M1ManifestProcess.DigestSHA256,
		"bicubic_resize":      pre.BicubicResize.DigestSHA256,
		"smart_resize":        pre.SmartResize.DigestSHA256,
		"cnn":                 pre.CNN.DigestSHA256,
	} {
		if len(digest) != 64 {
			return fmt.Errorf("%s digest %q is not sha256", name, digest)
		}
	}
	return nil
}

func readFrozenFile(repoRoot, rel string, wantBytes int64, wantSHA string) ([]byte, string, error) {
	path := filepath.Join(repoRoot, filepath.FromSlash(rel))
	info, err := os.Stat(path)
	if err != nil {
		return nil, "", fmt.Errorf("stat frozen file %s: %w", rel, err)
	}
	if info.Size() > maxFrozenFileBytes {
		return nil, "", fmt.Errorf("frozen file %s size %d exceeds limit %d", rel, info.Size(), maxFrozenFileBytes)
	}
	if info.Size() != wantBytes {
		return nil, "", fmt.Errorf("frozen file %s size=%d want=%d", rel, info.Size(), wantBytes)
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, "", fmt.Errorf("read frozen file %s: %w", rel, err)
	}
	got := sha256Hex(raw)
	if int64(len(raw)) != wantBytes {
		return nil, "", fmt.Errorf("frozen file %s bytes=%d want=%d", rel, len(raw), wantBytes)
	}
	if got != wantSHA {
		return nil, "", fmt.Errorf("frozen file %s sha256=%s want=%s", rel, got, wantSHA)
	}
	return raw, got, nil
}

func decodeReport(raw []byte) (parity.Report, error) {
	var rep parity.Report
	if err := decodeStrict(raw, &rep); err != nil {
		return rep, err
	}
	return rep, nil
}

func decodeStrict(raw []byte, out any) error {
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.DisallowUnknownFields()
	if err := dec.Decode(out); err != nil {
		return err
	}
	if err := dec.Decode(&struct{}{}); !errors.Is(err, io.EOF) {
		return errors.New("trailing data after JSON object")
	}
	return nil
}

func sha256Hex(raw []byte) string {
	sum := sha256.Sum256(raw)
	return hex.EncodeToString(sum[:])
}
