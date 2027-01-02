package parity

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"os"
	"path/filepath"
	"strings"
)

const (
	tokenizerGoldenRel  = "tools/vlm_m64/fixtures/tokenizer_golden.json"
	tokenizerFuzzRel    = "tools/vlm_m64/fixtures/tokenizer_fuzz.json"
	imageprocGoldenRel  = "tools/vlm_m64/fixtures/imageproc_golden.json"
	preprocessEdgesRel  = "tools/vlm_m64/fixtures/preprocess_edges.json"
	m1GoldenRel         = "tools/vlm_m1/fixtures/m1_golden.json"
	m1ManifestPromptRel = "tools/vlm_m1/fixtures/m1_manifest_prompt_fixture.json"
	synthTokenizerRel   = "vision/vlm/tokenizer/testdata/tokenizer.json"
	synthGoldenRel      = "vision/vlm/tokenizer/testdata/golden.json"

	maxInputFileBytes = 64 << 20
)

// BuildSources reads and pins every phase64 input file.
func BuildSources(repoRoot, tokenizerPath string) (Sources, error) {
	var sources Sources
	var err error
	if sources.RealTokenizer, err = fileRef(repoRoot, tokenizerPath); err != nil {
		return sources, fmt.Errorf("real tokenizer: %w", err)
	}
	fixed := []struct {
		name string
		rel  string
		dst  *FileRef
	}{
		{"tokenizer golden fixture", tokenizerGoldenRel, &sources.TokenizerGolden},
		{"tokenizer fuzz fixture", tokenizerFuzzRel, &sources.TokenizerFuzz},
		{"imageproc golden fixture", imageprocGoldenRel, &sources.ImageprocGolden},
		{"preprocess edges fixture", preprocessEdgesRel, &sources.PreprocessEdges},
		{"m1 golden fixture", m1GoldenRel, &sources.M1Golden},
		{"m1 manifest prompt fixture", m1ManifestPromptRel, &sources.M1ManifestPrompt},
		{"synthetic tokenizer fixture", synthTokenizerRel, &sources.SyntheticTokenizer},
		{"synthetic tokenizer golden", synthGoldenRel, &sources.SyntheticGolden},
	}
	for _, item := range fixed {
		ref, err := fileRef(repoRoot, filepath.Join(repoRoot, filepath.FromSlash(item.rel)))
		if err != nil {
			return sources, fmt.Errorf("%s: %w", item.name, err)
		}
		if ref.Path != item.rel {
			return sources, fmt.Errorf("%s path=%q want %q", item.name, ref.Path, item.rel)
		}
		*item.dst = ref
	}
	return sources, nil
}

// BuildReport computes all unified parity sections and pins all sources.
func BuildReport(repoRoot, tokenizerPath, generatedAt string) (*Report, error) {
	sources, err := BuildSources(repoRoot, tokenizerPath)
	if err != nil {
		return nil, err
	}
	real, err := EvaluateRealTokenizer(repoRoot, tokenizerPath)
	if err != nil {
		return nil, fmt.Errorf("tokenizer real artifact: %w", err)
	}
	synth, err := EvaluateSyntheticTokenizer(repoRoot)
	if err != nil {
		return nil, fmt.Errorf("tokenizer synthetic fixture: %w", err)
	}
	pre, err := EvaluatePreprocess(repoRoot)
	if err != nil {
		return nil, fmt.Errorf("preprocess: %w", err)
	}
	return &Report{
		SchemaVersion: ReportSchema,
		Tool:          ReportTool,
		GeneratedAt:   generatedAt,
		Sources:       sources,
		Tokenizer: TokenizerSection{
			Real:      real,
			Synthetic: synth,
		},
		Preprocess: pre,
	}, nil
}

func fileRef(repoRoot, path string) (FileRef, error) {
	raw, err := readLimitedFile(path, maxInputFileBytes)
	if err != nil {
		return FileRef{}, err
	}
	return FileRef{
		Path:   displayPath(repoRoot, path),
		Bytes:  int64(len(raw)),
		SHA256: sha256Hex(raw),
	}, nil
}

func displayPath(repoRoot, path string) string {
	absRoot, rootErr := filepath.Abs(repoRoot)
	absPath, pathErr := filepath.Abs(path)
	if rootErr == nil && pathErr == nil {
		if rel, err := filepath.Rel(absRoot, absPath); err == nil && rel != ".." &&
			!strings.HasPrefix(rel, ".."+string(filepath.Separator)) {
			return filepath.ToSlash(rel)
		}
	}
	return filepath.ToSlash(filepath.Clean(path))
}

func readLimitedFile(path string, maxBytes int64) ([]byte, error) {
	info, err := os.Stat(path)
	if err != nil {
		return nil, err
	}
	if !info.Mode().IsRegular() {
		return nil, fmt.Errorf("%s is not a regular file", path)
	}
	if info.Size() > maxBytes {
		return nil, fmt.Errorf("%s size %d exceeds limit %d", path, info.Size(), maxBytes)
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	if int64(len(raw)) != info.Size() {
		return nil, fmt.Errorf("%s size changed while reading (%d vs %d)", path, len(raw), info.Size())
	}
	return raw, nil
}

func sha256Hex(raw []byte) string {
	sum := sha256.Sum256(raw)
	return hex.EncodeToString(sum[:])
}
