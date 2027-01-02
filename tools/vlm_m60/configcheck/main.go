// Command vlm60configcheck validates the Phase 60 VLM configuration contract:
// runtime image-processing defaults, published model manifest min/max pixels,
// the manifest-aligned M1 prompt fixture, and the frozen legacy golden.
package main

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"path/filepath"

	"github.com/DavidSche/raven-onnxruntime/vision/vlm/imageproc"
)

const (
	canonicalMinPixels = 16384
	canonicalMaxPixels = 2073600
	legacyMinPixels    = 65536
	legacyMaxPixels    = 16777216

	manifest2BSHA   = "671924b98d4f6452078e2c08802f9340ac5efd7e1a947e78ce5b8ddd1bb75188"
	manifest4BSHA   = "5d71b0191a5333f1ddebdee2f28aa631abf7ce353706dd0ac662e4ab58f3d782"
	legacyGoldenSHA = "16dd06cf8b35a63db94f93872d6180fb27b95f97d9bca548b81640efdf6af99a"

	manifest2BPath    = "models/vlm/wevisone-vl-2b-onnx/manifest.json"
	manifest4BPath    = "models/vlm/qwen3-vl-4b-onnx/manifest.json"
	companionPath     = "tools/vlm_m1/fixtures/m1_manifest_prompt_fixture.json"
	legacyGoldenPath  = "tools/vlm_m1/fixtures/m1_golden.json"
	sourceProcessorPC = "models/vlm/wevisone-vl-2b-source/processor_config.json"
)

type manifestFile struct {
	Params struct {
		MinPixels int `json:"min_pixels"`
		MaxPixels int `json:"max_pixels"`
	} `json:"params"`
	VLM struct {
		ImageProcessor struct {
			MinPixels                int `json:"min_pixels"`
			MaxPixels                int `json:"max_pixels"`
			ProcessorConfigMinPixels int `json:"processor_config_min_pixels"`
			ProcessorConfigMaxPixels int `json:"processor_config_max_pixels"`
		} `json:"image_processor"`
	} `json:"vlm"`
}

type companionFixture struct {
	SchemaVersion int `json:"schema_version"`
	Source        struct {
		ManifestPath        string `json:"manifest_path"`
		ManifestSHA256      string `json:"manifest_sha256"`
		LegacyFixturePath   string `json:"legacy_fixture_path"`
		LegacyFixtureSHA256 string `json:"legacy_fixture_sha256"`
	} `json:"source"`
	Processor struct {
		MinPixels int `json:"min_pixels"`
		MaxPixels int `json:"max_pixels"`
	} `json:"processor"`
}

type sourceProcessorConfig struct {
	ImageProcessor struct {
		Size struct {
			ShortestEdge int `json:"shortest_edge"`
			LongestEdge  int `json:"longest_edge"`
		} `json:"size"`
	} `json:"image_processor"`
}

func main() {
	repoRoot := flag.String("repo-root", ".", "repository root directory")
	flag.Parse()
	if err := run(*repoRoot); err != nil {
		fmt.Fprintf(os.Stderr, "vlm60configcheck: %v\n", err)
		os.Exit(1)
	}
	fmt.Println("vlm60configcheck: OK imageproc.min_pixels=16384 max_pixels=2073600 manifest_2b=16384/2073600 manifest_4b=65536/16777216 legacy_m1_golden=frozen")
}

func run(repoRoot string) error {
	def := imageproc.DefaultConfig()
	if def.MinPixels != canonicalMinPixels || def.MaxPixels != canonicalMaxPixels {
		return fmt.Errorf("imageproc defaults = %d/%d, want %d/%d", def.MinPixels, def.MaxPixels, canonicalMinPixels, canonicalMaxPixels)
	}
	if err := validateCompanion(repoRoot); err != nil {
		return err
	}
	if err := validateOptionalManifest(repoRoot, manifest2BPath, manifest2BSHA, canonicalMinPixels, canonicalMaxPixels); err != nil {
		return err
	}
	if err := validateOptionalManifest(repoRoot, manifest4BPath, manifest4BSHA, legacyMinPixels, legacyMaxPixels); err != nil {
		return err
	}
	if err := validateSourceProcessorConfig(repoRoot); err != nil {
		return err
	}
	return nil
}

func validateCompanion(repoRoot string) error {
	raw, err := os.ReadFile(filepath.Join(repoRoot, filepath.FromSlash(companionPath)))
	if err != nil {
		return fmt.Errorf("read manifest-aligned M1 prompt fixture: %w", err)
	}
	legacyRaw, err := os.ReadFile(filepath.Join(repoRoot, filepath.FromSlash(legacyGoldenPath)))
	if err != nil {
		return fmt.Errorf("read legacy M1 golden: %w", err)
	}
	return validateCompanionBytes(raw, legacyRaw)
}

func validateCompanionBytes(raw, legacyRaw []byte) error {
	var fixture companionFixture
	if err := json.Unmarshal(raw, &fixture); err != nil {
		return fmt.Errorf("parse manifest-aligned M1 prompt fixture: %w", err)
	}
	if fixture.SchemaVersion != 1 {
		return fmt.Errorf("manifest-aligned M1 prompt fixture schema_version=%d, want 1", fixture.SchemaVersion)
	}
	if fixture.Processor.MinPixels != canonicalMinPixels || fixture.Processor.MaxPixels != canonicalMaxPixels {
		return fmt.Errorf("manifest-aligned M1 prompt fixture processor=%d/%d, want %d/%d", fixture.Processor.MinPixels, fixture.Processor.MaxPixels, canonicalMinPixels, canonicalMaxPixels)
	}
	if fixture.Source.ManifestPath != manifest2BPath {
		return fmt.Errorf("manifest-aligned M1 prompt fixture manifest_path=%q, want %q", fixture.Source.ManifestPath, manifest2BPath)
	}
	if fixture.Source.ManifestSHA256 != manifest2BSHA {
		return fmt.Errorf("manifest-aligned M1 prompt fixture manifest_sha256=%q, want %q", fixture.Source.ManifestSHA256, manifest2BSHA)
	}
	if fixture.Source.LegacyFixturePath != legacyGoldenPath {
		return fmt.Errorf("manifest-aligned M1 prompt fixture legacy_fixture_path=%q, want %q", fixture.Source.LegacyFixturePath, legacyGoldenPath)
	}
	if fixture.Source.LegacyFixtureSHA256 != legacyGoldenSHA {
		return fmt.Errorf("manifest-aligned M1 prompt fixture legacy_fixture_sha256=%q, want %q", fixture.Source.LegacyFixtureSHA256, legacyGoldenSHA)
	}
	if got := sha256Hex(legacyRaw); got != legacyGoldenSHA {
		return fmt.Errorf("legacy M1 golden sha256=%s, want %s", got, legacyGoldenSHA)
	}
	return nil
}

func validateOptionalManifest(repoRoot, relPath, wantSHA string, wantMin, wantMax int) error {
	path := filepath.Join(repoRoot, filepath.FromSlash(relPath))
	raw, err := os.ReadFile(path)
	if os.IsNotExist(err) {
		return nil
	}
	if err != nil {
		return fmt.Errorf("read manifest %s: %w", relPath, err)
	}
	if err := validateManifest(raw, wantSHA, wantMin, wantMax); err != nil {
		return fmt.Errorf("manifest %s: %w", relPath, err)
	}
	return nil
}

func validateManifest(raw []byte, wantSHA string, wantMin, wantMax int) error {
	if got := sha256Hex(raw); got != wantSHA {
		return fmt.Errorf("sha256=%s, want %s", got, wantSHA)
	}
	var m manifestFile
	if err := json.Unmarshal(raw, &m); err != nil {
		return fmt.Errorf("parse: %w", err)
	}
	ip := m.VLM.ImageProcessor
	if ip.MinPixels != wantMin || ip.MaxPixels != wantMax {
		return fmt.Errorf("image_processor min/max=%d/%d, want %d/%d", ip.MinPixels, ip.MaxPixels, wantMin, wantMax)
	}
	if m.Params.MinPixels != ip.MinPixels || m.Params.MaxPixels != ip.MaxPixels {
		return fmt.Errorf("params min/max=%d/%d disagrees with image_processor=%d/%d", m.Params.MinPixels, m.Params.MaxPixels, ip.MinPixels, ip.MaxPixels)
	}
	if ip.ProcessorConfigMinPixels != legacyMinPixels || ip.ProcessorConfigMaxPixels != legacyMaxPixels {
		return fmt.Errorf("image_processor processor_config min/max=%d/%d, want %d/%d", ip.ProcessorConfigMinPixels, ip.ProcessorConfigMaxPixels, legacyMinPixels, legacyMaxPixels)
	}
	return nil
}

func validateSourceProcessorConfig(repoRoot string) error {
	path := filepath.Join(repoRoot, filepath.FromSlash(sourceProcessorPC))
	raw, err := os.ReadFile(path)
	if os.IsNotExist(err) {
		return nil
	}
	if err != nil {
		return fmt.Errorf("read source processor_config.json: %w", err)
	}
	var cfg sourceProcessorConfig
	if err := json.Unmarshal(raw, &cfg); err != nil {
		return fmt.Errorf("parse source processor_config.json: %w", err)
	}
	if cfg.ImageProcessor.Size.ShortestEdge != legacyMinPixels || cfg.ImageProcessor.Size.LongestEdge != legacyMaxPixels {
		return fmt.Errorf("source processor_config.json size=%d/%d, want %d/%d", cfg.ImageProcessor.Size.ShortestEdge, cfg.ImageProcessor.Size.LongestEdge, legacyMinPixels, legacyMaxPixels)
	}
	return nil
}

func sha256Hex(data []byte) string {
	sum := sha256.Sum256(data)
	return hex.EncodeToString(sum[:])
}
