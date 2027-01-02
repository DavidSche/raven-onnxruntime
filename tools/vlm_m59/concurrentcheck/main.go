package main

import (
	"errors"
	"flag"
	"fmt"
	"os"
	"strings"
)

const (
	checkerPrefix = "vlm59concurrentcheck:"

	reportSHA256    = "d61652a5b96c03899940bc7f132b856fcf3236ce7320201e292a5de97435c8e1"
	reportBytes     = 49252
	gateTotalExpect = 18

	sourceManifestSchema   = "phase59-qwen3vl-4b-concurrency-cancellation-source-manifest-v1"
	sourceManifestRoots    = "vision/vlm,tools/vlm_m59"
	sourceManifestSuffixes = ".go,.py"
	sourceManifestAgg      = "fc7a5df07d72841a5c28fd21d4608af967ce3395121c50946325c518409fe722"
	sourceManifestFiles    = 79
	sourceManifestLines    = 25659
	sourceManifestSHA      = "8d1a0d7425c6642902f61c1609de6e47de36a404cc126b9b1a11f68041848924"
	sourceManifestBytes    = 7839
)

func main() {
	if err := runCLI(os.Args[1:]); err != nil {
		fmt.Fprintf(os.Stderr, "%s %v\n", checkerPrefix, err)
		os.Exit(1)
	}
}

func runCLI(args []string) error {
	fs := flag.NewFlagSet("vlm59concurrentcheck", flag.ContinueOnError)
	reportPath := fs.String("report", "", "path to frozen Phase 59 report")
	expectedSHA := fs.String("expected-sha256", "", "expected SHA-256 of frozen report")
	sourceManifestPath := fs.String("source-manifest", "", "path to frozen Phase 59 source manifest")
	repoRoot := fs.String("repo-root", ".", "repository root")
	manifestPath := fs.String("manifest", "", "optional path to published Qwen3-VL-4B manifest.json")
	manifest2BPath := fs.String("manifest-2b", "", "optional path to published WeVisOne-VL-2B manifest.json")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if fs.NArg() != 0 {
		return fmt.Errorf("unexpected positional args: %v", fs.Args())
	}
	if *reportPath == "" || *expectedSHA == "" || *sourceManifestPath == "" {
		return errors.New("-report, -expected-sha256, and -source-manifest are required")
	}
	if !isHex64(*expectedSHA) {
		return fmt.Errorf("invalid -expected-sha256 %q", *expectedSHA)
	}
	if *expectedSHA != reportSHA256 {
		return fmt.Errorf("expected-sha256 %s does not match checker constant %s", *expectedSHA, reportSHA256)
	}
	rawReport, err := os.ReadFile(*reportPath)
	if err != nil {
		return fmt.Errorf("read report: %w", err)
	}
	rep, err := validateReport(rawReport, *expectedSHA)
	if err != nil {
		return fmt.Errorf("report validation failed: %w", err)
	}
	rawManifest, err := os.ReadFile(*sourceManifestPath)
	if err != nil {
		return fmt.Errorf("read source manifest: %w", err)
	}
	if err := validateSourceManifest(rawManifest, *repoRoot); err != nil {
		return fmt.Errorf("source manifest validation failed: %w", err)
	}
	if *manifestPath != "" {
		rawModelManifest, err := os.ReadFile(*manifestPath)
		if err != nil {
			return fmt.Errorf("read model manifest: %w", err)
		}
		if err := validateModelManifest(rawModelManifest, rep); err != nil {
			return fmt.Errorf("model manifest validation failed: %w", err)
		}
	}
	if *manifest2BPath != "" {
		rawModelManifest2B, err := os.ReadFile(*manifest2BPath)
		if err != nil {
			return fmt.Errorf("read model manifest 2B: %w", err)
		}
		if err := validateModelManifest2B(rawModelManifest2B); err != nil {
			return fmt.Errorf("model manifest 2B validation failed: %w", err)
		}
	}
	fmt.Printf("%s OK schema=%s Gates=%d/%d report_sha256=%s source_manifest_aggregate=%s\n",
		checkerPrefix, rep.Schema, rep.GatePassed, rep.GateTotal, reportSHA256, sourceManifestAgg)
	return nil
}

func isHex64(s string) bool {
	if len(s) != 64 {
		return false
	}
	for i := 0; i < len(s); i++ {
		c := s[i]
		if (c < '0' || c > '9') && (c < 'a' || c > 'f') {
			return false
		}
	}
	return true
}

func countSourceLines(raw []byte) int {
	if len(raw) == 0 {
		return 0
	}
	n := 0
	for _, b := range raw {
		if b == '\n' {
			n++
		}
	}
	if raw[len(raw)-1] != '\n' {
		n++
	}
	return n
}

func stringsTrimSuffix(s, suffix string) string {
	return strings.TrimSuffix(s, suffix)
}
