// Command vlmcontract evaluates the frozen tokenizer and image preprocessing
// parity contracts and writes the unified phase64 evidence report.
package main

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"time"

	"github.com/DavidSche/raven-onnxruntime/tools/vlm_m64/internal/parity"
)

func main() {
	os.Exit(run(os.Args[1:], os.Stdout, os.Stderr))
}

func run(args []string, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("vlmcontract", flag.ContinueOnError)
	fs.SetOutput(stderr)
	repoRoot := fs.String("repo-root", ".", "repository root")
	tokenizerPath := fs.String("tokenizer", "", "path to real tokenizer.json (default: <repo-root>/models/vlm/wevisone-vl-2b-onnx/tokenizer.json)")
	outPath := fs.String("out", "", "path to write frozen parity report JSON")
	if err := fs.Parse(args); err != nil {
		return 2
	}
	if *outPath == "" || fs.NArg() != 0 {
		fmt.Fprintln(stderr, "usage: vlmcontract -repo-root PATH [-tokenizer PATH] -out PATH")
		return 2
	}
	root, err := filepath.Abs(*repoRoot)
	if err != nil {
		fmt.Fprintf(stderr, "vlmcontract: resolve repo root: %v\n", err)
		return 1
	}
	tokPath := *tokenizerPath
	if tokPath == "" {
		tokPath = filepath.Join(root, "models", "vlm", "wevisone-vl-2b-onnx", "tokenizer.json")
	} else if !filepath.IsAbs(tokPath) {
		tokPath = filepath.Join(root, tokPath)
	}
	report, err := parity.BuildReport(root, tokPath, time.Now().UTC().Format(time.RFC3339))
	if err != nil {
		fmt.Fprintf(stderr, "vlmcontract: %v\n", err)
		return 1
	}
	var buf bytes.Buffer
	enc := json.NewEncoder(&buf)
	enc.SetEscapeHTML(false)
	enc.SetIndent("", "  ")
	if err := enc.Encode(report); err != nil {
		fmt.Fprintf(stderr, "vlmcontract: encode report: %v\n", err)
		return 1
	}
	if dir := filepath.Dir(*outPath); dir != "." {
		if err := os.MkdirAll(dir, 0o755); err != nil {
			fmt.Fprintf(stderr, "vlmcontract: create output dir: %v\n", err)
			return 1
		}
	}
	if err := os.WriteFile(*outPath, buf.Bytes(), 0o644); err != nil {
		fmt.Fprintf(stderr, "vlmcontract: write report: %v\n", err)
		return 1
	}
	pre := report.Preprocess
	preCases := pre.M1LegacyProcess.Cases + pre.M1ManifestProcess.Cases + pre.BicubicResize.Cases + pre.SmartResize.Passed + pre.CNN.Cases
	fmt.Fprintf(stdout, "vlmcontract: wrote %s tokenizer_added=%d tokenizer_cases=%d fuzz_cases=%d synthetic_cases=%d preprocess_cases=%d report_sha256=%s\n",
		*outPath, report.Tokenizer.Real.AddedTokenChecks, report.Tokenizer.Real.GoldenCases,
		report.Tokenizer.Real.FuzzCases, report.Tokenizer.Synthetic.GoldenCases, preCases, sha256Hex(buf.Bytes()))
	return 0
}

func sha256Hex(raw []byte) string {
	sum := sha256.Sum256(raw)
	return hex.EncodeToString(sum[:])
}
