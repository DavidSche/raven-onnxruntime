// Command runtimecontract evaluates the frozen pure-Go runtime contract gate
// and writes the phase65 evidence report.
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

	"github.com/DavidSche/raven-onnxruntime/tools/vlm_m65/internal/gate"
)

func main() {
	os.Exit(run(os.Args[1:], os.Stdout, os.Stderr))
}

func run(args []string, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("runtimecontract", flag.ContinueOnError)
	fs.SetOutput(stderr)
	repoRoot := fs.String("repo-root", ".", "repository root")
	outPath := fs.String("out", "", "path to write frozen runtime contract report JSON")
	if err := fs.Parse(args); err != nil {
		return 2
	}
	if *outPath == "" || fs.NArg() != 0 {
		fmt.Fprintln(stderr, "usage: runtimecontract -repo-root PATH -out PATH")
		return 2
	}
	root, err := filepath.Abs(*repoRoot)
	if err != nil {
		fmt.Fprintf(stderr, "runtimecontract: resolve repo root: %v\n", err)
		return 1
	}
	report, err := gate.BuildReport(root, time.Now().UTC().Format(time.RFC3339))
	if err != nil {
		fmt.Fprintf(stderr, "runtimecontract: %v\n", err)
		return 1
	}
	var buf bytes.Buffer
	enc := json.NewEncoder(&buf)
	enc.SetEscapeHTML(false)
	enc.SetIndent("", "  ")
	if err := enc.Encode(report); err != nil {
		fmt.Fprintf(stderr, "runtimecontract: encode report: %v\n", err)
		return 1
	}
	if dir := filepath.Dir(*outPath); dir != "." {
		if err := os.MkdirAll(dir, 0o755); err != nil {
			fmt.Fprintf(stderr, "runtimecontract: create output dir: %v\n", err)
			return 1
		}
	}
	if err := os.WriteFile(*outPath, buf.Bytes(), 0o644); err != nil {
		fmt.Fprintf(stderr, "runtimecontract: write report: %v\n", err)
		return 1
	}
	fmt.Fprintf(stdout, "runtimecontract: wrote %s checks=%d/%d sections=%d report_sha256=%s\n",
		*outPath, report.Summary.PassedChecks, report.Summary.TotalChecks,
		report.Summary.Sections, sha256Hex(buf.Bytes()))
	return 0
}

func sha256Hex(raw []byte) string {
	sum := sha256.Sum256(raw)
	return hex.EncodeToString(sum[:])
}
