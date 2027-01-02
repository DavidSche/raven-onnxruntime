// Command vlm66ocrprotocheck validates the frozen phase66 extended OCR protocol
// metrics report without ONNX Runtime, Python, GPU, or model weights. It checks
// frozen fixture/report bytes and SHA-256, decodes strictly, recomputes every
// metric through vision/protocoleval, and rejects semantic drift.
package main

import (
	"flag"
	"fmt"
	"io"
	"os"
)

func main() {
	os.Exit(run(os.Args[1:], os.Stdout, os.Stderr))
}

func run(args []string, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("vlm66ocrprotocheck", flag.ContinueOnError)
	fs.SetOutput(stderr)
	repoRoot := fs.String("repo-root", ".", "repository root")
	if err := fs.Parse(args); err != nil {
		return 2
	}
	if fs.NArg() != 0 {
		fmt.Fprintln(stderr, "usage: vlm66ocrprotocheck [-repo-root PATH]")
		return 2
	}
	stats, err := validateRepo(*repoRoot)
	if err != nil {
		fmt.Fprintf(stderr, "vlm66ocrprotocheck: %v\n", err)
		return 1
	}
	fmt.Fprintf(stdout,
		"vlm66ocrprotocheck: OK cases=%d regs_gt=%d regs_pred=%d polygon05=%d/%d/%d polygon075=%d/%d/%d box05=%d/%d/%d box075=%d/%d/%d order_exact=%d line_exact=%d word_modes=%d fixture_sha256=%s report_sha256=%s\n",
		stats.Cases, stats.GTRegionCount, stats.PredRegionCount,
		stats.PolygonTP05, stats.PolygonFP05, stats.PolygonFN05,
		stats.PolygonTP075, stats.PolygonFP075, stats.PolygonFN075,
		stats.BoxTP05, stats.BoxFP05, stats.BoxFN05,
		stats.BoxTP075, stats.BoxFP075, stats.BoxFN075,
		stats.OrderExactCases, stats.LineExactLines, stats.WordModes,
		stats.FixtureSHA256, stats.ReportSHA256)
	return 0
}
