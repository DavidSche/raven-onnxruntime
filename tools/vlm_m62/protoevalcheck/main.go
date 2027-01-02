package main

import (
	"flag"
	"fmt"
	"io"
	"os"

	"github.com/DavidSche/raven-onnxruntime/vision/protocoleval"
)

const (
	expectedSchema      = protocoleval.SchemaVersion
	expectedTool        = "tools/vlm_m62/protoeval"
	fixtureRelPath      = "tools/vlm_m62/fixtures/protocol_cases.json"
	reportRelPath       = "tools/vlm_m62/out/protocol_metrics.json"
	frozenFixtureBytes  = 4940
	frozenFixtureSHA256 = "f7f9d59b23b1ec3de34cdd2036c2a42fbe1b283474fd11276de77ced827ad69d"
	frozenReportBytes   = 18401
	frozenReportSHA256  = "e3ae8d0a3bebfce1a7b25291f3022a3dbc8b0920b580fb6a96317b989cbb4d2f"
	fixtureSchema       = "m62-vlm-protocol-cases-v1"
	expectedCaseCount   = 11
	maxFrozenFileBytes  = 8 << 20
)

func main() {
	os.Exit(run(os.Args[1:], os.Stdout, os.Stderr))
}

func run(args []string, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("vlm62protoevalcheck", flag.ContinueOnError)
	fs.SetOutput(stderr)
	repoRoot := fs.String("repo-root", ".", "repository root")
	if err := fs.Parse(args); err != nil {
		return 2
	}
	if fs.NArg() != 0 {
		fmt.Fprintln(stderr, "usage: vlm62protoevalcheck [-repo-root PATH]")
		return 2
	}
	stats, err := validateRepo(*repoRoot)
	if err != nil {
		fmt.Fprintf(stderr, "vlm62protoevalcheck: %v\n", err)
		return 1
	}
	fmt.Fprintf(stdout,
		"vlm62protoevalcheck: OK cases=%d tasks=%d syntax_ok_rate=%.6f obj_presence_accuracy=%.6f coordinate_token_match_rate=%.6f count_mae=%.6f ocr_mean_cer=%.6f box_tp05=%d box_fp05=%d box_fn05=%d fixture_sha256=%s report_sha256=%s\n",
		stats.Cases, stats.Tasks, stats.SyntaxOKRate, stats.OBJPresenceAccuracy,
		stats.CoordinateTokenMatchRate, stats.CountMAE, stats.OCRMeanCER,
		stats.BoxTP05, stats.BoxFP05, stats.BoxFN05,
		frozenFixtureSHA256, frozenReportSHA256)
	return 0
}
