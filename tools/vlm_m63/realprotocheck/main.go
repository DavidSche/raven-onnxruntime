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
	fs := flag.NewFlagSet("vlm63realprotocheck", flag.ContinueOnError)
	fs.SetOutput(stderr)
	repoRoot := fs.String("repo-root", ".", "repository root")
	if err := fs.Parse(args); err != nil {
		return 2
	}
	if fs.NArg() != 0 {
		fmt.Fprintln(stderr, "usage: vlm63realprotocheck [-repo-root PATH]")
		return 2
	}
	stats, err := validateRepo(*repoRoot)
	if err != nil {
		fmt.Fprintf(stderr, "vlm63realprotocheck: %v\n", err)
		return 1
	}
	fmt.Fprintf(stdout,
		"vlm63realprotocheck: OK cases=%d protocol_tasks=%d count_cases=%d ocr_cases=%d ocr_word_cases=%d syntax_ok_rate=%.6f obj_count_exact_rate=%.6f coordinate_token_match_rate=%.6f count_mae=%.6f box_tp05=%d box_fp05=%d box_fn05=%d ocr_box_tp05=%d gt_sha256=%s report_sha256=%s\n",
		stats.Cases, stats.Tasks, stats.CountCases, stats.OCRCases, stats.OCRWordCases,
		stats.SyntaxOKRate, stats.OBJCountExactRate, stats.CoordinateMatchRate, stats.CountMAE,
		stats.BoxTP05, stats.BoxFP05, stats.BoxFN05, stats.OCRBoxTP05,
		frozenGTSHA256, frozenReportSHA256)
	return 0
}
