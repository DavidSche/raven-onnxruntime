// Command vlm64contractcheck validates the frozen phase64 unified tokenizer
// and preprocessing parity report without ONNX Runtime, Python or model
// weights. When the published tokenizer.json artifact is present locally it
// also rechecks the full 1036-added-token / 69-golden / 1500-fuzz parity set.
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
	fs := flag.NewFlagSet("vlm64contractcheck", flag.ContinueOnError)
	fs.SetOutput(stderr)
	repoRoot := fs.String("repo-root", ".", "repository root")
	if err := fs.Parse(args); err != nil {
		return 2
	}
	if fs.NArg() != 0 {
		fmt.Fprintln(stderr, "usage: vlm64contractcheck [-repo-root PATH]")
		return 2
	}
	stats, err := validateRepo(*repoRoot)
	if err != nil {
		fmt.Fprintf(stderr, "vlm64contractcheck: %v\n", err)
		return 1
	}
	fmt.Fprintf(stdout,
		"vlm64contractcheck: OK tokenizer_added=%d golden=%d fuzz=%d synthetic=%d m1_legacy=%d m1_manifest=%d bicubic=%d smart_golden=%d smart_edge=%d smart_passed=%d cnn=%d real_tokenizer_rechecked=%t report_sha256=%s\n",
		stats.TokenizerAddedTokens, stats.TokenizerGoldenCases, stats.TokenizerFuzzCases,
		stats.SyntheticCases, stats.M1LegacyCases, stats.M1ManifestCases, stats.BicubicCases,
		stats.SmartGoldenCases, stats.SmartEdgeCases, stats.SmartPassed, stats.CNNCases,
		stats.RealTokenizerRechecked, frozenReportSHA256)
	return 0
}
