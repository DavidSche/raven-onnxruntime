// Command realproto recomputes protocol metrics over the real WeVisOne-VL-2B
// capability responses frozen in tools/vlm_m5/out/m7_capability_envelope.json,
// resolving ground truth from tools/vlm_m5/capability/fixtures.json and the
// phase63 GT mapping fixture.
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

	"github.com/DavidSche/raven-onnxruntime/tools/vlm_m63/internal/realcap"
)

const (
	maxInputBytes = 64 << 20
)

func main() {
	os.Exit(run(os.Args[1:], os.Stdout, os.Stderr))
}

func run(args []string, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("realproto", flag.ContinueOnError)
	fs.SetOutput(stderr)
	envelopePath := fs.String("envelope", "", "path to frozen m5 capability envelope JSON")
	fixturesPath := fs.String("fixtures", "", "path to frozen m5 capability fixtures JSON")
	gtPath := fs.String("gt", "", "path to phase63 GT mapping JSON")
	outPath := fs.String("out", "", "path to write frozen metrics report JSON")
	if err := fs.Parse(args); err != nil {
		return 2
	}
	if *envelopePath == "" || *fixturesPath == "" || *gtPath == "" || *outPath == "" || fs.NArg() != 0 {
		fmt.Fprintln(stderr, "usage: realproto -envelope PATH -fixtures PATH -gt PATH -out PATH")
		return 2
	}
	envelopeRaw, err := readLimitedFile(*envelopePath, maxInputBytes)
	if err != nil {
		fmt.Fprintf(stderr, "realproto: read envelope: %v\n", err)
		return 1
	}
	fixturesRaw, err := readLimitedFile(*fixturesPath, maxInputBytes)
	if err != nil {
		fmt.Fprintf(stderr, "realproto: read fixtures: %v\n", err)
		return 1
	}
	gtRaw, err := readLimitedFile(*gtPath, maxInputBytes)
	if err != nil {
		fmt.Fprintf(stderr, "realproto: read gt: %v\n", err)
		return 1
	}
	result, err := realcap.Evaluate(envelopeRaw, fixturesRaw, gtRaw)
	if err != nil {
		fmt.Fprintf(stderr, "realproto: evaluate: %v\n", err)
		return 1
	}
	envelopeSHA := sha256Hex(envelopeRaw)
	fixturesSHA := sha256Hex(fixturesRaw)
	gtSHA := sha256Hex(gtRaw)
	clean := func(p string) string { return filepath.ToSlash(filepath.Clean(p)) }
	report := realcap.ReportFile{
		SchemaVersion:        realcap.ReportSchema,
		Tool:                 realcap.ReportTool,
		GeneratedAt:          time.Now().UTC().Format(time.RFC3339),
		SourceEnvelope:       clean(*envelopePath),
		SourceEnvelopeSHA256: envelopeSHA,
		SourceFixtures:       clean(*fixturesPath),
		SourceFixturesSHA256: fixturesSHA,
		GT:                   clean(*gtPath),
		GTSHA256:             gtSHA,
		Result:               *result,
	}
	var buf bytes.Buffer
	enc := json.NewEncoder(&buf)
	enc.SetEscapeHTML(false)
	enc.SetIndent("", "  ")
	if err := enc.Encode(report); err != nil {
		fmt.Fprintf(stderr, "realproto: encode report: %v\n", err)
		return 1
	}
	if dir := filepath.Dir(*outPath); dir != "." {
		if err := os.MkdirAll(dir, 0o755); err != nil {
			fmt.Fprintf(stderr, "realproto: create output dir: %v\n", err)
			return 1
		}
	}
	if err := os.WriteFile(*outPath, buf.Bytes(), 0o644); err != nil {
		fmt.Fprintf(stderr, "realproto: write report: %v\n", err)
		return 1
	}
	fmt.Fprintf(stdout, "realproto: wrote %s cases=%d ocr_word_cases=%d envelope_sha256=%s fixtures_sha256=%s gt_sha256=%s report_sha256=%s\n",
		*outPath, result.Summary.Cases, result.WordMetrics.OCRWordCases,
		envelopeSHA, fixturesSHA, gtSHA, sha256Hex(buf.Bytes()))
	return 0
}

func readLimitedFile(path string, maxBytes int64) ([]byte, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	raw, err := io.ReadAll(io.LimitReader(f, maxBytes+1))
	if err != nil {
		return nil, err
	}
	if int64(len(raw)) > maxBytes {
		return nil, fmt.Errorf("file exceeds %d bytes", maxBytes)
	}
	return raw, nil
}

func sha256Hex(raw []byte) string {
	sum := sha256.Sum256(raw)
	return hex.EncodeToString(sum[:])
}
