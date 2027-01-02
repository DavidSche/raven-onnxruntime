package main

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"time"

	"github.com/DavidSche/raven-onnxruntime/vision/protocoleval"
)

const (
	fixtureSchemaVersion = "m62-vlm-protocol-cases-v1"
	reportTool           = "tools/vlm_m62/protoeval"
	maxFixtureBytes      = 4 << 20
)

type fixtureFile struct {
	SchemaVersion string              `json:"schema_version"`
	Cases         []protocoleval.Case `json:"cases"`
}

type reportFile struct {
	SchemaVersion string `json:"schema_version"`
	Tool          string `json:"tool"`
	GeneratedAt   string `json:"generated_at"`
	Fixture       string `json:"fixture"`
	FixtureSHA256 string `json:"fixture_sha256"`
	protocoleval.Result
}

func main() {
	os.Exit(run(os.Args[1:], os.Stdout, os.Stderr))
}

func run(args []string, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("protoeval", flag.ContinueOnError)
	fs.SetOutput(stderr)
	fixturePath := fs.String("fixture", "", "path to protocol cases JSON")
	outPath := fs.String("out", "", "path to write frozen metrics report JSON")
	if err := fs.Parse(args); err != nil {
		return 2
	}
	if *fixturePath == "" || *outPath == "" || fs.NArg() != 0 {
		fmt.Fprintln(stderr, "usage: protoeval -fixture PATH -out PATH")
		return 2
	}
	raw, err := readLimitedFile(*fixturePath, maxFixtureBytes)
	if err != nil {
		fmt.Fprintf(stderr, "protoeval: read fixture: %v\n", err)
		return 1
	}
	fx, err := decodeFixture(raw)
	if err != nil {
		fmt.Fprintf(stderr, "protoeval: fixture: %v\n", err)
		return 1
	}
	result, err := protocoleval.Evaluate(fx.Cases, protocoleval.DefaultConfig())
	if err != nil {
		fmt.Fprintf(stderr, "protoeval: evaluate: %v\n", err)
		return 1
	}
	sum := sha256.Sum256(raw)
	report := reportFile{
		SchemaVersion: protocoleval.SchemaVersion,
		Tool:          reportTool,
		GeneratedAt:   time.Now().UTC().Format(time.RFC3339),
		Fixture:       filepath.ToSlash(*fixturePath),
		FixtureSHA256: hex.EncodeToString(sum[:]),
		Result:        *result,
	}
	var buf bytes.Buffer
	enc := json.NewEncoder(&buf)
	enc.SetEscapeHTML(false)
	enc.SetIndent("", "  ")
	if err := enc.Encode(report); err != nil {
		fmt.Fprintf(stderr, "protoeval: encode report: %v\n", err)
		return 1
	}
	if dir := filepath.Dir(*outPath); dir != "." {
		if err := os.MkdirAll(dir, 0o755); err != nil {
			fmt.Fprintf(stderr, "protoeval: create output dir: %v\n", err)
			return 1
		}
	}
	if err := os.WriteFile(*outPath, buf.Bytes(), 0o644); err != nil {
		fmt.Fprintf(stderr, "protoeval: write report: %v\n", err)
		return 1
	}
	fmt.Fprintf(stdout, "protoeval: wrote %s cases=%d fixture_sha256=%s\n", *outPath, len(fx.Cases), report.FixtureSHA256)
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

func decodeFixture(raw []byte) (fixtureFile, error) {
	var fx fixtureFile
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&fx); err != nil {
		return fx, err
	}
	if err := dec.Decode(&struct{}{}); !errors.Is(err, io.EOF) {
		return fx, errors.New("trailing data after JSON object")
	}
	if fx.SchemaVersion != fixtureSchemaVersion {
		return fx, fmt.Errorf("schema_version=%q want %q", fx.SchemaVersion, fixtureSchemaVersion)
	}
	if len(fx.Cases) == 0 {
		return fx, errors.New("cases is empty")
	}
	return fx, nil
}
