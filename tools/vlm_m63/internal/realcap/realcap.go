// Package realcap derives protocol evaluation cases from the frozen
// WeVisOne-VL-2B capability envelope (real model responses) plus ground truth
// resolved from the capability fixture manifest. It is shared by the phase63
// runner and CI checker so both recompute identical evidence.
package realcap

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"sort"
	"strings"

	"github.com/DavidSche/raven-onnxruntime/vision/protocoleval"
)

const (
	GTFixtureSchema = "m63-vlm-real-capability-gt-v1"
	ReportSchema    = "m63-vlm-real-capability-protocol-metrics-v1"
	ReportTool      = "tools/vlm_m63/realproto"

	expectedEnvelopeVersion = "vlm-eval-report-v1"
	expectedEnvelopeSchema  = "m5-capability-v1"
	expectedEnvelopeTool    = "tools/vlm_m5/capability"
	expectedFixturesSchema  = "m5-capability-fixtures-v1"
	expectedManifestSHA256  = "671924b98d4f6452078e2c08802f9340ac5efd7e1a947e78ce5b8ddd1bb75188"
)

// GTFile is the frozen mapping from real capability-envelope cases to ground
// truth sources. It is decoded strictly by DecodeGT.
type GTFile struct {
	SchemaVersion        string   `json:"schema_version"`
	SourceEnvelope       string   `json:"source_envelope"`
	SourceEnvelopeSHA256 string   `json:"source_envelope_sha256"`
	SourceFixtures       string   `json:"source_fixtures"`
	SourceFixturesSHA256 string   `json:"source_fixtures_sha256"`
	Notes                []string `json:"notes,omitempty"`
	Cases                []GTCase `json:"cases"`
}

// GTCase selects one envelope case and declares how its ground truth is
// resolved from the capability fixtures or explicit m1 square geometry.
type GTCase struct {
	ID          string    `json:"id"`
	Task        string    `json:"task"`
	Kind        string    `json:"kind"`
	Section     string    `json:"section,omitempty"`
	FixtureKey  string    `json:"fixture_key,omitempty"`
	ObjectKey   string    `json:"object_key,omitempty"`
	ImageWidth  int       `json:"image_width,omitempty"`
	ImageHeight int       `json:"image_height,omitempty"`
	GTBoxPixels []float64 `json:"gt_box_pixels,omitempty"`
}

type fixtureManifest struct {
	SchemaVersion string                     `json:"schema_version"`
	OCR           map[string]fixtureOCR      `json:"ocr"`
	Refer         map[string]fixtureRefer    `json:"refer"`
	Count         map[string]fixtureCount    `json:"count"`
	Boundary      map[string]fixtureBoundary `json:"boundary"`
}

type fixtureOCR struct {
	File string     `json:"file"`
	W    int        `json:"w"`
	H    int        `json:"h"`
	Text string     `json:"text"`
	Box  [4]float64 `json:"box"`
}

type fixtureRefer struct {
	File    string                `json:"file"`
	W       int                   `json:"w"`
	H       int                   `json:"h"`
	Objects map[string][4]float64 `json:"objects"`
}

type fixtureCount struct {
	File  string `json:"file"`
	W     int    `json:"w"`
	H     int    `json:"h"`
	Count int    `json:"count"`
}

type fixtureBoundary struct {
	File string `json:"file"`
	W    int    `json:"w"`
	H    int    `json:"h"`
}

type envelopeReport struct {
	EnvelopeVersion string         `json:"envelope_version"`
	SchemaVersion   string         `json:"schema_version"`
	Tool            string         `json:"tool"`
	ManifestSHA256  string         `json:"manifest_sha256"`
	Cases           []envelopeCase `json:"cases"`
}

type envelopeCase struct {
	ID               string `json:"id"`
	Category         string `json:"category"`
	Fixture          string `json:"fixture"`
	Response         string `json:"response"`
	ItemCount        int    `json:"item_count"`
	ResponseSyntaxOK bool   `json:"response_syntax_ok"`
}

// WordCase is the per-OCR-case word metric entry in the phase63 report.
type WordCase struct {
	ID string `json:"id"`
	protocoleval.OCRWordResult
}

// WordMetrics aggregates word-level OCR metrics over the real capability OCR
// cases.
type WordMetrics struct {
	OCRWordCases     int        `json:"ocr_word_cases"`
	OCRWordExactRate float64    `json:"ocr_word_exact_rate"`
	OCRWordMeanWER   float64    `json:"ocr_word_mean_wer"`
	Cases            []WordCase `json:"cases"`
}

// Result is the recomputable phase63 evidence payload.
type Result struct {
	protocoleval.Result
	WordMetrics WordMetrics `json:"word_metrics"`
}

// DecodeGT strictly decodes a GT fixture JSON document.
func DecodeGT(raw []byte) (GTFile, error) {
	var gt GTFile
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&gt); err != nil {
		return gt, err
	}
	if err := dec.Decode(&struct{}{}); !errors.Is(err, io.EOF) {
		return gt, errors.New("trailing data after JSON object")
	}
	if gt.SchemaVersion != GTFixtureSchema {
		return gt, fmt.Errorf("schema_version=%q want %q", gt.SchemaVersion, GTFixtureSchema)
	}
	if gt.SourceEnvelope == "" || gt.SourceEnvelopeSHA256 == "" || gt.SourceFixtures == "" || gt.SourceFixturesSHA256 == "" {
		return gt, errors.New("source paths and sha256 fields are required")
	}
	if len(gt.Cases) == 0 {
		return gt, errors.New("cases is empty")
	}
	seen := make(map[string]bool, len(gt.Cases))
	for _, c := range gt.Cases {
		if c.ID == "" || c.Task == "" || c.Kind == "" {
			return gt, fmt.Errorf("invalid gt case %+v", c)
		}
		if seen[c.ID] {
			return gt, fmt.Errorf("duplicate gt case id %q", c.ID)
		}
		seen[c.ID] = true
	}
	return gt, nil
}

// Evaluate validates source hashes, builds cases from the real 2B capability
// envelope, recomputes protocol metrics, and adds word-level OCR metrics.
func Evaluate(envelopeRaw, fixturesRaw, gtRaw []byte) (*Result, error) {
	gt, err := DecodeGT(gtRaw)
	if err != nil {
		return nil, fmt.Errorf("gt fixture: %w", err)
	}
	if err := verifySourceHash("envelope", envelopeRaw, gt.SourceEnvelopeSHA256); err != nil {
		return nil, err
	}
	if err := verifySourceHash("fixtures", fixturesRaw, gt.SourceFixturesSHA256); err != nil {
		return nil, err
	}
	var fx fixtureManifest
	if err := json.Unmarshal(fixturesRaw, &fx); err != nil {
		return nil, fmt.Errorf("fixtures: %w", err)
	}
	if fx.SchemaVersion != expectedFixturesSchema {
		return nil, fmt.Errorf("fixtures schema_version=%q want %q", fx.SchemaVersion, expectedFixturesSchema)
	}
	var env envelopeReport
	if err := json.Unmarshal(envelopeRaw, &env); err != nil {
		return nil, fmt.Errorf("envelope: %w", err)
	}
	if env.EnvelopeVersion != expectedEnvelopeVersion || env.SchemaVersion != expectedEnvelopeSchema || env.Tool != expectedEnvelopeTool {
		return nil, fmt.Errorf("envelope header=%q/%q/%q", env.EnvelopeVersion, env.SchemaVersion, env.Tool)
	}
	if env.ManifestSHA256 != expectedManifestSHA256 {
		return nil, fmt.Errorf("envelope manifest_sha256=%s want %s", env.ManifestSHA256, expectedManifestSHA256)
	}
	envByID := make(map[string]envelopeCase, len(env.Cases))
	for _, c := range env.Cases {
		if _, dup := envByID[c.ID]; dup {
			return nil, fmt.Errorf("duplicate envelope case id %q", c.ID)
		}
		envByID[c.ID] = c
	}

	cases := make([]protocoleval.Case, 0, len(gt.Cases))
	sortedGT := append([]GTCase(nil), gt.Cases...)
	sort.Slice(sortedGT, func(i, j int) bool { return sortedGT[i].ID < sortedGT[j].ID })
	for _, gc := range sortedGT {
		ec, ok := envByID[gc.ID]
		if !ok {
			return nil, fmt.Errorf("envelope missing gt case %q", gc.ID)
		}
		c, err := buildCase(gc, ec, fx)
		if err != nil {
			return nil, fmt.Errorf("case %s: %w", gc.ID, err)
		}
		cases = append(cases, c)
	}
	result, err := protocoleval.Evaluate(cases, protocoleval.DefaultConfig())
	if err != nil {
		return nil, fmt.Errorf("evaluate: %w", err)
	}
	for i, c := range cases {
		if got, want := result.Cases[i].PredCount, envByID[c.ID].ItemCount; got != want {
			return nil, fmt.Errorf("case %s parsed pred_count=%d disagrees with envelope item_count=%d", c.ID, got, want)
		}
	}
	words := WordMetrics{Cases: make([]WordCase, 0, 4)}
	var werSum float64
	var exact int
	for _, c := range cases {
		if !strings.EqualFold(strings.TrimSpace(c.Task), "ocr") {
			continue
		}
		r := protocoleval.EvaluateOCRWords(c.GTText, protocoleval.OCRTextForCase(c))
		words.Cases = append(words.Cases, WordCase{ID: c.ID, OCRWordResult: r})
		werSum += r.WER
		if r.Exact {
			exact++
		}
	}
	words.OCRWordCases = len(words.Cases)
	if words.OCRWordCases > 0 {
		words.OCRWordExactRate = float64(exact) / float64(words.OCRWordCases)
		words.OCRWordMeanWER = werSum / float64(words.OCRWordCases)
	}
	return &Result{Result: *result, WordMetrics: words}, nil
}

func verifySourceHash(name string, raw []byte, want string) error {
	sum := sha256.Sum256(raw)
	got := hex.EncodeToString(sum[:])
	if got != want {
		return fmt.Errorf("%s sha256=%s want %s", name, got, want)
	}
	return nil
}

func buildCase(gc GTCase, ec envelopeCase, fx fixtureManifest) (protocoleval.Case, error) {
	c := protocoleval.Case{
		ID:       gc.ID,
		Task:     gc.Task,
		Response: ec.Response,
	}
	switch gc.Kind {
	case "fixture_ocr":
		if gc.Section != "ocr" {
			return c, fmt.Errorf("kind fixture_ocr section=%q", gc.Section)
		}
		f, ok := fx.OCR[gc.FixtureKey]
		if !ok {
			return c, fmt.Errorf("ocr fixture %q missing", gc.FixtureKey)
		}
		if err := checkFixtureFile(ec, f.File); err != nil {
			return c, err
		}
		box, err := normalizeBox(f.Box, f.W, f.H)
		if err != nil {
			return c, err
		}
		c.ImageWidth, c.ImageHeight = f.W, f.H
		c.GTCount = 1
		c.GTText = f.Text
		c.GTBoxes = []protocoleval.GTBox{{Box: box, Label: f.Text, Text: f.Text}}
		return c, nil
	case "fixture_refer_object":
		if gc.Section != "refer" {
			return c, fmt.Errorf("kind fixture_refer_object section=%q", gc.Section)
		}
		f, ok := fx.Refer[gc.FixtureKey]
		if !ok {
			return c, fmt.Errorf("refer fixture %q missing", gc.FixtureKey)
		}
		if err := checkFixtureFile(ec, f.File); err != nil {
			return c, err
		}
		pix, ok := f.Objects[gc.ObjectKey]
		if !ok {
			return c, fmt.Errorf("refer object %q missing in %q", gc.ObjectKey, gc.FixtureKey)
		}
		box, err := normalizeBox(pix, f.W, f.H)
		if err != nil {
			return c, err
		}
		c.ImageWidth, c.ImageHeight = f.W, f.H
		c.GTCount = 1
		c.GTBoxes = []protocoleval.GTBox{{Box: box, Label: gc.ObjectKey}}
		return c, nil
	case "fixture_count":
		if gc.Section != "count" {
			return c, fmt.Errorf("kind fixture_count section=%q", gc.Section)
		}
		f, ok := fx.Count[gc.FixtureKey]
		if !ok {
			return c, fmt.Errorf("count fixture %q missing", gc.FixtureKey)
		}
		if err := checkFixtureFile(ec, f.File); err != nil {
			return c, err
		}
		c.ImageWidth, c.ImageHeight = f.W, f.H
		c.GTCount = f.Count
		return c, nil
	case "fixture_boundary_blank":
		if gc.Section != "boundary" {
			return c, fmt.Errorf("kind fixture_boundary_blank section=%q", gc.Section)
		}
		f, ok := fx.Boundary[gc.FixtureKey]
		if !ok {
			return c, fmt.Errorf("boundary fixture %q missing", gc.FixtureKey)
		}
		if err := checkFixtureFile(ec, f.File); err != nil {
			return c, err
		}
		c.ImageWidth, c.ImageHeight = f.W, f.H
		c.GTCount = 0
		return c, nil
	case "m1_square":
		if len(gc.GTBoxPixels) != 4 {
			return c, fmt.Errorf("m1_square gt_box_pixels=%v want 4 values", gc.GTBoxPixels)
		}
		if gc.ImageWidth <= 0 || gc.ImageHeight <= 0 {
			return c, fmt.Errorf("m1_square image size=%dx%d", gc.ImageWidth, gc.ImageHeight)
		}
		box, err := normalizeBox([4]float64{gc.GTBoxPixels[0], gc.GTBoxPixels[1], gc.GTBoxPixels[2], gc.GTBoxPixels[3]}, gc.ImageWidth, gc.ImageHeight)
		if err != nil {
			return c, err
		}
		if !strings.HasSuffix(strings.ReplaceAll(ec.Fixture, "\\", "/"), "square_1to1_1obj.png") {
			return c, fmt.Errorf("envelope fixture=%q is not square_1to1_1obj.png", ec.Fixture)
		}
		c.ImageWidth, c.ImageHeight = gc.ImageWidth, gc.ImageHeight
		c.GTCount = 1
		c.GTBoxes = []protocoleval.GTBox{{Box: box, Label: "object"}}
		return c, nil
	default:
		return c, errUnknownKind(gc.Kind)
	}
}

func errUnknownKind(kind string) error {
	return fmt.Errorf("unknown kind %q", kind)
}

func checkFixtureFile(ec envelopeCase, file string) error {
	if file == "" {
		return errors.New("fixture manifest file is empty")
	}
	if strings.ReplaceAll(ec.Fixture, "\\", "/") != file {
		return fmt.Errorf("envelope fixture=%q does not match manifest file=%q", ec.Fixture, file)
	}
	return nil
}

func normalizeBox(pix [4]float64, w, h int) ([4]float64, error) {
	var out [4]float64
	if w <= 0 || h <= 0 {
		return out, fmt.Errorf("invalid image size %dx%d", w, h)
	}
	for _, v := range pix {
		if math.IsNaN(v) || math.IsInf(v, 0) {
			return out, fmt.Errorf("non-finite box value %v", v)
		}
	}
	if pix[0] < 0 || pix[1] < 0 || pix[2] > float64(w) || pix[3] > float64(h) || pix[2] <= pix[0] || pix[3] <= pix[1] {
		return out, fmt.Errorf("box pixels %v invalid for %dx%d", pix, w, h)
	}
	out = [4]float64{pix[0] / float64(w), pix[1] / float64(h), pix[2] / float64(w), pix[3] / float64(h)}
	return out, nil
}
