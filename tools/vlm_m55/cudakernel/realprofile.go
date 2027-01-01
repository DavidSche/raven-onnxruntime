package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"image"
	_ "image/png"
	"os"
	"path/filepath"
	"strings"

	"github.com/DavidSche/raven-onnxruntime/vision/vlm"
)

type profileShapeMap map[string][]int

type profileArgs struct {
	OpName          string            `json:"op_name"`
	Provider        string            `json:"provider"`
	InputTypeShape  []profileShapeMap `json:"input_type_shape"`
	OutputTypeShape []profileShapeMap `json:"output_type_shape"`
}

type profileEvent struct {
	Name string      `json:"name"`
	Cat  string      `json:"cat"`
	Ph   string      `json:"ph"`
	Dur  float64     `json:"dur"`
	Args profileArgs `json:"args"`
}

func shapeOf(m profileShapeMap) (tensorShape, error) {
	if len(m) != 1 {
		return tensorShape{}, fmt.Errorf("shape map has %d dtypes", len(m))
	}
	for dtype, dims := range m {
		cp := make([]int, len(dims))
		copy(cp, dims)
		return tensorShape{DType: dtype, Shape: cp}, nil
	}
	return tensorShape{}, errors.New("empty shape map")
}

func sameInts(a, b []int) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

func isShape5(s tensorShape, dims ...int) bool {
	return len(s.Shape) == 5 && sameInts(s.Shape, dims)
}

func isPVMatMulEvent(ev profileEvent) bool {
	if ev.Args.OpName != "MatMul" || len(ev.Args.InputTypeShape) < 2 || len(ev.Args.OutputTypeShape) < 1 {
		return false
	}
	in0, err0 := shapeOf(ev.Args.InputTypeShape[0])
	in1, err1 := shapeOf(ev.Args.InputTypeShape[1])
	out, err2 := shapeOf(ev.Args.OutputTypeShape[0])
	if err0 != nil || err1 != nil || err2 != nil {
		return false
	}
	if len(in0.Shape) != 5 || len(in1.Shape) != 5 || len(out.Shape) != 5 {
		return false
	}
	return in0.Shape[0] == 1 && in0.Shape[1] == 8 && in0.Shape[2] == 2 && in0.Shape[3] == 260 &&
		in1.Shape[0] == 1 && in1.Shape[1] == 8 && in1.Shape[2] == 1 && in1.Shape[4] == 128 &&
		in0.Shape[4] == in1.Shape[3] && out.Shape[0] == 1 && out.Shape[1] == 8 && out.Shape[2] == 2 &&
		out.Shape[3] == 260 && out.Shape[4] == 128
}

func parseRealProfile(path string) (realProfileRow, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return realProfileRow{}, err
	}
	var events []profileEvent
	if err := json.Unmarshal(raw, &events); err != nil {
		return realProfileRow{}, fmt.Errorf("decode profile %s: %w", path, err)
	}
	row := realProfileRow{DecoderProfileBytes: len(raw), DecoderProfileEvents: len(events)}
	var foundSoft, foundFused, foundPV bool
	for _, ev := range events {
		if ev.Cat != "Node" || ev.Ph != "X" {
			continue
		}
		switch {
		case ev.Args.OpName == "Softmax":
			in, err := shapeOf(ev.Args.InputTypeShape[0])
			if err != nil {
				return row, fmt.Errorf("softmax shape: %w", err)
			}
			out, err := shapeOf(ev.Args.OutputTypeShape[0])
			if err != nil {
				return row, fmt.Errorf("softmax out shape: %w", err)
			}
			if len(in.Shape) == 5 && in.Shape[0] == 1 && in.Shape[1] == 8 && in.Shape[2] == 2 && in.Shape[3] == 260 && sameInts(in.Shape, out.Shape) {
				row.SoftmaxNodeCount++
				row.SoftmaxInputShape = in
				row.SoftmaxTotalDurUS += ev.Dur
				foundSoft = true
			}
		case ev.Args.OpName == "FusedMatMul":
			if len(ev.Args.InputTypeShape) < 2 || len(ev.Args.OutputTypeShape) < 1 {
				continue
			}
			in0, err0 := shapeOf(ev.Args.InputTypeShape[0])
			in1, err1 := shapeOf(ev.Args.InputTypeShape[1])
			out, err2 := shapeOf(ev.Args.OutputTypeShape[0])
			if err0 != nil || err1 != nil || err2 != nil {
				continue
			}
			if len(in0.Shape) == 5 && len(in1.Shape) == 5 && len(out.Shape) == 5 && in0.Shape[0] == 1 && in0.Shape[1] == 8 && in0.Shape[2] == 2 && in0.Shape[3] == 260 && in0.Shape[4] == 128 && in1.Shape[1] == 8 && in1.Shape[2] == 1 && in1.Shape[4] == 128 && out.Shape[3] == 260 && out.Shape[4] == in1.Shape[3] {
				row.FusedMatMulNodeCount++
				row.FusedMatMulQShape = in0
				row.FusedMatMulKShape = in1
				row.FusedMatMulOutputShape = out
				row.FusedMatMulTotalDurUS += ev.Dur
				foundFused = true
			}
		case isPVMatMulEvent(ev):
			in0, _ := shapeOf(ev.Args.InputTypeShape[0])
			in1, _ := shapeOf(ev.Args.InputTypeShape[1])
			out, _ := shapeOf(ev.Args.OutputTypeShape[0])
			row.PVMatMulNodeCount++
			row.PVMatMulPShape = in0
			row.PVMatMulVShape = in1
			row.PVMatMulOutputShape = out
			row.PVMatMulTotalDurUS += ev.Dur
			foundPV = true
		}
	}
	if !foundSoft || !foundFused || !foundPV {
		return row, fmt.Errorf("profile %s missing target nodes: softmax=%v fused=%v pv=%v", path, foundSoft, foundFused, foundPV)
	}
	if row.SoftmaxNodeCount != expectedLayerNodes || row.FusedMatMulNodeCount != expectedLayerNodes || row.PVMatMulNodeCount != expectedLayerNodes {
		return row, fmt.Errorf("profile %s node counts softmax=%d fused=%d pv=%d want %d", path, row.SoftmaxNodeCount, row.FusedMatMulNodeCount, row.PVMatMulNodeCount, expectedLayerNodes)
	}
	return row, nil
}

func pickDecoderProfile(dir string) (string, error) {
	entries, err := os.ReadDir(dir)
	if err != nil {
		return "", err
	}
	sortNames := make([]string, 0, len(entries))
	for _, e := range entries {
		if !e.IsDir() && strings.HasSuffix(e.Name(), ".json") && strings.Contains(e.Name(), "decoder") {
			sortNames = append(sortNames, filepath.Join(dir, e.Name()))
		}
	}
	if len(sortNames) == 0 {
		return "", fmt.Errorf("no decoder profile JSON files in %s", dir)
	}
	matches := make([]string, 0, 1)
	for _, p := range sortNames {
		raw, err := os.ReadFile(p)
		if err != nil {
			return "", err
		}
		var events []profileEvent
		if err := json.Unmarshal(raw, &events); err != nil {
			continue
		}
		for _, ev := range events {
			if ev.Cat == "Node" && ev.Args.OpName == "FusedMatMul" {
				matches = append(matches, p)
				break
			}
		}
	}
	if len(matches) != 1 {
		return "", fmt.Errorf("expected exactly one decoder profile in %s, found %d (%v)", dir, len(matches), matches)
	}
	return matches[0], nil
}

func loadGoldenPrompt(path string) (string, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return "", err
	}
	if sha256Bytes(raw) != goldenSHA256 || len(raw) != 336271 {
		return "", fmt.Errorf("golden json sha/bytes=%s/%d want %s/336271", sha256Bytes(raw), len(raw), goldenSHA256)
	}
	var doc struct {
		Cases []struct {
			ID       string `json:"id"`
			ChatText string `json:"chat_text"`
		} `json:"cases"`
	}
	if err := json.Unmarshal(raw, &doc); err != nil {
		return "", fmt.Errorf("decode golden: %w", err)
	}
	for _, c := range doc.Cases {
		if c.ID == goldenCaseID {
			if c.ChatText == "" {
				return "", errors.New("golden chat_text empty")
			}
			return c.ChatText, nil
		}
	}
	return "", fmt.Errorf("golden case %q not found", goldenCaseID)
}

func verifyRealArtifacts(opts options) (realModelEvidence, string, image.Image, error) {
	var ev realModelEvidence
	manifest, err := sha256File(filepath.Join(opts.modelDir, "manifest.json"))
	if err != nil {
		return ev, "", nil, fmt.Errorf("manifest: %w", err)
	}
	ev.Manifest = manifest
	ev.ManifestVerified = manifest.SHA256 == realManifestSHA256 && manifest.Bytes == realManifestBytes
	if !ev.ManifestVerified {
		return ev, "", nil, fmt.Errorf("manifest sha/bytes=%s/%d want %s/%d", manifest.SHA256, manifest.Bytes, realManifestSHA256, realManifestBytes)
	}
	decoder, err := sha256File(filepath.Join(opts.modelDir, "fp16", "decoder.onnx"))
	if err != nil {
		return ev, "", nil, fmt.Errorf("decoder: %w", err)
	}
	ev.Decoder = decoder
	ev.DecoderVerified = decoder.SHA256 == realDecoderSHA256 && decoder.Bytes == realDecoderBytes
	if !ev.DecoderVerified {
		return ev, "", nil, fmt.Errorf("decoder sha/bytes=%s/%d want %s/%d", decoder.SHA256, decoder.Bytes, realDecoderSHA256, realDecoderBytes)
	}
	fixtureHash, err := sha256File(opts.fixture)
	if err != nil {
		return ev, "", nil, fmt.Errorf("fixture: %w", err)
	}
	ev.Fixture = fixtureHash
	ev.FixtureVerified = fixtureHash.SHA256 == fixtureSHA256 && fixtureHash.Bytes == fixtureBytes
	if !ev.FixtureVerified {
		return ev, "", nil, fmt.Errorf("fixture sha/bytes=%s/%d want %s/%d", fixtureHash.SHA256, fixtureHash.Bytes, fixtureSHA256, fixtureBytes)
	}
	goldenHash, err := sha256File(opts.golden)
	if err != nil {
		return ev, "", nil, fmt.Errorf("golden: %w", err)
	}
	ev.GoldenJSON = goldenHash
	ev.GoldenVerified = goldenHash.SHA256 == goldenSHA256 && goldenHash.Bytes == 336271
	if !ev.GoldenVerified {
		return ev, "", nil, fmt.Errorf("golden sha/bytes=%s/%d want %s/336271", goldenHash.SHA256, goldenHash.Bytes, goldenSHA256)
	}
	ev.ModelDir = filepath.ToSlash(opts.modelDir)
	ev.ModelFamily = realModelFamily
	ev.ModelRevision = realModelRevision
	ev.GoldenCaseID = goldenCaseID
	ev.ExpectedPrompt = expectedPromptTokens
	ev.ExpectedImageTokens = expectedImageTokens
	prompt, err := loadGoldenPrompt(opts.golden)
	if err != nil {
		return ev, "", nil, err
	}
	f, err := os.Open(opts.fixture)
	if err != nil {
		return ev, "", nil, err
	}
	img, _, err := image.Decode(f)
	closeErr := f.Close()
	if err != nil {
		return ev, "", nil, fmt.Errorf("decode fixture: %w", err)
	}
	if closeErr != nil {
		return ev, "", nil, fmt.Errorf("close fixture: %w", closeErr)
	}
	return ev, prompt, img, nil
}

func runRealProfileStage(opts options) (realModelEvidence, error) {
	ev, prompt, img, err := verifyRealArtifacts(opts)
	if err != nil {
		return ev, err
	}
	profileRoot, err := os.MkdirTemp("", "cudakernel-profile-")
	if err != nil {
		return ev, fmt.Errorf("create profile temp dir: %w", err)
	}
	cleanupPending := true
	defer func() {
		if cleanupPending {
			_ = os.RemoveAll(profileRoot)
		}
	}()
	cfg := vlm.DefaultConfig()
	cfg.ModelDir = opts.modelDir
	cfg.OnnxRuntimeLibPath = opts.ortLib
	cfg.Policy = vlm.ExecutionRequireGPU
	cfg.Variant = "fp16"
	cfg.PrefillChunkTokens = 8192
	eng, err := vlm.New(cfg)
	if err != nil {
		return ev, fmt.Errorf("open real 2b engine: %w", err)
	}
	defer func() { _ = eng.Destroy() }()
	ctx := context.Background()
	rows := make([]realProfileRow, 0, len(realModelMaxNew))
	for _, mn := range realModelMaxNew {
		runDir := filepath.Join(profileRoot, fmt.Sprintf("max%d", mn))
		if err := os.MkdirAll(runDir, 0o755); err != nil {
			return ev, err
		}
		eng.SetBenchmarkProfilePrefix(filepath.Join(runDir, "p"))
		req := vlm.Request{Prompt: prompt, MaxNewTokens: mn, Temperature: 0}
		diag, err := eng.BenchmarkPrefillDiagnostics(ctx, img, req, []int{0}, nil)
		eng.SetBenchmarkProfilePrefix("")
		if err != nil {
			return ev, fmt.Errorf("real diagnostics max_new_tokens=%d: %w", mn, err)
		}
		profilePath, err := pickDecoderProfile(runDir)
		if err != nil {
			return ev, fmt.Errorf("max_new_tokens=%d: %w", mn, err)
		}
		row, err := parseRealProfile(profilePath)
		if err != nil {
			return ev, fmt.Errorf("max_new_tokens=%d: %w", mn, err)
		}
		row.MaxNewTokens = mn
		row.KVStorageLen = diag.KVStorageLen
		if len(diag.AttentionMaskLengths) == 0 {
			return ev, fmt.Errorf("max_new_tokens=%d: no attention mask length", mn)
		}
		row.AttentionMaskLength = diag.AttentionMaskLengths[len(diag.AttentionMaskLengths)-1]
		row.PromptTokens = diag.PromptTokens
		row.ImageTokens = diag.ImageTokens
		if len(ev.Profiles) == 0 {
			ev.ObservedPrompt = diag.PromptTokens
			ev.ObservedImageTokens = diag.ImageTokens
		}
		rows = append(rows, row)
		// Remove this run's profiles immediately to keep temp disk usage small.
		if err := os.RemoveAll(runDir); err != nil {
			return ev, fmt.Errorf("remove profile run dir: %w", err)
		}
	}
	ev.Profiles = rows
	if err := os.RemoveAll(profileRoot); err != nil {
		return ev, fmt.Errorf("remove profile temp root: %w", err)
	}
	cleanupPending = false
	ev.ProfileDirRemoved = true
	return ev, nil
}
