package main

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"image"
	_ "image/png"
	"io"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/DavidSche/raven-onnxruntime/vision/qwen3vl"
	"github.com/DavidSche/raven-onnxruntime/vision/vlm"
)

type artifactSpec struct {
	ModelDir               string
	ManifestSHA            string
	ManifestBytes          int
	ModelFamily            string
	ModelRevision          string
	WeightsSHA             string
	PublishedActiveVariant string
	RuntimeVariant         string
	GraphContractVersion   string
	VisionGraphSHA         string
	VisionGraphBytes       int64
	EmbedGraphSHA          string
	EmbedGraphBytes        int64
	DecoderGraphSHA        string
	DecoderGraphBytes      int64
	VisionDataBytes        int64
	EmbedDataBytes         int64
	DecoderDataBytes       int64
}

type fixtureSpec struct {
	ID              string
	Path            string
	SHA             string
	Bytes           int
	Width           int
	Height          int
	Task            string
	SystemPrompt    string
	UserPrompt      string
	MaxNewTokens    int
	Temperature     int
	PromptTokens    int
	ImageTokens     int
	GeneratedTokens int
	PrefillChunks   int
	FinishReason    string
	TokenSHA        string
	TextSHA         string
}

var spec4B = artifactSpec{
	ModelDir: model4BDirDefault, ManifestSHA: manifest4BSHA, ManifestBytes: manifest4BBytes,
	ModelFamily: model4BFamily, ModelRevision: model4BRevision, WeightsSHA: weights4BSHA,
	PublishedActiveVariant: activeVariant4B, RuntimeVariant: variantFP16, GraphContractVersion: graphContract3,
	VisionGraphSHA: visionGraph4BSHA, VisionGraphBytes: visionGraph4BBytes,
	EmbedGraphSHA: embedGraph4BSHA, EmbedGraphBytes: embedGraph4BBytes,
	DecoderGraphSHA: decoderGraph4BSHA, DecoderGraphBytes: decoderGraph4BBytes,
	VisionDataBytes: visionData4BBytes, EmbedDataBytes: embedData4BBytes, DecoderDataBytes: decoderData4BBytes,
}

var smallSpec = fixtureSpec{
	ID: smallFixtureID, Path: smallFixturePath, SHA: smallFixtureSHA, Bytes: smallFixtureBytes,
	Width: smallFixtureWidth, Height: smallFixtureHeight, Task: smallTask,
	SystemPrompt: systemPrompt, UserPrompt: imagePrompt, MaxNewTokens: imageMaxNew, Temperature: temperatureReq,
	PromptTokens: smallPromptTokens, ImageTokens: smallImageTokens, GeneratedTokens: smallGenTokens,
	PrefillChunks: smallPrefillChunks, FinishReason: smallFinishReason,
	TokenSHA: smallTokenSHA, TextSHA: smallTextSHA,
}

var squareSpec = fixtureSpec{
	ID: squareFixtureID, Path: squareFixturePath, SHA: squareFixtureSHA, Bytes: squareFixtureBytes,
	Width: squareWidth, Height: squareHeight, Task: smallTask,
	SystemPrompt: systemPrompt, UserPrompt: imagePrompt, MaxNewTokens: imageMaxNew, Temperature: temperatureReq,
	PromptTokens: 160, ImageTokens: 144, GeneratedTokens: 16, PrefillChunks: 1, FinishReason: "max_new_tokens",
	TokenSHA: "970b407114497d1e01866ca6568d74babd483cfbaecc7d5753e907b24b3b1a78",
	TextSHA:  "911bf6e68d2b4cfaeb7be5b6c85f9d842d08ff8b5925246cd5160319fde0eebe",
}

var wideSpec = fixtureSpec{
	ID: wideFixtureID, Path: wideFixturePath, SHA: wideFixtureSHA, Bytes: wideFixtureBytes,
	Width: wideWidth, Height: wideHeight, Task: smallTask,
	SystemPrompt: systemPrompt, UserPrompt: imagePrompt, MaxNewTokens: imageMaxNew, Temperature: temperatureReq,
	PromptTokens: 216, ImageTokens: 200, GeneratedTokens: 16, PrefillChunks: 1, FinishReason: "max_new_tokens",
	TokenSHA: "70defaa7f726a345f20100bb2af23b9516f5351009375d7ac2df2777fa91f152",
	TextSHA:  "be5c9f110062e68d620398b1a8b967ca8c5828be199083e81cca9f8567e02954",
}

var multiSpec = fixtureSpec{
	ID: multiFixtureID, Path: multiFixturePath, SHA: multiFixtureSHA, Bytes: multiFixtureBytes,
	Width: multiWidth, Height: multiHeight, Task: smallTask,
	SystemPrompt: systemPrompt, UserPrompt: imagePrompt, MaxNewTokens: imageMaxNew, Temperature: temperatureReq,
	PromptTokens: 241, ImageTokens: 225, GeneratedTokens: 16, PrefillChunks: 1, FinishReason: "max_new_tokens",
	TokenSHA: "5c0e113ec153b3a6bde22a0cffa62aa18678329c36c620389435b48c7f8d1067",
	TextSHA:  "49704baa72dc509efe60002ebc9623f80ac1b084c50e97a614d707bbaf8db18b",
}

var textOnlySpec = fixtureSpec{
	ID: textOnlyFixtureID, Path: "", SHA: "", Bytes: 0, Width: 0, Height: 0, Task: textOnlyTask,
	SystemPrompt: systemPrompt, UserPrompt: textOnlyPrompt, MaxNewTokens: textOnlyMaxNew, Temperature: temperatureReq,
	PromptTokens: 15, ImageTokens: 0, GeneratedTokens: 2, PrefillChunks: 1, FinishReason: "stop",
	TokenSHA: "4041f155f5ec673cea96a1a4921867242c467ee65efb51c66fdb9f80eda91c7c",
	TextSHA:  "603d1bfe9c73dcb1414baf0660fc7aa9d94832f09a77ba9e0e3295afbd9f96ca",
}

var allFixtureSpecs = []fixtureSpec{smallSpec, squareSpec, wideSpec, multiSpec, textOnlySpec}

func lookupFixtureSpec(id string) (fixtureSpec, bool) {
	for _, s := range allFixtureSpecs {
		if s.ID == id {
			return s, true
		}
	}
	return fixtureSpec{}, false
}

func expectedTokensForSpec(spec fixtureSpec) []int {
	switch spec.ID {
	case smallFixtureID:
		return expectedSmallTokens
	case squareFixtureID:
		return expectedSquareTokens
	case wideFixtureID:
		return expectedWideTokens
	case multiFixtureID:
		return expectedMultiTokens
	case textOnlyFixtureID:
		return expectedTextOnlyTokens
	default:
		return nil
	}
}

func sha256Hex(raw []byte) string {
	sum := sha256.Sum256(raw)
	return hex.EncodeToString(sum[:])
}

func sha256File(path string) (string, error) {
	f, err := os.Open(path)
	if err != nil {
		return "", err
	}
	defer f.Close()
	h := sha256.New()
	if _, err := io.Copy(h, f); err != nil {
		return "", err
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}

func fileSize(path string) (int64, error) {
	info, err := os.Stat(path)
	if err != nil {
		return 0, err
	}
	return info.Size(), nil
}

func hashTokenIDs(ids []int) string {
	raw, err := json.Marshal(ids)
	if err != nil {
		return ""
	}
	return sha256Hex(raw)
}

func round6(v float64) float64 {
	r := math.Round(v*1e6) / 1e6
	if r == 0 {
		return 0
	}
	return r
}

func finitePositive(v float64) bool {
	return !math.IsNaN(v) && !math.IsInf(v, 0) && v > 0
}

func finiteNonNeg(v float64) bool {
	return !math.IsNaN(v) && !math.IsInf(v, 0) && v >= 0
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

func verifyArtifact(modelDir string, spec artifactSpec) (artifactRecord, error) {
	manifestPath := filepath.Join(modelDir, "manifest.json")
	raw, err := os.ReadFile(manifestPath)
	if err != nil {
		return artifactRecord{}, fmt.Errorf("read manifest %s: %w", manifestPath, err)
	}
	if len(raw) != spec.ManifestBytes {
		return artifactRecord{}, fmt.Errorf("manifest bytes=%d want %d", len(raw), spec.ManifestBytes)
	}
	if got := sha256Hex(raw); got != spec.ManifestSHA {
		return artifactRecord{}, fmt.Errorf("manifest sha256=%s want %s", got, spec.ManifestSHA)
	}
	var m manifestCheck
	if err := json.Unmarshal(raw, &m); err != nil {
		return artifactRecord{}, fmt.Errorf("parse manifest: %w", err)
	}
	if m.VLM.ModelFamily != spec.ModelFamily || m.VLM.ModelRevision != spec.ModelRevision ||
		m.VLM.WeightsSHA256 != spec.WeightsSHA || strconv.Itoa(m.VLM.GraphContractVersion) != spec.GraphContractVersion ||
		m.VLM.Quantization.ActiveVariant != spec.PublishedActiveVariant {
		return artifactRecord{}, fmt.Errorf("manifest fields mismatch for %s", spec.ModelDir)
	}
	graphs := []struct {
		rel       string
		wantSHA   string
		wantBytes int64
		hashFile  bool
	}{
		{"fp16/vision.onnx", spec.VisionGraphSHA, spec.VisionGraphBytes, true},
		{"fp16/embed_tokens.onnx", spec.EmbedGraphSHA, spec.EmbedGraphBytes, true},
		{"fp16/decoder.onnx", spec.DecoderGraphSHA, spec.DecoderGraphBytes, true},
		{"fp16/vision.onnx.data", "", spec.VisionDataBytes, false},
		{"fp16/embed_tokens.onnx.data", "", spec.EmbedDataBytes, false},
		{"fp16/decoder.onnx.data", "", spec.DecoderDataBytes, false},
	}
	for _, g := range graphs {
		full := filepath.Join(modelDir, filepath.FromSlash(g.rel))
		size, err := fileSize(full)
		if err != nil {
			return artifactRecord{}, fmt.Errorf("stat %s: %w", g.rel, err)
		}
		if size != g.wantBytes {
			return artifactRecord{}, fmt.Errorf("%s bytes=%d want %d", g.rel, size, g.wantBytes)
		}
		if g.hashFile {
			got, err := sha256File(full)
			if err != nil {
				return artifactRecord{}, fmt.Errorf("hash %s: %w", g.rel, err)
			}
			if got != g.wantSHA {
				return artifactRecord{}, fmt.Errorf("%s sha256=%s want %s", g.rel, got, g.wantSHA)
			}
		}
	}
	displayDir := filepath.ToSlash(filepath.Clean(modelDir))
	return artifactRecord{
		ModelDir:               displayDir,
		ManifestPath:           filepath.ToSlash(filepath.Join(displayDir, "manifest.json")),
		ManifestSHA256:         spec.ManifestSHA,
		ManifestBytes:          spec.ManifestBytes,
		ModelFamily:            spec.ModelFamily,
		ModelRevision:          spec.ModelRevision,
		WeightsSHA256:          spec.WeightsSHA,
		PublishedActiveVariant: spec.PublishedActiveVariant,
		RuntimeVariant:         spec.RuntimeVariant,
		GraphContractVersion:   spec.GraphContractVersion,
		VisionGraphSHA256:      spec.VisionGraphSHA,
		VisionGraphBytes:       spec.VisionGraphBytes,
		EmbedGraphSHA256:       spec.EmbedGraphSHA,
		EmbedGraphBytes:        spec.EmbedGraphBytes,
		DecoderGraphSHA256:     spec.DecoderGraphSHA,
		DecoderGraphBytes:      spec.DecoderGraphBytes,
		VisionDataBytes:        spec.VisionDataBytes,
		EmbedDataBytes:         spec.EmbedDataBytes,
		DecoderDataBytes:       spec.DecoderDataBytes,
	}, nil
}

func verifyFixture(spec fixtureSpec) (fixtureRecord, error) {
	rec := fixtureRecord{
		ID:              spec.ID,
		Path:            spec.Path,
		SHA256:          spec.SHA,
		Bytes:           spec.Bytes,
		Width:           spec.Width,
		Height:          spec.Height,
		Task:            spec.Task,
		SystemPrompt:    spec.SystemPrompt,
		UserPrompt:      spec.UserPrompt,
		MaxNewTokens:    spec.MaxNewTokens,
		Temperature:     spec.Temperature,
		PromptTokens:    spec.PromptTokens,
		ImageTokens:     spec.ImageTokens,
		GeneratedTokens: spec.GeneratedTokens,
		PrefillChunks:   spec.PrefillChunks,
		FinishReason:    spec.FinishReason,
		TokenIDsSHA256:  spec.TokenSHA,
		TextSHA256:      spec.TextSHA,
	}
	if spec.Path == "" {
		if spec.SHA != "" || spec.Bytes != 0 || spec.Width != 0 || spec.Height != 0 || spec.ImageTokens != 0 {
			return fixtureRecord{}, fmt.Errorf("text-only fixture %s must not carry image fields", spec.ID)
		}
		return rec, nil
	}
	raw, err := os.ReadFile(spec.Path)
	if err != nil {
		return fixtureRecord{}, fmt.Errorf("read fixture %s: %w", spec.Path, err)
	}
	if len(raw) != spec.Bytes {
		return fixtureRecord{}, fmt.Errorf("fixture %s bytes=%d want %d", spec.ID, len(raw), spec.Bytes)
	}
	if got := sha256Hex(raw); got != spec.SHA {
		return fixtureRecord{}, fmt.Errorf("fixture %s sha256=%s want %s", spec.ID, got, spec.SHA)
	}
	img, _, err := image.Decode(bytes.NewReader(raw))
	if err != nil {
		return fixtureRecord{}, fmt.Errorf("decode fixture %s: %w", spec.ID, err)
	}
	b := img.Bounds()
	if b.Dx() != spec.Width || b.Dy() != spec.Height {
		return fixtureRecord{}, fmt.Errorf("fixture %s dimensions=%dx%d want %dx%d", spec.ID, b.Dx(), b.Dy(), spec.Width, spec.Height)
	}
	return rec, nil
}

func loadFixtureImage(spec fixtureSpec) (image.Image, error) {
	if spec.Path == "" {
		return nil, nil
	}
	f, err := os.Open(spec.Path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	img, _, err := image.Decode(f)
	if err != nil {
		return nil, fmt.Errorf("decode %s: %w", spec.Path, err)
	}
	return img, nil
}

func collectHostInfo() (hostRecord, error) {
	smPath, err := exec.LookPath("nvidia-smi")
	if err != nil {
		return hostRecord{}, fmt.Errorf("nvidia-smi not found: %w", err)
	}
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	out, err := exec.CommandContext(ctx, smPath, "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader,nounits").Output()
	if err != nil {
		return hostRecord{}, fmt.Errorf("query gpu: %w", err)
	}
	line := strings.TrimSpace(strings.Split(strings.TrimSpace(string(out)), "\n")[0])
	parts := strings.Split(line, ",")
	if len(parts) < 3 {
		return hostRecord{}, fmt.Errorf("unexpected nvidia-smi output %q", line)
	}
	total, err := strconv.Atoi(strings.TrimSpace(parts[1]))
	if err != nil {
		return hostRecord{}, fmt.Errorf("parse gpu total %q: %w", strings.TrimSpace(parts[1]), err)
	}
	return hostRecord{
		OS:            runtime.GOOS,
		Arch:          runtime.GOARCH,
		GoVersion:     runtime.Version(),
		NumCPU:        runtime.NumCPU(),
		GPUName:       strings.TrimSpace(parts[0]),
		GPUDriver:     strings.TrimSpace(parts[2]),
		GPUTotalMiB:   total,
		NvidiaSMIPath: smPath,
	}, nil
}

func queryGPUUsedMiB() (int, error) {
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	out, err := exec.CommandContext(ctx, "nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits").Output()
	if err != nil {
		return 0, err
	}
	line := strings.TrimSpace(strings.Split(strings.TrimSpace(string(out)), "\n")[0])
	v, err := strconv.Atoi(line)
	if err != nil {
		return 0, fmt.Errorf("parse gpu used %q: %w", line, err)
	}
	return v, nil
}

type gpuSampleResult struct {
	PeakMiB int
	Samples int
	Err     string
}

type gpuSampler struct {
	interval time.Duration
	stopCh   chan struct{}
	doneCh   chan struct{}
	mu       sync.Mutex
	peak     int
	samples  int
	errMsg   string
}

func startGPUSampler(intervalMS int) *gpuSampler {
	s := &gpuSampler{
		interval: time.Duration(intervalMS) * time.Millisecond,
		stopCh:   make(chan struct{}),
		doneCh:   make(chan struct{}),
	}
	go func() {
		defer close(s.doneCh)
		ticker := time.NewTicker(s.interval)
		defer ticker.Stop()
		query := func() {
			used, err := queryGPUUsedMiB()
			s.mu.Lock()
			defer s.mu.Unlock()
			if err != nil {
				s.errMsg = err.Error()
				return
			}
			if used > s.peak {
				s.peak = used
			}
			s.samples++
		}
		query()
		for {
			select {
			case <-s.stopCh:
				query()
				return
			case <-ticker.C:
				query()
			}
		}
	}()
	return s
}

func (s *gpuSampler) stop() gpuSampleResult {
	close(s.stopCh)
	<-s.doneCh
	s.mu.Lock()
	defer s.mu.Unlock()
	return gpuSampleResult{PeakMiB: s.peak, Samples: s.samples, Err: s.errMsg}
}

func executionFromInfo(info vlm.ExecutionInfo) executionRecord {
	return executionRecord{
		Policy:               string(info.Policy),
		Provider:             info.Provider,
		ORTReportedVersion:   info.ORTReportedVersion,
		CUDAInitialized:      info.CUDAInitialized,
		StrictEP:             info.StrictEP,
		VisionProvider:       info.VisionProvider,
		EmbedProvider:        info.EmbedProvider,
		DecoderProvider:      info.DecoderProvider,
		MaskProvider:         info.MaskProvider,
		MaskDecodeChunkSize:  info.MaskDecodeChunkSize,
		FallbackReason:       info.FallbackReason,
		ModelArtifactID:      info.ModelArtifactID,
		GraphContractVersion: info.GraphContractVersion,
		Variant:              info.Variant,
		ActivationDType:      info.ActivationDType,
	}
}

func newChatEngine(modelDir, ortLib string) (*qwen3vl.Engine, error) {
	cfg := qwen3vl.DefaultConfig()
	cfg.ModelDir = modelDir
	cfg.OnnxRuntimeLibPath = ortLib
	cfg.Policy = vlm.ExecutionRequireGPU
	cfg.Variant = variantFP16
	cfg.PrefillChunkTokens = 1024
	cfg.SystemPrompt = systemPrompt
	cfg.MaxTextLen = 8192
	cfg.MaxNewTokens = 64
	cfg.SkipFileHashVerify = false
	return qwen3vl.New(cfg)
}

func runChatCall(ctx context.Context, eng *qwen3vl.Engine, img image.Image, prompt string, maxNew int, index int, caseID string, spec fixtureSpec) callRecord {
	start := time.Now()
	gen, err := eng.Chat(ctx, img, qwen3vl.ChatRequest{
		UserPrompt: prompt,
		Generation: vlm.Request{MaxNewTokens: maxNew, Temperature: temperatureReq},
	})
	elapsedMS := round6(float64(time.Since(start).Microseconds()) / 1000.0)
	if err != nil {
		return callRecord{
			Index:     index,
			CaseID:    caseID,
			LatencyMS: elapsedMS,
			TokenIDs:  []int{},
			Error:     err.Error(),
		}
	}
	if gen == nil {
		return callRecord{
			Index:     index,
			CaseID:    caseID,
			LatencyMS: elapsedMS,
			TokenIDs:  []int{},
			Error:     "chat returned nil result",
		}
	}
	tokenIDs := append(make([]int, 0, len(gen.TokenIDs)), gen.TokenIDs...)
	call := callRecord{
		Index:           index,
		CaseID:          caseID,
		LatencyMS:       elapsedMS,
		PrefillMS:       round6(float64(gen.Usage.PrefillDuration.Microseconds()) / 1000.0),
		DecodeMS:        round6(float64(gen.Usage.DecodeDuration.Microseconds()) / 1000.0),
		PromptTokens:    gen.Usage.PromptTokens,
		ImageTokens:     gen.Usage.ImageTokens,
		GeneratedTokens: gen.Usage.GeneratedTokens,
		PrefillChunks:   gen.Usage.PrefillChunks,
		FinishReason:    string(gen.FinishReason),
		TokenIDs:        tokenIDs,
		TokenCount:      len(tokenIDs),
		TokenIDsSHA256:  hashTokenIDs(tokenIDs),
		Text:            gen.Text,
		TextSHA256:      sha256Hex([]byte(gen.Text)),
	}
	if gen.Usage.GeneratedTokens > 0 && gen.Usage.DecodeDuration > 0 {
		call.DecodeTokensPerSecond = round6(float64(gen.Usage.GeneratedTokens) / gen.Usage.DecodeDuration.Seconds())
	}
	if spec.ID != "" {
		call.ExactExpected = callFieldsMatch(call, spec)
	}
	return call
}

func callFieldsMatch(c callRecord, spec fixtureSpec) bool {
	if c.Error != "" || spec.TokenSHA == "" || spec.GeneratedTokens <= 0 {
		return false
	}
	tokens := expectedTokensForSpec(spec)
	if c.TokenCount != len(c.TokenIDs) || !sameInts(c.TokenIDs, tokens) || len(c.TokenIDs) != spec.GeneratedTokens {
		return false
	}
	if c.TokenIDsSHA256 != spec.TokenSHA || c.TokenIDsSHA256 != hashTokenIDs(c.TokenIDs) {
		return false
	}
	if c.TextSHA256 != sha256Hex([]byte(c.Text)) || c.TextSHA256 != spec.TextSHA {
		return false
	}
	return c.PromptTokens == spec.PromptTokens &&
		c.ImageTokens == spec.ImageTokens &&
		c.GeneratedTokens == spec.GeneratedTokens &&
		c.PrefillChunks == spec.PrefillChunks &&
		c.FinishReason == spec.FinishReason &&
		finitePositive(c.LatencyMS) &&
		finiteNonNeg(c.PrefillMS) &&
		finiteNonNeg(c.DecodeMS) &&
		finitePositive(c.DecodeTokensPerSecond)
}

func deriveLatency(calls []callRecord) latencyRecord {
	n := len(calls)
	out := latencyRecord{Count: n}
	if n == 0 {
		return out
	}
	lat := make([]float64, 0, n)
	sum := 0.0
	tpsSum := 0.0
	for _, c := range calls {
		lat = append(lat, c.LatencyMS)
		sum += c.LatencyMS
		tpsSum += c.DecodeTokensPerSecond
	}
	sorted := append([]float64(nil), lat...)
	for i := 1; i < len(sorted); i++ {
		for j := i; j > 0 && sorted[j] < sorted[j-1]; j-- {
			sorted[j], sorted[j-1] = sorted[j-1], sorted[j]
		}
	}
	quant := func(p float64) float64 {
		idx := int(math.Ceil(p*float64(n))) - 1
		if idx < 0 {
			idx = 0
		}
		if idx >= n {
			idx = n - 1
		}
		return sorted[idx]
	}
	out.MinMS = round6(sorted[0])
	out.P50MS = round6(quant(0.50))
	out.P90MS = round6(quant(0.90))
	out.P95MS = round6(quant(0.95))
	out.P99MS = round6(quant(0.99))
	out.MaxMS = round6(sorted[n-1])
	out.MeanMS = round6(sum / float64(n))
	out.TotalMS = round6(sum)
	out.P95OverP50 = round6(out.P95MS / out.P50MS)
	out.DecodeTokensPerSecondMean = round6(tpsSum / float64(n))
	return out
}

func baselineMean(calls []callRecord) float64 {
	if len(calls) == 0 {
		return 0
	}
	sum := 0.0
	for _, c := range calls {
		sum += c.LatencyMS
	}
	return round6(sum / float64(len(calls)))
}
