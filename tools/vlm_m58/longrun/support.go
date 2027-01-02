package main

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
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
	"time"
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
	Query           string
	SystemPrompt    string
	UserPrompt      string
	MaxNewTokens    int
	Temperature     int
	PromptTokens    int
	ImageTokens     int
	GeneratedTokens int
	PrefillChunks   int
	FinishReason    string
	ItemCount       int
	TokenSHA        string
	TextSHA         string
}

var spec2B = artifactSpec{
	ModelDir:               model2BDirDefault,
	ManifestSHA:            manifest2BSHA,
	ManifestBytes:          manifest2BBytes,
	ModelFamily:            model2BFamily,
	ModelRevision:          model2BRevision,
	WeightsSHA:             weights2BSHA,
	PublishedActiveVariant: activeVariant2B,
	RuntimeVariant:         variantFP16,
	GraphContractVersion:   graphContract3,
	VisionGraphSHA:         visionGraph2BSHA,
	VisionGraphBytes:       visionGraph2BBytes,
	EmbedGraphSHA:          embedGraph2BSHA,
	EmbedGraphBytes:        embedGraph2BBytes,
	DecoderGraphSHA:        decoderGraph2BSHA,
	DecoderGraphBytes:      decoderGraph2BBytes,
	VisionDataBytes:        visionData2BBytes,
	EmbedDataBytes:         embedData2BBytes,
	DecoderDataBytes:       decoderData2BBytes,
}

var spec4B = artifactSpec{
	ModelDir:               model4BDirDefault,
	ManifestSHA:            manifest4BSHA,
	ManifestBytes:          manifest4BBytes,
	ModelFamily:            model4BFamily,
	ModelRevision:          model4BRevision,
	WeightsSHA:             weights4BSHA,
	PublishedActiveVariant: activeVariant4B,
	RuntimeVariant:         variantFP16,
	GraphContractVersion:   graphContract3,
	VisionGraphSHA:         visionGraph4BSHA,
	VisionGraphBytes:       visionGraph4BBytes,
	EmbedGraphSHA:          embedGraph4BSHA,
	EmbedGraphBytes:        embedGraph4BBytes,
	DecoderGraphSHA:        decoderGraph4BSHA,
	DecoderGraphBytes:      decoderGraph4BBytes,
	VisionDataBytes:        visionData4BBytes,
	EmbedDataBytes:         embedData4BBytes,
	DecoderDataBytes:       decoderData4BBytes,
}

var detectSpec = fixtureSpec{
	ID:              detectFixtureID,
	Path:            detectFixturePath,
	SHA:             detectFixtureSHA,
	Bytes:           detectFixtureBytes,
	Width:           detectFixtureWidth,
	Height:          detectFixtureHeight,
	Task:            detectTask,
	Query:           detectQuery,
	MaxNewTokens:    detectMaxNew,
	Temperature:     temperatureReq,
	PromptTokens:    detectPromptTokens,
	ImageTokens:     detectImageTokens,
	GeneratedTokens: detectGenTokens,
	PrefillChunks:   detectPrefillChunks,
	FinishReason:    detectFinishReason,
	ItemCount:       detectItemCount,
	TokenSHA:        detectTokenSHA,
	TextSHA:         detectTextSHA,
}

var chatSpec = fixtureSpec{
	ID:              chatFixtureID,
	Path:            chatFixturePath,
	SHA:             chatFixtureSHA,
	Bytes:           chatFixtureBytes,
	Width:           chatFixtureWidth,
	Height:          chatFixtureHeight,
	Task:            chatTask,
	SystemPrompt:    "",
	UserPrompt:      chatUserPrompt,
	MaxNewTokens:    chatMaxNew,
	Temperature:     temperatureReq,
	PromptTokens:    chatPromptTokens,
	ImageTokens:     chatImageTokens,
	GeneratedTokens: chatGenTokens,
	PrefillChunks:   chatPrefillChunks,
	FinishReason:    chatFinishReason,
	ItemCount:       chatItemCount,
	TokenSHA:        chatTokenSHA,
	TextSHA:         "",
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

func round3(v float64) float64 {
	r := math.Round(v*1000) / 1000
	if r == 0 {
		return 0
	}
	return r
}

func round6(v float64) float64 {
	r := math.Round(v*1e6) / 1e6
	if r == 0 {
		return 0
	}
	return r
}

func bytesToMiB(v uint64) float64 {
	return float64(v) / (1024 * 1024)
}

func signedMiBDelta(a, b uint64) float64 {
	return round3((float64(a) - float64(b)) / (1024 * 1024))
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

func verifyFixture(path string, spec fixtureSpec) (fixtureRecord, error) {
	raw, err := os.ReadFile(path)
	if err != nil {
		return fixtureRecord{}, fmt.Errorf("read fixture %s: %w", path, err)
	}
	if len(raw) != spec.Bytes {
		return fixtureRecord{}, fmt.Errorf("fixture bytes=%d want %d", len(raw), spec.Bytes)
	}
	if got := sha256Hex(raw); got != spec.SHA {
		return fixtureRecord{}, fmt.Errorf("fixture sha256=%s want %s", got, spec.SHA)
	}
	img, _, err := image.Decode(bytes.NewReader(raw))
	if err != nil {
		return fixtureRecord{}, fmt.Errorf("decode fixture: %w", err)
	}
	b := img.Bounds()
	if b.Dx() != spec.Width || b.Dy() != spec.Height {
		return fixtureRecord{}, fmt.Errorf("fixture dimensions=%dx%d want %dx%d", b.Dx(), b.Dy(), spec.Width, spec.Height)
	}
	return fixtureRecord{
		ID:              spec.ID,
		Path:            spec.Path,
		SHA256:          spec.SHA,
		Bytes:           spec.Bytes,
		Width:           spec.Width,
		Height:          spec.Height,
		Task:            spec.Task,
		Query:           spec.Query,
		SystemPrompt:    spec.SystemPrompt,
		UserPrompt:      spec.UserPrompt,
		MaxNewTokens:    spec.MaxNewTokens,
		Temperature:     spec.Temperature,
		PromptTokens:    spec.PromptTokens,
		ImageTokens:     spec.ImageTokens,
		GeneratedTokens: spec.GeneratedTokens,
		PrefillChunks:   spec.PrefillChunks,
		FinishReason:    spec.FinishReason,
		ItemCount:       spec.ItemCount,
		TokenIDsSHA256:  spec.TokenSHA,
		TextSHA256:      spec.TextSHA,
	}, nil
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

func sampleGPUForCommand(ctx context.Context, cmd *exec.Cmd) (gpuMemorySample, error) {
	idle, err := queryGPUUsedMiB()
	if err != nil {
		return gpuMemorySample{}, fmt.Errorf("idle gpu query: %w", err)
	}
	if err := cmd.Start(); err != nil {
		return gpuMemorySample{}, fmt.Errorf("start child: %w", err)
	}
	s := gpuMemorySample{IdleBeforeMiB: idle, ChildStartMiB: idle, SampledPeakMiB: idle}
	if used, qerr := queryGPUUsedMiB(); qerr == nil {
		s.ChildStartMiB = used
		if used > s.SampledPeakMiB {
			s.SampledPeakMiB = used
		}
		s.Samples++
	}
	done := make(chan error, 1)
	go func() { done <- cmd.Wait() }()
	ticker := time.NewTicker(gpuPollIntervalMS * time.Millisecond)
	defer ticker.Stop()
	for {
		select {
		case werr := <-done:
			if used, qerr := queryGPUUsedMiB(); qerr == nil {
				s.PostExitMiB = used
				if used > s.SampledPeakMiB {
					s.SampledPeakMiB = used
				}
				s.Samples++
			} else {
				s.Err = qerr.Error()
			}
			if werr != nil {
				return s, werr
			}
			if s.Samples == 0 {
				s.Err = "no gpu samples collected"
				return s, errors.New("no gpu samples collected")
			}
			return s, nil
		case <-ticker.C:
			if used, qerr := queryGPUUsedMiB(); qerr == nil {
				if used > s.SampledPeakMiB {
					s.SampledPeakMiB = used
				}
				s.Samples++
			} else {
				s.Err = qerr.Error()
			}
		case <-ctx.Done():
			_ = cmd.Process.Kill()
			<-done
			s.Err = ctx.Err().Error()
			return s, ctx.Err()
		}
	}
}

func runChildScenario(ctx context.Context, scenarioID, modelDir, ortLib, fixturePath, workDir string) (gpuMemorySample, *childScenarioResult, error) {
	outPath := filepath.Join(workDir, scenarioID+".json")
	exe, err := os.Executable()
	if err != nil {
		return gpuMemorySample{}, nil, fmt.Errorf("os.Executable: %w", err)
	}
	cmd := exec.CommandContext(ctx, exe,
		"-child-scenario", scenarioID,
		"-child-model", modelDir,
		"-child-ort-lib", ortLib,
		"-child-fixture", fixturePath,
		"-child-out", outPath,
	)
	var stdout, stderr bytes.Buffer
	cmd.Stdout = &stdout
	cmd.Stderr = &stderr
	sample, runErr := sampleGPUForCommand(ctx, cmd)
	if runErr != nil {
		return sample, nil, fmt.Errorf("child %s failed: %w stdout=%q stderr=%q", scenarioID, runErr, stdout.String(), stderr.String())
	}
	raw, err := os.ReadFile(outPath)
	if err != nil {
		return sample, nil, fmt.Errorf("read child result %s: %w stderr=%q", scenarioID, err, stderr.String())
	}
	var wrap childWrapper
	if err := json.Unmarshal(raw, &wrap); err != nil {
		return sample, nil, fmt.Errorf("decode child result %s: %w", scenarioID, err)
	}
	if wrap.Error != "" {
		return sample, wrap.Scenario, fmt.Errorf("child %s reported error: %s", scenarioID, wrap.Error)
	}
	if wrap.Scenario == nil {
		return sample, nil, fmt.Errorf("child %s returned no scenario", scenarioID)
	}
	if wrap.Scenario.ID != scenarioID {
		return sample, wrap.Scenario, fmt.Errorf("child scenario id=%q want %q", wrap.Scenario.ID, scenarioID)
	}
	return sample, wrap.Scenario, nil
}

func snapshotFromCounters(c processCounters, calls int, gpuUsed int) snapshotRecord {
	return snapshotRecord{
		CallsCompleted:  calls,
		WorkingSetBytes: c.WorkingSetBytes,
		WorkingSetMiB:   round3(bytesToMiB(c.WorkingSetBytes)),
		PagefileBytes:   c.PagefileBytes,
		PagefileMiB:     round3(bytesToMiB(c.PagefileBytes)),
		PageFaultCount:  c.PageFaultCount,
		HandleCount:     c.HandleCount,
		GPUUsedMiB:      gpuUsed,
	}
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

func deriveResource(child *childScenarioResult) resourceRecord {
	checkpoints := append([]snapshotRecord(nil), child.Checkpoints...)
	minWS, maxWS := uint64(math.MaxUint64), uint64(0)
	minPF, maxPF := uint64(math.MaxUint64), uint64(0)
	for _, c := range checkpoints {
		if c.WorkingSetBytes < minWS {
			minWS = c.WorkingSetBytes
		}
		if c.WorkingSetBytes > maxWS {
			maxWS = c.WorkingSetBytes
		}
		if c.PagefileBytes < minPF {
			minPF = c.PagefileBytes
		}
		if c.PagefileBytes > maxPF {
			maxPF = c.PagefileBytes
		}
	}
	if len(checkpoints) == 0 {
		minWS, maxWS, minPF, maxPF = 0, 0, 0, 0
	}
	peak := child.ProcessPeak
	return resourceRecord{
		ProcessSampleIntervalMS:          procPollInterval,
		ProcessSamples:                   peak.Samples,
		PeakWorkingSetBytes:              peak.PeakWorkingSetBytes,
		PeakWorkingSetMiB:                round3(bytesToMiB(peak.PeakWorkingSetBytes)),
		PeakPagefileBytes:                peak.PeakPagefileBytes,
		PeakPagefileMiB:                  round3(bytesToMiB(peak.PeakPagefileBytes)),
		PageFaultCount:                   peak.PageFaultCount,
		AfterLoad:                        child.AfterLoad,
		PostRun:                          child.PostRun,
		PostDestroy:                      child.PostDestroy,
		Checkpoints:                      checkpoints,
		PostRunGrowthWorkingSetMiB:       signedMiBDelta(child.PostRun.WorkingSetBytes, child.AfterLoad.WorkingSetBytes),
		PostRunGrowthPagefileMiB:         signedMiBDelta(child.PostRun.PagefileBytes, child.AfterLoad.PagefileBytes),
		PostDestroyResidualWorkingSetMiB: signedMiBDelta(child.PostDestroy.WorkingSetBytes, child.AfterLoad.WorkingSetBytes),
		PostDestroyDeltaWorkingSetMiB:    signedMiBDelta(child.PostDestroy.WorkingSetBytes, child.PostRun.WorkingSetBytes),
		PostDestroyResidualPagefileMiB:   signedMiBDelta(child.PostDestroy.PagefileBytes, child.AfterLoad.PagefileBytes),
		PostDestroyDeltaPagefileMiB:      signedMiBDelta(child.PostDestroy.PagefileBytes, child.PostRun.PagefileBytes),
		PostDestroyHandleDelta:           int(child.PostDestroy.HandleCount) - int(child.AfterLoad.HandleCount),
		CheckpointWorkingSetSpreadMiB:    round3(bytesToMiB(maxWS - minWS)),
		CheckpointPagefileSpreadMiB:      round3(bytesToMiB(maxPF - minPF)),
	}
}

func probeFromSample(sample gpuMemorySample, childStart int, checkpoints []snapshotRecord, extra ...int) probeGpuRecord {
	peak := sample.SampledPeakMiB
	if childStart > peak {
		peak = childStart
	}
	for _, cp := range checkpoints {
		if cp.GPUUsedMiB > peak {
			peak = cp.GPUUsedMiB
		}
	}
	for _, v := range extra {
		if v > peak {
			peak = v
		}
	}
	return probeGpuRecord{
		Sampler:        "nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits",
		IntervalMS:     gpuPollIntervalMS,
		Samples:        sample.Samples,
		SamplerError:   sample.Err,
		IdleBeforeMiB:  sample.IdleBeforeMiB,
		ChildStartMiB:  childStart,
		SampledPeakMiB: sample.SampledPeakMiB,
		PeakMiB:        peak,
		PostExitMiB:    sample.PostExitMiB,
	}
}

func buildScenarioRecord(id, task string, child *childScenarioResult, sample gpuMemorySample) scenarioRecord {
	lat := deriveLatency(child.Calls)
	res := deriveResource(child)
	gpu := probeFromSample(sample, child.ChildStartMiB, child.Checkpoints, child.AfterLoad.GPUUsedMiB, child.PostRun.GPUUsedMiB, child.PostDestroy.GPUUsedMiB)
	return scenarioRecord{
		ID:             id,
		Task:           task,
		Success:        child.Success,
		Error:          child.Error,
		ORTVersion:     child.ORTVersion,
		ChildStartMiB:  child.ChildStartMiB,
		InitMS:         child.InitMS,
		LoopWallMS:     child.LoopWallMS,
		DestroyMS:      child.DestroyMS,
		DestroyError:   child.DestroyError,
		CallsCompleted: len(child.Calls),
		Execution:      child.Execution,
		Calls:          child.Calls,
		Latency:        lat,
		Resource:       res,
		GPU:            gpu,
	}
}
