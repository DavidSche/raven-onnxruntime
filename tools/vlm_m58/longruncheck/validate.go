package main

import (
	"errors"
	"fmt"
	"math"
	"strings"
)

func validateReport(r *report) error {
	if r.Schema != schema || r.ReportType != reportType {
		return fmt.Errorf("schema/type=%q/%q", r.Schema, r.ReportType)
	}
	if r.RunnerPrefix != runnerPrefix {
		return fmt.Errorf("runner_prefix=%q", r.RunnerPrefix)
	}
	if r.Method != reportMethod {
		return errors.New("method mismatch")
	}
	if r.ProductionCodeChanged {
		return errors.New("production_code_changed must be false")
	}
	if r.AdoptionStatus != adoptionStatus {
		return fmt.Errorf("adoption_status=%q", r.AdoptionStatus)
	}
	if err := checkTime(r.GeneratedAt); err != nil {
		return err
	}
	if err := validateHost(r.Host); err != nil {
		return err
	}
	if err := validateArtifact(r.Artifacts.Wevisone2B, spec2B); err != nil {
		return fmt.Errorf("artifacts.wevisone_2b: %w", err)
	}
	if err := validateArtifact(r.Artifacts.Qwen3VL4B, spec4B); err != nil {
		return fmt.Errorf("artifacts.qwen3_vl_4b: %w", err)
	}
	if err := validateFixture(r.Fixtures.Detect, detectSpec); err != nil {
		return fmt.Errorf("fixtures.detect_multi_5obj: %w", err)
	}
	if err := validateFixture(r.Fixtures.Chat, chatSpec); err != nil {
		return fmt.Errorf("fixtures.small_96x64: %w", err)
	}
	if err := validateProbeConfig(r.ProbeConfig); err != nil {
		return err
	}
	if len(r.Scenarios) != 2 {
		return fmt.Errorf("scenarios len=%d want 2", len(r.Scenarios))
	}
	if err := validateScenario(r.Scenarios[0], "2b_detect", detectTask, detectSpec, spec2B, expected2BTokens, "cpu", 8); err != nil {
		return fmt.Errorf("scenario 2b_detect: %w", err)
	}
	if err := validateScenario(r.Scenarios[1], "4b_chat", chatTask, chatSpec, spec4B, expected4BTokens, "", 0); err != nil {
		return fmt.Errorf("scenario 4b_chat: %w", err)
	}
	if err := validateDecision(r.Decision, r.Scenarios[0], r.Scenarios[1]); err != nil {
		return err
	}
	if err := validateGates(r); err != nil {
		return err
	}
	return nil
}

func validateHost(h hostRecord) error {
	if h.OS != "windows" || h.Arch != "amd64" {
		return fmt.Errorf("host os/arch=%s/%s", h.OS, h.Arch)
	}
	if !strings.HasPrefix(h.GoVersion, "go1.") || h.NumCPU <= 0 || h.GPUName == "" || h.GPUDriver == "" ||
		h.NvidiaSMIPath == "" || h.GPUTotalMiB != gpuTotalMiB || h.ORTVersion != ortVersion {
		return errors.New("host fields mismatch")
	}
	return nil
}

func validateArtifact(a artifactRecord, spec artifactSpec) error {
	wantPath := spec.ModelDir + "/manifest.json"
	if a.ModelDir != spec.ModelDir || a.ManifestPath != wantPath ||
		a.ManifestSHA256 != spec.ManifestSHA || a.ManifestBytes != spec.ManifestBytes ||
		a.ModelFamily != spec.ModelFamily || a.ModelRevision != spec.ModelRevision ||
		a.WeightsSHA256 != spec.WeightsSHA || a.PublishedActiveVariant != spec.PublishedActiveVariant ||
		a.RuntimeVariant != spec.RuntimeVariant || a.GraphContractVersion != spec.GraphContractVersion ||
		a.VisionGraphSHA256 != spec.VisionGraphSHA || a.VisionGraphBytes != spec.VisionGraphBytes ||
		a.EmbedGraphSHA256 != spec.EmbedGraphSHA || a.EmbedGraphBytes != spec.EmbedGraphBytes ||
		a.DecoderGraphSHA256 != spec.DecoderGraphSHA || a.DecoderGraphBytes != spec.DecoderGraphBytes ||
		a.VisionDataBytes != spec.VisionDataBytes || a.EmbedDataBytes != spec.EmbedDataBytes ||
		a.DecoderDataBytes != spec.DecoderDataBytes {
		return errors.New("artifact binding mismatch")
	}
	return nil
}

func validateFixture(f fixtureRecord, spec fixtureSpec) error {
	if f.ID != spec.ID || f.Path != spec.Path || f.SHA256 != spec.SHA || f.Bytes != spec.Bytes ||
		f.Width != spec.Width || f.Height != spec.Height || f.Task != spec.Task || f.Query != spec.Query ||
		f.SystemPrompt != spec.SystemPrompt || f.UserPrompt != spec.UserPrompt ||
		f.MaxNewTokens != spec.MaxNewTokens || f.Temperature != spec.Temperature ||
		f.PromptTokens != spec.PromptTokens || f.ImageTokens != spec.ImageTokens ||
		f.GeneratedTokens != spec.GeneratedTokens || f.PrefillChunks != spec.PrefillChunks ||
		f.FinishReason != spec.FinishReason || f.ItemCount != spec.ItemCount ||
		f.TokenIDsSHA256 != spec.TokenSHA || f.TextSHA256 != spec.TextSHA {
		return errors.New("fixture binding mismatch")
	}
	return nil
}

func validateProbeConfig(p probeConfigRecord) error {
	if p.CallsPerModel != callsPerModel || p.Temperature != temperatureReq ||
		p.GPUSampleIntervalMS != gpuIntervalMS || p.ProcessSampleIntervalMS != procIntervalMS ||
		!sameInts(p.CheckpointCalls, []int{0, 10, 25, 50, 75, 100}) ||
		!p.HashVerifyEnabled || p.DetectQuery != detectQuery || p.ChatSystemPrompt != "" ||
		p.ChatUserPrompt != chatUserPrompt || p.DetectMaxNewTokens != detectMaxNew ||
		p.ChatMaxNewTokens != chatMaxNew {
		return errors.New("probe_config mismatch")
	}
	return nil
}

func validateExecution(e executionRecord, spec artifactSpec) error {
	wantMask := ""
	wantChunk := 0
	if spec.ModelFamily == family2B {
		wantMask = "cpu"
		wantChunk = 8
	}
	wantArtifactID := spec.ModelFamily + "@" + spec.ModelRevision + "#manifest-sha256:" + spec.ManifestSHA
	if e.Policy != "require_gpu" || e.Provider != "cuda" || e.ORTReportedVersion != ortVersion ||
		!e.CUDAInitialized || !e.StrictEP || e.VisionProvider != "cuda" || e.EmbedProvider != "cpu" ||
		e.DecoderProvider != "cuda" || e.MaskProvider != wantMask || e.MaskDecodeChunkSize != wantChunk ||
		e.FallbackReason != "" || e.ModelArtifactID != wantArtifactID ||
		e.GraphContractVersion != spec.GraphContractVersion || e.Variant != spec.RuntimeVariant ||
		e.ActivationDType != "float16" {
		return errors.New("execution record mismatch")
	}
	return nil
}

func validateCall(c callRecord, index int, spec fixtureSpec, expectedTokens []int) error {
	if c.Index != index || c.Error != "" || !c.ExactBaseline {
		return fmt.Errorf("index/error/exact_baseline mismatch at %d", index)
	}
	if !finitePositive(c.LatencyMS) || !finiteNonNeg(c.PrefillMS) || !finiteNonNeg(c.DecodeMS) ||
		!finitePositive(c.DecodeTokensPerSecond) {
		return fmt.Errorf("call %d timing invalid", index)
	}
	if c.PromptTokens != spec.PromptTokens || c.ImageTokens != spec.ImageTokens ||
		c.GeneratedTokens != spec.GeneratedTokens || c.PrefillChunks != spec.PrefillChunks ||
		c.FinishReason != spec.FinishReason || c.ItemCount != spec.ItemCount {
		return fmt.Errorf("call %d usage/fields mismatch", index)
	}
	if c.TokenCount != len(c.TokenIDs) || len(c.TokenIDs) != spec.GeneratedTokens ||
		!sameInts(c.TokenIDs, expectedTokens) || c.TokenIDsSHA256 != spec.TokenSHA ||
		c.TokenIDsSHA256 != hashTokenIDs(c.TokenIDs) {
		return fmt.Errorf("call %d tokens mismatch", index)
	}
	if c.Text == "" || c.TextSHA256 != sha256Hex([]byte(c.Text)) {
		return fmt.Errorf("call %d text/hash mismatch", index)
	}
	if spec.TextSHA != "" && c.TextSHA256 != spec.TextSHA {
		return fmt.Errorf("call %d text sha mismatch", index)
	}
	return nil
}

func validateScenario(sc scenarioRecord, wantID, wantTask string, spec fixtureSpec, art artifactSpec, expectedTokens []int, wantMask string, wantChunk int) error {
	if sc.ID != wantID || sc.Task != wantTask || !sc.Success || sc.Error != "" || sc.DestroyError != "" {
		return errors.New("identity/success/error mismatch")
	}
	if sc.ORTVersion != ortVersion || sc.CallsCompleted != callsPerModel || len(sc.Calls) != callsPerModel {
		return errors.New("ort version or call count mismatch")
	}
	if sc.ChildStartMiB <= 0 || sc.ChildStartMiB > gpuTotalMiB || !finitePositive(sc.InitMS) ||
		!finitePositive(sc.LoopWallMS) || !finiteNonNeg(sc.DestroyMS) {
		return errors.New("scenario timing/start mismatch")
	}
	if err := validateExecution(sc.Execution, art); err != nil {
		return err
	}
	if sc.Execution.MaskProvider != wantMask || sc.Execution.MaskDecodeChunkSize != wantChunk {
		return errors.New("scenario mask config mismatch")
	}
	for i, c := range sc.Calls {
		if err := validateCall(c, i+1, spec, expectedTokens); err != nil {
			return err
		}
	}
	if err := validateLatency(sc.Latency, sc.Calls); err != nil {
		return err
	}
	if err := validateResource(sc.Resource, wantID); err != nil {
		return err
	}
	if err := validateGPU(sc.GPU, sc.ChildStartMiB, sc.Resource); err != nil {
		return err
	}
	return nil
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

func validateLatency(got latencyRecord, calls []callRecord) error {
	want := deriveLatency(calls)
	if got.Count != want.Count || got.Count != callsPerModel {
		return errors.New("latency count mismatch")
	}
	if !near6(got.MinMS, want.MinMS) || !near6(got.P50MS, want.P50MS) ||
		!near6(got.P90MS, want.P90MS) || !near6(got.P95MS, want.P95MS) ||
		!near6(got.P99MS, want.P99MS) || !near6(got.MaxMS, want.MaxMS) ||
		!near6(got.MeanMS, want.MeanMS) || !near6(got.TotalMS, want.TotalMS) ||
		!near6(got.P95OverP50, want.P95OverP50) ||
		!near6(got.DecodeTokensPerSecondMean, want.DecodeTokensPerSecondMean) {
		return errors.New("latency derived values mismatch")
	}
	if !finitePositive(got.MinMS) || !finitePositive(got.P50MS) || !finitePositive(got.P95MS) || !finitePositive(got.MaxMS) {
		return errors.New("latency values must be positive")
	}
	return nil
}

func validateSnapshot(s snapshotRecord, wantCalls int) error {
	if s.CallsCompleted != wantCalls || s.WorkingSetBytes == 0 || s.PagefileBytes == 0 ||
		s.PageFaultCount == 0 || s.HandleCount == 0 || s.GPUUsedMiB <= 0 || s.GPUUsedMiB > gpuTotalMiB {
		return fmt.Errorf("snapshot bytes/counters mismatch at calls=%d", s.CallsCompleted)
	}
	if !near6(s.WorkingSetMiB, round3(bytesToMiB(s.WorkingSetBytes))) ||
		!near6(s.PagefileMiB, round3(bytesToMiB(s.PagefileBytes))) {
		return fmt.Errorf("snapshot mib rounding mismatch at calls=%d", s.CallsCompleted)
	}
	return nil
}

func snapshotEqual(a, b snapshotRecord) bool {
	return a.CallsCompleted == b.CallsCompleted && a.WorkingSetBytes == b.WorkingSetBytes &&
		near6(a.WorkingSetMiB, b.WorkingSetMiB) && a.PagefileBytes == b.PagefileBytes &&
		near6(a.PagefileMiB, b.PagefileMiB) && a.PageFaultCount == b.PageFaultCount &&
		a.HandleCount == b.HandleCount && a.GPUUsedMiB == b.GPUUsedMiB
}

func validateResource(res resourceRecord, scenarioID string) error {
	if res.ProcessSampleIntervalMS != procIntervalMS || res.ProcessSamples <= 0 ||
		res.PeakWorkingSetBytes == 0 || res.PeakPagefileBytes == 0 || res.PageFaultCount == 0 {
		return errors.New("resource process sample summary mismatch")
	}
	if !near6(res.PeakWorkingSetMiB, round3(bytesToMiB(res.PeakWorkingSetBytes))) ||
		!near6(res.PeakPagefileMiB, round3(bytesToMiB(res.PeakPagefileBytes))) {
		return errors.New("resource peak mib rounding mismatch")
	}
	if err := validateSnapshot(res.AfterLoad, 0); err != nil {
		return err
	}
	if err := validateSnapshot(res.PostRun, callsPerModel); err != nil {
		return err
	}
	if err := validateSnapshot(res.PostDestroy, callsPerModel); err != nil {
		return err
	}
	if len(res.Checkpoints) != 6 {
		return fmt.Errorf("checkpoints len=%d want 6", len(res.Checkpoints))
	}
	wantCalls := []int{0, 10, 25, 50, 75, 100}
	maxWS, maxPF := res.AfterLoad.WorkingSetBytes, res.AfterLoad.PagefileBytes
	for i, cp := range res.Checkpoints {
		if err := validateSnapshot(cp, wantCalls[i]); err != nil {
			return err
		}
		if cp.WorkingSetBytes > maxWS {
			maxWS = cp.WorkingSetBytes
		}
		if cp.PagefileBytes > maxPF {
			maxPF = cp.PagefileBytes
		}
		if i > 0 && cp.PageFaultCount < res.Checkpoints[i-1].PageFaultCount {
			return fmt.Errorf("checkpoint page_fault_count regressed at calls=%d", wantCalls[i])
		}
	}
	if !snapshotEqual(res.AfterLoad, res.Checkpoints[0]) {
		return errors.New("after_load must equal checkpoint 0")
	}
	if !snapshotEqual(res.PostRun, res.Checkpoints[5]) {
		return errors.New("post_run must equal checkpoint 100")
	}
	if res.PostDestroy.PageFaultCount < res.PostRun.PageFaultCount || res.PageFaultCount != res.PostDestroy.PageFaultCount {
		return errors.New("post_destroy/pagefault summary mismatch")
	}
	if res.PeakWorkingSetBytes < res.PostRun.WorkingSetBytes || res.PeakWorkingSetBytes < maxWS ||
		res.PeakPagefileBytes < res.PostRun.PagefileBytes || res.PeakPagefileBytes < maxPF {
		return errors.New("resource peak below checkpoint/postrun values")
	}
	minWS, maxCheckWS := res.Checkpoints[0].WorkingSetBytes, res.Checkpoints[0].WorkingSetBytes
	minPF, maxCheckPF := res.Checkpoints[0].PagefileBytes, res.Checkpoints[0].PagefileBytes
	for _, cp := range res.Checkpoints[1:] {
		if cp.WorkingSetBytes < minWS {
			minWS = cp.WorkingSetBytes
		}
		if cp.WorkingSetBytes > maxCheckWS {
			maxCheckWS = cp.WorkingSetBytes
		}
		if cp.PagefileBytes < minPF {
			minPF = cp.PagefileBytes
		}
		if cp.PagefileBytes > maxCheckPF {
			maxCheckPF = cp.PagefileBytes
		}
	}
	if !near6(res.PostRunGrowthWorkingSetMiB, signedMiBDelta(res.PostRun.WorkingSetBytes, res.AfterLoad.WorkingSetBytes)) ||
		!near6(res.PostRunGrowthPagefileMiB, signedMiBDelta(res.PostRun.PagefileBytes, res.AfterLoad.PagefileBytes)) ||
		!near6(res.PostDestroyResidualWorkingSetMiB, signedMiBDelta(res.PostDestroy.WorkingSetBytes, res.AfterLoad.WorkingSetBytes)) ||
		!near6(res.PostDestroyDeltaWorkingSetMiB, signedMiBDelta(res.PostDestroy.WorkingSetBytes, res.PostRun.WorkingSetBytes)) ||
		!near6(res.PostDestroyResidualPagefileMiB, signedMiBDelta(res.PostDestroy.PagefileBytes, res.AfterLoad.PagefileBytes)) ||
		!near6(res.PostDestroyDeltaPagefileMiB, signedMiBDelta(res.PostDestroy.PagefileBytes, res.PostRun.PagefileBytes)) ||
		!near6(res.CheckpointWorkingSetSpreadMiB, round3(bytesToMiB(maxCheckWS-minWS))) ||
		!near6(res.CheckpointPagefileSpreadMiB, round3(bytesToMiB(maxCheckPF-minPF))) ||
		res.PostDestroyHandleDelta != int(res.PostDestroy.HandleCount)-int(res.AfterLoad.HandleCount) {
		return fmt.Errorf("resource derived values mismatch for %s", scenarioID)
	}
	return nil
}

func validateGPU(g probeGpuRecord, childStart int, res resourceRecord) error {
	if g.Sampler != gpuSamplerString || g.IntervalMS != gpuIntervalMS || g.Samples <= 0 ||
		g.SamplerError != "" || g.IdleBeforeMiB <= 0 || g.IdleBeforeMiB > gpuTotalMiB ||
		g.ChildStartMiB <= 0 || g.ChildStartMiB != childStart ||
		g.SampledPeakMiB < g.IdleBeforeMiB || g.SampledPeakMiB > gpuTotalMiB ||
		g.PostExitMiB <= 0 || g.PostExitMiB > gpuTotalMiB {
		return errors.New("gpu probe fields mismatch")
	}
	peak := g.SampledPeakMiB
	if g.ChildStartMiB > peak {
		peak = g.ChildStartMiB
	}
	consider := func(v int) {
		if v > peak {
			peak = v
		}
	}
	for _, cp := range res.Checkpoints {
		consider(cp.GPUUsedMiB)
	}
	consider(res.AfterLoad.GPUUsedMiB)
	consider(res.PostRun.GPUUsedMiB)
	consider(res.PostDestroy.GPUUsedMiB)
	if peak != g.PeakMiB || peak > gpuTotalMiB {
		return fmt.Errorf("gpu peak formula=%d want %d", peak, g.PeakMiB)
	}
	return nil
}

func validateDecision(dec decisionRecord, sc2, sc4 scenarioRecord) error {
	if dec.AdoptionStatus != adoptionStatus || dec.ProductionCodeChanged || dec.Recommended ||
		dec.Adopted || dec.PublishedArtifactModified {
		return errors.New("decision flags/status mismatch")
	}
	wantConclusion := fmt.Sprintf(
		"Across 100 sequential deterministic requests per model, both published fp16 contract-v3 engines completed with zero errors and bit-identical outputs (WeVisOne-VL-2B detection 100/100 exact; Qwen3-VL-4B chat 100/100 exact). Whole-device GPU peaks stayed within the 12282 MiB device (%d MiB 2B, %d MiB 4B), post-destroy GPU residuals were %d MiB and %d MiB, and process working-set/pagefile growth stayed bounded; no sustained growth or destroy leak was observed. Evidence is diagnostic only; no production code, artifact, manifest, or default changed.",
		sc2.GPU.PeakMiB, sc4.GPU.PeakMiB,
		sc2.Resource.PostDestroy.GPUUsedMiB-sc2.ChildStartMiB,
		sc4.Resource.PostDestroy.GPUUsedMiB-sc4.ChildStartMiB,
	)
	if dec.Conclusion != wantConclusion {
		return errors.New("decision conclusion mismatch")
	}
	if len(dec.Limitations) != 10 {
		return fmt.Errorf("limitations len=%d want 10", len(dec.Limitations))
	}
	joined := strings.Join(dec.Limitations, "\n")
	needles := []string{
		"nvidia-smi samples whole-device",
		"PSAPI GetProcessMemoryInfo/GetProcessHandleCount",
		"Single host/GPU/artifact scope",
		"Deterministic temperature=0 single fixture per model",
		"100 sequential calls per model",
		"checkpoint GPU values",
		"debug.FreeOSMemory",
		"Graph hash binding verifies",
		"Latency p95/p50 bands",
		"Mask decoder",
	}
	for _, n := range needles {
		if !strings.Contains(joined, n) {
			return fmt.Errorf("limitations missing %q", n)
		}
	}
	return nil
}
