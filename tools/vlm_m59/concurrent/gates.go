package main

import (
	"fmt"
	"math"
)

func artifactOK(a artifactRecord, spec artifactSpec) bool {
	wantManifestPath := spec.ModelDir + "/manifest.json"
	return a.ModelDir == spec.ModelDir &&
		a.ManifestPath == wantManifestPath &&
		a.ManifestSHA256 == spec.ManifestSHA &&
		a.ManifestBytes == spec.ManifestBytes &&
		a.ModelFamily == spec.ModelFamily &&
		a.ModelRevision == spec.ModelRevision &&
		a.WeightsSHA256 == spec.WeightsSHA &&
		a.PublishedActiveVariant == spec.PublishedActiveVariant &&
		a.RuntimeVariant == spec.RuntimeVariant &&
		a.GraphContractVersion == spec.GraphContractVersion &&
		a.VisionGraphSHA256 == spec.VisionGraphSHA &&
		a.VisionGraphBytes == spec.VisionGraphBytes &&
		a.EmbedGraphSHA256 == spec.EmbedGraphSHA &&
		a.EmbedGraphBytes == spec.EmbedGraphBytes &&
		a.DecoderGraphSHA256 == spec.DecoderGraphSHA &&
		a.DecoderGraphBytes == spec.DecoderGraphBytes &&
		a.VisionDataBytes == spec.VisionDataBytes &&
		a.EmbedDataBytes == spec.EmbedDataBytes &&
		a.DecoderDataBytes == spec.DecoderDataBytes
}

func fixtureOK(f fixtureRecord, spec fixtureSpec) bool {
	return f.ID == spec.ID && f.Path == spec.Path && f.SHA256 == spec.SHA && f.Bytes == spec.Bytes &&
		f.Width == spec.Width && f.Height == spec.Height && f.Task == spec.Task &&
		f.SystemPrompt == spec.SystemPrompt && f.UserPrompt == spec.UserPrompt &&
		f.MaxNewTokens == spec.MaxNewTokens && f.Temperature == spec.Temperature &&
		f.PromptTokens == spec.PromptTokens && f.ImageTokens == spec.ImageTokens &&
		f.GeneratedTokens == spec.GeneratedTokens && f.PrefillChunks == spec.PrefillChunks &&
		f.FinishReason == spec.FinishReason &&
		f.TokenIDsSHA256 == spec.TokenSHA && f.TextSHA256 == spec.TextSHA
}

func execOK(e executionRecord) bool {
	wantArtifactID := spec4B.ModelFamily + "@" + spec4B.ModelRevision + "#manifest-sha256:" + spec4B.ManifestSHA
	return e.Policy == "require_gpu" &&
		e.Provider == "cuda" &&
		e.ORTReportedVersion == ortVersionExpect &&
		e.CUDAInitialized &&
		e.StrictEP &&
		e.VisionProvider == "cuda" &&
		e.EmbedProvider == "cpu" &&
		e.DecoderProvider == "cuda" &&
		e.MaskProvider == "" &&
		e.MaskDecodeChunkSize == 0 &&
		e.FallbackReason == "" &&
		e.ModelArtifactID == wantArtifactID &&
		e.GraphContractVersion == spec4B.GraphContractVersion &&
		e.Variant == spec4B.RuntimeVariant &&
		e.ActivationDType == "float16"
}

func exactCall(c callRecord, index int, spec fixtureSpec) bool {
	return c.Index == index && c.CaseID == spec.ID && c.Error == "" && c.ExactExpected && callFieldsMatch(c, spec)
}

func fixturesGateOK(r *report) bool {
	if len(r.Fixtures) != len(allFixtureSpecs) {
		return false
	}
	for i, spec := range allFixtureSpecs {
		if !fixtureOK(r.Fixtures[i], spec) {
			return false
		}
	}
	return true
}

func baselineMatrixOK(r *report) (bool, int) {
	if len(r.BaselineMatrix) != len(allFixtureSpecs) {
		return false, 0
	}
	exact := 0
	for i, spec := range allFixtureSpecs {
		b := r.BaselineMatrix[i]
		if b.CaseID != spec.ID || len(b.Repeats) != baselineRepeats || b.ExactCount != baselineRepeats || !b.AllExact {
			return false, exact
		}
		if math.Abs(b.MeanLatencyMS-baselineMean(b.Repeats)) > 1e-9 {
			return false, exact
		}
		for j, c := range b.Repeats {
			if !exactCall(c, j+1, spec) {
				return false, exact
			}
			exact++
		}
	}
	warmOK := exactCall(r.Warmup, 1, smallSpec) && r.Warmup.CaseID == smallSpec.ID
	return warmOK, exact
}

func longtailCallsOK(r *report) (bool, int) {
	if len(r.LongtailCalls) != longtailCalls {
		return false, 0
	}
	exact := 0
	for i, c := range r.LongtailCalls {
		if !exactCall(c, i+1, smallSpec) {
			return false, exact
		}
		exact++
	}
	want := deriveLatency(r.LongtailCalls)
	l := r.LongtailLatency
	if l.Count != longtailCalls || !near6(l.MinMS, want.MinMS) || !near6(l.P50MS, want.P50MS) ||
		!near6(l.P90MS, want.P90MS) || !near6(l.P95MS, want.P95MS) || !near6(l.P99MS, want.P99MS) ||
		!near6(l.MaxMS, want.MaxMS) || !near6(l.MeanMS, want.MeanMS) || !near6(l.TotalMS, want.TotalMS) ||
		!near6(l.P95OverP50, want.P95OverP50) ||
		!near6(l.DecodeTokensPerSecondMean, want.DecodeTokensPerSecondMean) {
		return false, exact
	}
	return true, exact
}

func near6(a, b float64) bool {
	return math.Abs(a-b) <= 1e-9
}

func concurrencyOK(c concurrencyRecord, mode string, serialRef float64) (bool, int) {
	if c.Mode != mode || c.Workers != 4 || len(c.Calls) != 4 || c.ExactCount != 4 || !c.AllExact ||
		!finitePositive(c.WallMS) || !finitePositive(c.SerialReferenceMS) || !finitePositive(c.WallOverSerial) {
		return false, 0
	}
	if !near6(c.SerialReferenceMS, serialRef) || !near6(c.WallOverSerial, round6(c.WallMS/serialRef)) {
		return false, 0
	}
	if c.WallOverSerial < serialMinRatio || c.WallOverSerial > serialMaxRatio {
		return false, 0
	}
	exact := 0
	for i, call := range c.Calls {
		var spec fixtureSpec
		if mode == "same_fixture" {
			spec = smallSpec
		} else {
			spec, _ = lookupFixtureSpec(mixedFixtureIDs[i])
		}
		if !exactCall(call, i+1, spec) {
			return false, exact
		}
		exact++
	}
	return true, exact
}

func emptyTokenSHA() string { return hashTokenIDs([]int{}) }

func preCancelOK(c callRecord) bool {
	return c.Index == 1 && c.CaseID == "pre_cancel" && c.Error == "" &&
		c.FinishReason == "cancelled" && c.PromptTokens == smallPromptTokens &&
		c.ImageTokens == smallImageTokens && c.GeneratedTokens == 0 && c.PrefillChunks == 0 &&
		c.TokenCount == 0 && len(c.TokenIDs) == 0 && c.TokenIDsSHA256 == emptyTokenSHA() &&
		c.Text == "" && c.TextSHA256 == sha256Hex([]byte("")) && !c.ExactExpected &&
		finitePositive(c.LatencyMS) && c.LatencyMS <= preCancelMaxMS &&
		finiteNonNeg(c.PrefillMS) && finiteNonNeg(c.DecodeMS)
}

func midDecodeOK(c callRecord) bool {
	if c.Index != 1 || c.CaseID != "mid_decode" || c.Error != "" ||
		c.FinishReason != "cancelled" || c.PromptTokens != smallPromptTokens ||
		c.ImageTokens != smallImageTokens || c.PrefillChunks != 1 ||
		c.GeneratedTokens <= 0 || c.GeneratedTokens >= midCancelMaxNew ||
		c.GeneratedTokens != c.TokenCount || len(c.TokenIDs) != c.TokenCount ||
		c.TokenIDsSHA256 != hashTokenIDs(c.TokenIDs) ||
		c.TextSHA256 != sha256Hex([]byte(c.Text)) || c.ExactExpected ||
		!finitePositive(c.LatencyMS) || c.LatencyMS > midCancelMaxMS ||
		!finiteNonNeg(c.PrefillMS) || !finiteNonNeg(c.DecodeMS) {
		return false
	}
	prefix := c.TokenIDs
	if len(prefix) > len(expectedSmallTokens) {
		prefix = prefix[:len(expectedSmallTokens)]
	}
	return sameInts(prefix, expectedSmallTokens[:len(prefix)])
}

func queuedActiveOK(c callRecord) bool {
	if c.Index != 1 || c.CaseID != "queued_active" || c.Error != "" ||
		(c.FinishReason != "stop" && c.FinishReason != "max_new_tokens") ||
		c.PromptTokens != smallPromptTokens || c.ImageTokens != smallImageTokens ||
		c.PrefillChunks != 1 || c.GeneratedTokens <= 0 || c.GeneratedTokens > queuedActiveMax ||
		c.GeneratedTokens != c.TokenCount || len(c.TokenIDs) != c.TokenCount ||
		c.TokenIDsSHA256 != hashTokenIDs(c.TokenIDs) ||
		c.TextSHA256 != sha256Hex([]byte(c.Text)) || c.ExactExpected ||
		!finitePositive(c.LatencyMS) || !finiteNonNeg(c.PrefillMS) || !finiteNonNeg(c.DecodeMS) {
		return false
	}
	return finiteNonNeg(c.DecodeTokensPerSecond)
}

func queuedCancelOK(c callRecord) bool {
	return c.Index == 2 && c.CaseID == "queued_cancel" && c.Error == "" &&
		c.FinishReason == "cancelled" && c.PromptTokens == smallPromptTokens &&
		c.ImageTokens == smallImageTokens && c.GeneratedTokens == 0 && c.PrefillChunks == 0 &&
		c.TokenCount == 0 && len(c.TokenIDs) == 0 && c.TokenIDsSHA256 == emptyTokenSHA() &&
		c.Text == "" && c.TextSHA256 == sha256Hex([]byte("")) && !c.ExactExpected &&
		finitePositive(c.LatencyMS) && c.LatencyMS >= queuedMinWaitMS &&
		finiteNonNeg(c.PrefillMS) && finiteNonNeg(c.DecodeMS)
}

func cancellationOK(c cancellationRecord) (pre, mid, queued, recovery bool) {
	pre = preCancelOK(c.PreCancel)
	mid = midDecodeOK(c.MidDecode)
	queued = c.CutoffMS == midCancelDelayMS && c.QueuedStartDelayMS == queuedDelayMS &&
		queuedActiveOK(c.QueuedActive) && queuedCancelOK(c.QueuedCancel) &&
		finitePositive(c.QueuedActiveDoneAtMS) && finitePositive(c.QueuedCancelDoneAtMS) &&
		c.QueuedCancelDoneAtMS+queuedPromiseMS >= c.QueuedActiveDoneAtMS &&
		c.QueuedCancelDoneAtMS >= float64(queuedDelayMS)
	recovery = exactCall(c.Recovery, 1, smallSpec)
	return
}

func computePeak(r *report) int {
	peak := r.GPU.SampledPeakMiB
	for _, v := range []int{
		r.GPU.IdleBeforeMiB, r.GPU.AfterLoadMiB, r.GPU.AfterBaselineMatrixMiB,
		r.GPU.AfterLongtailMiB, r.GPU.AfterSameConcurrencyMiB,
		r.GPU.AfterMixedConcurrencyMiB, r.GPU.AfterCancellationMiB, r.GPU.PostDestroyMiB,
	} {
		if v > peak {
			peak = v
		}
	}
	return peak
}

func gpuPeakOK(r *report) bool {
	g := r.GPU
	if g.Sampler != gpuSamplerDescr || g.IntervalMS != gpuPollIntervalMS || g.Samples <= 0 ||
		g.SamplerError != "" || g.IdleBeforeMiB <= 0 || g.AfterLoadMiB <= g.IdleBeforeMiB ||
		g.PeakMiB != computePeak(r) || g.PeakMiB <= 0 || g.PeakMiB > gpuTotalMiBExpect ||
		g.PeakMiB < g.AfterLoadMiB {
		return false
	}
	for _, v := range []int{
		g.AfterBaselineMatrixMiB, g.AfterLongtailMiB, g.AfterSameConcurrencyMiB,
		g.AfterMixedConcurrencyMiB, g.AfterCancellationMiB, g.PostDestroyMiB,
	} {
		if v <= 0 || v > gpuTotalMiBExpect || v > g.PeakMiB {
			return false
		}
	}
	return true
}

func gpuDestroyOK(r *report) bool {
	g := r.GPU
	if g.DestroyError != "" || !finiteNonNeg(g.DestroyMS) || g.PostDestroyMiB <= 0 || g.AfterLoadMiB <= 0 {
		return false
	}
	return g.PostDestroyMiB <= g.IdleBeforeMiB+gpuDestroyMaxMiB &&
		g.PostDestroyMiB < g.AfterLoadMiB &&
		g.AfterLoadMiB-g.PostDestroyMiB >= 1024
}

func sameFixtureSerialRef(r *report) float64 {
	if len(r.BaselineMatrix) == 0 {
		return 0
	}
	return round6(float64(sameWorkers) * r.BaselineMatrix[0].MeanLatencyMS)
}

func mixedFixtureSerialRef(r *report) float64 {
	if len(r.BaselineMatrix) != len(allFixtureSpecs) {
		return 0
	}
	sum := 0.0
	for i, id := range mixedFixtureIDs {
		for _, b := range r.BaselineMatrix {
			if b.CaseID == id {
				sum += b.MeanLatencyMS
				break
			}
		}
		_ = i
	}
	return round6(sum)
}

func computeGates(r *report) []gateCheck {
	hostOK := r.Host.OS == "windows" && r.Host.Arch == "amd64" && r.Host.GoVersion != "" && r.Host.NumCPU > 0 &&
		r.Host.GPUName != "" && r.Host.GPUDriver != "" && r.Host.GPUTotalMiB == gpuTotalMiBExpect &&
		r.Host.NvidiaSMIPath != "" && r.Host.ORTVersion == ortVersionExpect &&
		r.GPU.Sampler == gpuSamplerDescr && r.GPU.IntervalMS == gpuPollIntervalMS
	artOK := artifactOK(r.Artifact, spec4B)
	fixOK := fixturesGateOK(r)
	exOK := execOK(r.Execution)
	baseOK, baseExact := baselineMatrixOK(r)
	longOK, longExact := longtailCallsOK(r)
	l := r.LongtailLatency
	latOK := longOK && l.Count == longtailCalls && finitePositive(l.P50MS) && finitePositive(l.P95MS) &&
		finitePositive(l.P99MS) && finitePositive(l.MaxMS) && finitePositive(l.P95OverP50) &&
		l.P95OverP50 <= latencyP95P50Max
	sameRef := sameFixtureSerialRef(r)
	mixedRef := mixedFixtureSerialRef(r)
	sameOK, sameExact := concurrencyOK(r.SameFixtureConcurrency, "same_fixture", sameRef)
	mixedOK, mixedExact := concurrencyOK(r.MixedFixtureConcurrency, "mixed_fixtures", mixedRef)
	c := r.Cancellation
	preOK, midOK, queuedOK, recOK := cancellationOK(c)
	gpuOK := gpuPeakOK(r)
	gpuDoneOK := gpuDestroyOK(r)
	prodOK := !r.ProductionCodeChanged && !r.Decision.ProductionCodeChanged && !r.Decision.PublishedArtifactModified
	headroom := gpuTotalMiBExpect - r.GPU.PeakMiB
	return []gateCheck{
		{"host_and_gpu_probe", hostOK, fmt.Sprintf("os_arch=%s/%s gpu_probed=true total_mib=%d ort_version=%s gpu_sampler=%s interval_ms=%d", r.Host.OS, r.Host.Arch, r.Host.GPUTotalMiB, r.Host.ORTVersion, r.GPU.Sampler, r.GPU.IntervalMS)},
		{"artifact_binding_4b", artOK, fmt.Sprintf("manifest_sha256=%s bytes=%d weights_sha256=%s binding_ok=%t", r.Artifact.ManifestSHA256, r.Artifact.ManifestBytes, r.Artifact.WeightsSHA256, artOK)},
		{"fixtures_binding", fixOK, fmt.Sprintf("fixtures=%d bound_ok=%t", len(r.Fixtures), fixOK)},
		{"execution_strict_cuda_4b", exOK, fmt.Sprintf("provider=%s strict_ep=%t variant=%s contract=%s vision=%s embed=%s decoder=%s mask=%s execution_ok=%t", r.Execution.Provider, r.Execution.StrictEP, r.Execution.Variant, r.Execution.GraphContractVersion, r.Execution.VisionProvider, r.Execution.EmbedProvider, r.Execution.DecoderProvider, r.Execution.MaskProvider, exOK)},
		{"baseline_matrix_exact", baseOK, fmt.Sprintf("fixtures=%d repeats=%d exact_calls=%d warmup_exact=%t", len(r.BaselineMatrix), baselineRepeats, baseExact, exactCall(r.Warmup, 1, smallSpec))},
		{"longtail_10_exact", longOK, fmt.Sprintf("calls=%d exact=%d generated=%d finish=%s token_sha=%s", longtailCalls, longExact, smallGenTokens, smallFinishReason, smallTokenSHA)},
		{"latency_p95_bounded", latOK, fmt.Sprintf("calls=%d p50_ms=%.3f p95_ms=%.3f p99_ms=%.3f max_ms=%.3f p95_over_p50=%.6f threshold=%.6f", l.Count, l.P50MS, l.P95MS, l.P99MS, l.MaxMS, l.P95OverP50, latencyP95P50Max)},
		{"same_fixture_concurrency_exact", sameOK, fmt.Sprintf("workers=%d exact=%d all_exact=%t case=%s", r.SameFixtureConcurrency.Workers, sameExact, r.SameFixtureConcurrency.AllExact, smallFixtureID)},
		{"same_fixture_serialized", sameOK, fmt.Sprintf("wall_ms=%.3f serial_reference_ms=%.3f wall_over_serial=%.6f band=[%.6f,%.6f]", r.SameFixtureConcurrency.WallMS, r.SameFixtureConcurrency.SerialReferenceMS, r.SameFixtureConcurrency.WallOverSerial, serialMinRatio, serialMaxRatio)},
		{"mixed_fixture_concurrency_exact", mixedOK, fmt.Sprintf("workers=%d exact=%d all_exact=%t fixtures=%s", r.MixedFixtureConcurrency.Workers, mixedExact, r.MixedFixtureConcurrency.AllExact, "small_96x64,wide_640x320,multi_480x480,text_only_ok")},
		{"mixed_fixture_serialized", mixedOK, fmt.Sprintf("wall_ms=%.3f serial_reference_ms=%.3f wall_over_serial=%.6f band=[%.6f,%.6f]", r.MixedFixtureConcurrency.WallMS, r.MixedFixtureConcurrency.SerialReferenceMS, r.MixedFixtureConcurrency.WallOverSerial, serialMinRatio, serialMaxRatio)},
		{"pre_cancel_no_inference", preOK, fmt.Sprintf("finish=%s prompt=%d image=%d generated=%d chunks=%d latency_ms=%.3f max_ms=%.3f", c.PreCancel.FinishReason, c.PreCancel.PromptTokens, c.PreCancel.ImageTokens, c.PreCancel.GeneratedTokens, c.PreCancel.PrefillChunks, c.PreCancel.LatencyMS, preCancelMaxMS)},
		{"mid_decode_cancel_terminates", midOK, fmt.Sprintf("finish=%s prompt=%d image=%d generated=%d chunks=%d latency_ms=%.3f max_ms=%.3f cutoff_ms=%d", c.MidDecode.FinishReason, c.MidDecode.PromptTokens, c.MidDecode.ImageTokens, c.MidDecode.GeneratedTokens, c.MidDecode.PrefillChunks, c.MidDecode.LatencyMS, midCancelMaxMS, c.CutoffMS)},
		{"queued_cancel_preserves_active", queuedOK, fmt.Sprintf("active_finish=%s active_generated=%d active_latency_ms=%.3f queued_finish=%s queued_generated=%d queued_chunks=%d queued_latency_ms=%.3f active_done_ms=%.3f queued_done_ms=%.3f promise_ms=%.3f", c.QueuedActive.FinishReason, c.QueuedActive.GeneratedTokens, c.QueuedActive.LatencyMS, c.QueuedCancel.FinishReason, c.QueuedCancel.GeneratedTokens, c.QueuedCancel.PrefillChunks, c.QueuedCancel.LatencyMS, c.QueuedActiveDoneAtMS, c.QueuedCancelDoneAtMS, queuedPromiseMS)},
		{"post_cancel_recovery_exact", recOK, fmt.Sprintf("finish=%s generated=%d token_sha=%s recovery_ok=%t", c.Recovery.FinishReason, c.Recovery.GeneratedTokens, c.Recovery.TokenIDsSHA256, recOK)},
		{"gpu_peak_within_device", gpuOK, fmt.Sprintf("max_peak_mib=%d gpu_total_mib=%d headroom_mib=%d samples=%d idle_before_mib=%d after_load_mib=%d", r.GPU.PeakMiB, gpuTotalMiBExpect, headroom, r.GPU.Samples, r.GPU.IdleBeforeMiB, r.GPU.AfterLoadMiB)},
		{"gpu_destroy_releases", gpuDoneOK, fmt.Sprintf("post_destroy_mib=%d idle_before_mib=%d residual_mib=%d threshold_mib=%d released_from_load_mib=%d destroy_ms=%.3f", r.GPU.PostDestroyMiB, r.GPU.IdleBeforeMiB, r.GPU.PostDestroyMiB-r.GPU.IdleBeforeMiB, gpuDestroyMaxMiB, r.GPU.AfterLoadMiB-r.GPU.PostDestroyMiB, r.GPU.DestroyMS)},
		{"production_code_unchanged", prodOK, fmt.Sprintf("production_code_changed=%t published_artifact_modified=%t", r.ProductionCodeChanged || r.Decision.ProductionCodeChanged, r.Decision.PublishedArtifactModified)},
	}
}
