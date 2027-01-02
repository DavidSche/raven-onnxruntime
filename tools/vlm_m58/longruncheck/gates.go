package main

import "fmt"

func callFieldsMatchForGate(c callRecord, spec fixtureSpec) bool {
	expected := expected2BTokens
	if spec.ID == chatFixtureID {
		expected = expected4BTokens
	}
	if c.TokenCount != len(c.TokenIDs) || !sameInts(c.TokenIDs, expected) || len(c.TokenIDs) != spec.GeneratedTokens {
		return false
	}
	if c.TokenIDsSHA256 != spec.TokenSHA || c.TokenIDsSHA256 != hashTokenIDs(c.TokenIDs) {
		return false
	}
	if c.TextSHA256 != sha256Hex([]byte(c.Text)) {
		return false
	}
	if spec.TextSHA != "" && c.TextSHA256 != spec.TextSHA {
		return false
	}
	return c.PromptTokens == spec.PromptTokens &&
		c.ImageTokens == spec.ImageTokens &&
		c.GeneratedTokens == spec.GeneratedTokens &&
		c.PrefillChunks == spec.PrefillChunks &&
		c.FinishReason == spec.FinishReason &&
		c.ItemCount == spec.ItemCount &&
		finitePositive(c.LatencyMS) &&
		finiteNonNeg(c.PrefillMS) &&
		finiteNonNeg(c.DecodeMS) &&
		finitePositive(c.DecodeTokensPerSecond)
}

func callsExactForGate(calls []callRecord, spec fixtureSpec) int {
	n := 0
	for i, c := range calls {
		if c.Index == i+1 && c.Error == "" && c.ExactBaseline && callFieldsMatchForGate(c, spec) {
			n++
		}
	}
	return n
}

func artifactOKForGate(a artifactRecord, spec artifactSpec) bool {
	return validateArtifact(a, spec) == nil
}

func fixtureOKForGate(f fixtureRecord, spec fixtureSpec) bool {
	return validateFixture(f, spec) == nil
}

func execOKForGate(e executionRecord, spec artifactSpec) bool {
	return validateExecution(e, spec) == nil
}

func baselineOKForGate(sc scenarioRecord, spec fixtureSpec) (bool, int) {
	exact := callsExactForGate(sc.Calls, spec)
	ok := sc.Success && sc.Error == "" && sc.DestroyError == "" && sc.ORTVersion == ortVersion &&
		sc.CallsCompleted == callsPerModel && len(sc.Calls) == callsPerModel && exact == callsPerModel
	return ok, exact
}

func gpuFitOKForGate(sc scenarioRecord) bool {
	if !sc.Success || sc.Error != "" || sc.GPU.SamplerError != "" || sc.GPU.Samples <= 0 ||
		sc.GPU.PeakMiB <= 0 || sc.GPU.PeakMiB > gpuTotalMiB || sc.GPU.IdleBeforeMiB <= 0 ||
		sc.GPU.ChildStartMiB <= 0 || sc.GPU.ChildStartMiB != sc.ChildStartMiB || sc.GPU.PostExitMiB <= 0 {
		return false
	}
	if sc.GPU.PeakMiB < sc.GPU.SampledPeakMiB || sc.GPU.PeakMiB < sc.GPU.ChildStartMiB {
		return false
	}
	for _, cp := range sc.Resource.Checkpoints {
		if cp.GPUUsedMiB <= 0 || cp.GPUUsedMiB > gpuTotalMiB || cp.GPUUsedMiB > sc.GPU.PeakMiB {
			return false
		}
	}
	if sc.Resource.AfterLoad.GPUUsedMiB <= 0 || sc.Resource.PostRun.GPUUsedMiB <= 0 || sc.Resource.PostDestroy.GPUUsedMiB <= 0 {
		return false
	}
	return sc.Resource.PostDestroy.GPUUsedMiB <= gpuTotalMiB
}

func gpuDestroyOKForGate(sc scenarioRecord) bool {
	if !sc.Success || sc.GPU.PostExitMiB <= 0 || sc.Resource.PostDestroy.GPUUsedMiB <= 0 || sc.ChildStartMiB <= 0 {
		return false
	}
	return sc.Resource.PostDestroy.GPUUsedMiB-sc.ChildStartMiB <= gpuDestroyMax
}

func processMemoryOKForGate(sc scenarioRecord) bool {
	r := sc.Resource
	if !sc.Success || r.ProcessSampleIntervalMS != procIntervalMS || len(r.Checkpoints) != 6 ||
		r.ProcessSamples <= 0 || r.PeakWorkingSetBytes == 0 || r.PeakPagefileBytes == 0 || r.PageFaultCount == 0 {
		return false
	}
	if r.PostRunGrowthWorkingSetMiB > processMaxMiB || r.PostRunGrowthPagefileMiB > processMaxMiB {
		return false
	}
	if r.CheckpointWorkingSetSpreadMiB > processMaxMiB || r.CheckpointPagefileSpreadMiB > processMaxMiB {
		return false
	}
	return r.PeakWorkingSetBytes >= r.PostRun.WorkingSetBytes && r.PeakPagefileBytes >= r.PostRun.PagefileBytes
}

func processDestroyOKForGate(sc scenarioRecord) bool {
	r := sc.Resource
	if !sc.Success || len(r.Checkpoints) != 6 || r.PostDestroy.WorkingSetBytes == 0 || r.PostDestroy.PagefileBytes == 0 {
		return false
	}
	if r.PostDestroyResidualWorkingSetMiB > processMaxMiB || r.PostDestroyResidualPagefileMiB > processMaxMiB {
		return false
	}
	if r.PostDestroyDeltaWorkingSetMiB > destroyMaxMiB || r.PostDestroyDeltaPagefileMiB > destroyMaxMiB {
		return false
	}
	return r.PostDestroyHandleDelta <= handleMaxDelta
}

func latencyOKForGate(sc scenarioRecord) bool {
	l := sc.Latency
	return sc.Success && sc.Error == "" && sc.CallsCompleted == callsPerModel && len(sc.Calls) == callsPerModel &&
		l.Count == callsPerModel && finitePositive(sc.LoopWallMS) && finiteNonNeg(sc.DestroyMS) &&
		finitePositive(l.P50MS) && finitePositive(l.P95MS) && finitePositive(l.P99MS) &&
		finitePositive(l.MaxMS) && finitePositive(l.P95OverP50) && l.P95OverP50 <= p95P50Max
}

func computeGates(r *report) []gateCheck {
	sc2 := r.Scenarios[0]
	sc4 := r.Scenarios[1]
	hostOK := r.Host.OS == "windows" && r.Host.Arch == "amd64" && r.Host.GoVersion != "" && r.Host.NumCPU > 0 &&
		r.Host.GPUName != "" && r.Host.GPUDriver != "" && r.Host.GPUTotalMiB == gpuTotalMiB &&
		r.Host.NvidiaSMIPath != "" && r.Host.ORTVersion == ortVersion
	f2OK := fixtureOKForGate(r.Fixtures.Detect, detectSpec)
	f4OK := fixtureOKForGate(r.Fixtures.Chat, chatSpec)
	a2OK := artifactOKForGate(r.Artifacts.Wevisone2B, spec2B) && f2OK
	a4OK := artifactOKForGate(r.Artifacts.Qwen3VL4B, spec4B) && f4OK
	e2OK := execOKForGate(sc2.Execution, spec2B)
	e4OK := execOKForGate(sc4.Execution, spec4B)
	b2OK, b2Exact := baselineOKForGate(sc2, detectSpec)
	b4OK, b4Exact := baselineOKForGate(sc4, chatSpec)
	g2OK := gpuFitOKForGate(sc2)
	g4OK := gpuFitOKForGate(sc4)
	gd2OK := gpuDestroyOKForGate(sc2)
	gd4OK := gpuDestroyOKForGate(sc4)
	pm2OK := processMemoryOKForGate(sc2)
	pm4OK := processMemoryOKForGate(sc4)
	pd2OK := processDestroyOKForGate(sc2)
	pd4OK := processDestroyOKForGate(sc4)
	lat2OK := latencyOKForGate(sc2)
	lat4OK := latencyOKForGate(sc4)
	prodOK := !r.ProductionCodeChanged && !r.Decision.ProductionCodeChanged && !r.Decision.PublishedArtifactModified
	gpuHeadroom := func(sc scenarioRecord) int { return gpuTotalMiB - sc.GPU.PeakMiB }
	return []gateCheck{
		{"host_and_gpu_probe", hostOK, fmt.Sprintf("os_arch=%s/%s gpu_probed=true total_mib=%d ort_version=%s", r.Host.OS, r.Host.Arch, r.Host.GPUTotalMiB, r.Host.ORTVersion)},
		{"artifact_binding_2b", a2OK, fmt.Sprintf("manifest_sha256=%s bytes=%d weights_sha256=%s fixture_sha256=%s binding_ok=%t", r.Artifacts.Wevisone2B.ManifestSHA256, r.Artifacts.Wevisone2B.ManifestBytes, r.Artifacts.Wevisone2B.WeightsSHA256, r.Fixtures.Detect.SHA256, a2OK)},
		{"artifact_binding_4b", a4OK, fmt.Sprintf("manifest_sha256=%s bytes=%d weights_sha256=%s fixture_sha256=%s binding_ok=%t", r.Artifacts.Qwen3VL4B.ManifestSHA256, r.Artifacts.Qwen3VL4B.ManifestBytes, r.Artifacts.Qwen3VL4B.WeightsSHA256, r.Fixtures.Chat.SHA256, a4OK)},
		{"execution_strict_cuda_2b", e2OK, fmt.Sprintf("provider=%s strict_ep=%t variant=%s contract=%s vision=%s embed=%s decoder=%s mask=%s execution_ok=%t", sc2.Execution.Provider, sc2.Execution.StrictEP, sc2.Execution.Variant, sc2.Execution.GraphContractVersion, sc2.Execution.VisionProvider, sc2.Execution.EmbedProvider, sc2.Execution.DecoderProvider, sc2.Execution.MaskProvider, e2OK)},
		{"execution_strict_cuda_4b", e4OK, fmt.Sprintf("provider=%s strict_ep=%t variant=%s contract=%s vision=%s embed=%s decoder=%s mask=%s execution_ok=%t", sc4.Execution.Provider, sc4.Execution.StrictEP, sc4.Execution.Variant, sc4.Execution.GraphContractVersion, sc4.Execution.VisionProvider, sc4.Execution.EmbedProvider, sc4.Execution.DecoderProvider, sc4.Execution.MaskProvider, e4OK)},
		{"baseline_2b_exact", b2OK, fmt.Sprintf("calls=%d exact=%d generated=%d items=%d prompt=%d image=%d chunks=%d finish=%s token_sha=%s", len(sc2.Calls), b2Exact, detectGen, detectItems, detectPrompt, detectImageToks, detectChunks, detectFinish, detectTokenSHA)},
		{"baseline_4b_exact", b4OK, fmt.Sprintf("calls=%d exact=%d generated=%d items=%d prompt=%d image=%d chunks=%d finish=%s token_sha=%s", len(sc4.Calls), b4Exact, chatGen, chatItems, chatPrompt, chatImageToks, chatChunks, chatFinish, chatTokenSHA)},
		{"gpu_peak_within_device_2b", g2OK, fmt.Sprintf("max_peak_mib=%d gpu_total_mib=%d headroom_mib=%d samples=%d", sc2.GPU.PeakMiB, gpuTotalMiB, gpuHeadroom(sc2), sc2.GPU.Samples)},
		{"gpu_peak_within_device_4b", g4OK, fmt.Sprintf("max_peak_mib=%d gpu_total_mib=%d headroom_mib=%d samples=%d", sc4.GPU.PeakMiB, gpuTotalMiB, gpuHeadroom(sc4), sc4.GPU.Samples)},
		{"gpu_destroy_releases_2b", gd2OK, fmt.Sprintf("post_destroy_mib=%d child_start_mib=%d residual_mib=%d threshold_mib=%d", sc2.Resource.PostDestroy.GPUUsedMiB, sc2.ChildStartMiB, sc2.Resource.PostDestroy.GPUUsedMiB-sc2.ChildStartMiB, gpuDestroyMax)},
		{"gpu_destroy_releases_4b", gd4OK, fmt.Sprintf("post_destroy_mib=%d child_start_mib=%d residual_mib=%d threshold_mib=%d", sc4.Resource.PostDestroy.GPUUsedMiB, sc4.ChildStartMiB, sc4.Resource.PostDestroy.GPUUsedMiB-sc4.ChildStartMiB, gpuDestroyMax)},
		{"process_memory_bounded_2b", pm2OK, fmt.Sprintf("peak_working_set_mib=%.3f post_run_growth_working_set_mib=%.3f post_run_growth_pagefile_mib=%.3f checkpoint_working_set_spread_mib=%.3f threshold_mib=%.3f", sc2.Resource.PeakWorkingSetMiB, sc2.Resource.PostRunGrowthWorkingSetMiB, sc2.Resource.PostRunGrowthPagefileMiB, sc2.Resource.CheckpointWorkingSetSpreadMiB, processMaxMiB)},
		{"process_memory_bounded_4b", pm4OK, fmt.Sprintf("peak_working_set_mib=%.3f post_run_growth_working_set_mib=%.3f post_run_growth_pagefile_mib=%.3f checkpoint_working_set_spread_mib=%.3f threshold_mib=%.3f", sc4.Resource.PeakWorkingSetMiB, sc4.Resource.PostRunGrowthWorkingSetMiB, sc4.Resource.PostRunGrowthPagefileMiB, sc4.Resource.CheckpointWorkingSetSpreadMiB, processMaxMiB)},
		{"process_destroy_releases_2b", pd2OK, fmt.Sprintf("post_destroy_residual_working_set_mib=%.3f post_destroy_delta_working_set_mib=%.3f post_destroy_residual_pagefile_mib=%.3f post_destroy_delta_pagefile_mib=%.3f post_destroy_handle_delta=%d threshold_mib=%.3f delta_threshold_mib=%.3f handle_threshold=%d", sc2.Resource.PostDestroyResidualWorkingSetMiB, sc2.Resource.PostDestroyDeltaWorkingSetMiB, sc2.Resource.PostDestroyResidualPagefileMiB, sc2.Resource.PostDestroyDeltaPagefileMiB, sc2.Resource.PostDestroyHandleDelta, processMaxMiB, destroyMaxMiB, handleMaxDelta)},
		{"process_destroy_releases_4b", pd4OK, fmt.Sprintf("post_destroy_residual_working_set_mib=%.3f post_destroy_delta_working_set_mib=%.3f post_destroy_residual_pagefile_mib=%.3f post_destroy_delta_pagefile_mib=%.3f post_destroy_handle_delta=%d threshold_mib=%.3f delta_threshold_mib=%.3f handle_threshold=%d", sc4.Resource.PostDestroyResidualWorkingSetMiB, sc4.Resource.PostDestroyDeltaWorkingSetMiB, sc4.Resource.PostDestroyResidualPagefileMiB, sc4.Resource.PostDestroyDeltaPagefileMiB, sc4.Resource.PostDestroyHandleDelta, processMaxMiB, destroyMaxMiB, handleMaxDelta)},
		{"latency_p95_bounded_2b", lat2OK, fmt.Sprintf("calls=%d p50_ms=%.3f p95_ms=%.3f p99_ms=%.3f max_ms=%.3f p95_over_p50=%.6f threshold=%.6f", sc2.Latency.Count, sc2.Latency.P50MS, sc2.Latency.P95MS, sc2.Latency.P99MS, sc2.Latency.MaxMS, sc2.Latency.P95OverP50, p95P50Max)},
		{"latency_p95_bounded_4b", lat4OK, fmt.Sprintf("calls=%d p50_ms=%.3f p95_ms=%.3f p99_ms=%.3f max_ms=%.3f p95_over_p50=%.6f threshold=%.6f", sc4.Latency.Count, sc4.Latency.P50MS, sc4.Latency.P95MS, sc4.Latency.P99MS, sc4.Latency.MaxMS, sc4.Latency.P95OverP50, p95P50Max)},
		{"production_code_unchanged", prodOK, fmt.Sprintf("production_code_changed=%t published_artifact_modified=%t", r.ProductionCodeChanged || r.Decision.ProductionCodeChanged, r.Decision.PublishedArtifactModified)},
	}
}

func validateGates(r *report) error {
	want := computeGates(r)
	if len(r.GateChecks) != len(expectedGateIDs) || len(want) != len(expectedGateIDs) {
		return fmt.Errorf("gate count=%d computed=%d want %d", len(r.GateChecks), len(want), len(expectedGateIDs))
	}
	passed := 0
	for i, w := range want {
		g := r.GateChecks[i]
		if g.ID != expectedGateIDs[i] || w.ID != expectedGateIDs[i] {
			return fmt.Errorf("gate[%d] id=%q/%q want %q", i, g.ID, w.ID, expectedGateIDs[i])
		}
		if g.Passed != w.Passed {
			return fmt.Errorf("gate %s passed=%v want %v", g.ID, g.Passed, w.Passed)
		}
		if g.Detail != w.Detail {
			return fmt.Errorf("gate %s detail=%q want %q", g.ID, g.Detail, w.Detail)
		}
		if w.Passed {
			passed++
		}
	}
	failed := len(want) - passed
	all := failed == 0
	if r.GateTotal != len(expectedGateIDs) || r.GatePassed != passed || r.GateFailed != failed || r.GateAllPassed != all {
		return fmt.Errorf("gate totals total/passed/failed/all=%d/%d/%d/%v want %d/%d/%d/%v", r.GateTotal, r.GatePassed, r.GateFailed, r.GateAllPassed, len(expectedGateIDs), passed, failed, all)
	}
	return nil
}
