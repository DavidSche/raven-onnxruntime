package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
	"time"
)

func decodeReport(raw []byte) (*report, error) {
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.DisallowUnknownFields()
	var r report
	if err := dec.Decode(&r); err != nil {
		return nil, fmt.Errorf("decode report: %w", err)
	}
	var extra any
	if err := dec.Decode(&extra); err != io.EOF {
		if err == nil {
			return nil, fmt.Errorf("trailing JSON value after report")
		}
		return nil, fmt.Errorf("trailing data after report: %w", err)
	}
	return &r, nil
}

func validateReport(raw []byte, expectedSHA string) (*report, error) {
	if len(raw) != reportBytes {
		return nil, fmt.Errorf("report bytes=%d want %d", len(raw), reportBytes)
	}
	if bytes.IndexByte(raw, '\r') >= 0 {
		return nil, fmt.Errorf("report contains CR byte")
	}
	if raw[len(raw)-1] != '\n' {
		return nil, fmt.Errorf("report does not end with LF")
	}
	got := sha256Hex(raw)
	if got != reportSHA256 || got != expectedSHA {
		return nil, fmt.Errorf("report sha256=%s want=%s expected=%s", got, reportSHA256, expectedSHA)
	}
	r, err := decodeReport(raw)
	if err != nil {
		return nil, err
	}
	if err := validateReportFields(r); err != nil {
		return nil, err
	}
	return r, nil
}

func validateReportFields(r *report) error {
	if r.Schema != schema || r.ReportType != reportType || r.RunnerPrefix != runnerPrefix ||
		r.Method != reportMethod || r.ProductionCodeChanged ||
		r.AdoptionStatus != adoptionStatus {
		return fmt.Errorf("top-level identity/metadata mismatch")
	}
	if _, err := time.Parse(time.RFC3339, r.GeneratedAt); err != nil {
		return fmt.Errorf("generated_at %q is not RFC3339: %w", r.GeneratedAt, err)
	}
	if err := validateHost(r.Host, r.GPU); err != nil {
		return err
	}
	if !artifactOK(r.Artifact, spec4B) {
		return fmt.Errorf("artifact binding mismatch")
	}
	if len(r.Fixtures) != len(allFixtureSpecs) {
		return fmt.Errorf("fixtures count=%d want %d", len(r.Fixtures), len(allFixtureSpecs))
	}
	for i, spec := range allFixtureSpecs {
		if !fixtureOK(r.Fixtures[i], spec) {
			return fmt.Errorf("fixture[%d] %s mismatch", i, spec.ID)
		}
	}
	if err := validateProbeConfig(r.ProbeConfig); err != nil {
		return err
	}
	if !execOK(r.Execution) {
		return fmt.Errorf("execution record mismatch")
	}
	if !finitePositive(r.InitMS) {
		return fmt.Errorf("init_ms not finite positive: %v", r.InitMS)
	}
	if err := validateBaseline(r); err != nil {
		return err
	}
	if err := validateLongtail(r); err != nil {
		return err
	}
	if err := validateConcurrency(r); err != nil {
		return err
	}
	if err := validateCancellation(r.Cancellation); err != nil {
		return err
	}
	if err := validateGPU(r); err != nil {
		return err
	}
	if err := validateDecision(r); err != nil {
		return err
	}
	if err := validateGates(r); err != nil {
		return err
	}
	return nil
}

func validateHost(h hostRecord, g gpuRecord) error {
	if h.OS != "windows" || h.Arch != "amd64" || h.GoVersion == "" || h.NumCPU <= 0 ||
		h.GPUName == "" || h.GPUDriver == "" || h.GPUTotalMiB != gpuTotalMiBExpect ||
		h.NvidiaSMIPath == "" || h.ORTVersion != ortVersionExpect ||
		g.Sampler != gpuSamplerDescr || g.IntervalMS != gpuPollIntervalMS {
		return fmt.Errorf("host/gpu probe metadata mismatch")
	}
	return nil
}

func validateProbeConfig(p probeConfigRecord) error {
	if p.BaselineRepeats != baselineRepeats || p.LongtailCalls != longtailCalls ||
		p.SameFixtureWorkers != sameWorkers || p.MixedFixtureWorkers != mixedWorkers ||
		p.GPUSampleIntervalMS != gpuPollIntervalMS || p.Temperature != temperatureReq ||
		!p.HashVerifyEnabled || p.SystemPrompt != systemPrompt || p.ImagePrompt != imagePrompt ||
		p.TextOnlyPrompt != textOnlyPrompt || p.ImageMaxNewTokens != imageMaxNew ||
		p.TextOnlyMaxNewTokens != textOnlyMaxNew || p.MidCancelMaxNewTokens != midCancelMaxNew ||
		p.QueuedActiveMaxTokens != queuedActiveMax || p.MidCancelDelayMS != midCancelDelayMS ||
		p.QueuedStartDelayMS != queuedDelayMS {
		return fmt.Errorf("probe_config mismatch")
	}
	return nil
}

func validateBaseline(r *report) error {
	if len(r.BaselineMatrix) != len(allFixtureSpecs) {
		return fmt.Errorf("baseline matrix count=%d want %d", len(r.BaselineMatrix), len(allFixtureSpecs))
	}
	if !exactCall(r.Warmup, 1, smallSpec) {
		return fmt.Errorf("warmup record mismatch")
	}
	for i, spec := range allFixtureSpecs {
		b := r.BaselineMatrix[i]
		if b.CaseID != spec.ID || len(b.Repeats) != baselineRepeats ||
			b.ExactCount != baselineRepeats || !b.AllExact {
			return fmt.Errorf("baseline[%s] metadata mismatch", spec.ID)
		}
		if !near6(b.MeanLatencyMS, baselineMean(b.Repeats)) {
			return fmt.Errorf("baseline[%s] mean_latency_ms mismatch", spec.ID)
		}
		for j, c := range b.Repeats {
			if !exactCall(c, j+1, spec) {
				return fmt.Errorf("baseline[%s] repeat %d mismatch", spec.ID, j+1)
			}
		}
	}
	return nil
}

func validateLongtail(r *report) error {
	if len(r.LongtailCalls) != longtailCalls {
		return fmt.Errorf("longtail calls=%d want %d", len(r.LongtailCalls), longtailCalls)
	}
	for i, c := range r.LongtailCalls {
		if !exactCall(c, i+1, smallSpec) {
			return fmt.Errorf("longtail call %d mismatch", i+1)
		}
	}
	want := deriveLatency(r.LongtailCalls)
	l := r.LongtailLatency
	if l.Count != longtailCalls || !near6(l.MinMS, want.MinMS) || !near6(l.P50MS, want.P50MS) ||
		!near6(l.P90MS, want.P90MS) || !near6(l.P95MS, want.P95MS) || !near6(l.P99MS, want.P99MS) ||
		!near6(l.MaxMS, want.MaxMS) || !near6(l.MeanMS, want.MeanMS) || !near6(l.TotalMS, want.TotalMS) ||
		!near6(l.P95OverP50, want.P95OverP50) ||
		!near6(l.DecodeTokensPerSecondMean, want.DecodeTokensPerSecondMean) {
		return fmt.Errorf("longtail latency aggregate mismatch")
	}
	if !finitePositive(l.P50MS) || !finitePositive(l.P95MS) || !finitePositive(l.P99MS) ||
		!finitePositive(l.MaxMS) || !finitePositive(l.P95OverP50) || l.P95OverP50 > latencyP95P50Max {
		return fmt.Errorf("longtail latency bounds failed p95_over_p50=%v", l.P95OverP50)
	}
	return nil
}

func validateConcurrency(r *report) error {
	if err := validateConcurrencyRecord(r.SameFixtureConcurrency, "same_fixture", "same_fixture_four_workers", sameFixtureSerialRef(r)); err != nil {
		return err
	}
	if err := validateConcurrencyRecord(r.MixedFixtureConcurrency, "mixed_fixtures", "mixed_fixtures_four_workers", mixedFixtureSerialRef(r)); err != nil {
		return err
	}
	return nil
}

func validateConcurrencyRecord(c concurrencyRecord, mode, name string, serialRef float64) error {
	if c.Name != name || c.Mode != mode || c.Workers != 4 || len(c.Calls) != 4 ||
		c.ExactCount != 4 || !c.AllExact || !finitePositive(c.WallMS) ||
		!finitePositive(c.SerialReferenceMS) || !finitePositive(c.WallOverSerial) ||
		!near6(c.SerialReferenceMS, serialRef) || !near6(c.WallOverSerial, round6(c.WallMS/serialRef)) ||
		c.WallOverSerial < serialMinRatio || c.WallOverSerial > serialMaxRatio {
		return fmt.Errorf("%s aggregate mismatch", mode)
	}
	for i, call := range c.Calls {
		var spec fixtureSpec
		if mode == "same_fixture" {
			spec = smallSpec
		} else {
			spec, _ = lookupFixtureSpec(mixedFixtureIDs[i])
		}
		if !exactCall(call, i+1, spec) {
			return fmt.Errorf("%s call %d mismatch", mode, i+1)
		}
	}
	return nil
}

func validateCancellation(c cancellationRecord) error {
	pre, mid, queued, recovery := cancellationOK(c)
	if !pre {
		return fmt.Errorf("pre_cancel record mismatch")
	}
	if !mid {
		return fmt.Errorf("mid_decode cancellation record mismatch")
	}
	if !queued {
		return fmt.Errorf("queued cancellation record mismatch")
	}
	if !recovery {
		return fmt.Errorf("post-cancel recovery record mismatch")
	}
	return nil
}

func validateGPU(r *report) error {
	if !gpuPeakOK(r) {
		return fmt.Errorf("gpu peak/sampler gate failed")
	}
	if !gpuDestroyOK(r) {
		return fmt.Errorf("gpu destroy/residual gate failed")
	}
	if r.GPU.PeakMiB != computePeak(r) {
		return fmt.Errorf("gpu peak_mib=%d != computed %d", r.GPU.PeakMiB, computePeak(r))
	}
	return nil
}

func expectedConclusion(r *report) string {
	baseExact, longExact := 0, 0
	if len(r.BaselineMatrix) == len(allFixtureSpecs) {
		for i, spec := range allFixtureSpecs {
			b := r.BaselineMatrix[i]
			if b.CaseID != spec.ID || len(b.Repeats) != baselineRepeats {
				continue
			}
			for j, c := range b.Repeats {
				if exactCall(c, j+1, spec) {
					baseExact++
				}
			}
		}
	}
	if len(r.LongtailCalls) == longtailCalls {
		for i, c := range r.LongtailCalls {
			if exactCall(c, i+1, smallSpec) {
				longExact++
			}
		}
	}
	return fmt.Sprintf(
		"Across a 5-fixture baseline matrix (2 repeats each) plus 10 sequential long-tail calls on small_96x64, the published Qwen3-VL-4B fp16 contract-v3 engine produced exact deterministic outputs (baseline %d/10, longtail %d/10). Same-engine 4-way concurrency stayed serialized (wall/serial=%.6f same, %.6f mixed) with all outputs exact. Pre-cancel, mid-decode cancel (%d tokens, %.3fms), and queued-cancel (%d tokens, %.3fms wait) completed without corrupting a post-cancel recovery request. Whole-device GPU peak was %d MiB of %d MiB (headroom %d MiB), post-destroy residual was %d MiB over idle. Evidence is diagnostic only; no production code, artifact, manifest, or default changed.",
		baseExact, longExact,
		r.SameFixtureConcurrency.WallOverSerial, r.MixedFixtureConcurrency.WallOverSerial,
		r.Cancellation.MidDecode.GeneratedTokens, r.Cancellation.MidDecode.LatencyMS,
		r.Cancellation.QueuedCancel.GeneratedTokens, r.Cancellation.QueuedCancel.LatencyMS,
		r.GPU.PeakMiB, gpuTotalMiBExpect, gpuTotalMiBExpect-r.GPU.PeakMiB,
		r.GPU.PostDestroyMiB-r.GPU.IdleBeforeMiB,
	)
}

func validateDecision(r *report) error {
	d := r.Decision
	if d.AdoptionStatus != adoptionStatus || d.ProductionCodeChanged || d.Recommended ||
		d.Adopted || d.PublishedArtifactModified {
		return fmt.Errorf("decision flags mismatch")
	}
	if len(d.Limitations) != len(limitations()) {
		return fmt.Errorf("limitations count=%d want %d", len(d.Limitations), len(limitations()))
	}
	wantLim := limitations()
	for i := range wantLim {
		if d.Limitations[i] != wantLim[i] {
			return fmt.Errorf("limitation[%d] mismatch", i)
		}
	}
	want := expectedConclusion(r)
	if d.Conclusion != want {
		return fmt.Errorf("conclusion mismatch: got=%q want=%q", d.Conclusion, want)
	}
	return nil
}

func validateGates(r *report) error {
	if r.GateTotal != gateTotalExpect || r.GatePassed != gateTotalExpect || r.GateFailed != 0 ||
		!r.GateAllPassed {
		return fmt.Errorf("gate totals mismatch total=%d passed=%d failed=%d all=%v",
			r.GateTotal, r.GatePassed, r.GateFailed, r.GateAllPassed)
	}
	if r.GateAllPassed != (r.GateFailed == 0) {
		return fmt.Errorf("gate_all_passed inconsistent with failed=%d", r.GateFailed)
	}
	want := computeGates(r)
	if len(r.GateChecks) != len(want) || len(want) != gateTotalExpect {
		return fmt.Errorf("gate_checks len=%d want=%d", len(r.GateChecks), len(want))
	}
	passed := 0
	for i := range want {
		got := r.GateChecks[i]
		if got.ID != want[i].ID || got.Passed != want[i].Passed || got.Detail != want[i].Detail {
			return fmt.Errorf("gate[%d] %q mismatch got=%+v want=%+v", i, want[i].ID, got, want[i])
		}
		if got.Passed {
			passed++
		}
	}
	if passed != r.GatePassed {
		return fmt.Errorf("gate passed count=%d want=%d", passed, r.GatePassed)
	}
	return nil
}

func validateSourceManifest(raw []byte, repoRoot string) error {
	if len(raw) != sourceManifestBytes {
		return fmt.Errorf("source manifest bytes=%d want %d", len(raw), sourceManifestBytes)
	}
	if got := sha256Hex(raw); got != sourceManifestSHA {
		return fmt.Errorf("source manifest sha256=%s want %s", got, sourceManifestSHA)
	}
	return validateSourceManifestText(string(raw), repoRoot)
}

func validateSourceManifestText(rawText string, repoRoot string) error {
	text := stringsTrimSuffix(rawText, "\n")
	lines := strings.Split(text, "\n")
	if len(lines) < 6 {
		return fmt.Errorf("source manifest too short: %d lines", len(lines))
	}
	wantHeader := []string{
		"# schema " + sourceManifestSchema,
		"# roots " + sourceManifestRoots,
		"# suffixes " + sourceManifestSuffixes,
		"# aggregate_sha256 " + sourceManifestAgg,
		fmt.Sprintf("# files %d lines %d", sourceManifestFiles, sourceManifestLines),
	}
	for i, want := range wantHeader {
		if lines[i] != want {
			return fmt.Errorf("source manifest header line %d mismatch: got=%q want=%q", i+1, lines[i], want)
		}
	}
	fileLines := lines[5:]
	if len(fileLines) != sourceManifestFiles {
		return fmt.Errorf("source manifest file entries=%d want %d", len(fileLines), sourceManifestFiles)
	}
	perFile := make([]string, 0, len(fileLines))
	totalLines := 0
	prevPath := ""
	for i, line := range fileLines {
		parts := strings.SplitN(line, "  ", 2)
		if len(parts) != 2 || !isHex64(parts[0]) {
			return fmt.Errorf("source manifest entry %d malformed", i+1)
		}
		digest, path := parts[0], parts[1]
		if path == "" || strings.Contains(path, "\\") || strings.HasPrefix(path, "/") ||
			(!strings.HasPrefix(path, "vision/vlm/") && !strings.HasPrefix(path, "tools/vlm_m59/")) ||
			strings.Contains(path, "/../") || strings.HasPrefix(path, "../") ||
			strings.Contains(path, "concurrentcheck") || path <= prevPath {
			return fmt.Errorf("source manifest entry %d invalid path %q", i+1, path)
		}
		if !strings.HasSuffix(path, ".go") && !strings.HasSuffix(path, ".py") {
			return fmt.Errorf("source manifest entry %d invalid suffix %q", i+1, path)
		}
		full := filepath.Join(repoRoot, filepath.FromSlash(path))
		rawFile, err := os.ReadFile(full)
		if err != nil {
			return fmt.Errorf("read %s: %w", path, err)
		}
		if got := sha256Hex(rawFile); got != digest {
			return fmt.Errorf("%s sha256=%s want %s", path, got, digest)
		}
		perFile = append(perFile, digest)
		totalLines += countSourceLines(rawFile)
		prevPath = path
	}
	if totalLines != sourceManifestLines {
		return fmt.Errorf("source manifest total lines=%d want %d", totalLines, sourceManifestLines)
	}
	agg := sha256Hex([]byte(strings.Join(perFile, "\n") + "\n"))
	if agg != sourceManifestAgg {
		return fmt.Errorf("source manifest aggregate=%s want %s", agg, sourceManifestAgg)
	}
	return nil
}

func validateModelManifest(raw []byte, r *report) error {
	if len(raw) != manifest4BBytes {
		return fmt.Errorf("model manifest bytes=%d want %d", len(raw), manifest4BBytes)
	}
	if got := sha256Hex(raw); got != manifest4BSHA {
		return fmt.Errorf("model manifest sha256=%s want %s", got, manifest4BSHA)
	}
	var m manifestCheck
	if err := json.Unmarshal(raw, &m); err != nil {
		return fmt.Errorf("parse model manifest: %w", err)
	}
	if m.VLM.ModelFamily != model4BFamily || m.VLM.ModelRevision != model4BRevision ||
		m.VLM.WeightsSHA256 != weights4BSHA || m.VLM.GraphContractVersion != 3 ||
		m.VLM.Quantization.ActiveVariant != activeVariant4B {
		return fmt.Errorf("model manifest fields mismatch")
	}
	if !artifactOK(r.Artifact, spec4B) {
		return fmt.Errorf("report artifact not bound to expected 4B manifest")
	}
	return nil
}

func validateModelManifest2B(raw []byte) error {
	if len(raw) != manifest2BBytes {
		return fmt.Errorf("model manifest 2B bytes=%d want %d", len(raw), manifest2BBytes)
	}
	if got := sha256Hex(raw); got != manifest2BSHA {
		return fmt.Errorf("model manifest 2B sha256=%s want %s", got, manifest2BSHA)
	}
	var m manifestCheck
	if err := json.Unmarshal(raw, &m); err != nil {
		return fmt.Errorf("parse model manifest 2B: %w", err)
	}
	if m.VLM.ModelFamily != model2BFamily || m.VLM.ModelRevision != model2BRevision ||
		m.VLM.WeightsSHA256 != weights2BSHA || m.VLM.GraphContractVersion != 3 ||
		m.VLM.Quantization.ActiveVariant != activeVariant2B {
		return fmt.Errorf("model manifest 2B fields mismatch")
	}
	return nil
}
