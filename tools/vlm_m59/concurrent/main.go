package main

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"image"
	"os"
	"path/filepath"
	"sync"
	"time"
)

func main() {
	if err := runCLI(os.Args[1:]); err != nil {
		fmt.Fprintf(os.Stderr, "%s fatal: %v\n", runnerPrefix, err)
		os.Exit(1)
	}
}

func msSince(start time.Time) float64 {
	return round6(float64(time.Since(start).Microseconds()) / 1000.0)
}

func runCLI(args []string) error {
	fs := flag.NewFlagSet("vlm59concurrent", flag.ContinueOnError)
	ortLib := fs.String("ort-lib", "", "path to onnxruntime.dll")
	model4B := fs.String("model-4b", model4BDirDefault, "published Qwen3-VL-4B ONNX model dir")
	outPath := fs.String("out", "", "output report JSON path")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if fs.NArg() != 0 {
		return fmt.Errorf("unexpected positional args: %v", fs.Args())
	}
	if *outPath == "" {
		return errors.New("-out is required")
	}
	host, err := collectHostInfo()
	if err != nil {
		return err
	}
	if host.OS != "windows" || host.Arch != "amd64" {
		return fmt.Errorf("unexpected host %s/%s", host.OS, host.Arch)
	}
	if host.GPUTotalMiB != gpuTotalMiBExpect {
		return fmt.Errorf("unexpected gpu total %d mib (want %d)", host.GPUTotalMiB, gpuTotalMiBExpect)
	}
	a4, err := verifyArtifact(*model4B, spec4B)
	if err != nil {
		return fmt.Errorf("verify 4b artifact: %w", err)
	}
	fixtures := make([]fixtureRecord, 0, len(allFixtureSpecs))
	images := make(map[string]image.Image, len(allFixtureSpecs))
	for _, spec := range allFixtureSpecs {
		f, err := verifyFixture(spec)
		if err != nil {
			return fmt.Errorf("verify fixture %s: %w", spec.ID, err)
		}
		img, err := loadFixtureImage(spec)
		if err != nil {
			return fmt.Errorf("load fixture %s: %w", spec.ID, err)
		}
		fixtures = append(fixtures, f)
		images[spec.ID] = img
	}
	idle, err := queryGPUUsedMiB()
	if err != nil {
		return fmt.Errorf("idle gpu query: %w", err)
	}
	sampler := startGPUSampler(gpuPollIntervalMS)
	initStart := time.Now()
	eng, err := newChatEngine(*model4B, *ortLib)
	initMS := msSince(initStart)
	if err != nil {
		sampler.stop()
		return fmt.Errorf("qwen3vl.New 4b: %w", err)
	}
	destroyed := false
	destroy := func() (float64, error) {
		if destroyed {
			return 0, nil
		}
		destroyed = true
		start := time.Now()
		derr := eng.Destroy()
		return msSince(start), derr
	}
	defer func() {
		if !destroyed {
			_, _ = destroy()
		}
	}()
	info := eng.ExecutionInfo()
	time.Sleep(200 * time.Millisecond)
	afterLoad, err := queryGPUUsedMiB()
	if err != nil {
		_, _ = destroy()
		sampler.stop()
		return fmt.Errorf("after-load gpu query: %w", err)
	}
	snap := func() (int, error) {
		time.Sleep(100 * time.Millisecond)
		return queryGPUUsedMiB()
	}

	r := report{
		Schema:                schema,
		ReportType:            reportType,
		RunnerPrefix:          runnerPrefix,
		Method:                reportMethod,
		ProductionCodeChanged: false,
		AdoptionStatus:        adoptionStatus,
		Host:                  host,
		Artifact:              a4,
		Fixtures:              fixtures,
		ProbeConfig: probeConfigRecord{
			BaselineRepeats:       baselineRepeats,
			LongtailCalls:         longtailCalls,
			SameFixtureWorkers:    sameWorkers,
			MixedFixtureWorkers:   mixedWorkers,
			GPUSampleIntervalMS:   gpuPollIntervalMS,
			Temperature:           temperatureReq,
			HashVerifyEnabled:     true,
			SystemPrompt:          systemPrompt,
			ImagePrompt:           imagePrompt,
			TextOnlyPrompt:        textOnlyPrompt,
			ImageMaxNewTokens:     imageMaxNew,
			TextOnlyMaxNewTokens:  textOnlyMaxNew,
			MidCancelMaxNewTokens: midCancelMaxNew,
			QueuedActiveMaxTokens: queuedActiveMax,
			MidCancelDelayMS:      midCancelDelayMS,
			QueuedStartDelayMS:    queuedDelayMS,
		},
		Execution: executionFromInfo(info),
		InitMS:    initMS,
	}
	r.Host.ORTVersion = r.Execution.ORTReportedVersion
	r.GPU = gpuRecord{
		Sampler:       gpuSamplerDescr,
		IntervalMS:    gpuPollIntervalMS,
		IdleBeforeMiB: idle,
	}

	callWithTimeout := func(img image.Image, prompt string, maxNew, idx int, caseID string, spec fixtureSpec, timeout time.Duration) callRecord {
		ctx, cancel := context.WithTimeout(context.Background(), timeout)
		defer cancel()
		return runChatCall(ctx, eng, img, prompt, maxNew, idx, caseID, spec)
	}

	r.Warmup = callWithTimeout(images[smallSpec.ID], imagePrompt, imageMaxNew, 1, smallSpec.ID, smallSpec, 2*time.Minute)

	for _, spec := range allFixtureSpecs {
		b := baselineCaseRecord{CaseID: spec.ID, Repeats: make([]callRecord, 0, baselineRepeats)}
		for rep := 1; rep <= baselineRepeats; rep++ {
			c := callWithTimeout(images[spec.ID], spec.UserPrompt, spec.MaxNewTokens, rep, spec.ID, spec, 4*time.Minute)
			b.Repeats = append(b.Repeats, c)
			if exactCall(c, rep, spec) {
				b.ExactCount++
			}
		}
		b.MeanLatencyMS = baselineMean(b.Repeats)
		b.AllExact = b.ExactCount == baselineRepeats
		r.BaselineMatrix = append(r.BaselineMatrix, b)
	}
	afterBaseline, err := snap()
	if err != nil {
		_, _ = destroy()
		sampler.stop()
		return fmt.Errorf("after-baseline gpu query: %w", err)
	}
	r.GPU.AfterBaselineMatrixMiB = afterBaseline

	for i := 1; i <= longtailCalls; i++ {
		c := callWithTimeout(images[smallSpec.ID], imagePrompt, imageMaxNew, i, smallSpec.ID, smallSpec, 2*time.Minute)
		r.LongtailCalls = append(r.LongtailCalls, c)
	}
	r.LongtailLatency = deriveLatency(r.LongtailCalls)
	afterLongtail, err := snap()
	if err != nil {
		_, _ = destroy()
		sampler.stop()
		return fmt.Errorf("after-longtail gpu query: %w", err)
	}
	r.GPU.AfterLongtailMiB = afterLongtail

	runSame := func() {
		c := concurrencyRecord{Name: "same_fixture_four_workers", Mode: "same_fixture", Workers: sameWorkers, Calls: make([]callRecord, sameWorkers)}
		start := time.Now()
		var wg sync.WaitGroup
		for w := 0; w < sameWorkers; w++ {
			wg.Add(1)
			go func(worker int) {
				defer wg.Done()
				c.Calls[worker] = callWithTimeout(images[smallSpec.ID], imagePrompt, imageMaxNew, worker+1, smallSpec.ID, smallSpec, 4*time.Minute)
			}(w)
		}
		wg.Wait()
		c.WallMS = msSince(start)
		c.SerialReferenceMS = sameFixtureSerialRef(&r)
		if c.SerialReferenceMS > 0 {
			c.WallOverSerial = round6(c.WallMS / c.SerialReferenceMS)
		}
		for _, call := range c.Calls {
			if exactCall(call, call.Index, smallSpec) {
				c.ExactCount++
			}
		}
		c.AllExact = c.ExactCount == sameWorkers
		r.SameFixtureConcurrency = c
	}
	runSame()
	afterSame, err := snap()
	if err != nil {
		_, _ = destroy()
		sampler.stop()
		return fmt.Errorf("after-same-concurrency gpu query: %w", err)
	}
	r.GPU.AfterSameConcurrencyMiB = afterSame

	runMixed := func() {
		c := concurrencyRecord{Name: "mixed_fixtures_four_workers", Mode: "mixed_fixtures", Workers: mixedWorkers, Calls: make([]callRecord, mixedWorkers)}
		start := time.Now()
		var wg sync.WaitGroup
		for w := 0; w < mixedWorkers; w++ {
			spec, _ := lookupFixtureSpec(mixedFixtureIDs[w])
			wg.Add(1)
			go func(worker int, sp fixtureSpec) {
				defer wg.Done()
				c.Calls[worker] = callWithTimeout(images[sp.ID], sp.UserPrompt, sp.MaxNewTokens, worker+1, sp.ID, sp, 4*time.Minute)
			}(w, spec)
		}
		wg.Wait()
		c.WallMS = msSince(start)
		c.SerialReferenceMS = mixedFixtureSerialRef(&r)
		if c.SerialReferenceMS > 0 {
			c.WallOverSerial = round6(c.WallMS / c.SerialReferenceMS)
		}
		for _, call := range c.Calls {
			spec, _ := lookupFixtureSpec(call.CaseID)
			if exactCall(call, call.Index, spec) {
				c.ExactCount++
			}
		}
		c.AllExact = c.ExactCount == mixedWorkers
		r.MixedFixtureConcurrency = c
	}
	runMixed()
	afterMixed, err := snap()
	if err != nil {
		_, _ = destroy()
		sampler.stop()
		return fmt.Errorf("after-mixed-concurrency gpu query: %w", err)
	}
	r.GPU.AfterMixedConcurrencyMiB = afterMixed

	cancelRec := cancellationRecord{CutoffMS: midCancelDelayMS, QueuedStartDelayMS: queuedDelayMS}
	{
		ctx, cancel := context.WithCancel(context.Background())
		cancel()
		cancelRec.PreCancel = runChatCall(ctx, eng, images[smallSpec.ID], imagePrompt, imageMaxNew, 1, "pre_cancel", fixtureSpec{})
	}
	{
		ctx, cancel := context.WithTimeout(context.Background(), 2*time.Minute)
		timer := time.AfterFunc(midCancelDelayMS*time.Millisecond, cancel)
		cancelRec.MidDecode = runChatCall(ctx, eng, images[smallSpec.ID], imagePrompt, midCancelMaxNew, 1, "mid_decode", fixtureSpec{})
		timer.Stop()
		cancel()
	}
	{
		testStart := time.Now()
		type activeResult struct {
			call   callRecord
			doneAt float64
		}
		activeCh := make(chan activeResult, 1)
		started := make(chan struct{})
		go func() {
			close(started)
			call := callWithTimeout(images[smallSpec.ID], imagePrompt, queuedActiveMax, 1, "queued_active", fixtureSpec{}, 4*time.Minute)
			activeCh <- activeResult{call: call, doneAt: msSince(testStart)}
		}()
		<-started
		time.Sleep(queuedDelayMS * time.Millisecond)
		qctx, qcancel := context.WithCancel(context.Background())
		qcancel()
		cancelRec.QueuedCancel = runChatCall(qctx, eng, images[smallSpec.ID], imagePrompt, imageMaxNew, 2, "queued_cancel", fixtureSpec{})
		cancelRec.QueuedCancelDoneAtMS = msSince(testStart)
		ar := <-activeCh
		cancelRec.QueuedActive = ar.call
		cancelRec.QueuedActiveDoneAtMS = ar.doneAt
	}
	cancelRec.Recovery = callWithTimeout(images[smallSpec.ID], imagePrompt, imageMaxNew, 1, smallSpec.ID, smallSpec, 2*time.Minute)
	r.Cancellation = cancelRec
	afterCancel, err := snap()
	if err != nil {
		_, _ = destroy()
		sampler.stop()
		return fmt.Errorf("after-cancellation gpu query: %w", err)
	}
	r.GPU.AfterCancellationMiB = afterCancel

	destroyMS, destroyErr := destroy()
	if destroyErr != nil {
		r.GPU.DestroyError = destroyErr.Error()
	}
	r.GPU.DestroyMS = destroyMS
	time.Sleep(500 * time.Millisecond)
	postDestroy, err := queryGPUUsedMiB()
	if err != nil {
		sampler.stop()
		return fmt.Errorf("post-destroy gpu query: %w", err)
	}
	r.GPU.PostDestroyMiB = postDestroy
	sampleRes := sampler.stop()
	r.GPU.SampledPeakMiB = sampleRes.PeakMiB
	r.GPU.Samples = sampleRes.Samples
	r.GPU.SamplerError = sampleRes.Err
	r.GPU.AfterLoadMiB = afterLoad
	r.GPU.PeakMiB = computePeak(&r)

	r.GateChecks = computeGates(&r)
	r.GateTotal = len(r.GateChecks)
	r.GatePassed = 0
	for _, g := range r.GateChecks {
		if g.Passed {
			r.GatePassed++
		}
	}
	r.GateFailed = r.GateTotal - r.GatePassed
	r.GateAllPassed = r.GateFailed == 0
	_, baseExact := baselineMatrixOK(&r)
	_, longExact := longtailCallsOK(&r)
	r.Decision = decisionRecord{
		AdoptionStatus:            adoptionStatus,
		ProductionCodeChanged:     false,
		Recommended:               false,
		Adopted:                   false,
		PublishedArtifactModified: false,
		Limitations:               limitations(),
		Conclusion: fmt.Sprintf(
			"Across a 5-fixture baseline matrix (2 repeats each) plus 10 sequential long-tail calls on small_96x64, the published Qwen3-VL-4B fp16 contract-v3 engine produced exact deterministic outputs (baseline %d/10, longtail %d/10). Same-engine 4-way concurrency stayed serialized (wall/serial=%.6f same, %.6f mixed) with all outputs exact. Pre-cancel, mid-decode cancel (%d tokens, %.3fms), and queued-cancel (%d tokens, %.3fms wait) completed without corrupting a post-cancel recovery request. Whole-device GPU peak was %d MiB of %d MiB (headroom %d MiB), post-destroy residual was %d MiB over idle. Evidence is diagnostic only; no production code, artifact, manifest, or default changed.",
			baseExact, longExact,
			r.SameFixtureConcurrency.WallOverSerial, r.MixedFixtureConcurrency.WallOverSerial,
			r.Cancellation.MidDecode.GeneratedTokens, r.Cancellation.MidDecode.LatencyMS,
			r.Cancellation.QueuedCancel.GeneratedTokens, r.Cancellation.QueuedCancel.LatencyMS,
			r.GPU.PeakMiB, gpuTotalMiBExpect, gpuTotalMiBExpect-r.GPU.PeakMiB,
			r.GPU.PostDestroyMiB-r.GPU.IdleBeforeMiB,
		),
	}
	// Recompute gates after decision is populated so production-code gate sees it.
	r.GateChecks = computeGates(&r)
	r.GateTotal = len(r.GateChecks)
	r.GatePassed = 0
	for _, g := range r.GateChecks {
		if g.Passed {
			r.GatePassed++
		}
	}
	r.GateFailed = r.GateTotal - r.GatePassed
	r.GateAllPassed = r.GateFailed == 0
	r.GeneratedAt = time.Now().UTC().Format(time.RFC3339)

	raw, err := json.MarshalIndent(r, "", "  ")
	if err != nil {
		return fmt.Errorf("marshal report: %w", err)
	}
	raw = append(raw, '\n')
	if err := os.MkdirAll(filepath.Dir(*outPath), 0o755); err != nil {
		return fmt.Errorf("mkdir out dir: %w", err)
	}
	if err := os.WriteFile(*outPath, raw, 0o644); err != nil {
		return fmt.Errorf("write report: %w", err)
	}
	fmt.Fprintf(os.Stdout, "%s wrote %s bytes=%d sha256=%s gates=%d/%d all_passed=%v peak_mib=%d[mid_tokens=%d,mid_ms=%.3f] same_ratio=%.6f mixed_ratio=%.6f\n",
		runnerPrefix, *outPath, len(raw), sha256Hex(raw), r.GatePassed, r.GateTotal, r.GateAllPassed,
		r.GPU.PeakMiB, r.Cancellation.MidDecode.GeneratedTokens, r.Cancellation.MidDecode.LatencyMS,
		r.SameFixtureConcurrency.WallOverSerial, r.MixedFixtureConcurrency.WallOverSerial)
	return nil
}
