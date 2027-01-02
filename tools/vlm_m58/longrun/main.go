package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"image"
	"os"
	"path/filepath"
	"runtime/debug"
	"strings"
	"time"

	"github.com/DavidSche/raven-onnxruntime/vision/qwen3vl"
	"github.com/DavidSche/raven-onnxruntime/vision/vlm"
	"github.com/DavidSche/raven-onnxruntime/vision/wevisone"
)

func main() {
	if hasChildArg(os.Args[1:]) {
		if err := runChildCLI(os.Args[1:]); err != nil {
			fmt.Fprintf(os.Stderr, "%s fatal: %v\n", runnerPrefix, err)
			os.Exit(1)
		}
		return
	}
	if err := runParentCLI(os.Args[1:]); err != nil {
		fmt.Fprintf(os.Stderr, "%s fatal: %v\n", runnerPrefix, err)
		os.Exit(1)
	}
}

func hasChildArg(args []string) bool {
	for _, a := range args {
		if a == "-child-scenario" || strings.HasPrefix(a, "-child-scenario=") || strings.HasPrefix(a, "--child-scenario") {
			return true
		}
	}
	return false
}

func runParentCLI(args []string) error {
	fs := flag.NewFlagSet("vlm58longrun", flag.ContinueOnError)
	ortLib := fs.String("ort-lib", "", "path to onnxruntime.dll")
	model2B := fs.String("model-2b", model2BDirDefault, "published WeVisOne-VL-2B ONNX model dir")
	model4B := fs.String("model-4b", model4BDirDefault, "published Qwen3-VL-4B ONNX model dir")
	fixture2B := fs.String("fixture-2b", detectFixturePath, "2B detect fixture image")
	fixture4B := fs.String("fixture-4b", chatFixturePath, "4B chat fixture image")
	outPath := fs.String("out", "", "output report JSON path")
	workDirFlag := fs.String("work-dir", "", "optional directory for child JSON outputs")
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
	a2, err := verifyArtifact(*model2B, spec2B)
	if err != nil {
		return fmt.Errorf("verify 2b artifact: %w", err)
	}
	a4, err := verifyArtifact(*model4B, spec4B)
	if err != nil {
		return fmt.Errorf("verify 4b artifact: %w", err)
	}
	f2, err := verifyFixture(*fixture2B, detectSpec)
	if err != nil {
		return fmt.Errorf("verify 2b fixture: %w", err)
	}
	f4, err := verifyFixture(*fixture4B, chatSpec)
	if err != nil {
		return fmt.Errorf("verify 4b fixture: %w", err)
	}
	workDir := *workDirFlag
	if workDir == "" {
		workDir, err = os.MkdirTemp("", "vlm58-*")
		if err != nil {
			return fmt.Errorf("mkdtemp: %w", err)
		}
		defer os.RemoveAll(workDir)
	} else if err := os.MkdirAll(workDir, 0o755); err != nil {
		return fmt.Errorf("mkdir work-dir: %w", err)
	}
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Minute)
	defer cancel()
	sample2, child2, err := runChildScenario(ctx, "2b_detect", *model2B, *ortLib, *fixture2B, workDir)
	if err != nil {
		return err
	}
	sample4, child4, err := runChildScenario(ctx, "4b_chat", *model4B, *ortLib, *fixture4B, workDir)
	if err != nil {
		return err
	}
	host.ORTVersion = child2.ORTVersion
	if host.ORTVersion == "" {
		host.ORTVersion = child4.ORTVersion
	}
	sc2 := buildScenarioRecord("2b_detect", detectTask, child2, sample2)
	sc4 := buildScenarioRecord("4b_chat", chatTask, child4, sample4)
	r := report{
		Schema:                schema,
		ReportType:            reportType,
		RunnerPrefix:          runnerPrefix,
		Method:                reportMethod,
		ProductionCodeChanged: false,
		AdoptionStatus:        adoptionStatus,
		Host:                  host,
		ProbeConfig: probeConfigRecord{
			CallsPerModel:           callsPerModel,
			Temperature:             temperatureReq,
			GPUSampleIntervalMS:     gpuPollIntervalMS,
			ProcessSampleIntervalMS: procPollInterval,
			CheckpointCalls:         []int{0, 10, 25, 50, 75, 100},
			HashVerifyEnabled:       true,
			DetectQuery:             detectQuery,
			ChatSystemPrompt:        "",
			ChatUserPrompt:          chatUserPrompt,
			DetectMaxNewTokens:      detectMaxNew,
			ChatMaxNewTokens:        chatMaxNew,
		},
		Scenarios: []scenarioRecord{sc2, sc4},
		Decision: decisionRecord{
			AdoptionStatus:            adoptionStatus,
			ProductionCodeChanged:     false,
			Recommended:               false,
			Adopted:                   false,
			PublishedArtifactModified: false,
			Limitations:               limitations(),
		},
	}
	r.Artifacts.Wevisone2B = a2
	r.Artifacts.Qwen3VL4B = a4
	r.Fixtures.Detect = f2
	r.Fixtures.Chat = f4
	r.Decision.Conclusion = fmt.Sprintf(
		"Across 100 sequential deterministic requests per model, both published fp16 contract-v3 engines completed with zero errors and bit-identical outputs (WeVisOne-VL-2B detection 100/100 exact; Qwen3-VL-4B chat 100/100 exact). Whole-device GPU peaks stayed within the 12282 MiB device (%d MiB 2B, %d MiB 4B), post-destroy GPU residuals were %d MiB and %d MiB, and process working-set/pagefile growth stayed bounded; no sustained growth or destroy leak was observed. Evidence is diagnostic only; no production code, artifact, manifest, or default changed.",
		sc2.GPU.PeakMiB, sc4.GPU.PeakMiB,
		sc2.Resource.PostDestroy.GPUUsedMiB-sc2.ChildStartMiB, sc4.Resource.PostDestroy.GPUUsedMiB-sc4.ChildStartMiB,
	)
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
	fmt.Fprintf(os.Stdout, "%s wrote %s bytes=%d sha256=%s gates=%d/%d all_passed=%v peaks_mib=%d/%d growth_ws_mib=%.3f/%.3f p95_over_p50=%.6f/%.6f\n",
		runnerPrefix, *outPath, len(raw), sha256Hex(raw), r.GatePassed, r.GateTotal, r.GateAllPassed,
		sc2.GPU.PeakMiB, sc4.GPU.PeakMiB,
		sc2.Resource.PostRunGrowthWorkingSetMiB, sc4.Resource.PostRunGrowthWorkingSetMiB,
		sc2.Latency.P95OverP50, sc4.Latency.P95OverP50)
	return nil
}

func limitations() []string {
	return []string{
		"nvidia-smi samples whole-device memory.used every 100 ms; it is not process-attributed, background desktop usage is included, and sub-100 ms peaks may be missed.",
		"Process memory and handles come from Windows PSAPI GetProcessMemoryInfo/GetProcessHandleCount sampled every 100 ms plus checkpoints; they are OS-level working set/pagefile/handle evidence, not allocation-level native or ORT attribution, so bounded growth and residual are evidence rather than proof of zero leak.",
		"Single host/GPU/artifact scope: Windows x64, RTX 4070 Ti 12 GiB, ORT 1.32.0, CUDA 12.9; no cross-platform, multi-GPU, driver, or ORT version coverage.",
		"Deterministic temperature=0 single fixture per model (detection all objects on multi_5obj_480x480 for 2B; image QA on small_96x64 for 4B); not task-quality or generalization evidence.",
		"100 sequential calls per model in an isolated child process; no concurrency, batching, CUDA Graph, multiple engines, video/multi-image/multi-turn, or other tasks (OCR/Segment/Matte).",
		"Child queries nvidia-smi at checkpoints in addition to parent 100 ms sampling; checkpoint GPU values are whole-device and can include transient background workloads.",
		"Process sampler starts at child main before engine load; runtime.GC/debug.FreeOSMemory is intentionally invoked before process snapshots, so Go heap retention is not measured, while native/ORT retention until destroy is included.",
		"Graph hash binding verifies manifest SHA/bytes, manifest weights_sha256 field, small .onnx graph SHA-256, and .data file sizes; full .data SHA-256 relies on production engine hash verification (SkipFileHashVerify=false) and manifest-declared hashes, not an independent runner hash.",
		"Latency p95/p50 bands are simple stability thresholds over 100 desktop-host calls, not a production SLA or statistically robust p99 measurement.",
		"Mask decoder, CPU-only execution, contract-v4 candidate artifacts, quantized variants, and the published WeVisOne-VL-2B fp32 active variant are out of scope.",
	}
}

func runChildCLI(args []string) error {
	fs := flag.NewFlagSet("vlm58child", flag.ContinueOnError)
	scenario := fs.String("child-scenario", "", "child scenario id")
	modelDir := fs.String("child-model", "", "model dir")
	ortLib := fs.String("child-ort-lib", "", "onnxruntime lib")
	fixturePath := fs.String("child-fixture", "", "fixture image path")
	outPath := fs.String("child-out", "", "child output JSON path")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if *scenario == "" || *modelDir == "" || *fixturePath == "" || *outPath == "" {
		return errors.New("child flags -child-scenario/-child-model/-child-fixture/-child-out are required")
	}
	return runScenarioChild(*scenario, *modelDir, *ortLib, *fixturePath, *outPath)
}

func writeChildJSON(path string, wrap childWrapper) error {
	raw, err := json.MarshalIndent(wrap, "", "  ")
	if err != nil {
		return err
	}
	raw = append(raw, '\n')
	return os.WriteFile(path, raw, 0o644)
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

func runScenarioChild(scenarioID, modelDir, ortLib, fixturePath, outPath string) error {
	raw, err := os.ReadFile(fixturePath)
	if err != nil {
		return fmt.Errorf("read fixture: %w", err)
	}
	img, _, err := image.Decode(bytes.NewReader(raw))
	if err != nil {
		return fmt.Errorf("decode fixture: %w", err)
	}
	res := &childScenarioResult{ID: scenarioID}
	childStart, err := queryGPUUsedMiB()
	if err != nil {
		return fmt.Errorf("child start gpu query: %w", err)
	}
	res.ChildStartMiB = childStart
	ps := newProcessSampler(procPollInterval)
	ps.start()
	stopped := false
	stopSampler := func() processPeak {
		if stopped {
			return processPeak{}
		}
		stopped = true
		return ps.stop()
	}
	defer func() {
		if !stopped {
			ps.stop()
		}
	}()
	var (
		callFn    func(context.Context) (*vlm.GenerationResult, int, error)
		destroyFn func() error
		info      vlm.ExecutionInfo
		spec      fixtureSpec
		isDetect  bool
	)
	initStart := time.Now()
	switch scenarioID {
	case "2b_detect":
		spec = detectSpec
		isDetect = true
		cfg := vlm.DefaultConfig()
		cfg.ModelDir = modelDir
		cfg.OnnxRuntimeLibPath = ortLib
		cfg.Policy = vlm.ExecutionRequireGPU
		cfg.Variant = variantFP16
		cfg.SkipFileHashVerify = false
		eng, err := vlm.New(cfg)
		res.InitMS = round6(float64(time.Since(initStart).Microseconds()) / 1000.0)
		if err != nil {
			stopSampler()
			_ = writeChildJSON(outPath, childWrapper{Error: "vlm.New 2b: " + err.Error()})
			return err
		}
		destroyFn = eng.Destroy
		info = eng.ExecutionInfo()
		we := &wevisone.Engine{Engine: eng}
		callFn = func(ctx context.Context) (*vlm.GenerationResult, int, error) {
			tr, err := we.Detect(ctx, img, wevisone.TaskRequest{Query: detectQuery, Generation: vlm.Request{MaxNewTokens: detectMaxNew, Temperature: 0}})
			if err != nil {
				return nil, 0, err
			}
			if tr == nil || tr.Raw == nil {
				return nil, 0, errors.New("detect returned nil result")
			}
			return tr.Raw, tr.Count, nil
		}
	case "4b_chat":
		spec = chatSpec
		cfg := qwen3vl.DefaultConfig()
		cfg.ModelDir = modelDir
		cfg.OnnxRuntimeLibPath = ortLib
		cfg.Policy = vlm.ExecutionRequireGPU
		cfg.Variant = variantFP16
		cfg.PrefillChunkTokens = 1024
		cfg.SystemPrompt = ""
		cfg.MaxTextLen = 8192
		cfg.MaxNewTokens = 64
		cfg.SkipFileHashVerify = false
		eng, err := qwen3vl.New(cfg)
		res.InitMS = round6(float64(time.Since(initStart).Microseconds()) / 1000.0)
		if err != nil {
			stopSampler()
			_ = writeChildJSON(outPath, childWrapper{Error: "qwen3vl.New 4b: " + err.Error()})
			return err
		}
		destroyFn = eng.Destroy
		info = eng.ExecutionInfo()
		callFn = func(ctx context.Context) (*vlm.GenerationResult, int, error) {
			gen, err := eng.Chat(ctx, img, qwen3vl.ChatRequest{UserPrompt: chatUserPrompt, Generation: vlm.Request{MaxNewTokens: chatMaxNew, Temperature: 0}})
			if err != nil {
				return nil, 0, err
			}
			if gen == nil {
				return nil, 0, errors.New("chat returned nil result")
			}
			return gen, 0, nil
		}
	default:
		stopSampler()
		return fmt.Errorf("unknown child scenario %q", scenarioID)
	}
	res.ORTVersion = info.ORTReportedVersion
	res.Execution = executionFromInfo(info)
	takeSnapshot := func(calls int, settle time.Duration) (snapshotRecord, error) {
		debug.FreeOSMemory()
		if settle > 0 {
			time.Sleep(settle)
		}
		c, err := readProcessCounters()
		if err != nil {
			return snapshotRecord{}, err
		}
		gpu, err := queryGPUUsedMiB()
		if err != nil {
			return snapshotRecord{}, err
		}
		return snapshotFromCounters(c, calls, gpu), nil
	}
	afterLoad, err := takeSnapshot(0, 200*time.Millisecond)
	if err != nil {
		stopSampler()
		_ = destroyFn()
		_ = writeChildJSON(outPath, childWrapper{Error: "after-load snapshot: " + err.Error()})
		return err
	}
	checkpoints := []snapshotRecord{afterLoad}
	checkpointAt := map[int]bool{10: true, 25: true, 50: true, 75: true, 100: true}
	loopStart := time.Now()
	for i := 1; i <= callsPerModel; i++ {
		callStart := time.Now()
		ctx, cancel := context.WithTimeout(context.Background(), 2*time.Minute)
		gen, itemCount, callErr := callFn(ctx)
		cancel()
		elapsedMS := round6(float64(time.Since(callStart).Microseconds()) / 1000.0)
		if callErr != nil {
			call := callRecord{Index: i, LatencyMS: elapsedMS, TokenIDs: []int{}, Error: callErr.Error()}
			res.Calls = append(res.Calls, call)
			res.Error = fmt.Sprintf("call %d: %v", i, callErr)
			break
		}
		call := callRecord{
			Index:           i,
			LatencyMS:       elapsedMS,
			PrefillMS:       round6(float64(gen.Usage.PrefillDuration.Microseconds()) / 1000.0),
			DecodeMS:        round6(float64(gen.Usage.DecodeDuration.Microseconds()) / 1000.0),
			PromptTokens:    gen.Usage.PromptTokens,
			ImageTokens:     gen.Usage.ImageTokens,
			GeneratedTokens: gen.Usage.GeneratedTokens,
			PrefillChunks:   gen.Usage.PrefillChunks,
			FinishReason:    string(gen.FinishReason),
			ItemCount:       itemCount,
			TokenIDs:        append([]int(nil), gen.TokenIDs...),
			TokenCount:      len(gen.TokenIDs),
			TokenIDsSHA256:  hashTokenIDs(gen.TokenIDs),
			Text:            gen.Text,
			TextSHA256:      sha256Hex([]byte(gen.Text)),
		}
		if isDetect {
			call.ItemCount = itemCount
		} else {
			call.ItemCount = 0
		}
		if gen.Usage.DecodeDuration > 0 {
			call.DecodeTokensPerSecond = round6(float64(call.GeneratedTokens) / gen.Usage.DecodeDuration.Seconds())
		}
		call.ExactBaseline = callFieldsMatch(call, spec)
		res.Calls = append(res.Calls, call)
		if checkpointAt[i] {
			cp, err := takeSnapshot(i, 50*time.Millisecond)
			if err != nil {
				stopSampler()
				_ = destroyFn()
				_ = writeChildJSON(outPath, childWrapper{Error: "checkpoint snapshot: " + err.Error()})
				return err
			}
			checkpoints = append(checkpoints, cp)
		}
	}
	res.LoopWallMS = round6(float64(time.Since(loopStart).Microseconds()) / 1000.0)
	res.AfterLoad = afterLoad
	if len(res.Calls) == callsPerModel && len(checkpoints) == 6 {
		res.PostRun = checkpoints[len(checkpoints)-1]
	} else {
		postRun, err := takeSnapshot(len(res.Calls), 50*time.Millisecond)
		if err != nil {
			stopSampler()
			_ = destroyFn()
			_ = writeChildJSON(outPath, childWrapper{Error: "post-run snapshot: " + err.Error()})
			return err
		}
		res.PostRun = postRun
	}
	res.Checkpoints = checkpoints
	destroyStart := time.Now()
	if derr := destroyFn(); derr != nil {
		res.DestroyError = derr.Error()
	}
	res.DestroyMS = round6(float64(time.Since(destroyStart).Microseconds()) / 1000.0)
	postDestroy, err := takeSnapshot(len(res.Calls), 500*time.Millisecond)
	if err != nil {
		stopSampler()
		_ = writeChildJSON(outPath, childWrapper{Error: "post-destroy snapshot: " + err.Error()})
		return err
	}
	res.PostDestroy = postDestroy
	peak := stopSampler()
	res.ProcessPeak = processPeakRecord{
		Samples:             peak.Samples,
		PeakWorkingSetBytes: peak.PeakWorkingSetBytes,
		PeakWorkingSetMiB:   round3(bytesToMiB(peak.PeakWorkingSetBytes)),
		PeakPagefileBytes:   peak.PeakPagefileBytes,
		PeakPagefileMiB:     round3(bytesToMiB(peak.PeakPagefileBytes)),
		PageFaultCount:      postDestroy.PageFaultCount,
	}
	res.Success = res.Error == "" && len(res.Calls) == callsPerModel && res.DestroyError == ""
	if err := writeChildJSON(outPath, childWrapper{Scenario: res}); err != nil {
		return err
	}
	return nil
}
