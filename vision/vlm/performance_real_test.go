package vlm

import (
	"bufio"
	"context"
	"encoding/json"
	"fmt"
	"image"
	_ "image/png"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"sort"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/DavidSche/raven-onnxruntime/vision/vlm/tokenizer"
)

// This file contains the gated M3 Phase 1 performance/stability benchmark.
// It only runs when RAVEN_VLM_BENCH=1 and RAVEN_VLM_MODEL_DIR/RAVEN_ORT_LIB_PATH
// are set. It reuses the existing model artifact and writes a JSON report to
// RAVEN_VLM_BENCH_OUT when that variable is set.

type m3LoadPhase struct {
	TotalMS     float64 `json:"total_ms"`
	ManifestMS  float64 `json:"manifest_validate_ms"`
	ORTBorrowMS float64 `json:"ort_borrow_ms"`
	CompatMS    float64 `json:"compat_check_ms"`
	SessionMS   float64 `json:"session_create_ms"`
	TokenizerMS float64 `json:"tokenizer_load_ms"`
}

type m3TimingSample struct {
	WallMS            float64 `json:"wall_ms"`
	PromptPrepMS      float64 `json:"prompt_prep_ms"`
	PrefillMS         float64 `json:"prefill_execution_ms"`
	FirstSampleMS     float64 `json:"first_token_sampling_ms"`
	TTFTMS            float64 `json:"ttft_ms"`
	PostFirstTokenMS  float64 `json:"post_first_token_ms"`
	PromptTokens      int     `json:"prompt_tokens"`
	TextPromptTokens  int     `json:"text_prompt_tokens"`
	ImageTokens       int     `json:"image_tokens"`
	GeneratedTokens   int     `json:"generated_tokens"`
	FinishReason      string  `json:"finish_reason"`
	ImageTokensPerSec float64 `json:"image_tokens_per_sec"`
	TextTokensPerSec  float64 `json:"text_prompt_tokens_per_sec"`
	TotalTokensPerSec float64 `json:"total_prefill_tokens_per_sec"`
}

type m3TTFTCase struct {
	ID         string           `json:"id"`
	ImageFile  string           `json:"image_file"`
	Width      int              `json:"width"`
	Height     int              `json:"height"`
	ColdFirst  *m3TimingSample  `json:"cold_first,omitempty"`
	Warmup     m3TimingSample   `json:"warmup"`
	WarmRuns   []m3TimingSample `json:"warm_runs"`
	WarmMedian m3TimingSample   `json:"warm_median"`
}

type m3DecodeStepSample struct {
	Step       int     `json:"step"`
	HistoryLen int     `json:"history_len"`
	LatencyMS  float64 `json:"latency_ms"`
}

type m3DecodeResult struct {
	Case               string               `json:"case"`
	MaxNewTokens       int                  `json:"max_new_tokens"`
	GeneratedTokens    int                  `json:"generated_tokens"`
	FinishReason       string               `json:"finish_reason"`
	PromptTokens       int                  `json:"prompt_tokens"`
	ImageTokens        int                  `json:"image_tokens"`
	PrefillMS          float64              `json:"prefill_ms"`
	DecodeMS           float64              `json:"decode_ms"`
	DecodeTokensPerSec float64              `json:"decode_tokens_per_sec"`
	DecodeSteps        int                  `json:"decode_steps"`
	StepLatencyMS      map[string]float64   `json:"step_latency_percentiles_ms"`
	Steps              []m3DecodeStepSample `json:"steps"`
}

type m3KVResult struct {
	TargetTokens     int            `json:"target_tokens"`
	ReloadMS         float64        `json:"reload_ms,omitempty"`
	PromptTokens     int            `json:"prompt_tokens"`
	PrefillMS        float64        `json:"prefill_ms"`
	DecodeStepMS     float64        `json:"decode_step_ms"`
	DecodeStepCount  int            `json:"decode_step_count"`
	Before           m3ProcSnapshot `json:"before"`
	After            m3ProcSnapshot `json:"after"`
	PeakWorkingSetMB float64        `json:"peak_working_set_mb"`
	PeakPrivateMB    float64        `json:"peak_private_mb"`
	PeakHandles      uint32         `json:"peak_handles"`
	GPUUsedBeforeMiB int64          `json:"gpu_used_before_mib"`
	GPUPeakMiB       int64          `json:"gpu_peak_mib"`
	BaseGPUUsedMiB   int64          `json:"baseline_gpu_used_mib"`
	Error            string         `json:"error,omitempty"`
}

type m3ProcSnapshot struct {
	WorkingSetMB           float64 `json:"working_set_mb"`
	PrivateMB              float64 `json:"private_mb"`
	Handles                uint32  `json:"handles"`
	GPUUsedMiB             int64   `json:"gpu_used_mib"`
	ProcessGPUDedicatedMiB float64 `json:"process_gpu_dedicated_mib"`
}

type m3StabilitySample struct {
	Cycle        int     `json:"cycle"`
	WorkingSetMB float64 `json:"working_set_mb"`
	PrivateMB    float64 `json:"private_mb"`
	Handles      uint32  `json:"handles"`
	GPUUsedMiB   int64   `json:"gpu_used_mib"`
	ElapsedMS    float64 `json:"cycle_elapsed_ms"`
}

type m3StabilityResult struct {
	Case                   string              `json:"case"`
	Cycles                 int                 `json:"cycles"`
	MaxNewTokens           int                 `json:"max_new_tokens"`
	WarmupRuns             int                 `json:"warmup_runs"`
	Start                  m3StabilitySample   `json:"start"`
	End                    m3StabilitySample   `json:"end"`
	SlopePerCycle          map[string]float64  `json:"slope_per_cycle"`
	SlopeFirstHalfPerCycle map[string]float64  `json:"slope_first_half_per_cycle"`
	SlopeLastHalfPerCycle  map[string]float64  `json:"slope_last_half_per_cycle"`
	Samples                []m3StabilitySample `json:"samples"`
	TokensConsistent       bool                `json:"tokens_consistent"`
}

type m3InferencePeak struct {
	Start                    m3ProcSnapshot `json:"start"`
	PeakWorkingSetMB         float64        `json:"peak_working_set_mb"`
	PeakPrivateMB            float64        `json:"peak_private_mb"`
	PeakHandles              uint32         `json:"peak_handles"`
	PeakGPUUsedMiB           int64          `json:"peak_gpu_used_mib"`
	IntraOpThreads           int            `json:"intra_op_threads"`
	ProcessCPUPercentAvg     float64        `json:"process_cpu_percent_avg"`
	ProcessCPUPercentPeak    float64        `json:"process_cpu_percent_peak"`
	SystemCPUPercentAvg      float64        `json:"system_cpu_percent_avg"`
	SystemCPUPercentPeak     float64        `json:"system_cpu_percent_peak"`
	GPUUtilPercentAvg        float64        `json:"gpu_util_percent_avg"`
	GPUUtilPercentPeak       float64        `json:"gpu_util_percent_peak"`
	GPUMemoryUtilPercentAvg  float64        `json:"gpu_memory_util_percent_avg"`
	GPUMemoryUtilPercentPeak float64        `json:"gpu_memory_util_percent_peak"`
	GPUSamples               int            `json:"gpu_samples"`
}

const (
	m3BenchSchema = "m5-vlm-bench-v1"
	m3BenchTool   = "vision/vlm/performance_real_test.go"
)

type m3BenchReport struct {
	Schema        string                 `json:"schema"`
	Tool          string                 `json:"tool"`
	Timestamp     string                 `json:"timestamp"`
	Environment   map[string]any         `json:"environment"`
	Load          map[string]m3LoadPhase `json:"model_load"`
	TTFT          []m3TTFTCase           `json:"ttft"`
	Decode        m3DecodeResult         `json:"decode"`
	KV            []m3KVResult           `json:"kv_scaling"`
	Stability     m3StabilityResult      `json:"stability_100_cycle"`
	InferencePeak *m3InferencePeak       `json:"inference_peak,omitempty"`
	Profiling     *m4ProfilingResult     `json:"profiling,omitempty"`
	Limits        *m4LimitsResult        `json:"limits,omitempty"`
}

type m3GoldenCase struct {
	ID    string `json:"id"`
	Chat  string `json:"chat_text"`
	Image struct {
		File string `json:"file"`
	} `json:"image"`
}

type m3GoldenFile struct {
	Cases []m3GoldenCase `json:"cases"`
}

func m3Default(v, def string) string {
	if strings.TrimSpace(v) == "" {
		return def
	}
	return v
}

func m3EnvOrSkip(t interface{ Skipf(string, ...any) }, name string) string {
	v := os.Getenv(name)
	if v == "" {
		t.Skipf("%s not set", name)
	}
	if !filepath.IsAbs(v) {
		if abs, err := filepath.Abs(v); err == nil {
			if _, statErr := os.Stat(abs); statErr == nil {
				return abs
			}
		}
		if cwd, err := os.Getwd(); err == nil {
			for d := cwd; ; {
				cand := filepath.Join(d, v)
				if _, statErr := os.Stat(cand); statErr == nil {
					return cand
				}
				parent := filepath.Dir(d)
				if parent == d {
					break
				}
				d = parent
			}
		}
		if abs, err := filepath.Abs(v); err == nil {
			return abs
		}
	}
	return v
}

func m3RepoRoot(t interface{ Fatalf(string, ...any) }) string {
	dir, err := os.Getwd()
	if err != nil {
		t.Fatalf("getwd: %v", err)
	}
	for {
		if _, err := os.Stat(filepath.Join(dir, "go.mod")); err == nil {
			return dir
		}
		parent := filepath.Dir(dir)
		if parent == dir {
			t.Fatalf("go.mod not found")
		}
		dir = parent
	}
}

func m3ReadGolden(t interface{ Fatalf(string, ...any) }) map[string]m3GoldenCase {
	p := filepath.Join(m3RepoRoot(t), "tools", "vlm_m1", "fixtures", "m1_golden.json")
	b, err := os.ReadFile(p)
	if err != nil {
		t.Fatalf("read m1_golden.json: %v", err)
	}
	var g m3GoldenFile
	if err := json.Unmarshal(b, &g); err != nil {
		t.Fatalf("parse m1_golden.json: %v", err)
	}
	out := make(map[string]m3GoldenCase, len(g.Cases))
	for _, c := range g.Cases {
		out[c.ID] = c
	}
	return out
}

func m3LoadImage(t interface{ Fatalf(string, ...any) }, root, rel string) image.Image {
	p := filepath.Join(root, "tools", "vlm_m1", "fixtures", rel)
	f, err := os.Open(p)
	if err != nil {
		t.Fatalf("open fixture image %s: %v", p, err)
	}
	defer func() { _ = f.Close() }()
	img, _, err := image.Decode(f)
	if err != nil {
		t.Fatalf("decode fixture image %s: %v", p, err)
	}
	return img
}

func m3Ms(d time.Duration) float64 { return float64(d) / float64(time.Millisecond) }

func m3Median(samples []float64) float64 {
	if len(samples) == 0 {
		return 0
	}
	c := append([]float64(nil), samples...)
	sort.Float64s(c)
	return c[len(c)/2]
}

func m3MedianTiming(samples []m3TimingSample) m3TimingSample {
	med := func(get func(m3TimingSample) float64) float64 {
		vals := make([]float64, len(samples))
		for i, s := range samples {
			vals[i] = get(s)
		}
		return m3Median(vals)
	}
	return m3TimingSample{
		WallMS:            med(func(s m3TimingSample) float64 { return s.WallMS }),
		PromptPrepMS:      med(func(s m3TimingSample) float64 { return s.PromptPrepMS }),
		PrefillMS:         med(func(s m3TimingSample) float64 { return s.PrefillMS }),
		FirstSampleMS:     med(func(s m3TimingSample) float64 { return s.FirstSampleMS }),
		TTFTMS:            med(func(s m3TimingSample) float64 { return s.TTFTMS }),
		PostFirstTokenMS:  med(func(s m3TimingSample) float64 { return s.PostFirstTokenMS }),
		ImageTokensPerSec: med(func(s m3TimingSample) float64 { return s.ImageTokensPerSec }),
		TextTokensPerSec:  med(func(s m3TimingSample) float64 { return s.TextTokensPerSec }),
		TotalTokensPerSec: med(func(s m3TimingSample) float64 { return s.TotalTokensPerSec }),
		PromptTokens:      samples[0].PromptTokens,
		TextPromptTokens:  samples[0].TextPromptTokens,
		ImageTokens:       samples[0].ImageTokens,
		GeneratedTokens:   samples[0].GeneratedTokens,
		FinishReason:      samples[0].FinishReason,
	}
}

func m3Percentile(sorted []float64, p float64) float64 {
	if len(sorted) == 0 {
		return 0
	}
	if p <= 0 {
		return sorted[0]
	}
	if p >= 100 {
		return sorted[len(sorted)-1]
	}
	// linear interpolation (same convention as numpy.percentile default)
	pos := (p / 100) * float64(len(sorted)-1)
	lo := int(math.Floor(pos))
	hi := int(math.Ceil(pos))
	if lo == hi {
		return sorted[lo]
	}
	frac := pos - float64(lo)
	return sorted[lo]*(1-frac) + sorted[hi]*frac
}

func m3GPUUsedMiB() int64 {
	out, err := exec.Command("nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits").Output()
	if err != nil {
		return -1
	}
	line := strings.TrimSpace(strings.Split(string(out), "\n")[0])
	n, err := strconv.ParseInt(strings.TrimSpace(line), 10, 64)
	if err != nil {
		return -1
	}
	return n
}

func m3ProcessGPUDedicatedMiB(pid int) float64 {
	script := fmt.Sprintf(`try { $v=(Get-Counter "\GPU Process Memory(*)\Dedicated Usage" -ErrorAction Stop).CounterSamples | Where-Object { $_.InstanceName -like "pid_%d_*" } | Measure-Object -Property CookedValue -Sum | Select-Object -ExpandProperty Sum; if ($v) { [math]::Round($v/1MB,2) } else { -1 } } catch { -1 }`, pid)
	out, err := exec.Command("powershell", "-NoProfile", "-Command", script).Output()
	if err != nil {
		return -1
	}
	s := strings.TrimSpace(string(out))
	v, err := strconv.ParseFloat(s, 64)
	if err != nil {
		return -1
	}
	return v
}

type m3ProcPeakMonitor struct {
	stop        chan struct{}
	done        chan struct{}
	peakWS      atomic.Uint64
	peakPrivate atomic.Uint64
	peakHandles atomic.Uint32
	mu          sync.Mutex
	startCPU    cpuTimes
	startAt     time.Time
	lastCPU     cpuTimes
	lastAt      time.Time
	haveLast    bool
	peakProcCPU float64
	peakSysCPU  float64
	procCPUAvg  float64
	sysCPUAvg   float64
}

func m3StartProcMonitor() *m3ProcPeakMonitor {
	m := &m3ProcPeakMonitor{
		stop:     make(chan struct{}),
		done:     make(chan struct{}),
		startCPU: readCPUTimes(),
		startAt:  time.Now(),
	}
	m.lastCPU = m.startCPU
	m.lastAt = m.startAt
	m.haveLast = m.startCPU.OK
	go func() {
		defer close(m.done)
		ticker := time.NewTicker(20 * time.Millisecond)
		defer ticker.Stop()
		update := func() {
			pm := readProcMetrics()
			if !pm.OK {
				return
			}
			for {
				old := m.peakWS.Load()
				if pm.WorkingSetBytes <= old || m.peakWS.CompareAndSwap(old, pm.WorkingSetBytes) {
					break
				}
			}
			for {
				old := m.peakPrivate.Load()
				if pm.PrivateBytes <= old || m.peakPrivate.CompareAndSwap(old, pm.PrivateBytes) {
					break
				}
			}
			for {
				old := m.peakHandles.Load()
				if pm.HandleCount <= old || m.peakHandles.CompareAndSwap(old, pm.HandleCount) {
					break
				}
			}
			ct := readCPUTimes()
			now := time.Now()
			if ct.OK && ct.Process >= 0 && ct.SystemTotal >= 0 && ct.SystemIdle >= 0 {
				m.mu.Lock()
				if m.haveLast && m.lastCPU.OK &&
					ct.Process >= m.lastCPU.Process &&
					ct.SystemTotal >= m.lastCPU.SystemTotal &&
					ct.SystemIdle >= m.lastCPU.SystemIdle {
					wall := now.Sub(m.lastAt).Seconds()
					if wall >= 0.01 {
						procDelta := ct.Process - m.lastCPU.Process
						procPct := procDelta.Seconds() / wall * 100
						if procPct >= 0 && procPct <= float64(runtime.NumCPU())*100 {
							if procPct > m.peakProcCPU {
								m.peakProcCPU = procPct
							}
						}
						totalDelta := ct.SystemTotal - m.lastCPU.SystemTotal
						idleDelta := ct.SystemIdle - m.lastCPU.SystemIdle
						if totalDelta > 0 && idleDelta >= 0 && idleDelta <= totalDelta {
							sysPct := (totalDelta - idleDelta).Seconds() / totalDelta.Seconds() * 100
							if sysPct >= 0 && sysPct <= 100 && sysPct > m.peakSysCPU {
								m.peakSysCPU = sysPct
							}
						}
					}
				}
				m.lastCPU = ct
				m.lastAt = now
				m.haveLast = true
				m.mu.Unlock()
			}
		}
		update()
		for {
			select {
			case <-m.stop:
				return
			case <-ticker.C:
				update()
			}
		}
	}()
	return m
}

func (m *m3ProcPeakMonitor) stopAndRead() (uint64, uint64, uint32) {
	close(m.stop)
	<-m.done
	// Compute whole-window averages from the first and last CPU counters.
	m.mu.Lock()
	defer m.mu.Unlock()
	ct := readCPUTimes()
	wall := time.Since(m.startAt).Seconds()
	if ct.OK && m.startCPU.OK && wall > 0 {
		m.procCPUAvg = (ct.Process - m.startCPU.Process).Seconds() / wall * 100
		totalDelta := ct.SystemTotal - m.startCPU.SystemTotal
		idleDelta := ct.SystemIdle - m.startCPU.SystemIdle
		if totalDelta > 0 {
			m.sysCPUAvg = (totalDelta - idleDelta).Seconds() / totalDelta.Seconds() * 100
		}

	}
	return m.peakWS.Load(), m.peakPrivate.Load(), m.peakHandles.Load()
}

func (m *m3ProcPeakMonitor) cpuStats() (procAvg, procPeak, sysAvg, sysPeak float64) {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.procCPUAvg, m.peakProcCPU, m.sysCPUAvg, m.peakSysCPU
}

type m3GPUMonitor struct {
	cmd     *exec.Cmd
	peak    atomic.Int64
	latest  atomic.Int64
	done    chan struct{}
	mu      sync.Mutex
	sumUtil float64
	maxUtil float64
	sumMem  float64
	maxMem  float64
	samples int
}

func m3StartGPUMonitor() *m3GPUMonitor {
	m := &m3GPUMonitor{done: make(chan struct{})}
	cmd := exec.Command("nvidia-smi", "--query-gpu=memory.used,utilization.gpu,utilization.memory", "--format=csv,noheader,nounits", "-lms", "100")
	out, err := cmd.StdoutPipe()
	if err != nil {
		close(m.done)
		return m
	}
	if err := cmd.Start(); err != nil {
		close(m.done)
		return m
	}
	m.cmd = cmd
	go func() {
		defer close(m.done)
		sc := bufio.NewScanner(out)
		for sc.Scan() {
			parts := strings.Split(strings.TrimSpace(sc.Text()), ",")
			if len(parts) != 3 {
				continue
			}
			memMiB, e1 := strconv.ParseInt(strings.TrimSpace(parts[0]), 10, 64)
			gpuUtil, e2 := strconv.ParseFloat(strings.TrimSpace(parts[1]), 64)
			memUtil, e3 := strconv.ParseFloat(strings.TrimSpace(parts[2]), 64)
			if e1 != nil || e2 != nil || e3 != nil {
				continue
			}
			m.latest.Store(memMiB)
			for {
				old := m.peak.Load()
				if memMiB <= old || m.peak.CompareAndSwap(old, memMiB) {
					break
				}
			}
			m.mu.Lock()
			m.sumUtil += gpuUtil
			if gpuUtil > m.maxUtil {
				m.maxUtil = gpuUtil
			}
			m.sumMem += memUtil
			if memUtil > m.maxMem {
				m.maxMem = memUtil
			}
			m.samples++
			m.mu.Unlock()
		}
		_ = cmd.Wait()
	}()
	return m
}

func (m *m3GPUMonitor) reset() {
	if base := m3GPUUsedMiB(); base > 0 {
		m.peak.Store(base)
	} else {
		m.peak.Store(0)
	}
	m.mu.Lock()
	m.sumUtil, m.maxUtil, m.sumMem, m.maxMem, m.samples = 0, 0, 0, 0, 0
	m.mu.Unlock()
}

// currentMiB returns the most recent background sample. Stability sampling
// uses this instead of spawning nvidia-smi: each child process visibly grows
// the parent Windows handle table, which would contaminate the handles curve.
func (m *m3GPUMonitor) currentMiB() int64 {
	if m == nil {
		return -1
	}
	if v := m.latest.Load(); v > 0 {
		return v
	}
	return -1
}

func (m *m3GPUMonitor) peakMiB() int64 {
	if m == nil {
		return -1
	}
	if p := m.peak.Load(); p > 0 {
		return p
	}
	return m3GPUUsedMiB()
}

func (m *m3GPUMonitor) utilStats() (avgGPU, maxGPU, avgMem, maxMem float64, samples int) {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.samples > 0 {
		avgGPU = m.sumUtil / float64(m.samples)
		avgMem = m.sumMem / float64(m.samples)
	}
	return avgGPU, m.maxUtil, avgMem, m.maxMem, m.samples
}

func (m *m3GPUMonitor) stop() {
	if m == nil {
		return
	}
	if m.cmd != nil && m.cmd.Process != nil {
		_ = m.cmd.Process.Kill()
	}
	<-m.done
}

func m3Snapshot(pid int) m3ProcSnapshot {
	pm := readProcMetrics()
	return m3ProcSnapshot{
		WorkingSetMB:           float64(pm.WorkingSetBytes) / (1024 * 1024),
		PrivateMB:              float64(pm.PrivateBytes) / (1024 * 1024),
		Handles:                pm.HandleCount,
		GPUUsedMiB:             m3GPUUsedMiB(),
		ProcessGPUDedicatedMiB: m3ProcessGPUDedicatedMiB(pid),
	}
}

func m3LoadInstrumented(cfg Config) (*Engine, m3LoadPhase, error) {
	start := time.Now()
	var p m3LoadPhase
	if err := cfg.Validate(); err != nil {
		return nil, p, err
	}
	modelDir, err := cfg.resolveModelDir()
	if err != nil {
		return nil, p, err
	}
	dirInfo, err := os.Stat(modelDir)
	if err != nil {
		return nil, p, fmt.Errorf("vlm: model directory %q: %w", modelDir, err)
	}
	if !dirInfo.IsDir() {
		return nil, p, fmt.Errorf("vlm: model directory %q is not a directory", modelDir)
	}

	t := time.Now()
	manifest, err := loadAndValidateManifest(modelDir, cfg.SkipFileHashVerify, cfg.AllowUnverified, cfg.Variant)
	p.ManifestMS = m3Ms(time.Since(t))
	if err != nil {
		return nil, p, err
	}
	limits, err := resolveSafetyLimits(cfg, manifest.Raw)
	if err != nil {
		return nil, p, err
	}
	t = time.Now()
	ortEng, err := borrowSharedORTEngine(cfg)
	p.ORTBorrowMS = m3Ms(time.Since(t))
	if err != nil {
		return nil, p, err
	}
	e := &Engine{cfg: cfg, manifest: manifest, limits: limits, ortEng: ortEng}
	t = time.Now()
	if err := e.checkManifestRuntimeCompat(); err != nil {
		p.CompatMS = m3Ms(time.Since(t))
		return nil, p, err
	}
	p.CompatMS = m3Ms(time.Since(t))

	policy := cfg.Policy
	if policy == "" {
		policy = ExecutionAuto
	}
	var rs *runtimeSessions
	fallbackReason := ""
	t = time.Now()
	switch policy {
	case ExecutionCPUOnly:
		rs, err = e.setupCPU()
		if err != nil {
			err = fmt.Errorf("vlm: CPU-only session setup: %w", err)
		}
	case ExecutionRequireGPU:
		rs, err = e.setupCUDA()
		if err != nil {
			err = fmt.Errorf("vlm: require_gpu: %w", err)
		}
	case ExecutionAuto:
		rs, err = e.setupCUDA()
		if err != nil {
			fallbackReason = err.Error()
			rs, err = e.setupCPU()
			if err != nil {
				err = fmt.Errorf("vlm: auto policy failed on CUDA (%s) and CPU fallback also failed: %w", fallbackReason, err)
			}
		}
	default:
		err = fmt.Errorf("vlm: unknown execution policy %q", policy)
	}
	p.SessionMS = m3Ms(time.Since(t))
	if err != nil {
		return nil, p, err
	}

	t = time.Now()
	tok, err := tokenizer.Load(manifest.TokenizerPath)
	p.TokenizerMS = m3Ms(time.Since(t))
	if err != nil {
		_ = rs.close(ortEng)
		return nil, p, fmt.Errorf("vlm: load tokenizer %q: %w", manifest.TokenizerPath, err)
	}
	e.sessions = rs
	e.tok = tok
	maskDecodeChunkSize := 0
	if rs.maskSess != nil {
		maskDecodeChunkSize = e.maskDecodeChunkSize()
	}
	e.info = ExecutionInfo{
		Policy:               policy,
		Provider:             rs.provider,
		ORTReportedVersion:   ortEng.GetVersion(),
		CUDAInitialized:      rs.cuda,
		StrictEP:             rs.strictEP,
		VisionProvider:       rs.provider,
		EmbedProvider:        map[bool]string{true: "cpu", false: rs.provider}[rs.embedOnCPU],
		DecoderProvider:      rs.provider,
		MaskProvider:         maskProviderForInfo(rs),
		MaskDecodeChunkSize:  maskDecodeChunkSize,
		FallbackReason:       fallbackReason,
		ModelArtifactID:      manifest.ArtifactID,
		GraphContractVersion: strconv.Itoa(manifest.Raw.VLM.GraphContractVersion),
		Variant:              manifest.Variant,
		ActivationDType:      manifest.ActivationDType,
	}
	p.TotalMS = m3Ms(time.Since(start))
	return e, p, nil
}

type m3FirstTokenTimes struct {
	prep, prefill, sample time.Duration
	have                  bool
}

func (f *m3FirstTokenTimes) observer(prep, prefill, sample time.Duration) {
	f.prep, f.prefill, f.sample, f.have = prep, prefill, sample, true
}

func m3TimingFromResult(res *GenerationResult, wall time.Duration, ft m3FirstTokenTimes) m3TimingSample {
	s := m3TimingSample{
		WallMS:           m3Ms(wall),
		PrefillMS:        m3Ms(res.Usage.PrefillDuration),
		PromptTokens:     res.Usage.PromptTokens,
		TextPromptTokens: res.Usage.PromptTokens - res.Usage.ImageTokens,
		ImageTokens:      res.Usage.ImageTokens,
		GeneratedTokens:  res.Usage.GeneratedTokens,
		FinishReason:     string(res.FinishReason),
	}
	if ft.have {
		s.PromptPrepMS = m3Ms(ft.prep)
		s.FirstSampleMS = m3Ms(ft.sample)
		s.TTFTMS = m3Ms(ft.prep + ft.prefill + ft.sample)
		post := wall - ft.prep - ft.prefill - ft.sample
		if post < 0 {
			post = 0
		}
		s.PostFirstTokenMS = m3Ms(post)
	}
	prefillSec := res.Usage.PrefillDuration.Seconds()
	if prefillSec > 0 {
		s.ImageTokensPerSec = float64(res.Usage.ImageTokens) / prefillSec
		s.TextTokensPerSec = float64(res.Usage.PromptTokens-res.Usage.ImageTokens) / prefillSec
		s.TotalTokensPerSec = float64(res.Usage.PromptTokens) / prefillSec
	}
	return s
}

func m3BuildPromptForTokens(tok *tokenizer.Tokenizer, target int) (string, error) {
	if target <= 0 {
		return "", fmt.Errorf("invalid target token count %d", target)
	}
	// Special added tokens are encoded one token each without BPE ambiguity;
	// repeating <|im_end|> gives an exact token count and no image placeholder.
	s := strings.Repeat("<|im_end|>", target)
	ids, err := tok.Encode(s)
	if err != nil {
		return "", err
	}
	if len(ids) == target {
		return s, nil
	}
	// Fallback: repeat a normal single-token word and accept the closest lower
	// token count.
	base := " the"
	lo, hi := 0, target*2
	for lo < hi {
		mid := (lo + hi + 1) / 2
		cand := strings.Repeat(base, mid)
		ids, err := tok.Encode(cand)
		if err != nil {
			return "", err
		}
		if len(ids) <= target {
			lo = mid
		} else {
			hi = mid - 1
		}
	}
	return strings.Repeat(base, lo), nil
}

func TestRealModelPerformanceBaseline(t *testing.T) {
	if os.Getenv("RAVEN_VLM_BENCH") != "1" {
		t.Skip("RAVEN_VLM_BENCH not set")
	}
	modelDir := m3EnvOrSkip(t, "RAVEN_VLM_MODEL_DIR")
	libPath := m3EnvOrSkip(t, "RAVEN_ORT_LIB_PATH")
	cfg := DefaultConfig()
	cfg.ModelDir = modelDir
	cfg.OnnxRuntimeLibPath = libPath
	cfg.Policy = ExecutionRequireGPU
	if p := os.Getenv("RAVEN_VLM_POLICY"); p != "" {
		cfg.Policy = ExecutionPolicy(p)
	}
	if os.Getenv("RAVEN_VLM_SKIP_HASH") == "1" {
		cfg.SkipFileHashVerify = true
	}
	if v := os.Getenv("RAVEN_VLM_VARIANT"); v != "" {
		cfg.Variant = v
	}
	if os.Getenv("RAVEN_VLM_ALLOW_UNVERIFIED") == "1" {
		cfg.AllowUnverified = true
	}
	if os.Getenv("RAVEN_VLM_MEM_PATTERN") == "1" {
		cfg.DisableMemPattern = false
	}
	if v := strings.TrimSpace(os.Getenv("RAVEN_VLM_MAX_TEXT_LEN")); v != "" {
		n, err := strconv.Atoi(v)
		if err != nil || n < 1 {
			t.Fatalf("invalid RAVEN_VLM_MAX_TEXT_LEN=%q", v)
		}
		cfg.MaxTextLen = n
	}
	cfg.recordEPGraph = true

	root := m3RepoRoot(t)
	golden := m3ReadGolden(t)
	pid := os.Getpid()

	report := m3BenchReport{
		Schema:    m3BenchSchema,
		Tool:      m3BenchTool,
		Timestamp: time.Now().Format(time.RFC3339),
		Environment: map[string]any{
			"goos":                  runtime.GOOS,
			"goarch":                runtime.GOARCH,
			"go_version":            runtime.Version(),
			"cgo_enabled":           os.Getenv("CGO_ENABLED"),
			"num_cpu":               runtime.NumCPU(),
			"configured_threads":    cfg.NumThreads,
			"policy":                cfg.Policy,
			"model_dir":             modelDir,
			"ort_lib":               libPath,
			"skip_hash":             cfg.SkipFileHashVerify,
			"variant":               cfg.Variant,
			"allow_unverified":      cfg.AllowUnverified,
			"disable_mem_pattern":   cfg.DisableMemPattern,
			"embed_on_gpu":          cfg.EmbedOnGPU,
			"record_ep_graph":       cfg.recordEPGraph,
			"baseline_gpu_used_mib": m3GPUUsedMiB(),
			"baseline_process_mb":   m3Snapshot(pid).WorkingSetMB,
		},
	}

	// --- section selection (env filters allow isolated reruns) ---
	sectionSet := map[string]bool{}
	for _, sec := range strings.Split(m3Default(os.Getenv("RAVEN_VLM_BENCH_SECTIONS"), "load,ttft,decode,stability,kv,profiling,limits"), ",") {
		sec = strings.TrimSpace(sec)
		if sec != "" {
			sectionSet[sec] = true
		}
	}
	report.Environment["sections"] = sectionSet
	report.Environment["gpu_name"] = func() string {
		out, err := exec.Command("nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader").Output()
		if err != nil {
			return ""
		}
		return strings.TrimSpace(string(out))
	}()

	var engine *Engine
	defer func() {
		if engine != nil {
			if err := engine.Destroy(); err != nil {
				t.Errorf("destroy benchmark engine: %v", err)
			}
		}
	}()

	if sectionSet["load"] {
		// --- Model load (cold then hot) ---
		coldStart := time.Now()
		coldEng, coldPhase, err := m3LoadInstrumented(cfg)
		if err != nil {
			t.Fatalf("cold instrumented load: %v", err)
		}
		coldWall := m3Ms(time.Since(coldStart))
		coldPhase.TotalMS = coldWall
		infoCold := coldEng.ExecutionInfo()
		if err := coldEng.Destroy(); err != nil {
			t.Fatalf("destroy cold engine: %v", err)
		}
		hotStart := time.Now()
		hotEng, hotPhase, err := m3LoadInstrumented(cfg)
		if err != nil {
			t.Fatalf("hot instrumented load: %v", err)
		}
		hotWall := m3Ms(time.Since(hotStart))
		hotPhase.TotalMS = hotWall
		engine = hotEng
		report.Load = map[string]m3LoadPhase{"cold": coldPhase, "hot": hotPhase}
		report.Environment["execution_info_cold"] = infoCold
		t.Logf("cold load total=%.1fms (manifest=%.1f ort=%.1f compat=%.1f sessions=%.1f tokenizer=%.1f)",
			coldPhase.TotalMS, coldPhase.ManifestMS, coldPhase.ORTBorrowMS, coldPhase.CompatMS, coldPhase.SessionMS, coldPhase.TokenizerMS)
		t.Logf("hot load total=%.1fms (manifest=%.1f ort=%.1f compat=%.1f sessions=%.1f tokenizer=%.1f)",
			hotPhase.TotalMS, hotPhase.ManifestMS, hotPhase.ORTBorrowMS, hotPhase.CompatMS, hotPhase.SessionMS, hotPhase.TokenizerMS)
	} else {
		loadCfg := cfg
		loadCfg.SkipFileHashVerify = true
		start := time.Now()
		e, phase, err := m3LoadInstrumented(loadCfg)
		if err != nil {
			t.Fatalf("load engine: %v", err)
		}
		engine = e
		t.Logf("single load (skip hash) total=%.1fms (sessions=%.1fms)", m3Ms(time.Since(start)), phase.SessionMS)
	}
	report.Environment["execution_info"] = engine.ExecutionInfo()
	report.Environment["after_load_snapshot"] = m3Snapshot(pid)
	t.Logf("execution info: %+v", engine.ExecutionInfo())

	// --- Fixtures shared by TTFT/decode/stability sections ---
	ttftIDs := []string{
		"square_1to1_1obj",
		"wide_2obj_640x320",
		"tall_1obj_320x640",
		"extreme_wide_1024x96",
		"multi_5obj_480x480",
	}
	type loadedCase struct {
		c   m3GoldenCase
		img image.Image
	}
	loaded := make([]loadedCase, 0, len(ttftIDs))
	for _, id := range ttftIDs {
		c, ok := golden[id]
		if !ok {
			t.Fatalf("golden case %q not found", id)
		}
		loaded = append(loaded, loadedCase{c: c, img: m3LoadImage(t, root, c.Image.File)})
	}

	// --- Inference peak RAM/VRAM monitors (load vs inference separation) ---
	monitorInference := sectionSet["ttft"] || sectionSet["decode"] || sectionSet["stability"]
	var infProcMon *m3ProcPeakMonitor
	var infGPUMon *m3GPUMonitor
	var infStart m3ProcSnapshot
	if monitorInference {
		infStart = m3Snapshot(pid)
		infProcMon = m3StartProcMonitor()
		infGPUMon = m3StartGPUMonitor()
		infGPUMon.reset()
	}

	// --- TTFT / prefill throughput by image resolution ---
	if sectionSet["ttft"] {
		runOneTiming := func(lc loadedCase, req Request) (m3TimingSample, error) {
			var ft m3FirstTokenTimes
			engine.firstTokenObserver = ft.observer
			defer func() { engine.firstTokenObserver = nil }()
			start := time.Now()
			res, err := engine.Generate(context.Background(), lc.img, req)
			wall := time.Since(start)
			if err != nil {
				return m3TimingSample{}, err
			}
			return m3TimingFromResult(res, wall, ft), nil
		}
		const warmRuns = 5
		for i, lc := range loaded {
			b := lc.img.Bounds()
			entry := m3TTFTCase{
				ID: lc.c.ID, ImageFile: lc.c.Image.File,
				Width: b.Dx(), Height: b.Dy(),
			}
			req := Request{Prompt: lc.c.Chat, MaxNewTokens: 1, StopTokenIDs: []int{0}}
			if i == 0 {
				// First real Generate after engine creation, before any warmup.
				first, err := runOneTiming(lc, req)
				if err != nil {
					t.Fatalf("cold-first TTFT %s: %v", lc.c.ID, err)
				}
				entry.ColdFirst = &first
			}
			for w := 0; w < 1; w++ {
				s, err := runOneTiming(lc, req)
				if err != nil {
					t.Fatalf("warmup TTFT %s: %v", lc.c.ID, err)
				}
				entry.Warmup = s
			}
			for r := 0; r < warmRuns; r++ {
				s, err := runOneTiming(lc, req)
				if err != nil {
					t.Fatalf("warm TTFT %s run %d: %v", lc.c.ID, r, err)
				}
				entry.WarmRuns = append(entry.WarmRuns, s)
			}
			entry.WarmMedian = m3MedianTiming(entry.WarmRuns)
			report.TTFT = append(report.TTFT, entry)
			t.Logf("ttft %s %dx%d prompt=%d image=%d warm median TTFT=%.2fms (prep=%.2f prefill=%.2f sample=%.2f) wall=%.2fms image_tok/s=%.1f total_tok/s=%.1f",
				entry.ID, entry.Width, entry.Height, entry.WarmMedian.PromptTokens, entry.WarmMedian.ImageTokens,
				entry.WarmMedian.TTFTMS, entry.WarmMedian.PromptPrepMS, entry.WarmMedian.PrefillMS,
				entry.WarmMedian.FirstSampleMS, entry.WarmMedian.WallMS,
				entry.WarmMedian.ImageTokensPerSec, entry.WarmMedian.TotalTokensPerSec)
		}
	}

	// --- Decode throughput with per-step latency distribution ---
	if sectionSet["decode"] {
		decodeCase := loaded[0]
		var decodeSteps []m3DecodeStepSample
		engine.decodeStepObserver = func(step, historyLen int, d time.Duration) {
			decodeSteps = append(decodeSteps, m3DecodeStepSample{
				Step: step, HistoryLen: historyLen, LatencyMS: m3Ms(d),
			})
		}
		decodeReq := Request{Prompt: decodeCase.c.Chat, MaxNewTokens: 64, StopTokenIDs: []int{0}}
		decodeRes, err := engine.Generate(context.Background(), decodeCase.img, decodeReq)
		engine.decodeStepObserver = nil
		if err != nil {
			t.Fatalf("decode benchmark: %v", err)
		}
		if decodeRes.FinishReason != FinishMaxTokens || len(decodeRes.TokenIDs) != 64 {
			t.Fatalf("decode benchmark finish=%s tokens=%d", decodeRes.FinishReason, len(decodeRes.TokenIDs))
		}
		decodeStepsCount := len(decodeRes.TokenIDs) - 1
		decodeSec := decodeRes.Usage.DecodeDuration.Seconds()
		decodeTokPerSec := 0.0
		if decodeSec > 0 {
			decodeTokPerSec = float64(decodeStepsCount) / decodeSec
		}
		stepVals := make([]float64, 0, len(decodeSteps))
		for _, s := range decodeSteps {
			stepVals = append(stepVals, s.LatencyMS)
		}
		sort.Float64s(stepVals)
		report.Decode = m3DecodeResult{
			Case:               decodeCase.c.ID,
			MaxNewTokens:       decodeReq.MaxNewTokens,
			GeneratedTokens:    len(decodeRes.TokenIDs),
			FinishReason:       string(decodeRes.FinishReason),
			PromptTokens:       decodeRes.Usage.PromptTokens,
			ImageTokens:        decodeRes.Usage.ImageTokens,
			PrefillMS:          m3Ms(decodeRes.Usage.PrefillDuration),
			DecodeMS:           m3Ms(decodeRes.Usage.DecodeDuration),
			DecodeTokensPerSec: decodeTokPerSec,
			DecodeSteps:        len(decodeSteps),
			StepLatencyMS: map[string]float64{
				"min": m3Percentile(stepVals, 0),
				"p50": m3Percentile(stepVals, 50),
				"p90": m3Percentile(stepVals, 90),
				"p95": m3Percentile(stepVals, 95),
				"max": m3Percentile(stepVals, 100),
			},
			Steps: decodeSteps,
		}
		t.Logf("decode %s: steps=%d decode=%.2fms decode_tok/s=%.3f p50=%.2fms p90=%.2fms p95=%.2fms max=%.2fms",
			decodeCase.c.ID, decodeStepsCount, m3Ms(decodeRes.Usage.DecodeDuration), decodeTokPerSec,
			report.Decode.StepLatencyMS["p50"], report.Decode.StepLatencyMS["p90"],
			report.Decode.StepLatencyMS["p95"], report.Decode.StepLatencyMS["max"])
	}

	// --- Stability cycles (run before KV scaling: KV OOM must not poison it) ---
	if sectionSet["stability"] {
		cycles := 100
		if raw := strings.TrimSpace(os.Getenv("RAVEN_VLM_BENCH_STABILITY_CYCLES")); raw != "" {
			n, err := strconv.Atoi(raw)
			if err != nil || n < 1 {
				t.Fatalf("invalid RAVEN_VLM_BENCH_STABILITY_CYCLES=%q", raw)
			}
			cycles = n
		}
		report.Environment["stability_cycles"] = cycles
		stableCase := loaded[0]
		stableReq := Request{Prompt: stableCase.c.Chat, MaxNewTokens: 4, StopTokenIDs: []int{0}}
		for i := 0; i < 2; i++ {
			if _, err := engine.Generate(context.Background(), stableCase.img, stableReq); err != nil {
				t.Fatalf("stability warmup %d: %v", i, err)
			}
		}
		baseRes, err := engine.Generate(context.Background(), stableCase.img, stableReq)
		if err != nil {
			t.Fatalf("stability baseline: %v", err)
		}
		baselineTokens := append([]int(nil), baseRes.TokenIDs...)
		stable := m3StabilityResult{
			Case: stableCase.c.ID, Cycles: cycles, MaxNewTokens: 4, WarmupRuns: 2,
			TokensConsistent: true,
		}
		recordSample := func(cycle int, elapsed time.Duration) m3StabilitySample {
			// Sample only in-process metrics (no child processes) and read the
			// latest background nvidia-smi sample. Spawning nvidia-smi/powershell
			// here leaked a handful of handles per call and dominated the curve.
			pm := readProcMetrics()
			gpuMiB := int64(-1)
			if infGPUMon != nil {
				gpuMiB = infGPUMon.currentMiB()
			}
			return m3StabilitySample{
				Cycle: cycle, WorkingSetMB: float64(pm.WorkingSetBytes) / (1024 * 1024),
				PrivateMB: float64(pm.PrivateBytes) / (1024 * 1024),
				Handles:   pm.HandleCount, GPUUsedMiB: gpuMiB, ElapsedMS: m3Ms(elapsed),
			}
		}
		stable.Start = recordSample(0, 0)
		stable.Samples = append(stable.Samples, stable.Start)
		for i := 1; i <= stable.Cycles; i++ {
			start := time.Now()
			res, err := engine.Generate(context.Background(), stableCase.img, stableReq)
			elapsed := time.Since(start)
			if err != nil {
				t.Fatalf("stability cycle %d: %v", i, err)
			}
			if len(res.TokenIDs) != len(baselineTokens) {
				stable.TokensConsistent = false
			} else {
				for k := range res.TokenIDs {
					if res.TokenIDs[k] != baselineTokens[k] {
						stable.TokensConsistent = false
						break
					}
				}
			}
			if i%10 == 0 || i == stable.Cycles {
				s := recordSample(i, elapsed)
				stable.Samples = append(stable.Samples, s)
				t.Logf("stability cycle=%d ws=%.1fMB private=%.1fMB handles=%d gpu=%dMiB cycle=%.1fms",
					s.Cycle, s.WorkingSetMB, s.PrivateMB, s.Handles, s.GPUUsedMiB, s.ElapsedMS)
			}
		}
		stable.End = stable.Samples[len(stable.Samples)-1]
		// Linear regression slopes per cycle for each resource metric.
		slope := func(get func(m3StabilitySample) float64) float64 {
			n := float64(len(stable.Samples))
			if n < 2 {
				return 0
			}
			var sumX, sumY, sumXY, sumXX float64
			for _, s := range stable.Samples {
				x, y := float64(s.Cycle), get(s)
				sumX += x
				sumY += y
				sumXY += x * y
				sumXX += x * x
			}
			den := n*sumXX - sumX*sumX
			if den == 0 {
				return 0
			}
			return (n*sumXY - sumX*sumY) / den
		}
		stable.SlopePerCycle = map[string]float64{
			"working_set_mb": slope(func(s m3StabilitySample) float64 { return s.WorkingSetMB }),
			"private_mb":     slope(func(s m3StabilitySample) float64 { return s.PrivateMB }),
			"handles":        slope(func(s m3StabilitySample) float64 { return float64(s.Handles) }),
			"gpu_used_mib":   slope(func(s m3StabilitySample) float64 { return float64(s.GPUUsedMiB) }),
		}
		slopeOn := func(samples []m3StabilitySample, get func(m3StabilitySample) float64) float64 {
			n := float64(len(samples))
			if n < 2 {
				return 0
			}
			var sumX, sumY, sumXY, sumXX float64
			for _, s := range samples {
				x, y := float64(s.Cycle), get(s)
				sumX += x
				sumY += y
				sumXY += x * y
				sumXX += x * x
			}
			den := n*sumXX - sumX*sumX
			if den == 0 {
				return 0
			}
			return (n*sumXY - sumX*sumY) / den
		}
		var firstHalf, lastHalf []m3StabilitySample
		for _, s := range stable.Samples {
			if s.Cycle <= stable.Cycles/2 {
				firstHalf = append(firstHalf, s)
			}
			if s.Cycle >= stable.Cycles/2 {
				lastHalf = append(lastHalf, s)
			}
		}
		stable.SlopeFirstHalfPerCycle = map[string]float64{
			"working_set_mb": slopeOn(firstHalf, func(s m3StabilitySample) float64 { return s.WorkingSetMB }),
			"private_mb":     slopeOn(firstHalf, func(s m3StabilitySample) float64 { return s.PrivateMB }),
			"handles":        slopeOn(firstHalf, func(s m3StabilitySample) float64 { return float64(s.Handles) }),
			"gpu_used_mib":   slopeOn(firstHalf, func(s m3StabilitySample) float64 { return float64(s.GPUUsedMiB) }),
		}
		stable.SlopeLastHalfPerCycle = map[string]float64{
			"working_set_mb": slopeOn(lastHalf, func(s m3StabilitySample) float64 { return s.WorkingSetMB }),
			"private_mb":     slopeOn(lastHalf, func(s m3StabilitySample) float64 { return s.PrivateMB }),
			"handles":        slopeOn(lastHalf, func(s m3StabilitySample) float64 { return float64(s.Handles) }),
			"gpu_used_mib":   slopeOn(lastHalf, func(s m3StabilitySample) float64 { return float64(s.GPUUsedMiB) }),
		}
		stable.Start.ElapsedMS = 0
		report.Stability = stable
		t.Logf("stability start ws=%.1f private=%.1f handles=%d gpu=%d | end ws=%.1f private=%.1f handles=%d gpu=%d | slope ws=%.4fMB/cycle private=%.4fMB/cycle handles=%.4f/cycle gpu=%.4fMiB/cycle tokens_consistent=%v",
			stable.Start.WorkingSetMB, stable.Start.PrivateMB, stable.Start.Handles, stable.Start.GPUUsedMiB,
			stable.End.WorkingSetMB, stable.End.PrivateMB, stable.End.Handles, stable.End.GPUUsedMiB,
			stable.SlopePerCycle["working_set_mb"], stable.SlopePerCycle["private_mb"],
			stable.SlopePerCycle["handles"], stable.SlopePerCycle["gpu_used_mib"], stable.TokensConsistent)
		t.Logf("stability last-half slope (cycle>=%d): ws=%+.4fMB/cycle private=%+.4fMB/cycle handles=%+.4f/cycle gpu=%+.4fMiB/cycle",
			stable.Cycles/2,
			stable.SlopeLastHalfPerCycle["working_set_mb"], stable.SlopeLastHalfPerCycle["private_mb"],
			stable.SlopeLastHalfPerCycle["handles"], stable.SlopeLastHalfPerCycle["gpu_used_mib"])
	}

	if monitorInference {
		peakWS, peakPriv, peakHandles := infProcMon.stopAndRead()
		procAvg, procPeak, sysAvg, sysPeak := infProcMon.cpuStats()
		peakGPU := infGPUMon.peakMiB()
		gpuUtilAvg, gpuUtilPeak, gpuMemAvg, gpuMemPeak, gpuSamples := infGPUMon.utilStats()
		infGPUMon.stop()
		report.InferencePeak = &m3InferencePeak{
			Start:                    infStart,
			PeakWorkingSetMB:         float64(peakWS) / (1024 * 1024),
			PeakPrivateMB:            float64(peakPriv) / (1024 * 1024),
			PeakHandles:              peakHandles,
			PeakGPUUsedMiB:           peakGPU,
			IntraOpThreads:           cfg.NumThreads,
			ProcessCPUPercentAvg:     procAvg,
			ProcessCPUPercentPeak:    procPeak,
			SystemCPUPercentAvg:      sysAvg,
			SystemCPUPercentPeak:     sysPeak,
			GPUUtilPercentAvg:        gpuUtilAvg,
			GPUUtilPercentPeak:       gpuUtilPeak,
			GPUMemoryUtilPercentAvg:  gpuMemAvg,
			GPUMemoryUtilPercentPeak: gpuMemPeak,
			GPUSamples:               gpuSamples,
		}
		t.Logf("inference peak: start ws=%.1fMB private=%.1fMB gpu=%dMiB | peak ws=%.1fMB private=%.1fMB handles=%d gpu=%dMiB (delta gpu=%+dMiB)",
			infStart.WorkingSetMB, infStart.PrivateMB, infStart.GPUUsedMiB,
			report.InferencePeak.PeakWorkingSetMB, report.InferencePeak.PeakPrivateMB,
			report.InferencePeak.PeakHandles, report.InferencePeak.PeakGPUUsedMiB,
			report.InferencePeak.PeakGPUUsedMiB-infStart.GPUUsedMiB)
		t.Logf("inference utilization: intra_op_threads=%d process_cpu avg=%.1f%% peak=%.1f%% system_cpu avg=%.1f%% peak=%.1f%% gpu_util avg=%.1f%% peak=%.1f%% gpu_mem_util avg=%.1f%% peak=%.1f%% (samples=%d)",
			cfg.NumThreads, procAvg, procPeak, sysAvg, sysPeak,
			gpuUtilAvg, gpuUtilPeak, gpuMemAvg, gpuMemPeak, gpuSamples)
	}

	// --- KV expansion: decode latency and peak memory at 512/1024/2048/4096 ---
	if sectionSet["kv"] {
		var targets []int
		for _, raw := range strings.Split(m3Default(os.Getenv("RAVEN_VLM_BENCH_KV_TARGETS"), "512,1024,2048,4096"), ",") {
			raw = strings.TrimSpace(raw)
			if raw == "" {
				continue
			}
			n, err := strconv.Atoi(raw)
			if err != nil {
				t.Fatalf("invalid KV target %q: %v", raw, err)
			}
			targets = append(targets, n)
		}
		report.Environment["kv_targets"] = targets
		report.Environment["kv_fresh_engine_per_target"] = os.Getenv("RAVEN_VLM_BENCH_KV_FRESH") != "0"
		gpuMon := m3StartGPUMonitor()
		defer gpuMon.stop()
		for _, target := range targets {
			kv := m3KVResult{TargetTokens: target, BaseGPUUsedMiB: m3GPUUsedMiB()}
			// A failed large prefill can leave ORT/CUDA state degraded in the
			// same process. Use a fresh Engine for every target by default so a
			// 2048 OOM cannot poison the 4096 measurement.
			if os.Getenv("RAVEN_VLM_BENCH_KV_FRESH") != "0" && target != targets[0] {
				if engine != nil {
					if err := engine.Destroy(); err != nil {
						t.Errorf("destroy KV engine before target %d: %v", target, err)
					}
					engine = nil
				}
				loadCfg := cfg
				loadCfg.SkipFileHashVerify = true
				reloadStart := time.Now()
				e, phase, err := m3LoadInstrumented(loadCfg)
				if err != nil {
					kv.Error = fmt.Sprintf("reload engine: %v", err)
					kv.After = m3Snapshot(pid)
					report.KV = append(report.KV, kv)
					t.Logf("kv target=%d reload error=%v", target, err)
					continue
				}
				engine = e
				kv.ReloadMS = m3Ms(time.Since(reloadStart))
				kv.BaseGPUUsedMiB = m3GPUUsedMiB()
				t.Logf("kv target=%d fresh engine reload=%.1fms sessions=%.1fms base_gpu=%dMiB",
					target, kv.ReloadMS, phase.SessionMS, kv.BaseGPUUsedMiB)
			}
			if engine == nil {
				kv.Error = "no engine available"
				report.KV = append(report.KV, kv)
				continue
			}
			prompt, err := m3BuildPromptForTokens(engine.tok, target)
			if err != nil {
				kv.Error = err.Error()
				report.KV = append(report.KV, kv)
				continue
			}
			kv.Before = m3Snapshot(pid)
			kv.GPUUsedBeforeMiB = m3GPUUsedMiB()
			gpuMon.reset()
			pmMon := m3StartProcMonitor()
			var steps []m3DecodeStepSample
			engine.decodeStepObserver = func(step, historyLen int, d time.Duration) {
				steps = append(steps, m3DecodeStepSample{Step: step, HistoryLen: historyLen, LatencyMS: m3Ms(d)})
			}
			ctx, cancel := context.WithTimeout(context.Background(), 10*time.Minute)
			res, genErr := engine.Generate(ctx, nil, Request{
				Prompt: prompt, MaxNewTokens: 2, StopTokenIDs: []int{0},
			})
			cancel()
			engine.decodeStepObserver = nil
			peakWS, peakPriv, peakHandles := pmMon.stopAndRead()
			kv.PeakWorkingSetMB = float64(peakWS) / (1024 * 1024)
			kv.PeakPrivateMB = float64(peakPriv) / (1024 * 1024)
			kv.PeakHandles = peakHandles
			kv.GPUPeakMiB = gpuMon.peakMiB()
			kv.After = m3Snapshot(pid)
			if genErr != nil {
				kv.Error = genErr.Error()
				t.Logf("kv target=%d error=%v peak_ws=%.0fMB peak_gpu=%dMiB after=%dMiB",
					target, genErr, kv.PeakWorkingSetMB, kv.GPUPeakMiB, kv.After.GPUUsedMiB)
			} else {
				kv.PromptTokens = res.Usage.PromptTokens
				kv.PrefillMS = m3Ms(res.Usage.PrefillDuration)
				kv.DecodeStepCount = len(steps)
				if len(steps) > 0 {
					kv.DecodeStepMS = steps[0].LatencyMS
				} else if res.Usage.GeneratedTokens > 1 {
					kv.DecodeStepMS = m3Ms(res.Usage.DecodeDuration) / float64(res.Usage.GeneratedTokens-1)
					kv.DecodeStepCount = res.Usage.GeneratedTokens - 1
				}
				t.Logf("kv target=%d actual_prompt=%d prefill=%.1fms decode_step=%.1fms peak_ws=%.0fMB peak_private=%.0fMB peak_gpu=%dMiB (base=%d) before=%d after=%d",
					target, kv.PromptTokens, kv.PrefillMS, kv.DecodeStepMS, kv.PeakWorkingSetMB,
					kv.PeakPrivateMB, kv.GPUPeakMiB, kv.BaseGPUUsedMiB, kv.GPUUsedBeforeMiB, kv.After.GPUUsedMiB)
			}
			report.KV = append(report.KV, kv)
		}
	}

	// --- M4 R12: ORT per-run profiling and EP graph assignment statistics ---
	if sectionSet["profiling"] {
		profileDir := os.Getenv("RAVEN_VLM_BENCH_PROFILE_DIR")
		if profileDir == "" {
			profileDir = filepath.Join(os.TempDir(), fmt.Sprintf("raven-vlm-m4-profile-%d", pid))
			defer func() { _ = os.RemoveAll(profileDir) }()
		}
		res := m4RunProfileSection(engine, loaded[0].c.ID, loaded[0].c.Chat, loaded[0].img, profileDir, 4)
		report.Profiling = res
		t.Logf("profiling case=%s prompt=%d image=%d generated=%d run=%.1fms dir=%s",
			res.Case, res.PromptTokens, res.ImageTokens, res.Generated, res.ProfileRunMS, res.ProfileDir)
		for _, name := range []string{"vision", "embed", "decoder"} {
			sp := res.Sessions[name]
			if sp.Error != "" {
				t.Logf("profile session=%s error=%s", name, sp.Error)
				continue
			}
			t.Logf("profile session=%s files=%d bytes=%d events=%d node_events=%d node_dur_us=%.1f providers=%v ops=%d",
				name, len(sp.Files), sp.SizeBytes, sp.EventCount, sp.NodeEventCount, sp.NodeDurationUS,
				sp.ProviderNodeDurUS, len(sp.OpCounts))
		}
		for _, name := range []string{"vision", "embed", "decoder"} {
			st := res.EPSessionInfo[name]
			if st.Error != "" {
				t.Logf("ep_assignment session=%s mode=%s error=%s", name, st.ProviderMode, st.Error)
				continue
			}
			parts := make([]string, 0, len(st.Providers))
			for _, pv := range st.Providers {
				parts = append(parts, fmt.Sprintf("%s:%d", pv.EPName, pv.NodeCount))
			}
			t.Logf("ep_assignment session=%s mode=%s total_nodes=%d providers=[%s]",
				name, st.ProviderMode, st.TotalNodes, strings.Join(parts, ","))
		}
	}

	// --- M4: 12 GB image-resolution envelope under FP16 ---
	if sectionSet["limits"] {
		res, newEngine := m4RunLimitsSection(engine, t, cfg)
		engine = newEngine
		report.Limits = res
		t.Logf("limits model_max_pixels=%d cases=%d", res.ModelMaxPixels, len(res.Cases))
		for _, c := range res.Cases {
			if c.Error != "" {
				t.Logf("limits %dx%d px=%d error=%s peak_gpu=%dMiB", c.Width, c.Height, c.RequestedPixels, c.Error, c.PeakGPUUsedMiB)
				continue
			}
			t.Logf("limits %dx%d px=%d prompt=%d image=%d prefill=%.1fms decode=%.1fms peak_gpu=%dMiB peak_ws=%.0fMB peak_private=%.0fMB",
				c.Width, c.Height, c.RequestedPixels, c.PromptTokens, c.ImageTokens,
				c.PrefillMS, c.DecodeMS, c.PeakGPUUsedMiB, c.PeakWorkingSetMB, c.PeakPrivateMB)
		}
	}

	// --- write JSON report if requested ---
	raw, err := json.MarshalIndent(report, "", "  ")
	if err != nil {
		t.Fatalf("marshal benchmark report: %v", err)
	}
	if out := os.Getenv("RAVEN_VLM_BENCH_OUT"); out != "" {
		if err := os.MkdirAll(filepath.Dir(out), 0o755); err != nil {
			t.Fatalf("mkdir benchmark out: %v", err)
		}
		if err := os.WriteFile(out, append(raw, '\n'), 0o644); err != nil {
			t.Fatalf("write benchmark out: %v", err)
		}
		t.Logf("benchmark report written to %s", out)
	}
}
