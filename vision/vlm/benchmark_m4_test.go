package vlm

import (
	"context"
	"encoding/json"
	"fmt"
	"image"
	"image/color"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"testing"
	"time"

	"github.com/DavidSche/raven-onnxruntime/ort"
)

// --- M4 benchmark diagnostics: EP graph assignment and ORT per-run profiling ---

type m4EPProviderStats struct {
	EPName        string         `json:"ep_name"`
	SubgraphCount int            `json:"subgraph_count"`
	NodeCount     int            `json:"node_count"`
	OpCounts      map[string]int `json:"op_counts"`
}

type m4SessionEPStats struct {
	Session      string              `json:"session"`
	Providers    []m4EPProviderStats `json:"providers,omitempty"`
	TotalNodes   int                 `json:"total_nodes"`
	ProviderMode string              `json:"provider_mode"`
	Error        string              `json:"error,omitempty"`
}

type m4TopOp struct {
	Op    string  `json:"op"`
	Count int     `json:"count"`
	DurUS float64 `json:"dur_us"`
}

type m4SessionProfile struct {
	Prefix             string             `json:"prefix"`
	Files              []string           `json:"files"`
	SizeBytes          int64              `json:"size_bytes"`
	EventCount         int                `json:"event_count"`
	NodeEventCount     int                `json:"node_event_count"`
	NodeDurationUS     float64            `json:"node_duration_us"`
	ProviderNodeCounts map[string]int     `json:"provider_node_counts"`
	ProviderNodeDurUS  map[string]float64 `json:"provider_node_dur_us"`
	OpCounts           map[string]int     `json:"op_counts"`
	OpDurUS            map[string]float64 `json:"op_dur_us"`
	TopOpsByDuration   []m4TopOp          `json:"top_ops_by_duration"`
	Error              string             `json:"error,omitempty"`
}

type m4ProfilingResult struct {
	Case          string                      `json:"case"`
	PromptTokens  int                         `json:"prompt_tokens"`
	ImageTokens   int                         `json:"image_tokens"`
	Generated     int                         `json:"generated_tokens"`
	ProfileRunMS  float64                     `json:"profile_run_ms"`
	ProfileDir    string                      `json:"profile_dir"`
	Sessions      map[string]m4SessionProfile `json:"sessions"`
	EPSessionInfo map[string]m4SessionEPStats `json:"ep_assignment_info"`
}

type m4ProfileEvent struct {
	Cat  string                     `json:"cat"`
	Name string                     `json:"name"`
	Dur  float64                    `json:"dur"`
	Args map[string]json.RawMessage `json:"args"`
}

func m4CollectEPStats(e *Engine) map[string]m4SessionEPStats {
	out := make(map[string]m4SessionEPStats)
	specs := []struct {
		name string
		sess *ort.Session
	}{
		{"vision", e.sessions.visionSess},
		{"embed", e.sessions.embedSess},
		{"decoder", e.sessions.decoderSess},
	}
	for _, sp := range specs {
		st := m4SessionEPStats{
			Session:      sp.name,
			ProviderMode: e.sessions.provider,
		}
		if sp.name == "embed" && e.sessions.embedOnCPU {
			st.ProviderMode = "cpu"
		}
		subs, err := sp.sess.EPGraphAssignmentInfo()
		if err != nil {
			st.Error = err.Error()
			out[sp.name] = st
			continue
		}
		byEP := make(map[string]*m4EPProviderStats)
		order := make([]string, 0)
		for _, sg := range subs {
			ps, ok := byEP[sg.EPName]
			if !ok {
				ps = &m4EPProviderStats{EPName: sg.EPName, OpCounts: make(map[string]int)}
				byEP[sg.EPName] = ps
				order = append(order, sg.EPName)
			}
			ps.SubgraphCount++
			for _, n := range sg.Nodes {
				ps.NodeCount++
				op := n.OperatorType
				if op == "" {
					op = n.Domain + ":" + n.Name
				}
				ps.OpCounts[op]++
			}
			st.TotalNodes += len(sg.Nodes)
		}
		sort.Strings(order)
		for _, ep := range order {
			st.Providers = append(st.Providers, *byEP[ep])
		}
		out[sp.name] = st
	}
	return out
}

func m4ParseProfileFile(path string) (m4SessionProfile, error) {
	var p m4SessionProfile
	info, err := os.Stat(path)
	if err != nil {
		return p, err
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		return p, err
	}
	var events []m4ProfileEvent
	if err := json.Unmarshal(raw, &events); err != nil {
		return p, fmt.Errorf("parse %s: %w", path, err)
	}
	p.Files = append(p.Files, filepath.Base(path))
	p.SizeBytes += info.Size()
	p.EventCount += len(events)
	p.ProviderNodeCounts = make(map[string]int)
	p.ProviderNodeDurUS = make(map[string]float64)
	p.OpCounts = make(map[string]int)
	p.OpDurUS = make(map[string]float64)
	strArg := func(args map[string]json.RawMessage, key string) string {
		raw, ok := args[key]
		if !ok {
			return ""
		}
		var s string
		if err := json.Unmarshal(raw, &s); err != nil {
			return ""
		}
		return s
	}
	for _, ev := range events {
		if ev.Cat != "Node" && ev.Args["op_name"] == nil {
			continue
		}
		op := strArg(ev.Args, "op_name")
		if op == "" {
			op = ev.Name
		}
		prov := strArg(ev.Args, "provider")
		if prov == "" {
			prov = "unknown"
		}
		if ev.Dur < 0 {
			ev.Dur = 0
		}
		p.NodeEventCount++
		p.NodeDurationUS += ev.Dur
		p.ProviderNodeCounts[prov]++
		p.ProviderNodeDurUS[prov] += ev.Dur
		p.OpCounts[op]++
		p.OpDurUS[op] += ev.Dur
	}
	ops := make([]m4TopOp, 0, len(p.OpCounts))
	for op, cnt := range p.OpCounts {
		ops = append(ops, m4TopOp{Op: op, Count: cnt, DurUS: p.OpDurUS[op]})
	}
	sort.Slice(ops, func(i, j int) bool {
		if ops[i].DurUS != ops[j].DurUS {
			return ops[i].DurUS > ops[j].DurUS
		}
		if ops[i].Count != ops[j].Count {
			return ops[i].Count > ops[j].Count
		}
		return ops[i].Op < ops[j].Op
	})
	if len(ops) > 12 {
		ops = ops[:12]
	}
	p.TopOpsByDuration = ops
	return p, nil
}

func m4RunProfileSection(e *Engine, caseID string, chat string, img image.Image, profileDir string, maxNew int) *m4ProfilingResult {
	res := &m4ProfilingResult{
		Case:          caseID,
		ProfileDir:    profileDir,
		Sessions:      make(map[string]m4SessionProfile),
		EPSessionInfo: m4CollectEPStats(e),
	}
	if profileDir == "" {
		res.ProfileDir = ""
		return res
	}
	if err := os.MkdirAll(profileDir, 0o755); err != nil {
		res.Sessions["error"] = m4SessionProfile{Error: err.Error()}
		return res
	}
	// Remove stale profile files for this prefix so the summary only reflects
	// this run (prefix is unique per invocation/output directory).
	prefix := filepath.Join(profileDir, "bench")
	if matches, _ := filepath.Glob(prefix + "*.json"); len(matches) > 0 {
		for _, m := range matches {
			_ = os.Remove(m)
		}
	}
	e.profilePrefix = prefix
	start := time.Now()
	gen, err := e.Generate(context.Background(), img, Request{
		Prompt: chat, MaxNewTokens: maxNew, StopTokenIDs: []int{0},
	})
	res.ProfileRunMS = m3Ms(time.Since(start))
	e.profilePrefix = ""
	if err != nil {
		res.Sessions["error"] = m4SessionProfile{Error: err.Error()}
		return res
	}
	res.PromptTokens = gen.Usage.PromptTokens
	res.ImageTokens = gen.Usage.ImageTokens
	res.Generated = len(gen.TokenIDs)
	for _, name := range []string{"vision", "embed", "decoder"} {
		sp := m4SessionProfile{
			Prefix:             prefix + "_" + name,
			ProviderNodeCounts: map[string]int{},
			ProviderNodeDurUS:  map[string]float64{},
			OpCounts:           map[string]int{},
			OpDurUS:            map[string]float64{},
		}
		matches, globErr := filepath.Glob(prefix + "_" + name + "*.json")
		if globErr != nil {
			sp.Error = globErr.Error()
		} else if len(matches) == 0 {
			sp.Error = "no profile file written"
		} else {
			sort.Strings(matches)
			var firstErr error
			for _, m := range matches {
				sub, err := m4ParseProfileFile(m)
				if err != nil {
					if firstErr == nil {
						firstErr = err
					}
					continue
				}
				sp.Files = append(sp.Files, sub.Files...)
				sp.SizeBytes += sub.SizeBytes
				sp.EventCount += sub.EventCount
				sp.NodeEventCount += sub.NodeEventCount
				sp.NodeDurationUS += sub.NodeDurationUS
				for k, v := range sub.ProviderNodeCounts {
					sp.ProviderNodeCounts[k] += v
				}
				for k, v := range sub.ProviderNodeDurUS {
					sp.ProviderNodeDurUS[k] += v
				}
				for k, v := range sub.OpCounts {
					sp.OpCounts[k] += v
				}
				for k, v := range sub.OpDurUS {
					sp.OpDurUS[k] += v
				}
				for _, top := range sub.TopOpsByDuration {
					_ = top
				}
			}
			if firstErr != nil {
				sp.Error = firstErr.Error()
			}
			// Recompute aggregated top ops from merged maps.
			ops := make([]m4TopOp, 0, len(sp.OpCounts))
			for op, cnt := range sp.OpCounts {
				ops = append(ops, m4TopOp{Op: op, Count: cnt, DurUS: sp.OpDurUS[op]})
			}
			sort.Slice(ops, func(i, j int) bool {
				if ops[i].DurUS != ops[j].DurUS {
					return ops[i].DurUS > ops[j].DurUS
				}
				if ops[i].Count != ops[j].Count {
					return ops[i].Count > ops[j].Count
				}
				return ops[i].Op < ops[j].Op
			})
			if len(ops) > 12 {
				ops = ops[:12]
			}
			sp.TopOpsByDuration = ops
		}
		res.Sessions[name] = sp
	}
	return res
}

// --- M4 benchmark: 12 GB image-resolution envelope ---

type m4LimitCase struct {
	Width            int     `json:"width"`
	Height           int     `json:"height"`
	RequestedPixels  int     `json:"requested_pixels"`
	PromptTokens     int     `json:"prompt_tokens"`
	ImageTokens      int     `json:"image_tokens"`
	PrefillMS        float64 `json:"prefill_ms"`
	DecodeMS         float64 `json:"decode_ms"`
	StartGPUUsedMiB  int64   `json:"start_gpu_used_mib"`
	PeakGPUUsedMiB   int64   `json:"peak_gpu_used_mib"`
	PeakWorkingSetMB float64 `json:"peak_working_set_mb"`
	PeakPrivateMB    float64 `json:"peak_private_mb"`
	Error            string  `json:"error,omitempty"`
}

type m4LimitsResult struct {
	ModelMaxPixels int           `json:"model_max_pixels"`
	Cases          []m4LimitCase `json:"cases"`
}

func m4SyntheticImage(w, h int) image.Image {
	img := image.NewRGBA(image.Rect(0, 0, w, h))
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			r := uint8((x * 255) / w)
			g := uint8((y * 255) / h)
			b := uint8(((x + y) * 255) / (w + h))
			img.SetRGBA(x, y, color.RGBA{R: r, G: g, B: b, A: 255})
		}
	}
	return img
}

func m4RunLimitsSection(e *Engine, t testing.TB, cfg Config) (*m4LimitsResult, *Engine) {
	res := &m4LimitsResult{ModelMaxPixels: e.manifest.Raw.Params.MaxPixels}
	prompt := "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>Locate all the instances that match the following description: all objects.<|im_end|>\n<|im_start|>assistant\n"
	sizes := [][2]int{
		{384, 384},
		{768, 768},
		{1024, 1024},
		{1088, 1088},
		{1152, 1152},
		{1216, 1216},
		{1280, 1280},
		{1440, 1440}, // 2,073,600 = model max_pixels cap
		{1920, 1080}, // 2,073,600 = model max_pixels cap
		{2048, 1536}, // above cap: processor downsizes
		{3840, 2160}, // above cap: processor downsizes
	}
	fresh := os.Getenv("RAVEN_VLM_BENCH_LIMITS_FRESH") != "0"
	for i, sz := range sizes {
		if i > 0 && fresh {
			swapStart := time.Now()
			if e != nil {
				if err := e.Destroy(); err != nil {
					t.Errorf("destroy limits engine before %dx%d: %v", sz[0], sz[1], err)
				}
				e = nil
			}
			loadCfg := cfg
			loadCfg.SkipFileHashVerify = true
			ne, phase, err := m3LoadInstrumented(loadCfg)
			if err != nil {
				res.Cases = append(res.Cases, m4LimitCase{
					Width: sz[0], Height: sz[1], RequestedPixels: sz[0] * sz[1],
					Error: fmt.Sprintf("reload engine: %v", err),
				})
				continue
			}
			e = ne
			t.Logf("limits fresh engine for %dx%d reload=%.1fms sessions=%.1fms",
				sz[0], sz[1], m3Ms(time.Since(swapStart)), phase.SessionMS)
		}
		c := m4LimitCase{Width: sz[0], Height: sz[1], RequestedPixels: sz[0] * sz[1]}
		img := m4SyntheticImage(sz[0], sz[1])
		c.StartGPUUsedMiB = m3GPUUsedMiB()
		gpuMon := m3StartGPUMonitor()
		gpuMon.reset()
		pmMon := m3StartProcMonitor()
		ctx, cancel := context.WithTimeout(context.Background(), 3*time.Minute)
		out, err := e.Generate(ctx, img, Request{Prompt: prompt, MaxNewTokens: 2, StopTokenIDs: []int{0}})
		cancel()
		peakWS, peakPriv, _ := pmMon.stopAndRead()
		c.PeakWorkingSetMB = float64(peakWS) / (1024 * 1024)
		c.PeakPrivateMB = float64(peakPriv) / (1024 * 1024)
		c.PeakGPUUsedMiB = gpuMon.peakMiB()
		gpuMon.stop()
		if err != nil {
			c.Error = err.Error()
		} else {
			c.PromptTokens = out.Usage.PromptTokens
			c.ImageTokens = out.Usage.ImageTokens
			c.PrefillMS = m3Ms(out.Usage.PrefillDuration)
			c.DecodeMS = m3Ms(out.Usage.DecodeDuration)
		}
		res.Cases = append(res.Cases, c)
	}
	return res, e
}

var _ = strings.TrimSpace
