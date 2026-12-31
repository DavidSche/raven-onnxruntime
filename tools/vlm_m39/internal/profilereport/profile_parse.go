package profilereport

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"sort"
	"strconv"
	"strings"
)

// ProfileRunSpec describes the exact decoder run a profile file belongs to.
type ProfileRunSpec struct {
	Index       int
	Kind        string // "prefill_chunk" or "decode_step"
	ChunkStart  int
	ChunkEnd    int
	ChunkTokens int
	ObserverMS  float64
	Capacity    int
}

type rawProfileEvent struct {
	Cat  string                     `json:"cat"`
	Name string                     `json:"name"`
	Dur  float64                    `json:"dur"`
	Args map[string]json.RawMessage `json:"args"`
}

type rawTypeShape []map[string][]json.Number

func argString(args map[string]json.RawMessage, key string) (string, bool, error) {
	raw, ok := args[key]
	if !ok {
		return "", false, nil
	}
	var s string
	if err := json.Unmarshal(raw, &s); err == nil {
		return s, true, nil
	}
	var n json.Number
	dec := json.NewDecoder(strings.NewReader(string(raw)))
	dec.UseNumber()
	if err := dec.Decode(&n); err == nil {
		return n.String(), true, nil
	}
	return "", true, fmt.Errorf("arg %s is neither string nor number: %s", key, strings.TrimSpace(string(raw)))
}

func argInt64(args map[string]json.RawMessage, key string) (int64, bool, error) {
	s, ok, err := argString(args, key)
	if err != nil || !ok {
		return 0, ok, err
	}
	s = strings.TrimSpace(s)
	if s == "" {
		return 0, true, nil
	}
	v, err := strconv.ParseInt(s, 10, 64)
	if err != nil {
		f, ferr := strconv.ParseFloat(s, 64)
		if ferr != nil {
			return 0, true, fmt.Errorf("arg %s=%q not integer: %w", key, s, err)
		}
		return int64(math.Round(f)), true, nil
	}
	return v, true, nil
}

func parseRawTypeShapes(raw json.RawMessage) ([][]int, error) {
	if len(raw) == 0 || string(raw) == "null" {
		return nil, nil
	}
	var entries rawTypeShape
	if err := json.Unmarshal(raw, &entries); err != nil {
		return nil, err
	}
	out := make([][]int, 0, len(entries))
	for _, entry := range entries {
		names := make([]string, 0, len(entry))
		for k := range entry {
			names = append(names, k)
		}
		sort.Strings(names)
		for _, name := range names {
			nums := entry[name]
			dims := make([]int, 0, len(nums))
			ok := true
			for _, n := range nums {
				v, err := strconv.Atoi(n.String())
				if err != nil {
					ok = false
					break
				}
				dims = append(dims, v)
			}
			if ok && len(dims) > 0 {
				out = append(out, dims)
			}
		}
	}
	return out, nil
}

func attentionShapeFor(shapes [][]int, capacity, chunk int) ([]int, int) {
	for _, dims := range shapes {
		if len(dims) >= 4 && dims[len(dims)-1] == capacity && dims[len(dims)-2] == chunk {
			return dims, capacity
		}
	}
	return nil, 0
}

func SummarizeDecoderProfile(path string, spec ProfileRunSpec) (ProfileRunSummary, error) {
	var out ProfileRunSummary
	raw, err := os.ReadFile(path)
	if err != nil {
		return out, fmt.Errorf("read decoder profile %s: %w", path, err)
	}
	var events []rawProfileEvent
	if err := json.Unmarshal(raw, &events); err != nil {
		return out, fmt.Errorf("parse decoder profile %s: %w", path, err)
	}
	if len(events) == 0 {
		return out, fmt.Errorf("decoder profile %s has zero events", path)
	}
	out.Index = spec.Index
	out.Kind = spec.Kind
	if spec.Kind == "prefill_chunk" {
		out.ChunkStart = spec.ChunkStart
		out.ChunkEnd = spec.ChunkEnd
		out.ChunkTokens = spec.ChunkTokens
		out.ChunkObserverMS = round6(spec.ObserverMS)
	} else {
		out.ChunkStart = -1
		out.ChunkEnd = -1
		out.ChunkTokens = 1
		out.ChunkObserverMS = 0
	}
	out.ExpectedAttentionScoreFP32Bytes = ExpectedAttentionScoreFP32Bytes(spec.ChunkTokens, spec.Capacity)

	opCounts := map[string]int{}
	opDur := map[string]int64{}
	attnOpCounts := map[string]int{}
	attnOpDur := map[string]int64{}
	var sessionModelRun, sessionMax int64
	hasModelRun := false
	maxAttnNodeIndex := math.MaxInt
	for i := range events {
		ev := &events[i]
		if ev.Cat == "Session" || strings.Contains(ev.Name, "model_run") {
			d := int64(math.Round(ev.Dur))
			if d > sessionMax {
				sessionMax = d
			}
			if strings.Contains(ev.Name, "model_run") && d > sessionModelRun {
				sessionModelRun = d
				hasModelRun = true
			}
			continue
		}
		if ev.Cat != "Node" {
			continue
		}
		op, ok, err := argString(ev.Args, "op_name")
		if err != nil {
			return out, fmt.Errorf("%s event %s: %w", path, ev.Name, err)
		}
		if !ok || op == "" {
			op = ev.Name
			if idx := strings.Index(op, "_"); idx > 0 {
				op = op[:idx]
			}
		}
		prov, _, err := argString(ev.Args, "provider")
		if err != nil {
			return out, fmt.Errorf("%s event %s: %w", path, ev.Name, err)
		}
		if prov == "" {
			prov = "unknown"
		}
		nodeIdx, _, err := argInt64(ev.Args, "node_index")
		if err != nil {
			return out, fmt.Errorf("%s event %s: %w", path, ev.Name, err)
		}
		outputSize, _, err := argInt64(ev.Args, "output_size")
		if err != nil {
			return out, fmt.Errorf("%s event %s: %w", path, ev.Name, err)
		}
		activationSize, _, err := argInt64(ev.Args, "activation_size")
		if err != nil {
			return out, fmt.Errorf("%s event %s: %w", path, ev.Name, err)
		}
		memInUse, _, err := argInt64(ev.Args, "mem_bytes_in_use")
		if err != nil {
			return out, fmt.Errorf("%s event %s: %w", path, ev.Name, err)
		}
		memPeak, _, err := argInt64(ev.Args, "mem_in_use_peak")
		if err != nil {
			return out, fmt.Errorf("%s event %s: %w", path, ev.Name, err)
		}
		memArena, _, err := argInt64(ev.Args, "mem_arena_held")
		if err != nil {
			return out, fmt.Errorf("%s event %s: %w", path, ev.Name, err)
		}
		memReq, _, err := argInt64(ev.Args, "mem_bytes_requested_in_use")
		if err != nil {
			return out, fmt.Errorf("%s event %s: %w", path, ev.Name, err)
		}
		outShapes, err := parseRawTypeShapes(ev.Args["output_type_shape"])
		if err != nil {
			return out, fmt.Errorf("%s event %s output_type_shape: %w", path, ev.Name, err)
		}
		inShapes, err := parseRawTypeShapes(ev.Args["input_type_shape"])
		if err != nil {
			return out, fmt.Errorf("%s event %s input_type_shape: %w", path, ev.Name, err)
		}
		for _, dims := range inShapes {
			for _, d := range dims {
				if d <= 0 {
					return out, fmt.Errorf("%s event %s non-positive input dim in %v", path, ev.Name, dims)
				}
			}
		}
		dur := int64(math.Round(ev.Dur))
		if dur < 0 {
			dur = 0
		}
		out.NodeCount++
		out.NodeDurationUS += dur
		switch prov {
		case "CUDAExecutionProvider":
			out.CUDAProviderNodeCount++
			out.CUDAProviderDurationUS += dur
		case "CPUExecutionProvider":
			out.CPUProviderNodeCount++
			out.CPUProviderDurationUS += dur
		default:
			return out, fmt.Errorf("%s event %s unexpected provider %q", path, ev.Name, prov)
		}
		out.TotalOutputBytesSum += outputSize
		opCounts[op]++
		opDur[op] += dur
		if memInUse > out.MaxMemBytesInUse {
			out.MaxMemBytesInUse = memInUse
		}
		if memPeak > out.MaxMemInUsePeakBytes {
			out.MaxMemInUsePeakBytes = memPeak
		}
		if memArena > out.MaxArenaHeldBytes {
			out.MaxArenaHeldBytes = memArena
		}
		if memReq > out.MaxMemBytesRequestedInUse {
			out.MaxMemBytesRequestedInUse = memReq
		}
		if activationSize > out.MaxActivationSizeBytes {
			out.MaxActivationSizeBytes = activationSize
		}
		if op == "ScatterND" {
			out.ScatterNDNodeCount++
			out.ScatterNDDurationUS += dur
			out.ScatterNDOutputBytesSum += outputSize
		}
		if dims, last := attentionShapeFor(outShapes, spec.Capacity, spec.ChunkTokens); dims != nil {
			out.AttentionShapeNodeCount++
			out.AttentionShapeDurationUS += dur
			if last > out.AttentionShapeMaxLastDim {
				out.AttentionShapeMaxLastDim = last
			}
			attnOpCounts[op]++
			attnOpDur[op] += dur
			if outputSize > out.AttentionMaxOutputBytes ||
				(outputSize == out.AttentionMaxOutputBytes &&
					(out.AttentionMaxOutputOp == "" || int(nodeIdx) < maxAttnNodeIndex || (int(nodeIdx) == maxAttnNodeIndex && op < out.AttentionMaxOutputOp))) {
				out.AttentionMaxOutputBytes = outputSize
				out.AttentionMaxOutputOp = op
				maxAttnNodeIndex = int(nodeIdx)
				out.AttentionMaxOutputShape = append([]int(nil), dims...)
			}
		}
	}
	if hasModelRun {
		out.SessionDurationUS = sessionModelRun
	} else {
		out.SessionDurationUS = sessionMax
	}
	out.Ops = buildOpList(opCounts, opDur, MaxRecordedTopOps)
	out.AttentionShapeOps = buildOpList(attnOpCounts, attnOpDur, 8)
	if out.NodeCount == 0 || out.SessionDurationUS <= 0 {
		return out, fmt.Errorf("decoder profile %s missing node/session events (nodes=%d session_us=%d)", path, out.NodeCount, out.SessionDurationUS)
	}
	return out, nil
}

func buildOpList(counts map[string]int, dur map[string]int64, limit int) []ProfileOpSummary {
	out := make([]ProfileOpSummary, 0, len(counts))
	for op, cnt := range counts {
		out = append(out, ProfileOpSummary{OpName: op, Count: cnt, DurationUS: dur[op]})
	}
	sort.Slice(out, func(i, j int) bool {
		if out[i].DurationUS != out[j].DurationUS {
			return out[i].DurationUS > out[j].DurationUS
		}
		if out[i].OpName != out[j].OpName {
			return out[i].OpName < out[j].OpName
		}
		return out[i].Count > out[j].Count
	})
	if limit > 0 && len(out) > limit {
		out = out[:limit]
	}
	return out
}
