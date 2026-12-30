package vlm

import (
	"context"
	"image"
	"image/draw"
	"os"
	"reflect"
	"strconv"
	"strings"
	"testing"
	"time"
)

// TestRealModelChunkedPrefillParityAndLongContext verifies the chunked-prefill
// runtime path against the historical single-shot path and exercises real
// 6144/8192-token prefill+decode on the CUDA FP16 artifact.
//
// It is gated behind RAVEN_VLM_LONG_CONTEXT=1 because it is a long-running
// memory/latency acceptance test, in addition to the usual model/DLL env vars.
func TestRealModelChunkedPrefillParityAndLongContext(t *testing.T) {
	if os.Getenv("RAVEN_VLM_LONG_CONTEXT") != "1" {
		t.Skip("RAVEN_VLM_LONG_CONTEXT not set")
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
	if v := os.Getenv("RAVEN_VLM_VARIANT"); v != "" {
		cfg.Variant = v
	} else {
		cfg.Variant = "fp16"
	}
	if os.Getenv("RAVEN_VLM_SKIP_HASH") == "1" {
		cfg.SkipFileHashVerify = true
	}
	if os.Getenv("RAVEN_VLM_ALLOW_UNVERIFIED") == "1" {
		cfg.AllowUnverified = true
	}
	chunk := DefaultPrefillChunkTokens
	if raw := strings.TrimSpace(os.Getenv("RAVEN_VLM_PREFILL_CHUNK")); raw != "" {
		n, err := strconv.Atoi(raw)
		if err != nil || n <= 0 {
			t.Fatalf("invalid RAVEN_VLM_PREFILL_CHUNK=%q", raw)
		}
		chunk = n
	}

	e, err := New(cfg)
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	defer func() { _ = e.Destroy() }()
	t.Logf("engine provider=%s variant=%s strict_ep=%v chunk=%d", e.ExecutionInfo().Provider, e.ExecutionInfo().Variant, e.ExecutionInfo().StrictEP, chunk)
	if !e.ExecutionInfo().StrictEP {
		t.Fatalf("strict EP not active: %+v", e.ExecutionInfo())
	}
	if e.ExecutionInfo().Provider != "cuda" {
		t.Fatalf("long-context test requires CUDA provider, got %q", e.ExecutionInfo().Provider)
	}

	run := func(imgLabel string, img image.Image, prompt string, chunkTokens int) *GenerationResult {
		e.cfg.PrefillChunkTokens = chunkTokens
		ctx, cancel := context.WithTimeout(context.Background(), 10*time.Minute)
		defer cancel()
		res, genErr := e.Generate(ctx, img, Request{
			Prompt: prompt, MaxNewTokens: 2, StopTokenIDs: []int{0},
		})
		if genErr != nil {
			t.Fatalf("%s chunk=%d Generate: %v", imgLabel, chunkTokens, genErr)
		}
		if res.FinishReason == FinishCancelled {
			t.Fatalf("%s chunk=%d unexpectedly cancelled", imgLabel, chunkTokens)
		}
		return res
	}

	// 1. Text-only parity: historical single-shot prefill vs chunked prefill.
	const textTarget = 2500
	textPrompt, err := m3BuildPromptForTokens(e.tok, textTarget)
	if err != nil {
		t.Fatalf("build %d-token prompt: %v", textTarget, err)
	}
	full := run("text_single", nil, textPrompt, textTarget+1)
	chunked := run("text_chunked", nil, textPrompt, 1024)
	if full.Usage.PromptTokens != textTarget || chunked.Usage.PromptTokens != textTarget {
		t.Fatalf("text prompt tokens full=%d chunked=%d want %d", full.Usage.PromptTokens, chunked.Usage.PromptTokens, textTarget)
	}
	if full.Usage.PrefillChunks != 1 {
		t.Fatalf("single-shot prefill chunks=%d want 1", full.Usage.PrefillChunks)
	}
	wantChunks := (textTarget + 1023) / 1024
	if chunked.Usage.PrefillChunks != wantChunks {
		t.Fatalf("chunked prefill chunks=%d want %d", chunked.Usage.PrefillChunks, wantChunks)
	}
	if !reflect.DeepEqual(full.TokenIDs, chunked.TokenIDs) {
		t.Fatalf("text parity token mismatch: single=%v chunked=%v", full.TokenIDs, chunked.TokenIDs)
	}
	if full.FinishReason != chunked.FinishReason {
		t.Fatalf("text parity finish mismatch: single=%q chunked=%q", full.FinishReason, chunked.FinishReason)
	}
	t.Logf("text parity ok tokens=%v prompt=%d chunks=%d/%d", chunked.TokenIDs, textTarget, full.Usage.PrefillChunks, chunked.Usage.PrefillChunks)

	// 2. Image+text parity with a chunk boundary forced to split the image span
	// so deepstack rows and image feature rows are sliced across chunks.
	root := m3RepoRoot(t)
	golden := m3ReadGolden(t)
	gc, ok := golden["blank_empty_320x192"]
	if !ok {
		t.Fatalf("golden case blank_empty_320x192 not found")
	}
	img := m3LoadImage(t, root, gc.Image.File)
	longChat := strings.Replace(gc.Chat, "<|image_pad|>", strings.Repeat(" the", 200)+"<|image_pad|>", 1)
	if longChat == gc.Chat {
		t.Fatalf("golden chat has no <|image_pad|> placeholder to expand")
	}
	fullImg := run("image_single", img, longChat, 4096)
	chunkedImg := run("image_chunked", img, longChat, 32)
	if fullImg.Usage.ImageTokens == 0 || chunkedImg.Usage.ImageTokens != fullImg.Usage.ImageTokens {
		t.Fatalf("image tokens full=%d chunked=%d", fullImg.Usage.ImageTokens, chunkedImg.Usage.ImageTokens)
	}
	if fullImg.Usage.PromptTokens != chunkedImg.Usage.PromptTokens || fullImg.Usage.PromptTokens <= 32 {
		t.Fatalf("image prompt tokens full=%d chunked=%d", fullImg.Usage.PromptTokens, chunkedImg.Usage.PromptTokens)
	}
	if !reflect.DeepEqual(fullImg.TokenIDs, chunkedImg.TokenIDs) {
		t.Fatalf("image parity token mismatch: single=%v chunked=%v", fullImg.TokenIDs, chunkedImg.TokenIDs)
	}
	if fullImg.FinishReason != chunkedImg.FinishReason {
		t.Fatalf("image parity finish mismatch: single=%q chunked=%q", fullImg.FinishReason, chunkedImg.FinishReason)
	}
	t.Logf("image parity ok tokens=%v prompt=%d image=%d chunks=%d/%d", chunkedImg.TokenIDs, chunkedImg.Usage.PromptTokens, chunkedImg.Usage.ImageTokens, fullImg.Usage.PrefillChunks, chunkedImg.Usage.PrefillChunks)

	// 3. Real long-context prefill+decode at 6144 and 8190 prompt tokens
	// (8190 + 2 requested new tokens = manifest max_text_len 8192).
	for _, target := range []int{6144, 8190} {
		e.cfg.PrefillChunkTokens = chunk
		prompt, err := m3BuildPromptForTokens(e.tok, target)
		if err != nil {
			t.Fatalf("build %d-token prompt: %v", target, err)
		}
		baseGPU := m3GPUUsedMiB()
		gpuMon := m3StartGPUMonitor()
		procMon := m3StartProcMonitor()
		ctx, cancel := context.WithTimeout(context.Background(), 15*time.Minute)
		start := time.Now()
		res, genErr := e.Generate(ctx, nil, Request{Prompt: prompt, MaxNewTokens: 2, StopTokenIDs: []int{0}})
		cancel()
		wall := time.Since(start)
		peakWS, peakPriv, peakHandles := procMon.stopAndRead()
		peakGPU := gpuMon.peakMiB()
		gpuMon.stop()
		if genErr != nil {
			t.Fatalf("long-context %d Generate: %v (peak_gpu=%dMiB)", target, genErr, peakGPU)
		}
		if res.Usage.PromptTokens != target {
			t.Fatalf("long-context %d prompt tokens=%d", target, res.Usage.PromptTokens)
		}
		wantChunks := (target + chunk - 1) / chunk
		if res.Usage.PrefillChunks != wantChunks {
			t.Fatalf("long-context %d chunks=%d want %d", target, res.Usage.PrefillChunks, wantChunks)
		}
		if len(res.TokenIDs) < 1 || res.Usage.GeneratedTokens != len(res.TokenIDs) || res.FinishReason == FinishCancelled {
			t.Fatalf("long-context %d invalid result: finish=%q tokens=%d generated=%d", target, res.FinishReason, len(res.TokenIDs), res.Usage.GeneratedTokens)
		}
		t.Logf("long-context ok target=%d prompt=%d chunks=%d prefill=%.1fms decode=%.1fms wall=%.1fms tokens=%v finish=%s peak_gpu=%dMiB(base=%d) peak_ws=%.0fMB peak_private=%.0fMB peak_handles=%d",
			target, res.Usage.PromptTokens, res.Usage.PrefillChunks, m3Ms(res.Usage.PrefillDuration), m3Ms(res.Usage.DecodeDuration), m3Ms(wall),
			res.TokenIDs, res.FinishReason, peakGPU, baseGPU, float64(peakWS)/(1024*1024), float64(peakPriv)/(1024*1024), peakHandles)
	}

	// 4. Real long-context prefill+decode with an image present at the same
	// 8190-token safety boundary (60 image tokens for the 320x192 fixture).
	const imageLongTarget = 8190
	imageLongChat := ""
	{
		lo, hi := 0, 12000
		for lo < hi {
			mid := (lo + hi) / 2
			cand := strings.Replace(gc.Chat, "<|image_pad|>", strings.Repeat(" the", mid)+"<|image_pad|>", 1)
			ids, encErr := e.tok.Encode(cand)
			if encErr != nil {
				t.Fatalf("tokenize long image chat: %v", encErr)
			}
			total := len(ids) - 1 + fullImg.Usage.ImageTokens
			if total < imageLongTarget {
				lo = mid + 1
			} else {
				hi = mid
			}
		}
		imageLongChat = strings.Replace(gc.Chat, "<|image_pad|>", strings.Repeat(" the", lo)+"<|image_pad|>", 1)
	}
	{
		e.cfg.PrefillChunkTokens = chunk
		baseGPU := m3GPUUsedMiB()
		gpuMon := m3StartGPUMonitor()
		procMon := m3StartProcMonitor()
		ctx, cancel := context.WithTimeout(context.Background(), 15*time.Minute)
		start := time.Now()
		res, genErr := e.Generate(ctx, img, Request{Prompt: imageLongChat, MaxNewTokens: 2, StopTokenIDs: []int{0}})
		cancel()
		wall := time.Since(start)
		peakWS, peakPriv, peakHandles := procMon.stopAndRead()
		peakGPU := gpuMon.peakMiB()
		gpuMon.stop()
		if genErr != nil {
			t.Fatalf("long-context image %d Generate: %v (peak_gpu=%dMiB)", imageLongTarget, genErr, peakGPU)
		}
		if res.Usage.PromptTokens != imageLongTarget {
			t.Fatalf("long-context image prompt tokens=%d want %d", res.Usage.PromptTokens, imageLongTarget)
		}
		if res.Usage.ImageTokens != fullImg.Usage.ImageTokens {
			t.Fatalf("long-context image tokens=%d want %d", res.Usage.ImageTokens, fullImg.Usage.ImageTokens)
		}
		wantChunks := (imageLongTarget + chunk - 1) / chunk
		if res.Usage.PrefillChunks != wantChunks {
			t.Fatalf("long-context image chunks=%d want %d", res.Usage.PrefillChunks, wantChunks)
		}
		if len(res.TokenIDs) < 1 || res.FinishReason == FinishCancelled {
			t.Fatalf("long-context image invalid result: finish=%q tokens=%d", res.FinishReason, len(res.TokenIDs))
		}
		t.Logf("long-context image ok target=%d prompt=%d image=%d chunks=%d prefill=%.1fms decode=%.1fms wall=%.1fms tokens=%v finish=%s peak_gpu=%dMiB(base=%d) peak_ws=%.0fMB peak_private=%.0fMB peak_handles=%d",
			imageLongTarget, res.Usage.PromptTokens, res.Usage.ImageTokens, res.Usage.PrefillChunks, m3Ms(res.Usage.PrefillDuration), m3Ms(res.Usage.DecodeDuration), m3Ms(wall),
			res.TokenIDs, res.FinishReason, peakGPU, baseGPU, float64(peakWS)/(1024*1024), float64(peakPriv)/(1024*1024), peakHandles)
	}

	// 5. Boundary image resolution 1216x1216 (1444 image tokens > 1024 chunk)
	// with chunked prefill: verifies the default 1216 image envelope remains
	// safe on 12 GiB now that decoder prefill is chunked.
	{
		big := image.NewRGBA(image.Rect(0, 0, 1216, 1216))
		draw.Draw(big, big.Bounds(), image.White, image.Point{}, draw.Src)
		e.cfg.PrefillChunkTokens = chunk
		baseGPU := m3GPUUsedMiB()
		gpuMon := m3StartGPUMonitor()
		procMon := m3StartProcMonitor()
		ctx, cancel := context.WithTimeout(context.Background(), 15*time.Minute)
		start := time.Now()
		res, genErr := e.Generate(ctx, big, Request{Prompt: gc.Chat, MaxNewTokens: 2, StopTokenIDs: []int{0}})
		cancel()
		wall := time.Since(start)
		peakWS, peakPriv, peakHandles := procMon.stopAndRead()
		peakGPU := gpuMon.peakMiB()
		gpuMon.stop()
		if genErr != nil {
			t.Fatalf("1216x1216 Generate: %v (peak_gpu=%dMiB)", genErr, peakGPU)
		}
		if res.Usage.ImageTokens != 1444 {
			t.Fatalf("1216x1216 image tokens=%d want 1444", res.Usage.ImageTokens)
		}
		wantChunks := (res.Usage.PromptTokens + chunk - 1) / chunk
		if res.Usage.PrefillChunks != wantChunks {
			t.Fatalf("1216x1216 chunks=%d want %d", res.Usage.PrefillChunks, wantChunks)
		}
		t.Logf("1216x1216 image ok prompt=%d image=%d chunks=%d prefill=%.1fms decode=%.1fms wall=%.1fms tokens=%v finish=%s peak_gpu=%dMiB(base=%d) peak_ws=%.0fMB peak_private=%.0fMB peak_handles=%d",
			res.Usage.PromptTokens, res.Usage.ImageTokens, res.Usage.PrefillChunks, m3Ms(res.Usage.PrefillDuration), m3Ms(res.Usage.DecodeDuration), m3Ms(wall),
			res.TokenIDs, res.FinishReason, peakGPU, baseGPU, float64(peakWS)/(1024*1024), float64(peakPriv)/(1024*1024), peakHandles)
	}

}
