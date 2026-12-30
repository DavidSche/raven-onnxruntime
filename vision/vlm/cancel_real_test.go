package vlm

import (
	"context"
	"image"
	"image/draw"
	"os"
	"strings"
	"testing"
	"time"
)

func cancelRealConfig(t *testing.T) Config {
	t.Helper()
	cfg := DefaultConfig()
	cfg.ModelDir = m3EnvOrSkip(t, "RAVEN_VLM_MODEL_DIR")
	cfg.OnnxRuntimeLibPath = m3EnvOrSkip(t, "RAVEN_ORT_LIB_PATH")
	cfg.Policy = ExecutionRequireGPU
	if p := os.Getenv("RAVEN_VLM_POLICY"); p != "" {
		cfg.Policy = ExecutionPolicy(p)
	}
	if v := os.Getenv("RAVEN_VLM_VARIANT"); v != "" {
		cfg.Variant = v
	}
	if os.Getenv("RAVEN_VLM_SKIP_HASH") == "1" {
		cfg.SkipFileHashVerify = true
	}
	if os.Getenv("RAVEN_VLM_ALLOW_UNVERIFIED") == "1" {
		cfg.AllowUnverified = true
	}
	return cfg
}

// TestRealModelInFlightCancellation verifies that a cancelled context
// terminates an already-running ORT run via RunOptions terminate instead of
// waiting for the current prefill chunk or vision-encoder run to finish, and
// that the same engine remains usable for a subsequent request.
//
// Gated behind RAVEN_VLM_CANCEL_TEST=1 because it allocates the 1216x1216
// vision geometry and takes several seconds on the CUDA GPU.
func TestRealModelInFlightCancellation(t *testing.T) {
	if os.Getenv("RAVEN_VLM_CANCEL_TEST") != "1" {
		t.Skip("RAVEN_VLM_CANCEL_TEST not set")
	}
	cfg := cancelRealConfig(t)
	cfg.PrefillChunkTokens = DefaultPrefillChunkTokens
	e, err := New(cfg)
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	defer func() { _ = e.Destroy() }()
	info := e.ExecutionInfo()
	if info.Provider != "cuda" || !info.StrictEP {
		t.Fatalf("in-flight cancellation test requires CUDA strict EP, info=%+v", info)
	}
	t.Logf("engine provider=%s variant=%s chunk=%d", info.Provider, info.Variant, cfg.PrefillChunkTokens)

	// Warm up lazy ORT/CUDA initialization and establish the full-prefill
	// baseline for the same 6144-token prompt.
	const promptTokens = 6144
	prompt := strings.Repeat("<|im_end|>", promptTokens)
	warmStart := time.Now()
	warm, err := e.Generate(context.Background(), nil, Request{Prompt: "hello", MaxNewTokens: 1})
	if err != nil {
		t.Fatalf("warmup Generate: %v", err)
	}
	if warm.FinishReason == FinishCancelled {
		t.Fatal("warmup unexpectedly cancelled")
	}
	t.Logf("warmup ok prompt=%d wall=%.1fms", warm.Usage.PromptTokens, m3Ms(time.Since(warmStart)))

	baseStart := time.Now()
	base, err := e.Generate(context.Background(), nil, Request{Prompt: prompt, MaxNewTokens: 1})
	if err != nil {
		t.Fatalf("baseline Generate: %v", err)
	}
	baseWall := time.Since(baseStart)
	if base.Usage.PromptTokens != promptTokens {
		t.Fatalf("baseline prompt tokens=%d want %d", base.Usage.PromptTokens, promptTokens)
	}
	if base.FinishReason == FinishCancelled || len(base.TokenIDs) == 0 {
		t.Fatalf("baseline invalid finish=%q tokens=%d", base.FinishReason, len(base.TokenIDs))
	}
	wantChunks := (promptTokens + cfg.PrefillChunkTokens - 1) / cfg.PrefillChunkTokens
	if base.Usage.PrefillChunks != wantChunks {
		t.Fatalf("baseline chunks=%d want %d", base.Usage.PrefillChunks, wantChunks)
	}
	t.Logf("baseline ok prompt=%d chunks=%d prefill=%.1fms wall=%.1fms",
		base.Usage.PromptTokens, base.Usage.PrefillChunks,
		m3Ms(base.Usage.PrefillDuration), m3Ms(baseWall))

	// Cancel deterministically 50ms after the first decoder prefill chunk
	// starts running. Without in-flight terminate the chunk would run to
	// completion and increment PrefillChunks before the next boundary check.
	firstChunkCh := make(chan int, 1)
	e.prefillChunkRunObserver = func(start, end int) {
		select {
		case firstChunkCh <- start:
		default:
		}
	}
	ctx, cancel := context.WithCancel(context.Background())
	cancelSent := make(chan time.Time, 1)
	stopWatcher := make(chan struct{})
	watcherDone := make(chan struct{})
	go func() {
		defer close(watcherDone)
		select {
		case <-firstChunkCh:
			time.Sleep(50 * time.Millisecond)
			cancelSent <- time.Now()
			cancel()
		case <-stopWatcher:
		}
	}()
	start := time.Now()
	res, err := e.Generate(ctx, nil, Request{Prompt: prompt, MaxNewTokens: 8})
	latency := time.Since(start)
	close(stopWatcher)
	<-watcherDone
	cancel()
	e.prefillChunkRunObserver = nil
	if err != nil {
		t.Fatalf("cancelled prefill Generate: %v", err)
	}
	var cancelToReturn time.Duration
	select {
	case at := <-cancelSent:
		cancelToReturn = time.Since(at)
	default:
		t.Fatal("prefill cancellation watcher did not fire; observer hook not reached")
	}
	if res.FinishReason != FinishCancelled {
		t.Fatalf("cancelled prefill finish=%q want %q", res.FinishReason, FinishCancelled)
	}
	if res.Usage.PromptTokens != promptTokens || len(res.TokenIDs) != 0 || res.Usage.GeneratedTokens != 0 {
		t.Fatalf("cancelled prefill result prompt=%d tokens=%v generated=%d", res.Usage.PromptTokens, res.TokenIDs, res.Usage.GeneratedTokens)
	}
	if res.Usage.PrefillChunks != 0 {
		t.Fatalf("cancelled prefill chunks=%d want 0; in-flight decoder run was not terminated", res.Usage.PrefillChunks)
	}
	if latency >= baseWall {
		t.Fatalf("cancelled prefill latency=%v >= baseline wall=%v", latency, baseWall)
	}
	t.Logf("prefill cancel ok chunks=%d/%d prefill=%.1fms latency=%.1fms cancel_to_return=%.1fms",
		res.Usage.PrefillChunks, base.Usage.PrefillChunks,
		m3Ms(res.Usage.PrefillDuration), m3Ms(latency), m3Ms(cancelToReturn))

	// Cancel during the 1216x1216 vision encoder run (~10s without in-flight
	// terminate). Cancel after 300ms so preprocessing has completed and the
	// vision session is executing; the call must return far sooner than the
	// full vision pass.
	big := image.NewRGBA(image.Rect(0, 0, 1216, 1216))
	draw.Draw(big, big.Bounds(), image.White, image.Point{}, draw.Src)
	visionPrompt := m3ReadGolden(t)["blank_empty_320x192"].Chat
	ctx2, cancel2 := context.WithCancel(context.Background())
	cancelTimer2 := time.AfterFunc(300*time.Millisecond, cancel2)
	start2 := time.Now()
	res2, err := e.Generate(ctx2, big, Request{Prompt: visionPrompt, MaxNewTokens: 8})
	latency2 := time.Since(start2)
	cancelTimer2.Stop()
	cancel2()
	if err != nil {
		t.Fatalf("cancelled vision Generate: %v", err)
	}
	if res2.FinishReason != FinishCancelled || len(res2.TokenIDs) != 0 || res2.Usage.GeneratedTokens != 0 {
		t.Fatalf("cancelled vision result finish=%q tokens=%v generated=%d", res2.FinishReason, res2.TokenIDs, res2.Usage.GeneratedTokens)
	}
	if res2.Usage.PromptTokens <= 0 || res2.Usage.ImageTokens != 1444 {
		t.Fatalf("cancelled vision usage=%+v", res2.Usage)
	}
	if res2.Usage.PrefillChunks != 0 {
		t.Fatalf("cancelled vision PrefillChunks=%d want 0", res2.Usage.PrefillChunks)
	}
	if latency2 > 3*time.Second {
		t.Fatalf("vision cancellation latency=%v > 3s; in-flight terminate did not interrupt vision run", latency2)
	}
	t.Logf("vision cancel ok prompt=%d image=%d latency=%.1fms",
		res2.Usage.PromptTokens, res2.Usage.ImageTokens, m3Ms(latency2))

	// Both terminated runs must leave sessions/bindings reusable.
	post, err := e.Generate(context.Background(), nil, Request{Prompt: "hello", MaxNewTokens: 8})
	if err != nil {
		t.Fatalf("Generate after cancellations: %v", err)
	}
	if post.FinishReason == FinishCancelled || len(post.TokenIDs) == 0 {
		t.Fatalf("post-cancel Generate finish=%q tokens=%d", post.FinishReason, len(post.TokenIDs))
	}
	t.Logf("post-cancel ok tokens=%d finish=%s", post.TokenIDs, post.FinishReason)
}
