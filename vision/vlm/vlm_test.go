package vlm

import (
	"errors"
	"strings"
	"testing"
)

func TestCheckContextLimit(t *testing.T) {
	// 112-token generation chat: 35 text prompt tokens + 77 image tokens,
	// 4096 max_new_tokens => total 4208 <= 8192.
	if err := CheckContextLimit(35, 77, 4096, 8192); err != nil {
		t.Fatalf("valid prompt rejected: %v", err)
	}
	// Exact boundary is allowed (<= max_text_len).
	if err := CheckContextLimit(100, 77, 8015, 8192); err != nil {
		t.Fatalf("exact boundary rejected: %v", err)
	}
	// One token over must return a typed error and never truncate.
	err := CheckContextLimit(100, 77, 8016, 8192)
	if err == nil {
		t.Fatal("expected context limit error")
	}
	var cle *ContextLimitError
	if !errors.As(err, &cle) {
		t.Fatalf("error type=%T want *ContextLimitError", err)
	}
	if cle.PromptTokens != 100 || cle.ImageTokens != 77 || cle.MaxNewTokens != 8016 || cle.MaxTextLen != 8192 {
		t.Fatalf("unexpected ContextLimitError fields: %+v", *cle)
	}
	if cle.Total() != 8193 {
		t.Fatalf("Total=%d want 8193", cle.Total())
	}
	if !strings.Contains(err.Error(), "exceeds max_text_len=8192") {
		t.Fatalf("error text=%q", err.Error())
	}

	// Zero image tokens is legal (text-only generic Qwen3-VL).
	if err := CheckContextLimit(100, 0, 8092, 8192); err != nil {
		t.Fatalf("text-only boundary rejected: %v", err)
	}
	if err := CheckContextLimit(100, 0, 8093, 8192); err == nil {
		t.Fatal("expected text-only context limit error")
	}

	// Invalid inputs are rejected explicitly rather than treated as zero.
	for _, tc := range []struct {
		name                          string
		prompt, image, maxNew, maxLen int
	}{
		{"negative_prompt", -1, 0, 1, 8192},
		{"negative_image", 1, -1, 1, 8192},
		{"negative_max_new", 1, 0, -1, 8192},
		{"zero_max_len", 1, 0, 1, 0},
		{"negative_max_len", 1, 0, 1, -2},
	} {
		t.Run(tc.name, func(t *testing.T) {
			err := CheckContextLimit(tc.prompt, tc.image, tc.maxNew, tc.maxLen)
			if err == nil || !strings.Contains(err.Error(), "invalid context limit inputs") {
				t.Fatalf("error=%v", err)
			}
			if errors.As(err, &cle) {
				t.Fatalf("invalid inputs must not produce ContextLimitError: %+v", *cle)
			}
		})
	}
}

func TestContractTypesAndErrorString(t *testing.T) {
	if ExecutionAuto != "auto" || ExecutionRequireGPU != "require_gpu" || ExecutionCPUOnly != "cpu_only" {
		t.Fatalf("unexpected ExecutionPolicy values: %q %q %q", ExecutionAuto, ExecutionRequireGPU, ExecutionCPUOnly)
	}
	if FinishStop != "stop" || FinishMaxTokens != "max_new_tokens" || FinishCancelled != "cancelled" {
		t.Fatalf("unexpected FinishReason values: %q %q %q", FinishStop, FinishMaxTokens, FinishCancelled)
	}
	if !strings.Contains(ErrEngineDestroyed.Error(), "engine destroyed") {
		t.Fatalf("ErrEngineDestroyed=%q", ErrEngineDestroyed.Error())
	}
}
