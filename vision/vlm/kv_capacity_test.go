package vlm

import "testing"

func TestDecoderInitialCapacity(t *testing.T) {
	cases := []struct {
		name         string
		prompt       int
		maxNewTokens int
		want         int
	}{
		{"minimum", 0, 0, 1},
		{"single_prompt_token", 1, 1, 1},
		{"one_generated_token_only_prefill", 179, 1, 179},
		{"two_token_benchmark_reserves_boundary", 4096, 2, 4097},
		{"standard_decode_reserves_full_plan", 179, 64, 242},
		{"long_output_is_bounded", 179, 4096, 179 + kvInitialDecodeReserve},
		{"exact_reserve_boundary", 100, kvInitialDecodeReserve + 1, 100 + kvInitialDecodeReserve},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if got := decoderInitialCapacity(tc.prompt, tc.maxNewTokens); got != tc.want {
				t.Fatalf("decoderInitialCapacity(%d, %d)=%d want %d", tc.prompt, tc.maxNewTokens, got, tc.want)
			}
		})
	}
}

func TestNextKVCapacity(t *testing.T) {
	cases := []struct {
		current, need, want int
	}{
		{1, 1, 1},
		{4, 5, 8},
		{8, 9, 16},
		{1, 3, 3},
		{0, 17, 17},
		{691, 1000, 1382},
		{691, 1383, 1383},
		{4096, 4097, 8192},
	}
	for _, tc := range cases {
		if got := nextKVCapacity(tc.current, tc.need); got != tc.want {
			t.Errorf("nextKVCapacity(%d, %d)=%d want %d", tc.current, tc.need, got, tc.want)
		}
	}
}
