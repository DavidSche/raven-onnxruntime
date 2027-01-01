package vlm

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/DavidSche/raven-onnxruntime/ort"
)

func TestSupportedGraphContractVersions(t *testing.T) {
	if SupportedGraphContractVersion != 3 || DynamicKVGraphContractVersion != 4 {
		t.Fatalf("contract constants v3=%d v4=%d", SupportedGraphContractVersion, DynamicKVGraphContractVersion)
	}
	for _, v := range []int{3, 4} {
		if !IsSupportedGraphContractVersion(v) {
			t.Fatalf("version %d should be supported", v)
		}
	}
	for _, v := range []int{-1, 0, 1, 2, 5, 99} {
		if IsSupportedGraphContractVersion(v) {
			t.Fatalf("version %d should be rejected", v)
		}
	}
}

func TestLoadManifestRejectsUnsupportedGraphContract(t *testing.T) {
	dir := t.TempDir()
	manifest := `{"format_version":"1.0","model_type":"vlm","vlm":{"schema_version":1,"graph_contract_version":5}}`
	if err := os.WriteFile(filepath.Join(dir, "manifest.json"), []byte(manifest), 0o600); err != nil {
		t.Fatal(err)
	}
	_, err := loadAndValidateManifest(dir, true, false, "")
	if err == nil || !strings.Contains(err.Error(), "vlm: unsupported graph_contract_version 5 (want 3 or 4)") {
		t.Fatalf("error=%v want unsupported graph_contract_version", err)
	}
}

func TestDynamicKVCacheContract(t *testing.T) {
	raw := manifestFile{}
	raw.VLM.Text = textManifest{
		HiddenSize:        8,
		NumLayers:         2,
		NumAttentionHeads: 1,
		NumKeyValueHeads:  1,
		HeadDim:           8,
		VocabSize:         32,
	}
	e := &Engine{
		manifest: &validatedManifest{Raw: &raw, ActivationDType: "float32"},
		sessions: &runtimeSessions{decoderSess: &ort.Session{}},
	}
	raw.VLM.GraphContractVersion = 3
	if e.usesDynamicKV() {
		t.Fatal("v3 engine must not use dynamic KV")
	}
	raw.VLM.GraphContractVersion = 4
	if !e.usesDynamicKV() {
		t.Fatal("v4 engine must use dynamic KV")
	}

	cache, err := e.newDecoderKVCache(8)
	if err != nil {
		t.Fatalf("newDecoderKVCache: %v", err)
	}
	defer cache.destroy()
	if !cache.dynamic || cache.capacity != 0 || cache.pastKV != nil || cache.bound {
		t.Fatalf("unexpected dynamic cache state: %+v", cache)
	}
	if cache.activeKV() != nil || cache.outputKV() != nil {
		t.Fatal("dynamic cache must not expose capacity-sized active/output buffers")
	}
	if err := cache.ensureCapacity(16); err == nil || !strings.Contains(err.Error(), "decoder KV cache: ensureCapacity called in dynamic mode") {
		t.Fatalf("ensureCapacity error=%v", err)
	}
	if cache.logicalLen != 0 {
		t.Fatalf("fresh dynamic cache logical_len=%d want 0", cache.logicalLen)
	}
	cache.destroy()
	cache.destroy()
}

func TestDynamicKVStepRejectsBadPastState(t *testing.T) {
	raw := manifestFile{}
	raw.VLM.GraphContractVersion = 4
	raw.VLM.Text = textManifest{
		HiddenSize:        8,
		NumLayers:         1,
		NumAttentionHeads: 1,
		NumKeyValueHeads:  1,
		HeadDim:           8,
		VocabSize:         32,
	}
	e := &Engine{
		manifest: &validatedManifest{Raw: &raw, ActivationDType: "float32"},
		sessions: &runtimeSessions{decoderSess: &ort.Session{}},
	}
	cache, err := e.newDecoderKVCache(1)
	if err != nil {
		t.Fatalf("newDecoderKVCache: %v", err)
	}
	defer cache.destroy()
	err = cache.ensureCapacity(4)
	if err == nil {
		t.Fatal("dynamic ensureCapacity unexpectedly succeeded")
	}
	if !strings.Contains(err.Error(), "dynamic mode") {
		t.Fatalf("ensureCapacity error=%v", err)
	}
}
