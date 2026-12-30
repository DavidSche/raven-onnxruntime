package vlm

import (
	"context"
	"errors"
	"path/filepath"
	"strings"
	"testing"

	"github.com/DavidSche/raven-onnxruntime/ort"
	"github.com/DavidSche/raven-onnxruntime/vision/vlm/tokenizer"
)

func capabilityTestManifest() manifestFile {
	var m manifestFile
	m.Params.MaxTextLen = 1024
	m.Params.MaxNewTokens = 16
	m.VLM.Text = textManifest{
		HiddenSize:         8,
		NumLayers:          2,
		NumAttentionHeads:  2,
		NumKeyValueHeads:   1,
		HeadDim:            4,
		VocabSize:          300,
		PadTokenID:         0,
		ImageTokenID:       1,
		VideoTokenID:       263,
		VisionStartTokenID: 2,
		VisionEndTokenID:   3,
		ObjTokenID:         264,
		MRopeSection:       []int{1, 1, 0},
		MRopeInterleaved:   true,
	}
	m.VLM.Generation = generationManifest{
		MaxNewTokens:      16,
		Temperature:       0,
		TopP:              1,
		TopK:              0,
		RepetitionPenalty: 1,
		StopTokenIDs:      []int{9},
	}
	m.VLM.Capabilities = capabilityInfo{
		Tasks:               []string{"detection"},
		TaskEvidence:        map[string][]string{"detection": {"square_1to1_1obj"}},
		SingleImageOnly:     true,
		ObjectHiddenPreNorm: true,
	}
	return m
}

func TestValidateCapabilitiesManifest(t *testing.T) {
	m := capabilityTestManifest()
	if err := validateCapabilitiesManifest(&m); err != nil {
		t.Fatalf("valid capabilities rejected: %v", err)
	}
	if err := validateCapabilitiesManifest(nil); err == nil || !strings.Contains(err.Error(), "manifest is not initialized") {
		t.Fatalf("nil manifest error=%v", err)
	}
	cases := []struct {
		name string
		mod  func(*manifestFile)
		want string
	}{
		{"mask_without_object_hidden", func(m *manifestFile) {
			m.VLM.Capabilities.MaskDecoder = true
			m.VLM.Capabilities.ObjectHiddenPreNorm = false
		}, "mask_decoder=true requires object_hidden_pre_norm=true"},
		{"object_hidden_without_obj_token", func(m *manifestFile) {
			m.VLM.Text.ObjTokenID = -1
		}, "object_hidden_pre_norm=true requires vlm.text.obj_token_id >= 0"},
		{"empty_task", func(m *manifestFile) {
			m.VLM.Capabilities.Tasks = []string{"detection", " "}
		}, "contains an empty task name"},
		{"duplicate_task", func(m *manifestFile) {
			m.VLM.Capabilities.Tasks = []string{"detection", "detection"}
		}, `contains duplicate task "detection"`},
		{"evidence_undeclared_task", func(m *manifestFile) {
			m.VLM.Capabilities.TaskEvidence["segmentation"] = []string{"seg_square_1obj"}
		}, `task_evidence contains undeclared task "segmentation"`},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			cm := capabilityTestManifest()
			tc.mod(&cm)
			err := validateCapabilitiesManifest(&cm)
			if err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("error=%v want substring %q", err, tc.want)
			}
		})
	}
}

func TestValidateRequestCapabilities(t *testing.T) {
	m := capabilityTestManifest()
	m.VLM.Capabilities.MaskDecoder = true
	vm := &validatedManifest{Raw: &m, HasMaskDecoder: true}
	if err := validateRequestCapabilities(vm, Request{CollectMaskFeatures: true, CollectObjectHidden: true}); err != nil {
		t.Fatalf("declared capabilities rejected: %v", err)
	}
	if err := validateRequestCapabilities(vm, Request{}); err != nil {
		t.Fatalf("plain request rejected: %v", err)
	}
	if err := validateRequestCapabilities(nil, Request{}); err == nil || !strings.Contains(err.Error(), "manifest is not initialized") {
		t.Fatalf("nil manifest error=%v", err)
	}

	noPreNorm := capabilityTestManifest()
	noPreNorm.VLM.Capabilities.MaskDecoder = true
	noPreNorm.VLM.Capabilities.ObjectHiddenPreNorm = false
	npm := &validatedManifest{Raw: &noPreNorm, HasMaskDecoder: true}
	for _, req := range []Request{{CollectObjectHidden: true}, {CollectMaskFeatures: true}} {
		if err := validateRequestCapabilities(npm, req); !errors.Is(err, ErrObjectHiddenUnavailable) {
			t.Fatalf("request=%+v error=%v want ErrObjectHiddenUnavailable", req, err)
		}
	}

	noMask := capabilityTestManifest()
	noMask.VLM.Capabilities.ObjectHiddenPreNorm = false
	nmm := &validatedManifest{Raw: &noMask, HasMaskDecoder: false}
	if err := validateRequestCapabilities(nmm, Request{CollectMaskFeatures: true}); !errors.Is(err, ErrMaskDecoderUnavailable) {
		t.Fatalf("mask request without mask decoder error=%v want ErrMaskDecoderUnavailable", err)
	}

	noObj := capabilityTestManifest()
	noObj.VLM.Text.ObjTokenID = -1
	nom := &validatedManifest{Raw: &noObj}
	if err := validateRequestCapabilities(nom, Request{CollectObjectHidden: true}); !errors.Is(err, ErrObjectHiddenUnavailable) {
		t.Fatalf("object hidden without <OBJ> error=%v want ErrObjectHiddenUnavailable", err)
	}
}

func TestValidatePromptModalities(t *testing.T) {
	m := capabilityTestManifest()
	m.VLM.Capabilities.Video = false
	vm := &validatedManifest{Raw: &m}
	if err := validatePromptModalities(vm, []int{10, 11, 12}); err != nil {
		t.Fatalf("non-video prompt rejected: %v", err)
	}
	err := validatePromptModalities(vm, []int{10, 263, 12})
	if err == nil || !strings.Contains(err.Error(), "video token id 263") || !strings.Contains(err.Error(), "capabilities.video=false") {
		t.Fatalf("video=false prompt error=%v", err)
	}
	m.VLM.Capabilities.Video = true
	if err := validatePromptModalities(vm, []int{263}); err == nil || !strings.Contains(err.Error(), "video input is not supported by this runtime") {
		t.Fatalf("video=true prompt error=%v", err)
	}
	if err := validatePromptModalities(nil, []int{263}); err == nil || !strings.Contains(err.Error(), "manifest is not initialized") {
		t.Fatalf("nil manifest error=%v", err)
	}
	// Token id 0 means video_token_id was omitted from an older manifest.
	m.VLM.Text.VideoTokenID = 0
	if err := validatePromptModalities(vm, []int{0, 263}); err != nil {
		t.Fatalf("unset video_token_id rejected token 0: %v", err)
	}
}

func TestGenerateRejectsUndeclaredCapabilitiesBeforeInference(t *testing.T) {
	tok, err := tokenizer.Load(filepath.Join("tokenizer", "testdata", "tokenizer.json"))
	if err != nil {
		t.Fatalf("load fixture tokenizer: %v", err)
	}
	newEngine := func(m manifestFile, hasMask bool) *Engine {
		e := &Engine{
			manifest: &validatedManifest{Raw: &m, HasMaskDecoder: hasMask},
			tok:      tok,
			ortEng:   &ort.Engine{},
			sessions: &runtimeSessions{},
		}
		return e
	}

	m := capabilityTestManifest()
	m.VLM.Capabilities.ObjectHiddenPreNorm = false
	e := newEngine(m, false)
	if _, err := e.Generate(context.Background(), nil, Request{Prompt: "hello", CollectObjectHidden: true}); !errors.Is(err, ErrObjectHiddenUnavailable) {
		t.Fatalf("CollectObjectHidden without capability error=%v want ErrObjectHiddenUnavailable", err)
	}
	if _, err := e.Generate(context.Background(), nil, Request{Prompt: "hello", CollectMaskFeatures: true}); !errors.Is(err, ErrMaskDecoderUnavailable) {
		t.Fatalf("CollectMaskFeatures without mask decoder error=%v want ErrMaskDecoderUnavailable", err)
	}

	// The fixture tokenizer maps <boxy> to token id 263, which the test
	// manifest declares as video_token_id.
	m = capabilityTestManifest()
	m.VLM.Capabilities.Video = false
	e = newEngine(m, false)
	if _, err := e.Generate(context.Background(), nil, Request{Prompt: "<boxy> describe", MaxNewTokens: 1}); err == nil || !strings.Contains(err.Error(), "capabilities.video=false") {
		t.Fatalf("video prompt with capabilities.video=false error=%v", err)
	}
	m.VLM.Capabilities.Video = true
	e = newEngine(m, false)
	if _, err := e.Generate(context.Background(), nil, Request{Prompt: "<boxy> describe", MaxNewTokens: 1}); err == nil || !strings.Contains(err.Error(), "video input is not supported by this runtime") {
		t.Fatalf("video prompt with capabilities.video=true error=%v", err)
	}
}
