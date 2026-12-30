package vlm

import (
	"errors"
	"strings"
	"testing"

	"github.com/DavidSche/raven-onnxruntime/vision/vlm/imageproc"
)

func safetyTestManifest(maxPixels, maxText, maxNew, patch, merge int) manifestFile {
	var m manifestFile
	m.Params.MaxPixels = maxPixels
	m.Params.MaxTextLen = maxText
	m.Params.MaxNewTokens = maxNew
	m.VLM.ImageProcessor.PatchSize = patch
	m.VLM.ImageProcessor.MergeSize = merge
	return m
}

func TestResolveSafetyLimitsDefaultsAndOverrides(t *testing.T) {
	m := safetyTestManifest(2073600, 8192, 4096, 16, 2)
	got, err := resolveSafetyLimits(Config{}, &m)
	if err != nil {
		t.Fatalf("resolve defaults: %v", err)
	}
	want := SafetyLimits{
		MaxImagePixels:  DefaultSafeMaxImagePixels,
		MaxVisualTokens: DefaultSafeMaxVisualTokens,
		MaxTextLen:      DefaultSafeMaxTextLen,
		MaxNewTokens:    4096,
	}
	if got != want {
		t.Fatalf("default safety limits=%+v want %+v", got, want)
	}
	if got.MaxImagePixels != 1478656 || got.MaxVisualTokens != 1444 || got.MaxTextLen != 8192 {
		t.Fatalf("recommended defaults changed: %+v", got)
	}

	// Explicit values may relax up to (but never beyond) the manifest limits.
	got, err = resolveSafetyLimits(Config{
		MaxImagePixels:  2073600,
		MaxVisualTokens: 2025,
		MaxTextLen:      8192,
		MaxNewTokens:    2048,
	}, &m)
	if err != nil {
		t.Fatalf("resolve explicit within manifest: %v", err)
	}
	if got.MaxImagePixels != 2073600 || got.MaxVisualTokens != 2025 || got.MaxTextLen != 8192 || got.MaxNewTokens != 2048 {
		t.Fatalf("explicit safety limits=%+v", got)
	}

	// A stricter manifest clamps defaults instead of rejecting zero config.
	toy := safetyTestManifest(65536, 100, 10, 16, 2)
	got, err = resolveSafetyLimits(Config{}, &toy)
	if err != nil {
		t.Fatalf("resolve toy manifest: %v", err)
	}
	if got.MaxImagePixels != 65536 || got.MaxVisualTokens != 64 || got.MaxTextLen != 100 || got.MaxNewTokens != 10 {
		t.Fatalf("toy safety limits=%+v", got)
	}

	for _, tc := range []struct {
		name string
		cfg  Config
		want string
	}{
		{"pixels_over_manifest", Config{MaxImagePixels: 2073601}, "exceeds manifest max_pixels"},
		{"text_over_manifest", Config{MaxTextLen: 8193}, "exceeds manifest max_text_len"},
		{"new_over_manifest", Config{MaxNewTokens: 4097}, "exceeds manifest max_new_tokens"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			_, err := resolveSafetyLimits(tc.cfg, &m)
			if err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("error=%v want substring %q", err, tc.want)
			}
		})
	}
	if _, err := resolveSafetyLimits(Config{}, nil); err == nil || !strings.Contains(err.Error(), "nil manifest") {
		t.Fatalf("nil manifest error=%v", err)
	}
	bad := safetyTestManifest(2073600, 8192, 4096, 0, 2)
	if _, err := resolveSafetyLimits(Config{}, &bad); err == nil || !strings.Contains(err.Error(), "invalid image processor") {
		t.Fatalf("bad image processor error=%v", err)
	}
}

func TestConfigValidateRejectsNegativeSafetyLimits(t *testing.T) {
	for _, tc := range []Config{
		{MaxImagePixels: -1},
		{MaxVisualTokens: -1},
		{MaxTextLen: -1},
		{MaxNewTokens: -1},
	} {
		if err := tc.Validate(); err == nil || !strings.Contains(err.Error(), "safety limits must be >= 0") {
			t.Fatalf("Validate(%+v) error=%v", tc, err)
		}
	}
}

func TestCheckImageEnvelopeBoundaries(t *testing.T) {
	imgCfg := imageproc.DefaultConfig()
	limits := SafetyLimits{
		MaxImagePixels:  DefaultSafeMaxImagePixels,
		MaxVisualTokens: DefaultSafeMaxVisualTokens,
		MaxTextLen:      DefaultSafeMaxTextLen,
		MaxNewTokens:    4096,
	}
	// Exact 1216x1216 is accepted (resized pixels=1,478,656, tokens=1444).
	if err := checkImageEnvelope(1216, 1216, 1216, 1216, imgCfg, limits); err != nil {
		t.Fatalf("1216x1216 rejected: %v", err)
	}
	// 1024x1024 is accepted (1,048,576 pixels, 1024 visual tokens).
	if err := checkImageEnvelope(1024, 1024, 1024, 1024, imgCfg, limits); err != nil {
		t.Fatalf("1024x1024 rejected: %v", err)
	}

	err := checkImageEnvelope(1280, 1280, 1280, 1280, imgCfg, limits)
	var pixelErr *ImagePixelLimitError
	if !errors.As(err, &pixelErr) {
		t.Fatalf("1280x1280 error type=%T err=%v", err, err)
	}
	if pixelErr.ResizedPixels != 1280*1280 || pixelErr.MaxImagePixels != limits.MaxImagePixels {
		t.Fatalf("pixel error fields=%+v", *pixelErr)
	}
	if !strings.Contains(err.Error(), "max_image_pixels=1478656") {
		t.Fatalf("pixel error string=%q", err.Error())
	}

	// SmartResize on 1920x1080 must be checked on the resized canvas, not the
	// source pixel count (2,073,600 source equals manifest max_pixels, but the
	// runtime envelope rejects the processed image before allocation).
	rh, rw, rsErr := imageproc.SmartResize(1080, 1920, imgCfg)
	if rsErr != nil {
		t.Fatalf("SmartResize: %v", rsErr)
	}
	err = checkImageEnvelope(1920, 1080, rw, rh, imgCfg, limits)
	if !errors.As(err, &pixelErr) {
		t.Fatalf("resized 1920x1080 error type=%T err=%v", err, err)
	}

	// Visual-token cap is enforced independently when it is stricter.
	tight := limits
	tight.MaxVisualTokens = 100
	err = checkImageEnvelope(1024, 1024, 1024, 1024, imgCfg, tight)
	var tokenErr *VisualTokenLimitError
	if !errors.As(err, &tokenErr) {
		t.Fatalf("visual cap error type=%T err=%v", err, err)
	}
	if tokenErr.VisualTokens != 1024 || tokenErr.MaxVisualTokens != 100 {
		t.Fatalf("visual token error fields=%+v", *tokenErr)
	}
	if !strings.Contains(err.Error(), "max_visual_tokens=100") {
		t.Fatalf("visual token error string=%q", err.Error())
	}
}

func TestResolveSafetyLimitsManifestDeclaration(t *testing.T) {
	m := safetyTestManifest(2073600, 8192, 4096, 16, 2)
	m.VLM.Safety = &safetyManifest{
		MaxImagePixels:  1216 * 1216,
		MaxVisualTokens: 1444,
		MaxTextLen:      4096,
		MaxNewTokens:    1024,
	}
	got, err := resolveSafetyLimits(Config{}, &m)
	if err != nil {
		t.Fatalf("resolve declared defaults: %v", err)
	}
	want := SafetyLimits{
		MaxImagePixels:  1478656,
		MaxVisualTokens: 1444,
		MaxTextLen:      4096,
		MaxNewTokens:    1024,
	}
	if got != want {
		t.Fatalf("declared safety limits=%+v want %+v", got, want)
	}

	// A declared envelope may also relax beyond the recommended defaults when
	// the artifact has measured/validated a larger safe envelope.
	relaxed := safetyTestManifest(2073600, 8192, 4096, 16, 2)
	relaxed.VLM.Safety = &safetyManifest{
		MaxImagePixels:  2073600,
		MaxVisualTokens: 2025,
		MaxTextLen:      8192,
		MaxNewTokens:    4096,
	}
	got, err = resolveSafetyLimits(Config{}, &relaxed)
	if err != nil {
		t.Fatalf("resolve relaxed declaration: %v", err)
	}
	if got.MaxImagePixels != 2073600 || got.MaxVisualTokens != 2025 || got.MaxTextLen != 8192 || got.MaxNewTokens != 4096 {
		t.Fatalf("relaxed safety limits=%+v", got)
	}

	// Explicit overrides above the declared envelope are rejected.
	for _, tc := range []struct {
		name string
		cfg  Config
		want string
	}{
		{"pixels_over_safety", Config{MaxImagePixels: 1478657}, "exceeds manifest safety.max_image_pixels"},
		{"visual_over_safety", Config{MaxVisualTokens: 1445}, "exceeds manifest safety.max_visual_tokens"},
		{"text_over_safety", Config{MaxTextLen: 4097}, "exceeds manifest safety.max_text_len"},
		{"new_over_safety", Config{MaxNewTokens: 1025}, "exceeds manifest safety.max_new_tokens"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			_, err := resolveSafetyLimits(tc.cfg, &m)
			if err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("error=%v want substring %q", err, tc.want)
			}
		})
	}

	// Explicit overrides below the declared envelope are accepted.
	got, err = resolveSafetyLimits(Config{
		MaxImagePixels:  1024 * 1024,
		MaxVisualTokens: 1024,
		MaxTextLen:      2048,
		MaxNewTokens:    512,
	}, &m)
	if err != nil {
		t.Fatalf("resolve stricter explicit: %v", err)
	}
	if got.MaxImagePixels != 1048576 || got.MaxVisualTokens != 1024 || got.MaxTextLen != 2048 || got.MaxNewTokens != 512 {
		t.Fatalf("stricter explicit safety limits=%+v", got)
	}
}
