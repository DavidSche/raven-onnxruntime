// Command blankregress runs a focused empty-target regression with multiple
// prompts and records both raw items and opt-in whole-image-box filtering.
package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"image"
	_ "image/jpeg"
	_ "image/png"
	"math"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/DavidSche/raven-onnxruntime/vision/vlm"
	"github.com/DavidSche/raven-onnxruntime/vision/wevisone"
)

type caseSpec struct {
	ID      string
	Fixture string
	Mode    string // detect or count_box
	Query   string
	MaxTok  int
}

type caseResult struct {
	ID                string       `json:"id"`
	Fixture           string       `json:"fixture"`
	Via               string       `json:"via"`
	Query             string       `json:"query"`
	Response          string       `json:"response"`
	ResponseSyntaxOK  bool         `json:"response_syntax_ok"`
	RawItemCount      int          `json:"raw_item_count"`
	RawBoxesNorm      [][4]float64 `json:"raw_boxes_norm,omitempty"`
	WholeImageBoxes   int          `json:"whole_image_box_count"`
	FilteredItemCount int          `json:"filtered_item_count"`
	TaskResultCount   *int         `json:"task_result_count,omitempty"`
	PolicyAppliedOK   *bool        `json:"policy_applied_ok,omitempty"`
	EmptyAfterPolicy  bool         `json:"empty_after_policy"`
	FinishReason      string       `json:"finish_reason"`
	GeneratedTokens   int          `json:"generated_tokens"`
	WallMS            float64      `json:"wall_ms"`
	Error             string       `json:"error,omitempty"`
}

type blankReport struct {
	SchemaVersion string `json:"schema_version"`
	Tool          string `json:"tool"`
	GeneratedAt   string `json:"generated_at"`
	Runtime       struct {
		ModelDir        string  `json:"model_dir"`
		Policy          string  `json:"policy"`
		Variant         string  `json:"variant"`
		ActivationDType string  `json:"activation_dtype"`
		Provider        string  `json:"provider"`
		StrictEP        bool    `json:"strict_ep"`
		ORTVersion      string  `json:"ort_reported_version"`
		LoadMS          float64 `json:"model_load_ms"`
	} `json:"runtime"`
	Summary struct {
		Total              int `json:"total"`
		Errors             int `json:"errors"`
		RawNonEmpty        int `json:"raw_non_empty"`
		WholeImageBoxCases int `json:"cases_with_whole_image_box"`
		FilteredEmpty      int `json:"filtered_empty"`
	} `json:"summary"`
	Cases []caseResult `json:"cases"`
	Notes []string     `json:"notes"`
}

func main() {
	fixturesDir := flag.String("fixtures-dir", "tools/vlm_m5/capability", "directory containing fixtures/")
	m1Dir := flag.String("m1-fixtures-dir", "tools/vlm_m1/fixtures/images", "M1 fixture image directory")
	outPath := flag.String("out", "tools/vlm_m5/out/m5_blank_prompt_regression.json", "output JSON path")
	modelDir := flag.String("model-dir", os.Getenv("RAVEN_VLM_MODEL_DIR"), "VLM artifact directory")
	ortLib := flag.String("ort-lib", os.Getenv("RAVEN_ORT_LIB_PATH"), "ONNX Runtime shared library path")
	variant := flag.String("variant", os.Getenv("RAVEN_VLM_VARIANT"), "artifact variant")
	policy := flag.String("policy", envDefault("RAVEN_VLM_POLICY", string(vlm.ExecutionAuto)), "execution policy")
	skipHash := flag.Bool("skip-hash", os.Getenv("RAVEN_VLM_SKIP_HASH") == "1", "skip manifest hash verification")
	allowUnverified := flag.Bool("allow-unverified", os.Getenv("RAVEN_VLM_ALLOW_UNVERIFIED") == "1", "allow unverified variant")
	flag.Parse()
	if *modelDir == "" {
		fmt.Fprintln(os.Stderr, "blankregress: -model-dir or RAVEN_VLM_MODEL_DIR is required")
		os.Exit(2)
	}
	cfg := wevisone.DefaultConfig()
	cfg.ModelDir = *modelDir
	if *ortLib != "" {
		cfg.OnnxRuntimeLibPath = *ortLib
	}
	cfg.Variant = *variant
	cfg.Policy = vlm.ExecutionPolicy(strings.ToLower(*policy))
	cfg.SkipFileHashVerify = *skipHash
	cfg.AllowUnverified = *allowUnverified
	if err := cfg.Validate(); err != nil {
		fmt.Fprintf(os.Stderr, "blankregress: invalid config: %v\n", err)
		os.Exit(2)
	}
	tLoad := time.Now()
	eng, err := wevisone.NewWeVisOneEngine(cfg)
	if err != nil {
		fmt.Fprintf(os.Stderr, "blankregress: NewWeVisOneEngine: %v\n", err)
		os.Exit(1)
	}
	loadMS := round3(float64(time.Since(tLoad).Nanoseconds()) / 1e6)
	defer func() { _ = eng.Destroy() }()
	exec := eng.ExecutionInfo()
	rep := &blankReport{
		SchemaVersion: "m5-blank-prompt-regression-v1",
		Tool:          "tools/vlm_m5/blankregress",
		GeneratedAt:   time.Now().UTC().Format(time.RFC3339),
		Notes: []string{
			"Focused real-model regression for design §7.1 item 3: empty-target images queried with multiple prompts, recording raw protocol output and opt-in FilterWholeImageBoxes behavior.",
			"TaskDetection calls enable TaskRequest.RejectWholeImageBoxes=true to verify end-to-end policy application; raw items are re-parsed from the response for comparison.",
			"count_box is exploratory (manifest_verified=false) and builds the generic prompt via BuildPrompt/BuildGenerationChatText like capability runner.",
			"Filtering whole-image boxes is opt-in; default ParseTaskItems/RunTask behavior remains compatible with official wevisone_vl parsing.",
		},
	}
	rep.Runtime.ModelDir = cfg.ModelDir
	rep.Runtime.Policy = string(cfg.Policy)
	rep.Runtime.Variant = exec.Variant
	rep.Runtime.ActivationDType = exec.ActivationDType
	rep.Runtime.Provider = exec.Provider
	rep.Runtime.StrictEP = exec.StrictEP
	rep.Runtime.ORTVersion = exec.ORTReportedVersion
	rep.Runtime.LoadMS = loadMS

	blank := filepath.Join(*fixturesDir, "fixtures", "boundary_blank.png")
	count0 := filepath.Join(*fixturesDir, "fixtures", "count_0.png")
	m1Blank := filepath.Join(*m1Dir, "blank_empty_320x192.png")
	specs := []caseSpec{
		{ID: "blank/detect_person", Fixture: blank, Mode: "detect", Query: "person", MaxTok: 64},
		{ID: "blank/detect_all_objects", Fixture: blank, Mode: "detect", Query: "all objects", MaxTok: 64},
		{ID: "blank/detect_red_circles", Fixture: blank, Mode: "detect", Query: "red circles", MaxTok: 64},
		{ID: "m1_blank/detect_all_objects", Fixture: m1Blank, Mode: "detect", Query: "all objects", MaxTok: 64},
		{ID: "count0/count_box_red_circles", Fixture: count0, Mode: "count_box", Query: "red circles", MaxTok: 160},
		{ID: "count0/count_box_person", Fixture: count0, Mode: "count_box", Query: "person", MaxTok: 160},
	}
	ctx := context.Background()
	for _, sp := range specs {
		cr := runCase(ctx, eng, sp)
		if cr.Error != "" {
			rep.Summary.Errors++
		}
		if cr.RawItemCount > 0 {
			rep.Summary.RawNonEmpty++
		}
		if cr.WholeImageBoxes > 0 {
			rep.Summary.WholeImageBoxCases++
		}
		if cr.EmptyAfterPolicy {
			rep.Summary.FilteredEmpty++
		}
		rep.Summary.Total++
		rep.Cases = append(rep.Cases, cr)
		fmt.Fprintf(os.Stderr, "[%s] raw=%d whole=%d filtered=%d empty=%t finish=%s err=%q\n",
			cr.ID, cr.RawItemCount, cr.WholeImageBoxes, cr.FilteredItemCount, cr.EmptyAfterPolicy, cr.FinishReason, cr.Error)
	}
	if err := os.MkdirAll(filepath.Dir(*outPath), 0o755); err != nil {
		fmt.Fprintf(os.Stderr, "blankregress: mkdir: %v\n", err)
		os.Exit(1)
	}
	data, err := json.MarshalIndent(rep, "", " ")
	if err != nil {
		fmt.Fprintf(os.Stderr, "blankregress: marshal: %v\n", err)
		os.Exit(1)
	}
	if err := os.WriteFile(*outPath, append(data, '\n'), 0o644); err != nil {
		fmt.Fprintf(os.Stderr, "blankregress: write: %v\n", err)
		os.Exit(1)
	}
	fmt.Fprintf(os.Stderr, "blankregress: wrote %s total=%d raw_non_empty=%d whole_image=%d\n",
		*outPath, rep.Summary.Total, rep.Summary.RawNonEmpty, rep.Summary.WholeImageBoxCases)
}

func runCase(ctx context.Context, eng *wevisone.Engine, sp caseSpec) caseResult {
	cr := caseResult{ID: sp.ID, Fixture: sp.Fixture, Query: sp.Query}
	img, err := decodeImage(sp.Fixture)
	if err != nil {
		cr.Error = err.Error()
		return cr
	}
	t0 := time.Now()
	var rawText string
	var finish vlm.FinishReason
	var genTokens int
	var items []wevisone.TaskItem
	var taskCount *int
	var policyOK *bool
	if sp.Mode == "detect" {
		cr.Via = "TaskDetection(RejectWholeImageBoxes=true)"
		res, gerr := eng.Detect(ctx, img, wevisone.TaskRequest{
			Query: sp.Query, RejectWholeImageBoxes: true,
			Generation: vlm.Request{MaxNewTokens: sp.MaxTok, Temperature: 0},
		})
		if gerr != nil {
			cr.Error = gerr.Error()
		}
		if res != nil && res.Raw != nil {
			rawText = res.Raw.Text
			finish = res.Raw.FinishReason
			genTokens = res.Raw.Usage.GeneratedTokens
			rawItems := wevisone.ParseTaskItems(rawText)
			items = rawItems
			tc := res.Count
			taskCount = &tc
			ok := itemsEqual(res.Items, wevisone.FilterWholeImageBoxes(rawItems))
			policyOK = &ok
		}
	} else {
		cr.Via = "Generate(BuildPrompt(count_box))"
		user, uerr := wevisone.BuildPrompt("count_box", wevisone.PromptOptions{Query: sp.Query})
		if uerr != nil {
			cr.Error = uerr.Error()
		} else {
			chat, cerr := wevisone.BuildGenerationChatText(user, true)
			if cerr != nil {
				cr.Error = cerr.Error()
			} else {
				res, gerr := eng.Generate(ctx, img, vlm.Request{Prompt: chat, MaxNewTokens: sp.MaxTok, Temperature: 0})
				if gerr != nil {
					cr.Error = gerr.Error()
				}
				if res != nil {
					rawText = res.Text
					finish = res.FinishReason
					genTokens = res.Usage.GeneratedTokens
					items = wevisone.ParseTaskItems(rawText)
				}
			}
		}
	}
	cr.WallMS = round3(float64(time.Since(t0).Nanoseconds()) / 1e6)
	cr.Response = rawText
	cr.ResponseSyntaxOK = wevisone.ResponseSyntaxOK(rawText)
	cr.FinishReason = string(finish)
	cr.GeneratedTokens = genTokens
	cr.RawItemCount = len(items)
	cr.TaskResultCount = taskCount
	cr.PolicyAppliedOK = policyOK
	for _, it := range items {
		if it.Box[2] > it.Box[0] && it.Box[3] > it.Box[1] {
			cr.RawBoxesNorm = append(cr.RawBoxesNorm, it.Box)
			if wevisone.IsWholeImageBox(it.Box) {
				cr.WholeImageBoxes++
			}
		}
	}
	filtered := wevisone.FilterWholeImageBoxes(items)
	cr.FilteredItemCount = len(filtered)
	cr.EmptyAfterPolicy = cr.Error == "" && len(filtered) == 0
	return cr
}

func itemsEqual(a, b []wevisone.TaskItem) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

func decodeImage(path string) (image.Image, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer func() { _ = f.Close() }()
	img, _, err := image.Decode(f)
	return img, err
}

func envDefault(k, d string) string {
	if v := os.Getenv(k); v != "" {
		return v
	}
	return d
}

func round3(v float64) float64 { return math.Round(v*1000) / 1000 }
