package wevisone

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"math"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	"github.com/DavidSche/raven-onnxruntime/vision/vlm/tokenizer"
)

func repoRoot(t *testing.T) string {
	t.Helper()
	wd, err := os.Getwd()
	if err != nil {
		t.Fatalf("getwd: %v", err)
	}
	dir := wd
	for {
		if _, err := os.Stat(filepath.Join(dir, "go.mod")); err == nil {
			return dir
		}
		parent := filepath.Dir(dir)
		if parent == dir {
			t.Fatalf("go.mod not found above %s", wd)
		}
		dir = parent
	}
}

func readJSON(t *testing.T, path string, out any) {
	t.Helper()
	data, err := os.ReadFile(path)
	if err != nil {
		t.Skipf("fixture %s unavailable: %v", path, err)
	}
	if err := json.Unmarshal(data, out); err != nil {
		t.Fatalf("parse %s: %v", path, err)
	}
}

func sha256HexString(s string) string {
	sum := sha256.Sum256([]byte(s))
	return hex.EncodeToString(sum[:])
}

type promptGolden struct {
	SystemPrompt string   `json:"system_prompt"`
	Tasks        []string `json:"tasks"`
	Prompts      map[string]struct {
		Input struct {
			Query          string      `json:"query"`
			ReferenceBoxes [][]float64 `json:"reference_boxes"`
			ImageSize      []int       `json:"image_size"`
		} `json:"input"`
		Prompt string `json:"prompt"`
	} `json:"prompts"`
	ParseCases []struct {
		Name     string       `json:"name"`
		Text     string       `json:"text"`
		Expected [][4]float64 `json:"expected"`
		Match    bool         `json:"match"`
	} `json:"parse_seg_boxes_cases"`
	TokenIDs map[string]int `json:"token_ids"`
	ChatGen  struct {
		Text         string   `json:"text"`
		TextSHA256   string   `json:"text_sha256"`
		InputIDs     []int    `json:"input_ids"`
		ImageGridTHW [][3]int `json:"image_grid_thw"`
	} `json:"chat_template_generation"`
	ChatTeacher struct {
		Text         string   `json:"text"`
		TextSHA256   string   `json:"text_sha256"`
		InputIDs     []int    `json:"input_ids"`
		ObjPositions []int    `json:"obj_positions"`
		ImageGridTHW [][3]int `json:"image_grid_thw"`
	} `json:"chat_template_teacher_forced"`
	AssistantSample string `json:"assistant_response_sample"`
}

const goldenUserPrompt = "Locate all the instances that match the following description: all objects."

func loadPromptGolden(t *testing.T) promptGolden {
	t.Helper()
	var golden promptGolden
	readJSON(t, filepath.Join(repoRoot(t), "tools", "vlm_m0", "fixtures", "prompt_golden.json"), &golden)
	return golden
}

func TestTaskNamesAndSystemPrompt(t *testing.T) {
	golden := loadPromptGolden(t)
	if DefaultSystemPrompt != golden.SystemPrompt {
		t.Fatalf("DefaultSystemPrompt=%q want %q", DefaultSystemPrompt, golden.SystemPrompt)
	}
	if !reflect.DeepEqual(TaskNames(), golden.Tasks) {
		t.Fatalf("TaskNames=%v want %v", TaskNames(), golden.Tasks)
	}
	if _, err := BuildPrompt(string(TaskCount), PromptOptions{Query: "cars"}); err == nil {
		t.Fatal("BuildPrompt(TaskCount) must be rejected (official task set has count_box/count_point)")
	}
}

func TestBuildPromptGolden(t *testing.T) {
	golden := loadPromptGolden(t)
	for task, item := range golden.Prompts {
		task, item := task, item
		t.Run(task, func(t *testing.T) {
			opts := PromptOptions{Query: item.Input.Query}
			if len(item.Input.ImageSize) == 2 {
				opts.ImageWidth = item.Input.ImageSize[0]
				opts.ImageHeight = item.Input.ImageSize[1]
			}
			for _, b := range item.Input.ReferenceBoxes {
				if len(b) != 4 {
					t.Fatalf("reference box len=%d", len(b))
				}
				opts.ReferenceBoxes = append(opts.ReferenceBoxes, [4]float64{b[0], b[1], b[2], b[3]})
			}
			got, err := BuildPrompt(task, opts)
			if err != nil {
				t.Fatalf("BuildPrompt: %v", err)
			}
			if got != item.Prompt {
				t.Fatalf("prompt mismatch:\n got=%q\nwant=%q", got, item.Prompt)
			}
		})
	}
}

func TestBuildPromptEdges(t *testing.T) {
	cases := []struct {
		name string
		task string
		opts PromptOptions
		want string
	}{
		{
			"detection_query_lines",
			"detection",
			PromptOptions{QueryLines: []string{" person ", "  ", "car"}},
			"Locate all the instances that match the following description: person. car.",
		},
		{
			"detection_unicode_line_breaks",
			"detection",
			PromptOptions{Query: " person\u2028car\r\n"},
			"Locate all the instances that match the following description: person. car.",
		},
		{
			"detection_python_strip_c0",
			"detection",
			PromptOptions{Query: "\u001cperson\u001f\ncar\n"},
			"Locate all the instances that match the following description: person. car.",
		},
		{
			"referring_period_preserved",
			"referring",
			PromptOptions{Query: "the red car."},
			"Locate the instances that match the following description: the red car.",
		},
		{
			"referring_question_preserved",
			"referring",
			PromptOptions{Query: "the red car?"},
			"Locate the instances that match the following description: the red car?",
		},
		{
			"referring_empty",
			"referring",
			PromptOptions{Query: ""},
			"Locate the instances that match the following description: ",
		},
		{
			"count_box_default",
			"count_box",
			PromptOptions{Query: ""},
			"How many objects in the image? Please count them with boxes.",
		},
		{
			"count_box_trimmed",
			"count_box",
			PromptOptions{Query: "  cars  "},
			"How many cars in the image? Please count them with boxes.",
		},
		{
			"count_point_query_lines",
			"count_point",
			PromptOptions{QueryLines: []string{"cars", " trucks "}},
			"How many cars trucks in the image?",
		},
		{
			"ocr_grounding_internal_whitespace",
			"ocr_grounding",
			PromptOptions{Query: "  STOP \n now "},
			"Locate the following text in the image: STOP \n now",
		},
		{
			"visual_prompt_multiple_boxes_clamped",
			"visual_prompt",
			PromptOptions{
				ReferenceBoxes: [][4]float64{{10, 20, 110, 220}, {-10, -20, 400, 350}},
				ImageWidth:     320,
				ImageHeight:    192,
			},
			"Locate all similar objects in the image based on the reference boxes: <ref>object 1</ref><box><31><104><343><1000>,<0><0><1000><1000></box>",
		},
		{
			"visual_prompt_zero_width",
			"visual_prompt",
			PromptOptions{ReferenceBoxes: [][4]float64{{10, 20, 110, 220}}, ImageWidth: 0, ImageHeight: 192},
			"Locate all similar objects in the image based on the reference boxes: <ref>object 1</ref><box></box>",
		},
		{
			"visual_prompt_no_boxes",
			"visual_prompt",
			PromptOptions{ReferenceBoxes: nil, ImageWidth: 320, ImageHeight: 192},
			"Locate all similar objects in the image based on the reference boxes: <ref>object 1</ref><box></box>",
		},
		{
			"segmentation_empty",
			"segmentation",
			PromptOptions{Query: ""},
			"Locate the instances that match the following description and provide the alpha mattes: ",
		},
		{
			"freeform_strip_only",
			"freeform",
			PromptOptions{Query: "  hello  world \n"},
			"hello  world",
		},
		{
			"point_query_lines",
			"point",
			PromptOptions{QueryLines: []string{"a", "b", "c"}},
			"point to: a. b. c",
		},
	}
	for _, tc := range cases {
		tc := tc
		t.Run(tc.name, func(t *testing.T) {
			got, err := BuildPrompt(tc.task, tc.opts)
			if err != nil {
				t.Fatalf("BuildPrompt: %v", err)
			}
			if got != tc.want {
				t.Fatalf("prompt mismatch:\n got=%q\nwant=%q", got, tc.want)
			}
		})
	}
	// Task name normalization matches task.strip().lower().
	got, err := BuildPrompt("  DETECTION \t", PromptOptions{Query: "car"})
	if err != nil {
		t.Fatalf("uppercase task: %v", err)
	}
	if got != "Locate all the instances that match the following description: car." {
		t.Fatalf("uppercase task prompt=%q", got)
	}
	if _, err := BuildPrompt("not_a_task", PromptOptions{}); err == nil || !strings.Contains(err.Error(), "unknown task") {
		t.Fatalf("invalid task err=%v", err)
	}
}

func TestChatTemplateGolden(t *testing.T) {
	golden := loadPromptGolden(t)
	genText, err := BuildGenerationChatText(goldenUserPrompt, true)
	if err != nil {
		t.Fatalf("BuildGenerationChatText: %v", err)
	}
	if genText != golden.ChatGen.Text {
		t.Fatalf("generation text mismatch:\n got=%q\nwant=%q", genText, golden.ChatGen.Text)
	}
	if got := sha256HexString(genText); got != golden.ChatGen.TextSHA256 {
		t.Fatalf("generation sha=%s want %s", got, golden.ChatGen.TextSHA256)
	}
	if golden.ChatGen.TextSHA256 != "61e5a9a485dc1535cc5cbe29ad8da8fd7db4ff0d768843a3c2628285855ca477" {
		t.Fatalf("unexpected fixture generation sha %s", golden.ChatGen.TextSHA256)
	}

	teacherText, err := BuildChatText(ChatTextInput{
		SystemPrompt:      DefaultSystemPrompt,
		UserPrompt:        goldenUserPrompt,
		HasImage:          true,
		AssistantResponse: &golden.AssistantSample,
	})
	if err != nil {
		t.Fatalf("BuildChatText teacher: %v", err)
	}
	if teacherText != golden.ChatTeacher.Text {
		t.Fatalf("teacher text mismatch:\n got=%q\nwant=%q", teacherText, golden.ChatTeacher.Text)
	}
	if got := sha256HexString(teacherText); got != golden.ChatTeacher.TextSHA256 {
		t.Fatalf("teacher sha=%s want %s", got, golden.ChatTeacher.TextSHA256)
	}
	if golden.ChatTeacher.TextSHA256 != "fc101c675de71a313d1919ccc55737f4b51d7242ae85b850c098cf0f7c5e47c4" {
		t.Fatalf("unexpected fixture teacher sha %s", golden.ChatTeacher.TextSHA256)
	}
}

func TestChatTextNoImageAndErrors(t *testing.T) {
	got, err := BuildChatText(ChatTextInput{
		SystemPrompt: "sys",
		UserPrompt:   "hi",
		HasImage:     false,
	})
	if err != nil {
		t.Fatalf("BuildChatText: %v", err)
	}
	want := "<|im_start|>system\nsys<|im_end|>\n<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n"
	if got != want {
		t.Fatalf("no-image text=%q want %q", got, want)
	}
	got, err = BuildChatText(ChatTextInput{
		SystemPrompt: "",
		UserPrompt:   "hi",
		HasImage:     false,
	})
	if err != nil {
		t.Fatalf("BuildChatText no system: %v", err)
	}
	want = "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n"
	if got != want {
		t.Fatalf("no-system text=%q want %q", got, want)
	}
	emptyResp := ""
	got, err = BuildChatText(ChatTextInput{
		SystemPrompt:      "",
		UserPrompt:        "hi",
		AssistantResponse: &emptyResp,
	})
	if err != nil {
		t.Fatalf("BuildChatText empty response: %v", err)
	}
	want = "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<|im_end|>\n"
	if got != want {
		t.Fatalf("empty-response text=%q want %q", got, want)
	}
	if _, err := BuildChatText(ChatTextInput{
		SystemPrompt: DefaultSystemPrompt,
		UserPrompt:   "hi <|image_pad|>",
		HasImage:     true,
	}); err == nil || !strings.Contains(err.Error(), "must not contain raw <|image_pad|>") {
		t.Fatalf("raw image pad error=%v", err)
	}
	if _, err := BuildGenerationChatText("hi <|image_pad|>", false); err != nil {
		t.Fatalf("no-image raw image pad should be allowed: %v", err)
	}
	if _, err := EncodeChatPrompt(nil, ChatTextInput{}, 151655, nil); err == nil || !strings.Contains(err.Error(), "nil tokenizer") {
		t.Fatalf("nil tokenizer error=%v", err)
	}
}

func loadArtifactTokenizer(t *testing.T) *tokenizer.Tokenizer {
	t.Helper()
	modelDir := os.Getenv("RAVEN_VLM_MODEL_DIR")
	if modelDir == "" {
		modelDir = filepath.Join(repoRoot(t), "models", "vlm", "wevisone-vl-2b-onnx")
	} else if !filepath.IsAbs(modelDir) {
		candidate := filepath.Join(repoRoot(t), modelDir)
		if _, err := os.Stat(candidate); err == nil {
			modelDir = candidate
		}
	}
	path := filepath.Join(modelDir, "tokenizer.json")
	tok, err := tokenizer.Load(path)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			t.Skipf("artifact tokenizer unavailable (set RAVEN_VLM_MODEL_DIR): %v", err)
		}
		t.Fatalf("Load tokenizer: %v", err)
	}
	return tok
}

func TestEncodeChatPromptGolden(t *testing.T) {
	tok := loadArtifactTokenizer(t)
	golden := loadPromptGolden(t)
	imageTokenID := golden.TokenIDs["<|image_pad|>"]
	if imageTokenID != 151655 {
		t.Fatalf("imageTokenID=%d", imageTokenID)
	}
	if len(golden.ChatGen.ImageGridTHW) != 1 {
		t.Fatalf("generation image grids=%v", golden.ChatGen.ImageGridTHW)
	}
	grid := golden.ChatGen.ImageGridTHW[0]
	imageCount := (grid[1] / 2) * (grid[2] / 2)
	if imageCount != 77 {
		t.Fatalf("image token count=%d want 77", imageCount)
	}
	// Generation prompt.
	gen, err := EncodeChatPrompt(tok, ChatTextInput{
		SystemPrompt: DefaultSystemPrompt,
		UserPrompt:   goldenUserPrompt,
		HasImage:     true,
	}, imageTokenID, []int{imageCount})
	if err != nil {
		t.Fatalf("EncodeChatPrompt generation: %v", err)
	}
	if gen.Text != golden.ChatGen.Text {
		t.Fatalf("generation text mismatch")
	}
	if !reflect.DeepEqual(gen.InputIDs, golden.ChatGen.InputIDs) {
		t.Fatalf("generation input ids mismatch: len got=%d want=%d", len(gen.InputIDs), len(golden.ChatGen.InputIDs))
	}
	if len(gen.RawInputIDs) != 36 {
		t.Fatalf("generation raw input ids len=%d want 36", len(gen.RawInputIDs))
	}
	if len(gen.ImageSpans) != 1 || gen.ImageSpans[0].End-gen.ImageSpans[0].Start != imageCount {
		t.Fatalf("generation image spans=%+v", gen.ImageSpans)
	}
	if gen.Expanded.PromptTokens != 112 || gen.Expanded.ImageTokens != 77 || gen.Expanded.TextPromptTokens != 35 {
		t.Fatalf("generation expanded counts=%+v", gen.Expanded)
	}
	countImage := 0
	for _, typ := range gen.MMTokenTypeIDs {
		if typ == 1 {
			countImage++
		}
	}
	if countImage != imageCount {
		t.Fatalf("mm token type image count=%d want %d", countImage, imageCount)
	}

	// Teacher-forced prompt.
	teacher, err := EncodeChatPrompt(tok, ChatTextInput{
		SystemPrompt:      DefaultSystemPrompt,
		UserPrompt:        goldenUserPrompt,
		HasImage:          true,
		AssistantResponse: &golden.AssistantSample,
	}, imageTokenID, []int{imageCount})
	if err != nil {
		t.Fatalf("EncodeChatPrompt teacher: %v", err)
	}
	if !reflect.DeepEqual(teacher.InputIDs, golden.ChatTeacher.InputIDs) {
		t.Fatalf("teacher input ids mismatch: len got=%d want=%d", len(teacher.InputIDs), len(golden.ChatTeacher.InputIDs))
	}
	objID := golden.TokenIDs["<OBJ>"]
	positions := FindTokenPositions(teacher.InputIDs, objID)
	if !reflect.DeepEqual(positions, golden.ChatTeacher.ObjPositions) {
		t.Fatalf("teacher <OBJ> positions=%v want %v", positions, golden.ChatTeacher.ObjPositions)
	}
	if positions[0] != 117 {
		t.Fatalf("teacher <OBJ> position=%d want 117", positions[0])
	}
	// The raw tokenized prompt must be exactly tokenizer.Encode(text), and the
	// expanded IDs must equal the expansion of that raw sequence.
	raw, err := tok.Encode(teacher.Text)
	if err != nil || !reflect.DeepEqual(raw, teacher.RawInputIDs) {
		t.Fatalf("raw ids mismatch: err=%v", err)
	}
	rawImageCount := 0
	for _, id := range raw {
		if id == imageTokenID {
			rawImageCount++
		}
	}
	if rawImageCount != 1 {
		t.Fatalf("raw placeholder count=%d want 1", rawImageCount)
	}
}

func TestParseSegBoxesGolden(t *testing.T) {
	golden := loadPromptGolden(t)
	if len(golden.ParseCases) == 0 {
		t.Fatal("no parse cases")
	}
	for _, tc := range golden.ParseCases {
		tc := tc
		t.Run(tc.Name, func(t *testing.T) {
			if !tc.Match {
				t.Fatalf("golden case is not marked match=true")
			}
			got := ParseSegBoxes(tc.Text)
			if len(got) != len(tc.Expected) {
				t.Fatalf("got %d boxes %v want %d boxes %v", len(got), got, len(tc.Expected), tc.Expected)
			}
			for i := range got {
				for j := 0; j < 4; j++ {
					if math.Abs(got[i][j]-tc.Expected[i][j]) > 1e-12 {
						t.Fatalf("box %d coord %d=%v want %v", i, j, got[i][j], tc.Expected[i][j])
					}
				}
			}
		})
	}
}

func TestParseSegBoxesUnicodeDigitsAndEdges(t *testing.T) {
	cases := []struct {
		name string
		text string
		want [][4]float64
	}{
		{
			"arabic_indic_digits",
			"<box><١٠><٢٠><٣٠٠><٤٠٠><OBJ></box>",
			[][4]float64{{0.01, 0.02, 0.3, 0.4}},
		},
		{
			"fullwidth_digits",
			"<box><１０><２０><３００><４００><OBJ></box>",
			[][4]float64{{0.01, 0.02, 0.3, 0.4}},
		},
		{
			"leading_zeros",
			"<box><0000><0010><0300><0400><OBJ></box>",
			[][4]float64{{0, 0.01, 0.3, 0.4}},
		},
		{
			"five_digit_coord_ignored",
			"<box><00010><20><300><400><OBJ></box>",
			nil,
		},
		{
			"multiple_objs_multiline",
			"<BOX><1><2><100><200><obj> extra <50><50><500><600><OBJ></bOx>",
			[][4]float64{{0.001, 0.002, 0.1, 0.2}, {0.05, 0.05, 0.5, 0.6}},
		},
		{
			"no_obj_marker",
			"<box><1><2><100><200></box>",
			nil,
		},
		{
			"body_trailing_newline_unclosed",
			"<box><10><20><300><400><OBJ>\n",
			[][4]float64{{0.01, 0.02, 0.3, 0.4}},
		},
		{
			"im_end_before_box",
			"<|im_end|><box><1><2><100><200><OBJ></box>",
			nil,
		},
	}
	for _, tc := range cases {
		tc := tc
		t.Run(tc.name, func(t *testing.T) {
			got := ParseSegBoxes(tc.text)
			if len(got) != len(tc.want) {
				t.Fatalf("got %d boxes %v want %d boxes %v", len(got), got, len(tc.want), tc.want)
			}
			for i := range got {
				for j := 0; j < 4; j++ {
					if math.Abs(got[i][j]-tc.want[i][j]) > 1e-12 {
						t.Fatalf("box %d coord %d=%v want %v", i, j, got[i][j], tc.want[i][j])
					}
				}
			}
		})
	}
}

func TestCleanResponseAndFindTokenPositions(t *testing.T) {
	cases := []struct {
		raw  string
		want string
	}{
		{"  <box><0><0><500><500><OBJ></box><|im_end|>junk  ", "<box><0><0><500><500><OBJ></box>"},
		{" \u001cabc<|endoftext|>def \n", "abc"},
		{"abc<|endoftext|>def<|im_end|>ghi", "abc"},
		{"abc<|im_end|>def<|endoftext|>ghi", "abc"},
		{"\t\n abc \r\n", "abc"},
		{"", ""},
	}
	for i, tc := range cases {
		if got := CleanResponse(tc.raw); got != tc.want {
			t.Fatalf("case %d CleanResponse(%q)=%q want %q", i, tc.raw, got, tc.want)
		}
	}
	// The official sample response survives cleanup unchanged.
	if got := CleanResponse("  " + "<box><0><0><500><500><OBJ></box>" + "<|im_end|>\n"); got != "<box><0><0><500><500><OBJ></box>" {
		t.Fatalf("sample cleanup=%q", got)
	}
	if got := FindTokenPositions([]int{1, 2, 1, 3, 1}, 1); !reflect.DeepEqual(got, []int{0, 2, 4}) {
		t.Fatalf("FindTokenPositions=%v", got)
	}
	if got := FindTokenPositions([]int{1, 2, 3}, 9); len(got) != 0 {
		t.Fatalf("FindTokenPositions missing=%v", got)
	}
	if got := FindTokenPositions(nil, 1); len(got) != 0 {
		t.Fatalf("FindTokenPositions nil=%v", got)
	}
}

func TestEncodeChatPromptErrors(t *testing.T) {
	tok := loadArtifactTokenizer(t)
	_, err := EncodeChatPrompt(tok, ChatTextInput{
		SystemPrompt: DefaultSystemPrompt,
		UserPrompt:   goldenUserPrompt,
		HasImage:     true,
	}, 151655, nil)
	if err == nil || !strings.Contains(err.Error(), "expand image tokens") {
		t.Fatalf("missing image counts err=%v", err)
	}
	_, err = EncodeChatPrompt(tok, ChatTextInput{
		SystemPrompt: DefaultSystemPrompt,
		UserPrompt:   goldenUserPrompt,
		HasImage:     false,
	}, 151655, []int{3})
	if err == nil || !strings.Contains(err.Error(), "expand image tokens") {
		t.Fatalf("extra image counts err=%v", err)
	}
}
