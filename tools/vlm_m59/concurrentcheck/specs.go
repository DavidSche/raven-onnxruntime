package main

type artifactSpec struct {
	ModelDir               string
	ManifestSHA            string
	ManifestBytes          int
	ModelFamily            string
	ModelRevision          string
	WeightsSHA             string
	PublishedActiveVariant string
	RuntimeVariant         string
	GraphContractVersion   string
	VisionGraphSHA         string
	VisionGraphBytes       int64
	EmbedGraphSHA          string
	EmbedGraphBytes        int64
	DecoderGraphSHA        string
	DecoderGraphBytes      int64
	VisionDataBytes        int64
	EmbedDataBytes         int64
	DecoderDataBytes       int64
}

type fixtureSpec struct {
	ID              string
	Path            string
	SHA             string
	Bytes           int
	Width           int
	Height          int
	Task            string
	SystemPrompt    string
	UserPrompt      string
	MaxNewTokens    int
	Temperature     int
	PromptTokens    int
	ImageTokens     int
	GeneratedTokens int
	PrefillChunks   int
	FinishReason    string
	TokenSHA        string
	TextSHA         string
}

var spec4B = artifactSpec{
	ModelDir: model4BDirDefault, ManifestSHA: manifest4BSHA, ManifestBytes: manifest4BBytes,
	ModelFamily: model4BFamily, ModelRevision: model4BRevision, WeightsSHA: weights4BSHA,
	PublishedActiveVariant: activeVariant4B, RuntimeVariant: variantFP16, GraphContractVersion: graphContract3,
	VisionGraphSHA: visionGraph4BSHA, VisionGraphBytes: visionGraph4BBytes,
	EmbedGraphSHA: embedGraph4BSHA, EmbedGraphBytes: embedGraph4BBytes,
	DecoderGraphSHA: decoderGraph4BSHA, DecoderGraphBytes: decoderGraph4BBytes,
	VisionDataBytes: visionData4BBytes, EmbedDataBytes: embedData4BBytes, DecoderDataBytes: decoderData4BBytes,
}

var smallSpec = fixtureSpec{
	ID: smallFixtureID, Path: smallFixturePath, SHA: smallFixtureSHA, Bytes: smallFixtureBytes,
	Width: smallFixtureWidth, Height: smallFixtureHeight, Task: smallTask,
	SystemPrompt: systemPrompt, UserPrompt: imagePrompt, MaxNewTokens: imageMaxNew, Temperature: temperatureReq,
	PromptTokens: smallPromptTokens, ImageTokens: smallImageTokens, GeneratedTokens: smallGenTokens,
	PrefillChunks: smallPrefillChunks, FinishReason: smallFinishReason,
	TokenSHA: smallTokenSHA, TextSHA: smallTextSHA,
}

var squareSpec = fixtureSpec{
	ID: squareFixtureID, Path: squareFixturePath, SHA: squareFixtureSHA, Bytes: squareFixtureBytes,
	Width: squareWidth, Height: squareHeight, Task: smallTask,
	SystemPrompt: systemPrompt, UserPrompt: imagePrompt, MaxNewTokens: imageMaxNew, Temperature: temperatureReq,
	PromptTokens: 160, ImageTokens: 144, GeneratedTokens: 16, PrefillChunks: 1, FinishReason: "max_new_tokens",
	TokenSHA: "970b407114497d1e01866ca6568d74babd483cfbaecc7d5753e907b24b3b1a78",
	TextSHA:  "911bf6e68d2b4cfaeb7be5b6c85f9d842d08ff8b5925246cd5160319fde0eebe",
}

var wideSpec = fixtureSpec{
	ID: wideFixtureID, Path: wideFixturePath, SHA: wideFixtureSHA, Bytes: wideFixtureBytes,
	Width: wideWidth, Height: wideHeight, Task: smallTask,
	SystemPrompt: systemPrompt, UserPrompt: imagePrompt, MaxNewTokens: imageMaxNew, Temperature: temperatureReq,
	PromptTokens: 216, ImageTokens: 200, GeneratedTokens: 16, PrefillChunks: 1, FinishReason: "max_new_tokens",
	TokenSHA: "70defaa7f726a345f20100bb2af23b9516f5351009375d7ac2df2777fa91f152",
	TextSHA:  "be5c9f110062e68d620398b1a8b967ca8c5828be199083e81cca9f8567e02954",
}

var multiSpec = fixtureSpec{
	ID: multiFixtureID, Path: multiFixturePath, SHA: multiFixtureSHA, Bytes: multiFixtureBytes,
	Width: multiWidth, Height: multiHeight, Task: smallTask,
	SystemPrompt: systemPrompt, UserPrompt: imagePrompt, MaxNewTokens: imageMaxNew, Temperature: temperatureReq,
	PromptTokens: 241, ImageTokens: 225, GeneratedTokens: 16, PrefillChunks: 1, FinishReason: "max_new_tokens",
	TokenSHA: "5c0e113ec153b3a6bde22a0cffa62aa18678329c36c620389435b48c7f8d1067",
	TextSHA:  "49704baa72dc509efe60002ebc9623f80ac1b084c50e97a614d707bbaf8db18b",
}

var textOnlySpec = fixtureSpec{
	ID: textOnlyFixtureID, Path: "", SHA: "", Bytes: 0, Width: 0, Height: 0, Task: textOnlyTask,
	SystemPrompt: systemPrompt, UserPrompt: textOnlyPrompt, MaxNewTokens: textOnlyMaxNew, Temperature: temperatureReq,
	PromptTokens: 15, ImageTokens: 0, GeneratedTokens: 2, PrefillChunks: 1, FinishReason: "stop",
	TokenSHA: "4041f155f5ec673cea96a1a4921867242c467ee65efb51c66fdb9f80eda91c7c",
	TextSHA:  "603d1bfe9c73dcb1414baf0660fc7aa9d94832f09a77ba9e0e3295afbd9f96ca",
}

var allFixtureSpecs = []fixtureSpec{smallSpec, squareSpec, wideSpec, multiSpec, textOnlySpec}

func lookupFixtureSpec(id string) (fixtureSpec, bool) {
	for _, s := range allFixtureSpecs {
		if s.ID == id {
			return s, true
		}
	}
	return fixtureSpec{}, false
}

func expectedTokensForSpec(spec fixtureSpec) []int {
	switch spec.ID {
	case smallFixtureID:
		return expectedSmallTokens
	case squareFixtureID:
		return expectedSquareTokens
	case wideFixtureID:
		return expectedWideTokens
	case multiFixtureID:
		return expectedMultiTokens
	case textOnlyFixtureID:
		return expectedTextOnlyTokens
	default:
		return nil
	}
}
