package eval

// PromptV1 is the reference WeVisOne M1 detection baseline prompt from
// /e/vlm_bench/providers.py. It is the only default prompt for the Detection
// Benchmark; PromptV2 was measured to be much worse (F1 79.85% -> 39.65% due to
// count_mismatch/loose_regex/dup_key) and exists only for A/B experiments.
const PromptV1 = "检测图中所有行人，只输出JSON：{\"count\":N,\"boxes\":[[x1,y1,x2,y2],...]}，boxes为归一化坐标(0~1)，x1y1左上x2y2右下。无人则count=0,boxes=[]。"

// PromptV2 is the A/B prompt contract experiment from providers.py. It must
// never be used as a default.
const PromptV2 = "检测图中所有行人（person），只输出一行 JSON，不要输出其他文字：\n{\"count\":N,\"boxes\":[[x1,y1,x2,y2],...]}\n要求：boxes 是二维数组，每个元素为一条框 [x1,y1,x2,y2]，全部为 0~1 归一化数字（x1,y1 左上角，x2,y2 右下角），不得用 0~1000 或像素坐标；无人时输出 {\"count\":0,\"boxes\":[]}。"
