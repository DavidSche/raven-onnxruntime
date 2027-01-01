package main

import (
	"errors"
	"fmt"
	"math"
	"path/filepath"

	"github.com/DavidSche/raven-onnxruntime/ort"
)

const cudaEPName = "CUDAExecutionProvider"

type toyRuntime struct {
	eng *ort.Engine
	dev *ort.EPDevice
}

func openToyRuntime(ortLib string) (*toyRuntime, error) {
	eng, err := ort.NewEngine(ortLib)
	if err != nil {
		return nil, fmt.Errorf("new ort engine: %w", err)
	}
	cudaLib := filepath.Join(filepath.Dir(ortLib), "onnxruntime_providers_cuda.dll")
	if err := eng.RegisterExecutionProviderLibrary(cudaEPName, cudaLib); err != nil {
		eng.Destroy()
		return nil, fmt.Errorf("register cuda provider: %w", err)
	}
	devs, err := eng.GetEPDevices()
	if err != nil {
		eng.Destroy()
		return nil, fmt.Errorf("get ep devices: %w", err)
	}
	var dev *ort.EPDevice
	for _, d := range devs {
		if d.EPName == cudaEPName {
			dev = d
			break
		}
	}
	if dev == nil {
		eng.Destroy()
		return nil, errors.New("no CUDAExecutionProvider device")
	}
	return &toyRuntime{eng: eng, dev: dev}, nil
}

func (r *toyRuntime) newCPUSession(modelPath string) (*ort.Session, error) {
	opts, err := r.eng.NewSessionOptions()
	if err != nil {
		return nil, fmt.Errorf("cpu session options: %w", err)
	}
	s, err := r.eng.NewSession(modelPath, opts)
	opts.Destroy()
	if err != nil {
		return nil, fmt.Errorf("cpu session %s: %w", modelPath, err)
	}
	return s, nil
}

func (r *toyRuntime) newCUDASession(modelPath string) (*ort.Session, error) {
	opts, err := r.eng.NewSessionOptions()
	if err != nil {
		return nil, fmt.Errorf("cuda session options: %w", err)
	}
	if err := opts.AppendExecutionProviderV2(r.dev, map[string]string{"use_tf32": "0"}); err != nil {
		opts.Destroy()
		return nil, fmt.Errorf("append cuda ep: %w", err)
	}
	s, err := r.eng.NewSession(modelPath, opts)
	opts.Destroy()
	if err != nil {
		return nil, fmt.Errorf("cuda session %s: %w", modelPath, err)
	}
	return s, nil
}

func runSingleOutput(sess *ort.Session, feeds map[string]*ort.Value, outName string) ([]float32, error) {
	res, err := sess.Run(feeds)
	if err != nil {
		return nil, err
	}
	defer func() {
		for _, v := range res {
			v.Destroy()
		}
	}()
	v, ok := res[outName]
	if !ok {
		return nil, fmt.Errorf("output %q missing", outName)
	}
	data, err := ort.GetTensorDataFloat32(v)
	if err != nil {
		return nil, fmt.Errorf("read output %s: %w", outName, err)
	}
	out := make([]float32, len(data))
	copy(out, data)
	return out, nil
}

func destroyResultMap(res map[string]*ort.Value) {
	for _, v := range res {
		if v != nil {
			v.Destroy()
		}
	}
}

func softmaxInput(C int) []float32 {
	const rows = 1 * 8 * 2 * 260
	x := make([]float32, rows*C)
	for r := 0; r < rows; r++ {
		for c := 0; c < C; c++ {
			if c < 260 {
				x[r*C+c] = float32(math.Sin(float64(r)*0.017+float64(c)*0.011+0.3) * 1.5)
			} else {
				// Padded capacity columns are masked out (-10000), matching
				// the attention-chain mask; their softmax mass is exactly 0.
				x[r*C+c] = -10000
			}
		}
	}
	return x
}

func runSoftmaxToy(eng *ort.Engine, sess *ort.Session, C int) ([]float32, error) {
	x := softmaxInput(C)
	xv, err := eng.NewTensorWithType([]int64{1, 8, 2, 260, int64(C)}, ort.TensorElementDataTypeFloat, x)
	if err != nil {
		return nil, err
	}
	defer xv.Destroy()
	return runSingleOutput(sess, map[string]*ort.Value{"x": xv}, "y")
}

func qwenBaseQ() []float32 {
	const n = 1 * 8 * 2 * 260 * 128
	q := make([]float32, n)
	for h := 0; h < 8; h++ {
		for qh := 0; qh < 2; qh++ {
			for r := 0; r < 260; r++ {
				for d := 0; d < 128; d++ {
					i := (((h*2+qh)*260+r)*128 + d)
					q[i] = float32(math.Sin(float64(h)*0.23+float64(qh)*0.7+float64(r)*0.019+float64(d)*0.011+0.4) * 0.9)
				}
			}
		}
	}
	return q
}

func attnKVLogical() (k, v []float32) {
	const heads = 8
	const logical = 260
	const dim = 128
	k = make([]float32, heads*logical*dim)
	v = make([]float32, heads*logical*dim)
	for h := 0; h < heads; h++ {
		for r := 0; r < logical; r++ {
			for d := 0; d < dim; d++ {
				i := (h*logical+r)*dim + d
				k[i] = float32(math.Sin(float64(h)*0.31+float64(r)*0.017+float64(d)*0.013+0.5) * 0.8)
				v[i] = float32(math.Sin(float64(h)*0.29+float64(r)*0.019+float64(d)*0.012+1.1) * 1.1)
			}
		}
	}
	return k, v
}

func expandKV(base []float32, C int) []float32 {
	const heads, logical, dim = 8, 260, 128
	out := make([]float32, heads*C*dim)
	for h := 0; h < heads; h++ {
		copy(out[(h*C)*dim:(h*C+logical)*dim], base[(h*logical)*dim:(h*logical+logical)*dim])
	}
	return out
}

func attentionMask(C int) []float32 {
	m := make([]float32, C)
	for i := 260; i < C; i++ {
		m[i] = -10000
	}
	return m
}

type attentionOutputs struct {
	out     []float32
	logits  []float32
	probs16 []float32
}

func runAttentionToy(eng *ort.Engine, sess *ort.Session, C int, q, kBase, vBase []float32) (attentionOutputs, error) {
	var result attentionOutputs
	q16, err := eng.NewFloat16TensorFromFloat32([]int64{1, 8, 2, 260, 128}, q)
	if err != nil {
		return result, err
	}
	k16, err := eng.NewFloat16TensorFromFloat32([]int64{1, 8, 1, int64(C), 128}, expandKV(kBase, C))
	if err != nil {
		q16.Destroy()
		return result, err
	}
	v16, err := eng.NewFloat16TensorFromFloat32([]int64{1, 8, 1, int64(C), 128}, expandKV(vBase, C))
	if err != nil {
		q16.Destroy()
		k16.Destroy()
		return result, err
	}
	m16, err := eng.NewFloat16TensorFromFloat32([]int64{1, 1, 1, 1, int64(C)}, attentionMask(C))
	if err != nil {
		q16.Destroy()
		k16.Destroy()
		v16.Destroy()
		return result, err
	}
	defer func() {
		q16.Destroy()
		k16.Destroy()
		v16.Destroy()
		m16.Destroy()
	}()
	res, err := sess.Run(map[string]*ort.Value{"q": q16, "k": k16, "v": v16, "mask": m16})
	if err != nil {
		return result, err
	}
	defer destroyResultMap(res)
	for name, dst := range map[string]*[]float32{"out": &result.out, "logits": &result.logits, "probs16": &result.probs16} {
		v, ok := res[name]
		if !ok {
			return result, fmt.Errorf("output %q missing", name)
		}
		data, err := ort.GetTensorDataFloat32(v)
		if err != nil {
			return result, fmt.Errorf("read %s: %w", name, err)
		}
		cp := make([]float32, len(data))
		copy(cp, data)
		*dst = cp
	}
	return result, nil
}

func pvBaseP() []float32 {
	const heads = 16
	const logical = 260
	out := make([]float32, heads*logical*logical)
	for h := 0; h < heads; h++ {
		for r := 0; r < logical; r++ {
			for c := 0; c < logical; c++ {
				out[(h*logical+r)*logical+c] = float32(math.Sin(float64(h)*0.37+float64(r)*0.015+float64(c)*0.012+0.1) * 0.05)
			}
		}
	}
	return out
}

func pvBaseV() []float32 {
	const heads = 8
	const logical = 260
	const dim = 128
	out := make([]float32, heads*logical*dim)
	for h := 0; h < heads; h++ {
		for r := 0; r < logical; r++ {
			for d := 0; d < dim; d++ {
				out[(h*logical+r)*dim+d] = float32(math.Sin(float64(h)*0.29+float64(r)*0.018+float64(d)*0.010+0.7) * 1.2)
			}
		}
	}
	return out
}

func expandPVP(base []float32, C int) []float32 {
	const heads, logical = 16, 260
	out := make([]float32, heads*logical*C)
	for h := 0; h < heads; h++ {
		for r := 0; r < logical; r++ {
			copy(out[(h*logical+r)*C:(h*logical+r)*C+logical], base[(h*logical+r)*logical:(h*logical+r)*logical+logical])
		}
	}
	return out
}

func expandPVV(base []float32, C int) []float32 {
	const heads, logical, dim = 8, 260, 128
	out := make([]float32, heads*C*dim)
	for h := 0; h < heads; h++ {
		copy(out[(h*C)*dim:(h*C+logical)*dim], base[(h*logical)*dim:(h*logical+logical)*dim])
	}
	return out
}

func runPVMatmul(eng *ort.Engine, sess *ort.Session, C int, pBase, vBase []float32) ([]float32, error) {
	p16, err := eng.NewFloat16TensorFromFloat32([]int64{1, 8, 2, 260, int64(C)}, expandPVP(pBase, C))
	if err != nil {
		return nil, err
	}
	v16, err := eng.NewFloat16TensorFromFloat32([]int64{1, 8, 1, int64(C), 128}, expandPVV(vBase, C))
	if err != nil {
		p16.Destroy()
		return nil, err
	}
	defer func() {
		p16.Destroy()
		v16.Destroy()
	}()
	return runSingleOutput(sess, map[string]*ort.Value{"p": p16, "v": v16}, "out")
}

func expandGemm(base []float32, rows, cols, C int) []float32 {
	out := make([]float32, C*cols)
	copy(out, base)
	_ = rows
	return out
}

func gemmBaseA() []float32 {
	a := make([]float32, 260*260)
	for k := 0; k < 260; k++ {
		for m := 0; m < 260; m++ {
			a[k*260+m] = float32(math.Sin(float64(k)*0.014+float64(m)*0.016+0.25) * 0.03)
		}
	}
	return a
}

func gemmBaseB() []float32 {
	b := make([]float32, 260*128)
	for k := 0; k < 260; k++ {
		for n := 0; n < 128; n++ {
			b[k*128+n] = float32(math.Sin(float64(k)*0.011+float64(n)*0.017+0.85) * 1.1)
		}
	}
	return b
}

func runGemmFixedLDA(eng *ort.Engine, sess *ort.Session, C int, aBase, bBase []float32) ([]float32, error) {
	a16, err := eng.NewFloat16TensorFromFloat32([]int64{int64(C), 260}, expandGemm(aBase, 260, 260, C))
	if err != nil {
		return nil, err
	}
	b16, err := eng.NewFloat16TensorFromFloat32([]int64{int64(C), 128}, expandGemm(bBase, 260, 128, C))
	if err != nil {
		a16.Destroy()
		return nil, err
	}
	defer func() {
		a16.Destroy()
		b16.Destroy()
	}()
	return runSingleOutput(sess, map[string]*ort.Value{"a": a16, "b": b16}, "out")
}

func runToyExperiments(rep *report, ortLib, toyDir string) (string, error) {
	rt, err := openToyRuntime(ortLib)
	if err != nil {
		return "", err
	}
	defer rt.eng.Destroy()
	ortVersion := rt.eng.GetVersion()

	if err := runSoftmaxSweep(rt, rep, toyDir); err != nil {
		return "", err
	}
	if err := runAttentionSweep(rt, rep, toyDir); err != nil {
		return "", err
	}
	if err := runMatmulSweep(rt, rep, toyDir); err != nil {
		return "", err
	}
	if err := runGemmSweep(rt, rep, toyDir); err != nil {
		return "", err
	}
	return ortVersion, nil
}

func runSoftmaxSweep(rt *toyRuntime, rep *report, toyDir string) error {
	model := filepath.Join(toyDir, softmaxToyFile)
	cpuSess, err := rt.newCPUSession(model)
	if err != nil {
		return err
	}
	defer cpuSess.Destroy()
	cudaSess, err := rt.newCUDASession(model)
	if err != nil {
		return err
	}
	defer cudaSess.Destroy()
	const rows = 1 * 8 * 2 * 260
	sliceBaseline := func(full []float32, C int) []float32 {
		out := make([]float32, expectedTotalLogits)
		for r := 0; r < rows; r++ {
			copy(out[r*260:(r+1)*260], full[r*C:r*C+260])
		}
		return out
	}
	cpuBaseFull, err := runSoftmaxToy(rt.eng, cpuSess, baselineCapacity)
	if err != nil {
		return fmt.Errorf("softmax cpu base: %w", err)
	}
	gpuBaseFull, err := runSoftmaxToy(rt.eng, cudaSess, baselineCapacity)
	if err != nil {
		return fmt.Errorf("softmax cuda base: %w", err)
	}
	cpuBase := sliceBaseline(cpuBaseFull, baselineCapacity)
	gpuBase := sliceBaseline(gpuBaseFull, baselineCapacity)
	rowsOut := make([]softmaxRow, 0, len(softmaxCapacities))
	for _, C := range softmaxCapacities {
		cpuFull, err := runSoftmaxToy(rt.eng, cpuSess, C)
		if err != nil {
			return fmt.Errorf("softmax cpu C=%d: %w", C, err)
		}
		gpuFull, err := runSoftmaxToy(rt.eng, cudaSess, C)
		if err != nil {
			return fmt.Errorf("softmax cuda C=%d: %w", C, err)
		}
		cpuSl := sliceBaseline(cpuFull, C)
		gpuSl := sliceBaseline(gpuFull, C)
		cpuMax, cpuExact := diffValues(cpuSl, cpuBase)
		gpuMax, gpuExact := diffValues(gpuSl, gpuBase)
		crossMax, crossExact := diffValues(cpuSl, gpuSl)
		rowsOut = append(rowsOut, softmaxRow{
			Capacity: C, TotalBits: expectedTotalLogits,
			CPUMaxAbs: cpuMax, CPUExactBits: cpuExact,
			GPUMaxAbs: gpuMax, GPUExactBits: gpuExact,
			CPUVsGPUMaxAbs: crossMax, CPUVsGPUExactBits: crossExact,
		})
	}
	rep.SoftmaxSweep = rowsOut
	return nil
}

func attentionPrefix(full []float32, C int) []float32 {
	const rows = 1 * 8 * 2 * 260
	out := make([]float32, expectedTotalLogits)
	for r := 0; r < rows; r++ {
		copy(out[r*260:(r+1)*260], full[r*C:r*C+260])
	}
	return out
}

func attentionTailStats(full []float32, rows, C int) (maxAbs float64, nonzero int, maxValue float64) {
	if C <= 260 {
		return 0, 0, 0
	}
	maxValue = math.Inf(-1)
	for r := 0; r < rows; r++ {
		for c := 260; c < C; c++ {
			v := full[r*C+c]
			a := math.Abs(float64(v))
			if a > maxAbs {
				maxAbs = a
			}
			if v != 0 {
				nonzero++
			}
			if float64(v) > maxValue {
				maxValue = float64(v)
			}
		}
	}
	if math.IsInf(maxValue, -1) {
		maxValue = 0
	}
	return maxAbs, nonzero, maxValue
}

func runAttentionSweep(rt *toyRuntime, rep *report, toyDir string) error {
	model := filepath.Join(toyDir, attentionToyFile)
	cpuSess, err := rt.newCPUSession(model)
	if err != nil {
		return err
	}
	defer cpuSess.Destroy()
	cudaSess, err := rt.newCUDASession(model)
	if err != nil {
		return err
	}
	defer cudaSess.Destroy()
	q := qwenBaseQ()
	kBase, vBase := attnKVLogical()
	const rows = 1 * 8 * 2 * 260
	var cpuBase, cudaBase attentionOutputs
	cpuBase, err = runAttentionToy(rt.eng, cpuSess, baselineCapacity, q, kBase, vBase)
	if err != nil {
		return fmt.Errorf("attention cpu base: %w", err)
	}
	cudaBase, err = runAttentionToy(rt.eng, cudaSess, baselineCapacity, q, kBase, vBase)
	if err != nil {
		return fmt.Errorf("attention cuda base: %w", err)
	}
	baseCPUOut := cpuBase.out
	baseCUDAOut := cudaBase.out
	baseCPULogits := attentionPrefix(cpuBase.logits, baselineCapacity)
	baseCUDALogits := attentionPrefix(cudaBase.logits, baselineCapacity)
	baseCPUProbs := attentionPrefix(cpuBase.probs16, baselineCapacity)
	baseCUDAProbs := attentionPrefix(cudaBase.probs16, baselineCapacity)

	rowsOut := make([]attentionRow, 0, len(attentionCapacities))
	for _, C := range attentionCapacities {
		co, err := runAttentionToy(rt.eng, cpuSess, C, q, kBase, vBase)
		if err != nil {
			return fmt.Errorf("attention cpu C=%d: %w", C, err)
		}
		goOut, err := runAttentionToy(rt.eng, cudaSess, C, q, kBase, vBase)
		if err != nil {
			return fmt.Errorf("attention cuda C=%d: %w", C, err)
		}
		diffFor := func(o, base attentionOutputs, baseOut []float32, baseLogits, baseProbs []float32) attentionDiff {
			logMax, logExact := diffValues(attentionPrefix(o.logits, C), baseLogits)
			probMax, probExact := diffValues(attentionPrefix(o.probs16, C), baseProbs)
			outMax, outExact := diffValues(o.out, baseOut)
			tpMax, tpNZ, _ := attentionTailStats(o.probs16, rows, C)
			_, _, tlMax := attentionTailStats(o.logits, rows, C)
			return attentionDiff{
				LogitsMaxAbs: logMax, LogitsExactBits: logExact,
				Probs16MaxAbs: probMax, Probs16ExactBits: probExact,
				OutMaxAbs: outMax, OutExactBits: outExact,
				TailProbMaxAbs: tpMax, TailProbNonzero: tpNZ, TailLogitMax: tlMax,
			}
		}
		cd := diffFor(co, cpuBase, baseCPUOut, baseCPULogits, baseCPUProbs)
		gd := diffFor(goOut, cudaBase, baseCUDAOut, baseCUDALogits, baseCUDAProbs)
		rowsOut = append(rowsOut, attentionRow{
			Capacity: C, TotalLogitsBits: expectedTotalLogits, TotalOutBits: expectedTotalPvOut,
			CUDA: gd, CPU: cd,
		})
	}
	rep.AttentionSweep = rowsOut
	return nil
}

func equalBits(a, b []float32) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if mathBits(a[i]) != mathBits(b[i]) {
			return false
		}
	}
	return true
}

func runMatmulSweep(rt *toyRuntime, rep *report, toyDir string) error {
	model := filepath.Join(toyDir, matmulToyFile)
	cpuSess, err := rt.newCPUSession(model)
	if err != nil {
		return err
	}
	defer cpuSess.Destroy()
	cudaSess, err := rt.newCUDASession(model)
	if err != nil {
		return err
	}
	defer cudaSess.Destroy()
	pBase := pvBaseP()
	vBase := pvBaseV()
	cpuOuts := make(map[int][]float32, len(matmulCapacities))
	gpuOuts := make(map[int][]float32, len(matmulCapacities))
	for _, C := range matmulCapacities {
		co, err := runPVMatmul(rt.eng, cpuSess, C, pBase, vBase)
		if err != nil {
			return fmt.Errorf("pv matmul cpu C=%d: %w", C, err)
		}
		goOut, err := runPVMatmul(rt.eng, cudaSess, C, pBase, vBase)
		if err != nil {
			return fmt.Errorf("pv matmul cuda C=%d: %w", C, err)
		}
		cpuOuts[C] = co
		gpuOuts[C] = goOut
	}
	cpuBase := cpuOuts[baselineCapacity]
	gpuBase := gpuOuts[baselineCapacity]
	rowsOut := make([]matmulRow, 0, len(matmulCapacities))
	for _, C := range matmulCapacities {
		co := cpuOuts[C]
		goOut := gpuOuts[C]
		cpuMax, cpuExact := diffValues(co, cpuBase)
		gpuMax, gpuExact := diffValues(goOut, gpuBase)
		crossMax, crossExact := diffValues(co, goOut)
		rowsOut = append(rowsOut, matmulRow{
			Capacity: C, Mod8: C % 8, Mod16: C % 16, Mod32: C % 32,
			TotalBits: expectedTotalPvOut,
			CPUMaxAbs: cpuMax, CPUExactBits: cpuExact,
			GPUMaxAbs: gpuMax, GPUExactBits: gpuExact,
			CPUVsGPUMaxAbs: crossMax, CPUVsGPUExactBits: crossExact,
		})
	}
	rep.MatmulSweep = rowsOut

	// Pairwise bit-equality classes over the CUDA sweep outputs.
	classes := make([][]int, 0)
	repCap := make([]int, 0)
	for _, C := range matmulCapacities {
		placed := false
		for i, rep := range repCap {
			if equalBits(gpuOuts[C], gpuOuts[rep]) {
				classes[i] = append(classes[i], C)
				placed = true
				break
			}
		}
		if !placed {
			classes = append(classes, []int{C})
			repCap = append(repCap, C)
		}
	}
	eqClasses := make([]equivalenceClass, 0, len(classes))
	for _, cl := range classes {
		eqClasses = append(eqClasses, equivalenceClass{Capacities: cl, Size: len(cl)})
	}
	equalPairs, totalPairs := 0, 0
	for i := 0; i < len(matmulCapacities); i++ {
		for j := i + 1; j < len(matmulCapacities); j++ {
			totalPairs++
			if equalBits(gpuOuts[matmulCapacities[i]], gpuOuts[matmulCapacities[j]]) {
				equalPairs++
			}
		}
	}
	baselineClass := []int{}
	for _, cl := range classes {
		for _, C := range cl {
			if C == baselineCapacity {
				baselineClass = append(baselineClass, cl...)
			}
		}
	}
	rep.MatmulPairwise = pairwiseEquality{
		Classes: eqClasses, BaselineClass: baselineClass,
		EqualPairs: equalPairs, TotalPairs: totalPairs,
	}

	if err := runTailPerturbation(rt, rep, cudaSess, pBase, vBase, gpuBase); err != nil {
		return err
	}
	if err := runDegenerateOnes(rt, rep, cpuSess, cudaSess, pBase, vBase, cpuBase, gpuBase); err != nil {
		return err
	}
	return runDeterminism(rt, rep, model, pBase, vBase, cpuOuts, gpuOuts)
}

func expandPVPTail(base []float32, C int, tail float32) []float32 {
	const heads, logical = 16, 260
	out := make([]float32, heads*logical*C)
	for h := 0; h < heads; h++ {
		for r := 0; r < logical; r++ {
			row := out[(h*logical+r)*C : (h*logical+r+1)*C]
			copy(row[:logical], base[(h*logical+r)*logical:(h*logical+r)*logical+logical])
			for c := logical; c < C; c++ {
				row[c] = tail
			}
		}
	}
	return out
}

func expandPVVTail(base []float32, C int, tail float32) []float32 {
	const heads, logical, dim = 8, 260, 128
	out := make([]float32, heads*C*dim)
	for h := 0; h < heads; h++ {
		copy(out[(h*C)*dim:(h*C+logical)*dim], base[(h*logical)*dim:(h*logical+logical)*dim])
		for r := logical; r < C; r++ {
			for d := 0; d < dim; d++ {
				out[(h*C+r)*dim+d] = tail
			}
		}
	}
	return out
}

func runPVTail(eng *ort.Engine, sess *ort.Session, C int, pBase, vBase []float32, pTail, vTail float32) ([]float32, error) {
	p16, err := eng.NewFloat16TensorFromFloat32([]int64{1, 8, 2, 260, int64(C)}, expandPVPTail(pBase, C, pTail))
	if err != nil {
		return nil, err
	}
	v16, err := eng.NewFloat16TensorFromFloat32([]int64{1, 8, 1, int64(C), 128}, expandPVVTail(vBase, C, vTail))
	if err != nil {
		p16.Destroy()
		return nil, err
	}
	defer func() {
		p16.Destroy()
		v16.Destroy()
	}()
	return runSingleOutput(sess, map[string]*ort.Value{"p": p16, "v": v16}, "out")
}

func finiteDiff(a, b []float32) (maxAbs float64, exactBits int, nanCount, finiteCount int) {
	for i := range a {
		if mathIsNaN(a[i]) || mathIsNaN(b[i]) {
			nanCount++
			continue
		}
		finiteCount++
		d := mathAbs(float64(a[i] - b[i]))
		if d > maxAbs {
			maxAbs = d
		}
		if mathBits(a[i]) == mathBits(b[i]) {
			exactBits++
		}
	}
	return maxAbs, exactBits, nanCount, finiteCount
}

func runTailPerturbation(rt *toyRuntime, rep *report, cudaSess *ort.Session, pBase, vBase []float32, gpuBase []float32) error {
	const C = tailPerturbationCap
	zeroOut, err := runPVTail(rt.eng, cudaSess, C, pBase, vBase, 0, 0)
	if err != nil {
		return fmt.Errorf("tail zero: %w", err)
	}
	zeroVsBaseMax, zeroVsBaseExact := diffValues(zeroOut, gpuBase)
	tp := tailPerturbation{
		Capacity: C, ZeroTailVsBaseMax: zeroVsBaseMax, ZeroTailVsBaseExact: zeroVsBaseExact,
		ZeroTailVsBaseTotal: expectedTotalPvOut,
	}
	type spec struct {
		name   string
		pTail  float32
		vTail  float32
		pLabel string
		vLabel string
	}
	nan32 := float32(math.NaN())
	inf32 := float32(math.Inf(1))
	specs := []spec{
		{"p_tail_one_v_tail_zero", 1, 0, "1", "0"},
		{"p_tail_zero_v_tail_one", 0, 1, "0", "1"},
		{"p_tail_one_v_tail_one", 1, 1, "1", "1"},
		{"p_tail_nan_v_tail_zero", nan32, 0, "NaN", "0"},
		{"p_tail_posinf_v_tail_zero", inf32, 0, "+Inf", "0"},
		{"p_tail_zero_v_tail_nan", 0, nan32, "0", "NaN"},
	}
	cases := make([]tailCase, 0, len(specs))
	for _, sp := range specs {
		out, err := runPVTail(rt.eng, cudaSess, C, pBase, vBase, sp.pTail, sp.vTail)
		if err != nil {
			return fmt.Errorf("tail %s: %w", sp.name, err)
		}
		maxZ, exactZ, nanCount, finiteCount := finiteDiff(out, zeroOut)
		maxB, _ := diffValues(out, gpuBase)
		var exactB int
		for i := range out {
			if mathBits(out[i]) == mathBits(gpuBase[i]) {
				exactB++
			}
		}
		if nanCount > 0 {
			maxB = -1
			exactB = 0
		}
		cases = append(cases, tailCase{
			Name: sp.name, PTail: sp.pLabel, VTail: sp.vLabel,
			VsZeroTailMaxAbs: maxZ, VsZeroTailExactBits: exactZ,
			VsBaselineMaxAbs: maxB, VsBaselineExactBits: exactB,
			NaNCount: nanCount, FiniteCount: finiteCount, TotalBits: expectedTotalPvOut,
		})
	}
	tp.Cases = cases
	rep.TailPerturbation = tp
	return nil
}

func runDegenerateOnes(rt *toyRuntime, rep *report, cpuSess, cudaSess *ort.Session, pBase, vBase, cpuBase, gpuBase []float32) error {
	caps := []int{260, 261, 262, 264, 268, 272, 276, 280, 288, 292, 300, 308, 320, 355, 772}
	type ones struct {
		p, v []float32
	}
	build := func(C int) ones {
		const headsP, rows, headsV, dim = 16, 260, 8, 128
		p := make([]float32, headsP*rows*C)
		v := make([]float32, headsV*C*dim)
		for h := 0; h < headsP; h++ {
			for r := 0; r < rows; r++ {
				row := p[(h*rows+r)*C : (h*rows+r+1)*C]
				for c := 0; c < rows; c++ {
					row[c] = 1
				}
			}
		}
		for h := 0; h < headsV; h++ {
			for r := 0; r < rows; r++ {
				for d := 0; d < dim; d++ {
					v[(h*C+r)*dim+d] = 1
				}
			}
		}
		return ones{p: p, v: v}
	}
	run := func(eng *ort.Engine, sess *ort.Session, C int, in ones) ([]float32, error) {
		p16, err := eng.NewFloat16TensorFromFloat32([]int64{1, 8, 2, 260, int64(C)}, in.p)
		if err != nil {
			return nil, err
		}
		v16, err := eng.NewFloat16TensorFromFloat32([]int64{1, 8, 1, int64(C), 128}, in.v)
		if err != nil {
			p16.Destroy()
			return nil, err
		}
		defer func() {
			p16.Destroy()
			v16.Destroy()
		}()
		return runSingleOutput(sess, map[string]*ort.Value{"p": p16, "v": v16}, "out")
	}
	_ = pBase
	_ = vBase
	// Base ones outputs at C=260 must be used instead of the sin baselines.
	baseIn := build(260)
	cpuBaseOnes, err := run(rt.eng, cpuSess, 260, baseIn)
	if err != nil {
		return fmt.Errorf("degenerate ones cpu base: %w", err)
	}
	gpuBaseOnes, err := run(rt.eng, cudaSess, 260, baseIn)
	if err != nil {
		return fmt.Errorf("degenerate ones cuda base: %w", err)
	}
	rows := make([]degenerateRow, 0, len(caps))
	allExact := true
	for _, C := range caps {
		in := build(C)
		co, err := run(rt.eng, cpuSess, C, in)
		if err != nil {
			return fmt.Errorf("degenerate ones cpu C=%d: %w", C, err)
		}
		goOut, err := run(rt.eng, cudaSess, C, in)
		if err != nil {
			return fmt.Errorf("degenerate ones cuda C=%d: %w", C, err)
		}
		maxG, exactG := diffValues(goOut, gpuBaseOnes)
		maxC, exactC := diffValues(co, cpuBaseOnes)
		if exactG != expectedTotalPvOut || exactC != expectedTotalPvOut {
			allExact = false
		}
		rows = append(rows, degenerateRow{
			Capacity: C, MaxAbs: maxG, ExactBits: exactG,
			CPUMaxAbs: maxC, CPUExactBits: exactC, TotalBits: expectedTotalPvOut,
		})
	}
	rep.DegenerateOnes = degenerateOnes{Capacities: caps, Rows: rows, AllExact: allExact}
	_ = cpuBase
	_ = gpuBase
	return nil
}

func runDeterminism(rt *toyRuntime, rep *report, model string, pBase, vBase []float32, cpuOuts, gpuOuts map[int][]float32) error {
	fresh, err := rt.newCUDASession(model)
	if err != nil {
		return fmt.Errorf("determinism fresh cuda session: %w", err)
	}
	defer fresh.Destroy()
	// Rebuild sessions used during sweep: they are not passed in, so create
	// a same-session comparison by running twice in one fresh session and
	// separately compare against sweep outputs and a second fresh session.
	rerunSess, err := rt.newCUDASession(model)
	if err != nil {
		return fmt.Errorf("determinism rerun cuda session: %w", err)
	}
	defer rerunSess.Destroy()
	run260a, err := runPVMatmul(rt.eng, rerunSess, 260, pBase, vBase)
	if err != nil {
		return fmt.Errorf("determinism rerun260a: %w", err)
	}
	run260b, err := runPVMatmul(rt.eng, rerunSess, 260, pBase, vBase)
	if err != nil {
		return fmt.Errorf("determinism rerun260b: %w", err)
	}
	run276a, err := runPVMatmul(rt.eng, rerunSess, 276, pBase, vBase)
	if err != nil {
		return fmt.Errorf("determinism rerun276a: %w", err)
	}
	run276b, err := runPVMatmul(rt.eng, rerunSess, 276, pBase, vBase)
	if err != nil {
		return fmt.Errorf("determinism rerun276b: %w", err)
	}
	fresh260, err := runPVMatmul(rt.eng, fresh, 260, pBase, vBase)
	if err != nil {
		return fmt.Errorf("determinism fresh260: %w", err)
	}
	fresh276, err := runPVMatmul(rt.eng, fresh, 276, pBase, vBase)
	if err != nil {
		return fmt.Errorf("determinism fresh276: %w", err)
	}
	base260 := gpuOuts[260]
	base276 := gpuOuts[276]
	type spec struct {
		name, expected string
		a, b           []float32
	}
	check := func(name, expected string, a, b []float32) determinismCase {
		maxAbs, exact := diffValues(a, b)
		passed := exact == len(a)
		if expected == "provider_divergent" {
			passed = exact < len(a) && maxAbs > 0
		}
		return determinismCase{
			Name: name, Expected: expected, MaxAbs: maxAbs, ExactBits: exact,
			TotalBits: len(a), Passed: passed,
		}
	}
	specs := []spec{
		{"cuda_same_session_repeat_260", "bit_exact", run260a, run260b},
		{"cuda_same_session_repeat_276", "bit_exact", run276a, run276b},
		{"cuda_sweep_vs_rerun_260", "bit_exact", base260, run260a},
		{"cuda_sweep_vs_rerun_276", "bit_exact", base276, run276a},
		{"cuda_fresh_session_260", "bit_exact", base260, fresh260},
		{"cuda_fresh_session_276", "bit_exact", base276, fresh276},
		{"cpu_vs_cuda_260", "provider_divergent", cpuOuts[260], base260},
		{"cpu_vs_cuda_276", "provider_divergent", cpuOuts[276], base276},
	}
	cases := make([]determinismCase, 0, len(specs))
	for _, sp := range specs {
		cases = append(cases, check(sp.name, sp.expected, sp.a, sp.b))
	}
	rep.Determinism = cases
	return nil
}

func runGemmSweep(rt *toyRuntime, rep *report, toyDir string) error {
	model := filepath.Join(toyDir, gemmFixedLDAToyFile)
	cpuSess, err := rt.newCPUSession(model)
	if err != nil {
		return err
	}
	defer cpuSess.Destroy()
	cudaSess, err := rt.newCUDASession(model)
	if err != nil {
		return err
	}
	defer cudaSess.Destroy()
	aBase := gemmBaseA()
	bBase := gemmBaseB()
	cpuBase, err := runGemmFixedLDA(rt.eng, cpuSess, baselineCapacity, aBase, bBase)
	if err != nil {
		return fmt.Errorf("gemm cpu base: %w", err)
	}
	gpuBase, err := runGemmFixedLDA(rt.eng, cudaSess, baselineCapacity, aBase, bBase)
	if err != nil {
		return fmt.Errorf("gemm cuda base: %w", err)
	}
	rows := make([]gemmRow, 0, len(gemmFixedLDACaps))
	for _, C := range gemmFixedLDACaps {
		co, err := runGemmFixedLDA(rt.eng, cpuSess, C, aBase, bBase)
		if err != nil {
			return fmt.Errorf("gemm cpu C=%d: %w", C, err)
		}
		goOut, err := runGemmFixedLDA(rt.eng, cudaSess, C, aBase, bBase)
		if err != nil {
			return fmt.Errorf("gemm cuda C=%d: %w", C, err)
		}
		cpuMax, cpuExact := diffValues(co, cpuBase)
		gpuMax, gpuExact := diffValues(goOut, gpuBase)
		crossMax, crossExact := diffValues(co, goOut)
		rows = append(rows, gemmRow{
			Capacity: C, Mod8: C % 8, TotalBits: expectedTotalGemmOut,
			CPUMaxAbs: cpuMax, CPUExactBits: cpuExact,
			GPUMaxAbs: gpuMax, GPUExactBits: gpuExact,
			CPUVsGPUMaxAbs: crossMax, CPUVsGPUExactBits: crossExact,
		})
	}
	rep.GemmFixedLDASweep = rows
	return nil
}
