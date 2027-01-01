package main

import (
	"encoding/csv"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
)

var ncuMetrics = []string{
	"launch__grid_size",
	"launch__block_size",
	"launch__shared_mem_per_block_allocated",
	"launch__registers_per_thread",
}

func ncuCommand(ncuPath string, args ...string) *exec.Cmd {
	lower := strings.ToLower(ncuPath)
	if strings.HasSuffix(lower, ".bat") || strings.HasSuffix(lower, ".cmd") {
		all := append([]string{"/c", ncuPath}, args...)
		return exec.Command("cmd.exe", all...)
	}
	return exec.Command(ncuPath, args...)
}

func runNCUChild(mode, toyDir, ortLib string) error {
	if ortLib == "" || toyDir == "" {
		return errors.New("child mode requires -child-ort-lib and -child-toy-dir")
	}
	rt, err := openToyRuntime(ortLib)
	if err != nil {
		return err
	}
	defer rt.eng.Destroy()
	switch mode {
	case "softmax":
		sess, err := rt.newCUDASession(filepath.Join(toyDir, softmaxToyFile))
		if err != nil {
			return err
		}
		defer sess.Destroy()
		for _, C := range softmaxCapacities {
			out, err := runSoftmaxToy(rt.eng, sess, C)
			if err != nil {
				return fmt.Errorf("child softmax C=%d: %w", C, err)
			}
			fmt.Fprintf(os.Stderr, "cudakernel-child softmax C=%d out=%d\n", C, len(out))
		}
	case "matmul":
		sess, err := rt.newCUDASession(filepath.Join(toyDir, matmulToyFile))
		if err != nil {
			return err
		}
		defer sess.Destroy()
		pBase := pvBaseP()
		vBase := pvBaseV()
		for _, C := range matmulCapacities {
			out, err := runPVMatmul(rt.eng, sess, C, pBase, vBase)
			if err != nil {
				return fmt.Errorf("child matmul C=%d: %w", C, err)
			}
			fmt.Fprintf(os.Stderr, "cudakernel-child matmul C=%d out=%d\n", C, len(out))
		}
	default:
		return fmt.Errorf("unknown ncu child mode %q", mode)
	}
	return nil
}

func ncuVersion(ncuPath string) (string, error) {
	cmd := ncuCommand(ncuPath, "--version")
	out, err := cmd.CombinedOutput()
	if err != nil {
		return "", fmt.Errorf("ncu --version: %w (%s)", err, truncateForError(string(out)))
	}
	text := string(out)
	for _, line := range strings.Split(text, "\n") {
		line = strings.TrimSpace(line)
		if strings.Contains(line, "Version") || strings.Contains(line, "2023.") || strings.Contains(line, "2024.") || strings.Contains(line, "2025.") {
			if line != "" {
				return line, nil
			}
		}
	}
	return strings.TrimSpace(text), nil
}

func truncateForError(s string) string {
	const max = 1500
	if len(s) <= max {
		return s
	}
	return s[len(s)-max:]
}

type ncuRecord struct {
	kernel string
	block  string
	grid   string
	values map[string]string
}

func parseNCUCSV(text string, wantLaunches int) ([]ncuLaunch, []string, error) {
	lines := strings.Split(text, "\n")
	colID, colKernel, colBlock, colGrid, colMetric, colValue := -1, -1, -1, -1, -1, -1
	records := map[int]*ncuRecord{}
	order := []int{}
	for _, line := range lines {
		line = strings.TrimSpace(line)
		if line == "" || !strings.HasPrefix(line, "\"") {
			continue
		}
		r, err := csv.NewReader(strings.NewReader(line)).Read()
		if err != nil {
			return nil, nil, fmt.Errorf("parse ncu csv line: %w", err)
		}
		if len(r) > 0 && r[0] == "ID" {
			for i, h := range r {
				switch h {
				case "ID":
					colID = i
				case "Kernel Name":
					colKernel = i
				case "Block Size":
					colBlock = i
				case "Grid Size":
					colGrid = i
				case "Metric Name":
					colMetric = i
				case "Metric Value":
					colValue = i
				}
			}
			continue
		}
		if colID < 0 || colKernel < 0 || colBlock < 0 || colGrid < 0 || colMetric < 0 || colValue < 0 {
			continue
		}
		if len(r) <= maxInt(colID, colKernel, colBlock, colGrid, colMetric, colValue) {
			continue
		}
		id, err := strconv.Atoi(strings.TrimSpace(r[colID]))
		if err != nil {
			continue
		}
		rec := records[id]
		if rec == nil {
			rec = &ncuRecord{values: map[string]string{}}
			records[id] = rec
			order = append(order, id)
		}
		if rec.kernel == "" {
			rec.kernel = r[colKernel]
		}
		if rec.block == "" {
			rec.block = r[colBlock]
		}
		if rec.grid == "" {
			rec.grid = r[colGrid]
		}
		rec.values[strings.TrimSpace(r[colMetric])] = strings.TrimSpace(r[colValue])
	}
	if len(order) != wantLaunches {
		return nil, nil, fmt.Errorf("ncu captured %d launches want %d (ids=%v)\n%s", len(order), wantLaunches, order, truncateForError(text))
	}
	sort.Ints(order)
	launches := make([]ncuLaunch, 0, wantLaunches)
	names := make(map[string]struct{})
	for i, id := range order {
		rec := records[id]
		if id != i {
			return nil, nil, fmt.Errorf("ncu launch ids not contiguous: got %d at index %d", id, i)
		}
		smem, err := parseMetricInt(rec.values["launch__shared_mem_per_block_allocated"])
		if err != nil {
			return nil, nil, fmt.Errorf("launch %d shared mem: %w", id, err)
		}
		regs, err := parseMetricInt(rec.values["launch__registers_per_thread"])
		if err != nil {
			return nil, nil, fmt.Errorf("launch %d registers: %w", id, err)
		}
		if rec.kernel == "" || rec.block == "" || rec.grid == "" {
			return nil, nil, fmt.Errorf("launch %d missing kernel/block/grid", id)
		}
		launches = append(launches, ncuLaunch{
			Launch: id, KernelName: rec.kernel, BlockSize: rec.block, GridSize: rec.grid,
			SharedMemBytes: smem, RegistersPerThread: regs,
		})
		names[rec.kernel] = struct{}{}
	}
	distinct := make([]string, 0, len(names))
	for n := range names {
		distinct = append(distinct, n)
	}
	sort.Strings(distinct)
	return launches, distinct, nil
}

func maxInt(vals ...int) int {
	m := 0
	for _, v := range vals {
		if v > m {
			m = v
		}
	}
	return m
}

func parseMetricInt(s string) (int, error) {
	s = strings.TrimSpace(s)
	s = strings.ReplaceAll(s, ",", "")
	if s == "" {
		return 0, errors.New("empty metric")
	}
	v, err := strconv.ParseInt(s, 10, 64)
	if err != nil {
		return 0, fmt.Errorf("parse %q: %w", s, err)
	}
	return int(v), nil
}

func runNCUCapture(ncuPath, ortLib, toyDir, mode string, caps []int) ([]ncuLaunch, []string, error) {
	exe, err := os.Executable()
	if err != nil {
		return nil, nil, fmt.Errorf("os.Executable: %w", err)
	}
	args := []string{
		"--target-processes", "all",
		"--launch-count", strconv.Itoa(len(caps)),
		"--metrics", strings.Join(ncuMetrics, ","),
		"--csv",
		exe,
		"-ncu-child", mode,
		"-child-ort-lib", ortLib,
		"-child-toy-dir", toyDir,
	}
	cmd := ncuCommand(ncuPath, args...)
	out, err := cmd.CombinedOutput()
	if err != nil {
		return nil, nil, fmt.Errorf("ncu %s: %w (%s)", mode, err, truncateForError(string(out)))
	}
	launches, distinct, err := parseNCUCSV(string(out), len(caps))
	if err != nil {
		return nil, nil, fmt.Errorf("ncu %s parse: %w", mode, err)
	}
	for i := range launches {
		launches[i].Capacity = caps[i]
	}
	return launches, distinct, nil
}

func runNCUEvidence(ncuPath, ortLib, toyDir string) (ncuEvidence, error) {
	version, err := ncuVersion(ncuPath)
	if err != nil {
		return ncuEvidence{}, err
	}
	ev := ncuEvidence{
		Tool: filepath.ToSlash(ncuPath), Version: version,
		Metrics: append([]string(nil), ncuMetrics...),
	}
	softLaunches, softNames, err := runNCUCapture(ncuPath, ortLib, toyDir, "softmax", softmaxCapacities)
	if err != nil {
		return ev, err
	}
	ev.Softmax = ncuSoftmax{Launches: softLaunches, DistinctKernelNames: softNames, AllCaptured: len(softLaunches) == len(softmaxCapacities)}
	mmLaunches, mmNames, err := runNCUCapture(ncuPath, ortLib, toyDir, "matmul", matmulCapacities)
	if err != nil {
		return ev, err
	}
	ev.Matmul = ncuMatmul{Launches: mmLaunches, DistinctKernelNames: mmNames, AllCaptured: len(mmLaunches) == len(matmulCapacities)}
	return ev, nil
}

var _ = sort.Strings
