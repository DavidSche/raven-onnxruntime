//go:build !windows

package vlm

import (
	"os"
	"runtime"
	"strconv"
	"strings"
)

type procMetrics struct {
	WorkingSetBytes uint64
	PrivateBytes    uint64
	PeakWorkingSet  uint64
	HandleCount     uint32
	OK              bool
}

func readProcMetrics() procMetrics {
	var out procMetrics
	if b, err := os.ReadFile("/proc/self/statm"); err == nil {
		fields := strings.Fields(string(b))
		if len(fields) >= 2 {
			if pages, err := strconv.ParseUint(fields[1], 10, 64); err == nil {
				out.WorkingSetBytes = pages * uint64(os.Getpagesize())
				out.OK = true
			}
		}
	}
	var ms runtime.MemStats
	runtime.ReadMemStats(&ms)
	out.PrivateBytes = ms.Sys
	out.PeakWorkingSet = out.WorkingSetBytes
	return out
}
