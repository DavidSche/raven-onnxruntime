//go:build windows

package vlm

import (
	"syscall"
	"unsafe"
)

type processMemoryCounters struct {
	CB                         uint32
	PageFaultCount             uint32
	PeakWorkingSetSize         uintptr
	WorkingSetSize             uintptr
	QuotaPeakPagedPoolUsage    uintptr
	QuotaPagedPoolUsage        uintptr
	QuotaPeakNonPagedPoolUsage uintptr
	QuotaNonPagedPoolUsage     uintptr
	PagefileUsage              uintptr
	PeakPagefileUsage          uintptr
}

type procMetrics struct {
	WorkingSetBytes uint64
	PrivateBytes    uint64
	PeakWorkingSet  uint64
	HandleCount     uint32
	OK              bool
}

var (
	benchPSAPI      = syscall.NewLazyDLL("psapi.dll")
	benchKernel32   = syscall.NewLazyDLL("kernel32.dll")
	benchGetMemInfo = benchPSAPI.NewProc("GetProcessMemoryInfo")
	benchGetHandles = benchKernel32.NewProc("GetProcessHandleCount")
)

func readProcMetrics() procMetrics {
	var out procMetrics
	h, err := syscall.GetCurrentProcess()
	if err != nil {
		return out
	}
	var mc processMemoryCounters
	mc.CB = uint32(unsafe.Sizeof(mc))
	r1, _, _ := benchGetMemInfo.Call(uintptr(h), uintptr(unsafe.Pointer(&mc)), unsafe.Sizeof(mc))
	if r1 == 0 {
		return out
	}
	var handles uint32
	_, _, _ = benchGetHandles.Call(uintptr(h), uintptr(unsafe.Pointer(&handles)))
	out.WorkingSetBytes = uint64(mc.WorkingSetSize)
	out.PrivateBytes = uint64(mc.PagefileUsage)
	out.PeakWorkingSet = uint64(mc.PeakWorkingSetSize)
	out.HandleCount = handles
	out.OK = true
	return out
}
