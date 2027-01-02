//go:build windows

package main

import (
	"fmt"
	"syscall"
	"unsafe"
)

var (
	psapiDLL          = syscall.NewLazyDLL("psapi.dll")
	kernel32DLL       = syscall.NewLazyDLL("kernel32.dll")
	procGetProcessMem = psapiDLL.NewProc("GetProcessMemoryInfo")
	procGetHandleCnt  = kernel32DLL.NewProc("GetProcessHandleCount")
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

func readProcessCounters() (processCounters, error) {
	var c processMemoryCounters
	c.CB = uint32(unsafe.Sizeof(c))
	cur, err := syscall.GetCurrentProcess()
	if err != nil {
		return processCounters{}, fmt.Errorf("GetCurrentProcess: %w", err)
	}
	handle := uintptr(cur)
	r1, _, err := procGetProcessMem.Call(handle, uintptr(unsafe.Pointer(&c)), uintptr(c.CB))
	if r1 == 0 {
		return processCounters{}, fmt.Errorf("GetProcessMemoryInfo: %w", err)
	}
	var handles uint32
	r2, _, err := procGetHandleCnt.Call(handle, uintptr(unsafe.Pointer(&handles)))
	if r2 == 0 {
		return processCounters{}, fmt.Errorf("GetProcessHandleCount: %w", err)
	}
	return processCounters{
		WorkingSetBytes: uint64(c.WorkingSetSize),
		PagefileBytes:   uint64(c.PagefileUsage),
		PageFaultCount:  uint64(c.PageFaultCount),
		HandleCount:     handles,
	}, nil
}
