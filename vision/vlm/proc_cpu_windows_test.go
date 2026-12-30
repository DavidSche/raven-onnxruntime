//go:build windows

package vlm

import (
	"syscall"
	"time"
	"unsafe"
)

type cpuTimes struct {
	Process     time.Duration
	SystemTotal time.Duration
	SystemIdle  time.Duration
	OK          bool
}

var (
	benchGetProcessTimes = benchKernel32.NewProc("GetProcessTimes")
	benchGetSystemTimes  = benchKernel32.NewProc("GetSystemTimes")
)

func filetimeDuration(ft syscall.Filetime) time.Duration {
	// GetProcessTimes/GetSystemTimes return elapsed FILETIME durations, not
	// absolute timestamps. syscall.Filetime.Nanoseconds assumes an absolute
	// 1601-based timestamp and would underflow for elapsed durations, so read
	// the raw 100-ns ticks directly.
	ticks := int64(ft.HighDateTime)<<32 | int64(ft.LowDateTime)
	return time.Duration(ticks * 100)
}

func readCPUTimes() cpuTimes {
	var out cpuTimes
	h, err := syscall.GetCurrentProcess()
	if err != nil {
		return out
	}
	var creation, exit, kernel, user syscall.Filetime
	r1, _, _ := benchGetProcessTimes.Call(
		uintptr(h),
		uintptr(unsafe.Pointer(&creation)),
		uintptr(unsafe.Pointer(&exit)),
		uintptr(unsafe.Pointer(&kernel)),
		uintptr(unsafe.Pointer(&user)),
	)
	if r1 == 0 {
		return out
	}
	out.Process = filetimeDuration(kernel) + filetimeDuration(user)

	var idle, sysKernel, sysUser syscall.Filetime
	r2, _, _ := benchGetSystemTimes.Call(
		uintptr(unsafe.Pointer(&idle)),
		uintptr(unsafe.Pointer(&sysKernel)),
		uintptr(unsafe.Pointer(&sysUser)),
	)
	if r2 != 0 {
		out.SystemIdle = filetimeDuration(idle)
		// On Windows GetSystemTimes kernel time includes idle time.
		out.SystemTotal = filetimeDuration(sysKernel) + filetimeDuration(sysUser)
	}
	out.OK = r1 != 0 && r2 != 0
	return out
}
