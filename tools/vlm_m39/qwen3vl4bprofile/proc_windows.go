//go:build windows

package main

import (
	"errors"
	"sync"
	"syscall"
	"time"
	"unsafe"
)

type processPeak struct {
	PeakWorkingSetBytes uint64
	PeakPagefileBytes   uint64
	PageFaultCount      uint64
	Samples             int
	OK                  bool
}

type processSampler struct {
	stopCh chan struct{}
	done   chan struct{}
	mu     sync.Mutex
	peak   processPeak
}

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

var (
	psapiDLL      = syscall.NewLazyDLL("psapi.dll")
	psapiMemInfo  = psapiDLL.NewProc("GetProcessMemoryInfo")
	currentHandle = syscall.GetCurrentProcess
)

func readProcessMemory() (processPeak, bool) {
	var out processPeak
	var mc processMemoryCounters
	mc.CB = uint32(unsafe.Sizeof(mc))
	h, err := currentHandle()
	if err != nil {
		return out, false
	}
	r1, _, _ := psapiMemInfo.Call(uintptr(h), uintptr(unsafe.Pointer(&mc)), unsafe.Sizeof(mc))
	if r1 == 0 {
		return out, false
	}
	out.PeakWorkingSetBytes = uint64(mc.PeakWorkingSetSize)
	out.PeakPagefileBytes = uint64(mc.PeakPagefileUsage)
	out.PageFaultCount = uint64(mc.PageFaultCount)
	out.Samples = 1
	out.OK = true
	return out, true
}

func startProcessSampler(intervalMS int) *processSampler {
	if intervalMS <= 0 {
		intervalMS = 100
	}
	s := &processSampler{
		stopCh: make(chan struct{}),
		done:   make(chan struct{}),
	}
	s.sampleOnce()
	go func() {
		defer close(s.done)
		ticker := time.NewTicker(time.Duration(intervalMS) * time.Millisecond)
		defer ticker.Stop()
		for {
			select {
			case <-s.stopCh:
				return
			case <-ticker.C:
				s.sampleOnce()
			}
		}
	}()
	return s
}

func (s *processSampler) sampleOnce() {
	p, ok := readProcessMemory()
	if !ok {
		return
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if !s.peak.OK {
		s.peak.OK = true
	}
	s.peak.Samples++
	if p.PeakWorkingSetBytes > s.peak.PeakWorkingSetBytes {
		s.peak.PeakWorkingSetBytes = p.PeakWorkingSetBytes
	}
	if p.PeakPagefileBytes > s.peak.PeakPagefileBytes {
		s.peak.PeakPagefileBytes = p.PeakPagefileBytes
	}
	if p.PageFaultCount > s.peak.PageFaultCount {
		s.peak.PageFaultCount = p.PageFaultCount
	}
}

func (s *processSampler) stop() (processPeak, error) {
	if s == nil {
		return processPeak{}, errors.New("nil process sampler")
	}
	select {
	case <-s.stopCh:
	default:
		close(s.stopCh)
	}
	select {
	case <-s.done:
	case <-time.After(5 * time.Second):
		return processPeak{}, errors.New("timed out stopping process sampler")
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if !s.peak.OK || s.peak.Samples == 0 {
		return processPeak{}, errors.New("no process memory samples collected")
	}
	return s.peak, nil
}
