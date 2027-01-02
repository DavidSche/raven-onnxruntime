package main

import (
	"sync"
	"time"
)

type processCounters struct {
	WorkingSetBytes uint64
	PagefileBytes   uint64
	PageFaultCount  uint64
	HandleCount     uint32
}

type processPeak struct {
	Samples             int
	PeakWorkingSetBytes uint64
	PeakPagefileBytes   uint64
}

type processSampler struct {
	intervalMS          int
	stopCh              chan struct{}
	doneCh              chan struct{}
	mu                  sync.Mutex
	peakWorkingSetBytes uint64
	peakPagefileBytes   uint64
	samples             int
}

func newProcessSampler(intervalMS int) *processSampler {
	if intervalMS <= 0 {
		intervalMS = 100
	}
	return &processSampler{
		intervalMS: intervalMS,
		stopCh:     make(chan struct{}),
		doneCh:     make(chan struct{}),
	}
}

func (s *processSampler) start() {
	s.sampleOnce()
	go func() {
		defer close(s.doneCh)
		ticker := time.NewTicker(time.Duration(s.intervalMS) * time.Millisecond)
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
}

func (s *processSampler) sampleOnce() {
	c, err := readProcessCounters()
	if err != nil {
		return
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if c.WorkingSetBytes > s.peakWorkingSetBytes {
		s.peakWorkingSetBytes = c.WorkingSetBytes
	}
	if c.PagefileBytes > s.peakPagefileBytes {
		s.peakPagefileBytes = c.PagefileBytes
	}
	s.samples++
}

func (s *processSampler) stop() processPeak {
	close(s.stopCh)
	<-s.doneCh
	s.sampleOnce()
	s.mu.Lock()
	defer s.mu.Unlock()
	return processPeak{
		Samples:             s.samples,
		PeakWorkingSetBytes: s.peakWorkingSetBytes,
		PeakPagefileBytes:   s.peakPagefileBytes,
	}
}
