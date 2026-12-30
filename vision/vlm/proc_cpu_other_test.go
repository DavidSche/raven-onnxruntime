//go:build !windows

package vlm

import (
	"os"
	"strconv"
	"strings"
	"time"
)

// readCPUTimes is a best-effort Linux/POSIX fallback for the benchmark-only
// CPU utilization sampler. On Linux /proc/self/stat reports process jiffies at
// the standard 100 Hz ticks and /proc/stat reports aggregate system jiffies.
func readCPUTimes() cpuTimes {
	var out cpuTimes
	if b, err := os.ReadFile("/proc/self/stat"); err == nil {
		// comm may contain spaces/parentheses; split after the last ')'.
		s := string(b)
		if i := strings.LastIndexByte(s, ')'); i >= 0 && i+2 < len(s) {
			fields := strings.Fields(s[i+2:])
			// After comm: state(0) ppid(1) pgrp(2) session(3) tty_nr(4)
			// tpgid(5) flags(6) minflt(7) cminflt(8) majflt(9) cmajflt(10)
			// utime(11) stime(12)
			if len(fields) > 12 {
				u, e1 := strconv.ParseInt(fields[11], 10, 64)
				k, e2 := strconv.ParseInt(fields[12], 10, 64)
				if e1 == nil && e2 == nil {
					out.Process = time.Duration(u+k) * (10 * time.Millisecond)
				}
			}
		}
	}
	if b, err := os.ReadFile("/proc/stat"); err == nil {
		lines := strings.Split(string(b), "\n")
		if len(lines) > 0 && strings.HasPrefix(lines[0], "cpu ") {
			fields := strings.Fields(lines[0])[1:]
			var vals []int64
			for _, f := range fields {
				v, err := strconv.ParseInt(f, 10, 64)
				if err != nil {
					vals = nil
					break
				}
				vals = append(vals, v)
			}
			// user nice system idle iowait irq softirq steal guest guest_nice
			if len(vals) >= 4 {
				idle := vals[3]
				if len(vals) >= 5 {
					idle += vals[4]
				}
				total := int64(0)
				for i, v := range vals {
					if i >= 8 { // guest/guest_nice already included in user/nice
						break
					}
					total += v
				}
				out.SystemIdle = time.Duration(idle) * (10 * time.Millisecond)
				out.SystemTotal = time.Duration(total) * (10 * time.Millisecond)
			}
		}
	}
	out.OK = true
	return out
}
