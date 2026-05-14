package batcher

// ANTI-VIBE GATE — PIDController
// 1. INVARIANTS: PRD invariant 1: integral clamped to [batchSizeMin, batchSizeMax]
//    BEFORE computing output on every update.
// 2. CRASH SAFETY: If process crashes mid-Update(), lastOutput holds the previous
//    valid batch size. On restart, PID reinitializes with safe defaults (lastOutput=8).
// 3. CONTENTION: Update() is called by a single goroutine (ticker loop, 1/sec).
//    No concurrent access to PID struct. O(1).
// 4. ADVERSARIAL:
//    (a) p99=1000ms, sloTarget=100ms for 300 updates: integral must stay ≤ 64, not 900*delta
//    (b) p99=0ms (below SLO): output must not exceed batchSizeMax=64
//    (c) dt < 1.0s: must return lastOutput unchanged (rate limit enforced)
// 5. OBSERVABILITY: pid_integral_term metric shows integral ∈ [1,64] always.

import (
	"testing"
	"time"
)

// TestAntiWindup_IntegralAlwaysClamped simulates a sustained burst (300 seconds
// of p99=500ms against a 100ms SLO). Without anti-windup, the integral would
// accumulate to ~300 * 400 = 120,000 — far exceeding [1,64].
// With anti-windup, it must stay within [1,64] at all times.
func TestAntiWindup_IntegralAlwaysClamped(t *testing.T) {
	pid := NewPIDController()
	for i := 0; i < 300; i++ {
		pid.lastUpdateAt = time.Now().Add(-2 * time.Second)
		_ = pid.Update(500.0, 100.0)
		if pid.integral < float64(pid.batchSizeMin) || pid.integral > float64(pid.batchSizeMax) {
			t.Errorf("anti-windup violated at iteration %d: integral=%f not in [%d,%d]",
				i, pid.integral, pid.batchSizeMin, pid.batchSizeMax)
		}
	}
}

// TestRateLimit_SubSecondReturnsPrevious verifies that calling Update() before
// 1 second has elapsed returns the cached output without changing state.
func TestRateLimit_SubSecondReturnsPrevious(t *testing.T) {
	pid := NewPIDController()
	pid.lastUpdateAt = time.Now() // stamp "just updated"
	pid.lastOutput = 32
	result := pid.Update(200.0, 100.0)
	if result != 32 {
		t.Errorf("sub-second update must return lastOutput=32, got %d", result)
	}
	if pid.integral != 0 {
		t.Errorf("sub-second update must not modify integral, got %f", pid.integral)
	}
}

// TestOutputBoundsAlwaysClamped verifies batch size stays in [1,64] under
// extreme inputs: very high latency and very low latency.
func TestOutputBoundsAlwaysClamped(t *testing.T) {
	pid := NewPIDController()

	// Extreme high latency — should push toward batchSizeMin
	pid.lastUpdateAt = time.Now().Add(-2 * time.Second)
	result := pid.Update(10000.0, 100.0)
	if result < pid.batchSizeMin || result > pid.batchSizeMax {
		t.Errorf("batch size %d out of bounds [%d,%d] under extreme high latency",
			result, pid.batchSizeMin, pid.batchSizeMax)
	}

	// Extreme low latency — should push toward batchSizeMax
	for i := 0; i < 20; i++ {
		pid.lastUpdateAt = time.Now().Add(-2 * time.Second)
		result = pid.Update(0.0, 100.0)
		if result < pid.batchSizeMin || result > pid.batchSizeMax {
			t.Errorf("batch size %d out of bounds [%d,%d] under extreme low latency",
				result, pid.batchSizeMin, pid.batchSizeMax)
		}
	}
}

// TestRecoveryAfterBurst verifies that after a sustained burst drives the
// batch size to minimum, returning to normal (below-SLO) traffic allows recovery
// within 10 update cycles. This is the load-bearing invariant test.
//
// Why p99=50ms (below SLO, not exactly at SLO):
//
//	When traffic normalizes after a burst, the system is underloaded —
//	p99 drops below the SLO target. This drives error negative, which decreases
//	the integral from its clamped-max (64) toward lower values.
//
//	WITHOUT anti-windup: integral could be ~120,000 after a 5-min burst.
//	At error=-50, each update subtracts only 50*2=100 from integral -> 1200 updates
//	needed before integral reaches zero. That's 1200 seconds (20 minutes) of minimum batch size.
//
//	WITH anti-windup: integral is clamped at 64 max during burst.
//	At error=-50, each update subtracts 50*2=100 -> integral goes negative immediately,
//	clamped to integralMin=1. Meanwhile Kp*(-50) = -25 drives newBatchSize upward.
//	Recovery within 1-2 update cycles.
func TestRecoveryAfterBurst(t *testing.T) {
	pid := NewPIDController()

	// Simulate burst: 60 seconds of high latency (p99=500ms vs SLO=100ms)
	for i := 0; i < 60; i++ {
		pid.lastUpdateAt = time.Now().Add(-2 * time.Second)
		pid.Update(500.0, 100.0)
	}

	// Traffic normalizes: p99 drops below SLO (underloaded after burst).
	// Drive 10 updates at p99=50ms (error = -50ms, below SLO).
	for i := 0; i < 10; i++ {
		pid.lastUpdateAt = time.Now().Add(-2 * time.Second)
		pid.Update(50.0, 100.0) // below SLO -> negative error -> batch size grows
	}

	// With anti-windup, integral was capped at 64 during burst.
	// Negative error drives integral down rapidly; Kp term increases batch size.
	// Without anti-windup: integral ~120,000, Ki term dominates for 20 minutes.
	if pid.lastOutput <= pid.batchSizeMin {
		t.Errorf("PID did not recover from burst within 10 cycles: stuck at min=%d (output=%d). "+
			"Anti-windup may be broken — integral during burst should have been clamped to [1,64].",
			pid.batchSizeMin, pid.lastOutput)
	}
}

// TestIntegralBoundsExposed verifies the Integral() accessor returns
// a value the monitoring system can scrape.
func TestIntegralAccessor(t *testing.T) {
	pid := NewPIDController()
	pid.lastUpdateAt = time.Now().Add(-2 * time.Second)
	pid.Update(200.0, 100.0)
	v := pid.Integral()
	if v < pid.integralMin || v > pid.integralMax {
		t.Errorf("Integral() = %f out of anti-windup bounds", v)
	}
}
