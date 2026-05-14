package batcher

import (
	"math"
	"time"
)

// PIDController adjusts batch size to maintain p99 latency at the SLO target.
//
// Tuning rationale (from PRD.md):
//
//	Kp = 0.5: A 50ms deviation adjusts batch size by ~25. Responsive but not oscillating.
//	Ki = 0.1: Corrects sustained deviation Kp alone cannot fix. Small prevents windup.
//	Kd = 0.05: Dampens response when error is decreasing; prevents post-burst overshoot.
//
// Anti-windup bounds = [1, 64] (batch size limits):
//
//	Without clamping: after a 5-minute burst integral = 5*60*error/sec.
//	Even after traffic normalizes, integral keeps batch size at minimum for minutes.
//	With clamping: recovery happens within 2-3 update cycles (2-3 seconds).
type PIDController struct {
	Kp float64
	Ki float64
	Kd float64

	// Anti-windup bounds — MANDATORY. Without these the system oscillates.
	integralMin float64
	integralMax float64

	integral     float64
	lastError    float64
	lastOutput   int
	lastUpdateAt time.Time

	batchSizeMin int
	batchSizeMax int
}

// NewPIDController returns a PID controller with empirically tuned gains.
func NewPIDController() *PIDController {
	return &PIDController{
		Kp:           0.5,
		Ki:           0.1,
		Kd:           0.05,
		integralMin:  1.0,
		integralMax:  64.0,
		batchSizeMin: 1,
		batchSizeMax: 64,
		lastOutput:   8,
	}
}

// Update computes the new batch size given the observed p99 latency.
//
// Rate-limited to once per second: per-request calls amplify noise, not signal.
//
// ORDERING IS MANDATORY:
//  1. Accumulate integral
//  2. Clamp integral (anti-windup) — BEFORE computing output
//  3. Compute PID output
//  4. Clamp output to batch size bounds
func (p *PIDController) Update(p99LatencyMs, sloTargetMs float64) int {
	now := time.Now()
	dt := now.Sub(p.lastUpdateAt).Seconds()

	// Rate limit: update at most once per second.
	if dt < 1.0 {
		return p.lastOutput
	}

	// Positive error = latency exceeds SLO = reduce batch size.
	errVal := p99LatencyMs - sloTargetMs

	// Step 1: accumulate
	p.integral += errVal * dt

	// Step 2: anti-windup clamp BEFORE output — this is the load-bearing requirement.
	// Clamping only the output would still let the integral accumulate without bound.
	p.integral = math.Max(p.integralMin, math.Min(p.integralMax, p.integral))

	// Step 3: compute PID output
	derivative := (errVal - p.lastError) / dt
	adjustment := p.Kp*errVal + p.Ki*p.integral + p.Kd*derivative

	// Positive adjustment -> latency too high → reduce batch size.
	newBatchSize := p.lastOutput - int(math.Round(adjustment))

	// Step 4: clamp output
	if newBatchSize < p.batchSizeMin {
		newBatchSize = p.batchSizeMin
	}
	if newBatchSize > p.batchSizeMax {
		newBatchSize = p.batchSizeMax
	}

	p.lastError = errVal
	p.lastUpdateAt = now
	p.lastOutput = newBatchSize

	return newBatchSize
}

// Integral returns the current integral term (for metrics / observability).
func (p *PIDController) Integral() float64 { return p.integral }

// LastOutput returns the most recent batch size output (for metrics).
func (p *PIDController) LastOutput() int { return p.lastOutput }
