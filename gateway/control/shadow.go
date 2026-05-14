// Package control — A/B shadow inference (PRD elite addition).
//
// Shadow inference routes a configurable percentage of requests to a shadow
// model variant in parallel with the primary, then compares outputs to track
// agreement rate. The shadow path is fully async: it never blocks the primary
// response, never returns errors to the client, and its latency is not counted
// toward the p99 SLO. This enables safe online evaluation of INT8 vs FP32
// agreement before committing to a full variant switch.
package control

import (
	"log"
	"math/rand"
	"sync/atomic"
)

// ShadowResult holds the comparison outcome of one shadow inference.
type ShadowResult struct {
	PrimaryClass string
	ShadowClass  string
	Agreed       bool
}

// ShadowRouter dispatches a fraction of requests to a shadow model variant
// for A/B comparison. It is safe for concurrent use.
type ShadowRouter struct {
	// SampleRate is the fraction of requests sent to shadow (0.0–1.0).
	// A value of 0.1 means ~10% of requests are shadowed.
	SampleRate float64

	// ShadowVariant is the variant used for shadow inference (e.g. "int8").
	ShadowVariant string

	// ResultCh receives comparison results. Buffered; drops if consumer is slow.
	ResultCh chan ShadowResult

	// Counters for Prometheus (atomic, no lock needed).
	TotalShadowed atomic.Int64
	TotalAgreed   atomic.Int64

	// inferFn is injected at construction; same signature as ModelSwitcher.InferFunc.
	inferFn func(texts []string, variant string) ([]string, error)
}

// NewShadowRouter creates a ShadowRouter with the given sample rate and shadow variant.
// inferFn is called for shadow inference; it must be non-nil.
func NewShadowRouter(sampleRate float64, shadowVariant string, inferFn func([]string, string) ([]string, error)) *ShadowRouter {
	return &ShadowRouter{
		SampleRate:    sampleRate,
		ShadowVariant: shadowVariant,
		ResultCh:      make(chan ShadowResult, 256),
		inferFn:       inferFn,
	}
}

// MaybeShadow fires an async shadow inference for primaryClass at sampleRate probability.
// It never blocks the caller. texts is the original input batch.
// primaryClasses is what the primary model returned.
func (s *ShadowRouter) MaybeShadow(texts []string, primaryClasses []string) {
	if len(texts) == 0 || rand.Float64() >= s.SampleRate {
		return
	}
	// Fire-and-forget goroutine — does not affect primary response path.
	go func() {
		shadowClasses, err := s.inferFn(texts, s.ShadowVariant)
		if err != nil {
			log.Printf("SHADOW: inference error on %s: %v", s.ShadowVariant, err)
			return
		}
		for i := range texts {
			if i >= len(primaryClasses) || i >= len(shadowClasses) {
				break
			}
			agreed := primaryClasses[i] == shadowClasses[i]
			s.TotalShadowed.Add(1)
			if agreed {
				s.TotalAgreed.Add(1)
			}
			result := ShadowResult{
				PrimaryClass: primaryClasses[i],
				ShadowClass:  shadowClasses[i],
				Agreed:       agreed,
			}
			select {
			case s.ResultCh <- result:
			default:
			}
		}
	}()
}

// AgreementRate returns the fraction of shadowed requests where primary and shadow agreed.
// Returns 1.0 (optimistic) if no requests have been shadowed yet.
func (s *ShadowRouter) AgreementRate() float64 {
	total := s.TotalShadowed.Load()
	if total == 0 {
		return 1.0
	}
	return float64(s.TotalAgreed.Load()) / float64(total)
}
