package batcher

import (
	"sync"
	"sync/atomic"
	"time"
)

// BatchRequest is a single inference request queued by the HTTP handler.
type BatchRequest struct {
	Text      string
	Priority  int32
	RequestID string
	// ResponseCh is buffered (cap=1) so dispatch never blocks on a slow client.
	ResponseCh chan BatchResponse
}

// BatchResponse carries the result back to the HTTP handler goroutine.
type BatchResponse struct {
	LogitsList     []float32
	PredictedClass string
	Confidence     float32
	Err            error
}

// HWMetrics carries hardware efficiency metrics from the executor for one batch.
// These are emitted per batch (not per request) per PRD invariant 6.
type HWMetrics struct {
	MemoryBandwidthGbps float64
	ComputeUtilPct      float64
	ArithmeticIntensity float64
	RooflineRegion      string
	MemoryPressure      float64
	InferenceLatencyMs  float64
}

// ExecutorClient is the interface the batcher uses to dispatch batches.
// Implemented by the gRPC client in production; swapped for a mock in tests.
type ExecutorClient interface {
	RunBatch(requests []*BatchRequest, variant string) ([]BatchResponse, *HWMetrics, error)
}

// HWMetricsCh is a channel the batcher writes HW metrics into after each dispatch.
// Consumers (main.go) read from it to update Prometheus gauges.
var HWMetricsCh = make(chan HWMetrics, 64)

// FillRateSample is emitted after each dispatch so the caller can track
// how efficiently batches are filled (actual / target).
type FillRateSample struct {
	Actual int
	Target int
}

// AdaptiveBatcher accumulates requests into batches and dispatches them
// to the executor. It uses a channel-based design — no per-request goroutines.
//
// Backpressure: when the queue channel is full, Submit() returns false immediately
// so the HTTP handler can return 503. It never blocks the calling goroutine.
type AdaptiveBatcher struct {
	queue chan *BatchRequest

	mu               sync.RWMutex
	currentBatchSize int
	maxWait          time.Duration

	executor      ExecutorClient
	activeVariant atomic.Value // stores string

	// FillRateCh receives a sample after every batch dispatch.
	// Buffered (cap=64); if the consumer is slow, samples are dropped (non-blocking).
	FillRateCh chan FillRateSample

	stopCh chan struct{}
	wg     sync.WaitGroup
}

// NewAdaptiveBatcher creates a batcher. Channel capacity = 10 × initBatchSize
// (PRD: "backpressure: channel buffer = 10×batch").
func NewAdaptiveBatcher(exec ExecutorClient, initBatchSize int, maxWait time.Duration) *AdaptiveBatcher {
	if initBatchSize < 1 {
		initBatchSize = 1
	}
	b := &AdaptiveBatcher{
		queue:            make(chan *BatchRequest, initBatchSize*10),
		currentBatchSize: initBatchSize,
		maxWait:          maxWait,
		executor:         exec,
		FillRateCh:       make(chan FillRateSample, 64),
		stopCh:           make(chan struct{}),
	}
	b.activeVariant.Store("fp32")
	return b
}

// SetBatchSize updates the target batch size. Called by the PID controller goroutine.
func (b *AdaptiveBatcher) SetBatchSize(size int) {
	if size < 1 {
		size = 1
	}
	if size > 64 {
		size = 64
	}
	b.mu.Lock()
	b.currentBatchSize = size
	b.mu.Unlock()
}

// SetVariant updates the active model variant. Called by the model switcher.
func (b *AdaptiveBatcher) SetVariant(variant string) {
	b.activeVariant.Store(variant)
}

// GetVariant returns the current active model variant.
func (b *AdaptiveBatcher) GetVariant() string {
	return b.activeVariant.Load().(string)
}

// Submit enqueues a request. Returns true if accepted, false (503) if queue is full.
// Uses a non-blocking select — never blocks the HTTP handler goroutine.
func (b *AdaptiveBatcher) Submit(req *BatchRequest) bool {
	select {
	case b.queue <- req:
		return true
	default:
		return false // caller must return 503
	}
}

// Start launches numWorkers worker goroutines. Each worker independently
// collects a batch and dispatches it. No per-request goroutines are created.
func (b *AdaptiveBatcher) Start(numWorkers int) {
	for i := 0; i < numWorkers; i++ {
		b.wg.Add(1)
		go b.worker()
	}
}

// Stop signals workers to exit and waits for them to drain. Idempotent.
func (b *AdaptiveBatcher) Stop() {
	// Guard against double-close in tests that call Stop() manually before cleanup.
	b.mu.Lock()
	select {
	case <-b.stopCh:
		// already closed
		b.mu.Unlock()
		b.wg.Wait()
		return
	default:
		close(b.stopCh)
	}
	b.mu.Unlock()
	b.wg.Wait()
}

func (b *AdaptiveBatcher) worker() {
	defer b.wg.Done()
	for {
		batch := b.collectBatch()
		if batch == nil {
			return // stop signal
		}
		if len(batch) == 0 {
			continue
		}
		b.dispatch(batch)
	}
}

// collectBatch gathers up to currentBatchSize requests, waiting at most maxWait.
// Returns nil on stop signal.
func (b *AdaptiveBatcher) collectBatch() []*BatchRequest {
	b.mu.RLock()
	target := b.currentBatchSize
	b.mu.RUnlock()

	batch := make([]*BatchRequest, 0, target)
	deadline := time.Now().Add(b.maxWait)

	for len(batch) < target {
		remaining := time.Until(deadline)
		if remaining <= 0 {
			break
		}
		select {
		case req, ok := <-b.queue:
			if !ok {
				return nil
			}
			batch = append(batch, req)
		case <-time.After(remaining):
			return batch
		case <-b.stopCh:
			return nil
		}
	}
	return batch
}

func (b *AdaptiveBatcher) dispatch(batch []*BatchRequest) {
	b.mu.RLock()
	target := b.currentBatchSize
	b.mu.RUnlock()

	// Emit fill rate sample non-blocking — drop if consumer is slow.
	sample := FillRateSample{Actual: len(batch), Target: target}
	select {
	case b.FillRateCh <- sample:
	default:
	}

	if b.executor == nil {
		for _, req := range batch {
			req.ResponseCh <- BatchResponse{}
		}
		return
	}

	variant := b.activeVariant.Load().(string)
	responses, hw, err := b.executor.RunBatch(batch, variant)

	// Forward HW metrics to the observability pipeline (non-blocking).
	if hw != nil {
		select {
		case HWMetricsCh <- *hw:
		default:
		}
	}

	for i, req := range batch {
		if err != nil {
			req.ResponseCh <- BatchResponse{Err: err}
		} else if i < len(responses) {
			req.ResponseCh <- responses[i]
		} else {
			req.ResponseCh <- BatchResponse{Err: nil}
		}
	}
}
