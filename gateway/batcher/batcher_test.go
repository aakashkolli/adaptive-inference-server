package batcher

// ANTI-VIBE GATE — AdaptiveBatcher
// 1. INVARIANTS: PRD invariant 5: channel full -> 503, never blocks caller goroutine.
//    Prohibited pattern: no per-request goroutines (workers are pooled at Start() time).
// 2. CRASH SAFETY: Buffered channel — in-flight items lost on crash, no corruption.
//    Workers exit cleanly via stopCh; pending ResponseCh senders see channel closed.
// 3. CONTENTION: Submit() is O(1) non-blocking. SetBatchSize() holds RWMutex briefly.
//    Under high concurrency: 503 rate rises, worker goroutine count stays constant.
// 4. ADVERSARIAL:
//    (a) 1000 rapid submits to small queue -> many rejected (false), none block
//    (b) SetBatchSize(0) -> clamped to 1
//    (c) SetBatchSize(100) -> clamped to 64
// 5. OBSERVABILITY: batch_fill_rate = actual/target tracks efficiency.

import (
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

func TestBackpressure_SubmitReturnsFalseWhenFull(t *testing.T) {
	// Queue capacity = 2*10 = 20; flood with 200 submits
	b := NewAdaptiveBatcher(nil, 2, 10*time.Millisecond)

	rejected := int64(0)
	var wg sync.WaitGroup
	for i := 0; i < 200; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			req := &BatchRequest{ResponseCh: make(chan BatchResponse, 1)}
			if !b.Submit(req) {
				atomic.AddInt64(&rejected, 1)
			}
		}()
	}
	wg.Wait()

	if rejected == 0 {
		t.Error("expected some 503 rejections under backpressure, got none")
	}
}

func TestSubmit_NeverBlocks(t *testing.T) {
	b := NewAdaptiveBatcher(nil, 1, 10*time.Millisecond)

	done := make(chan struct{})
	go func() {
		// Send 1000 requests without draining — should return immediately each time
		for i := 0; i < 1000; i++ {
			req := &BatchRequest{ResponseCh: make(chan BatchResponse, 1)}
			b.Submit(req) // return value intentionally ignored
		}
		close(done)
	}()

	select {
	case <-done:
		// OK — all submits returned without blocking
	case <-time.After(1 * time.Second):
		t.Error("Submit() blocked — this must never happen (invariant 5)")
	}
}

func TestSetBatchSize_ClampedToMin(t *testing.T) {
	b := NewAdaptiveBatcher(nil, 8, 10*time.Millisecond)
	b.SetBatchSize(0)
	b.mu.RLock()
	sz := b.currentBatchSize
	b.mu.RUnlock()
	if sz < 1 {
		t.Errorf("SetBatchSize(0) should clamp to 1, got %d", sz)
	}
}

func TestSetBatchSize_ClampedToMax(t *testing.T) {
	b := NewAdaptiveBatcher(nil, 8, 10*time.Millisecond)
	b.SetBatchSize(100)
	b.mu.RLock()
	sz := b.currentBatchSize
	b.mu.RUnlock()
	if sz > 64 {
		t.Errorf("SetBatchSize(100) should clamp to 64, got %d", sz)
	}
}

func TestWorkerDispatches_EndToEnd(t *testing.T) {
	dispatched := int64(0)
	mockExec := &mockExecutor{dispatched: &dispatched}

	b := NewAdaptiveBatcher(mockExec, 2, 50*time.Millisecond)
	b.Start(1)
	defer b.Stop()

	responseCh := make(chan BatchResponse, 1)
	req := &BatchRequest{Text: "hello", ResponseCh: responseCh}
	if !b.Submit(req) {
		t.Fatal("Submit should succeed with empty queue")
	}

	select {
	case resp := <-responseCh:
		if resp.Err != nil {
			t.Errorf("unexpected error: %v", resp.Err)
		}
	case <-time.After(2 * time.Second):
		t.Error("timed out waiting for dispatch")
	}
}

func TestSetVariant_StoresNewVariant(t *testing.T) {
	b := NewAdaptiveBatcher(nil, 4, 10*time.Millisecond)
	b.SetVariant("int8")
	if v := b.activeVariant.Load().(string); v != "int8" {
		t.Errorf("expected variant=int8, got %s", v)
	}
}

// mockExecutor records dispatch calls and returns empty responses.
type mockExecutor struct {
	dispatched *int64
}

func (m *mockExecutor) RunBatch(requests []*BatchRequest, variant string) ([]BatchResponse, *HWMetrics, error) {
	atomic.AddInt64(m.dispatched, int64(len(requests)))
	responses := make([]BatchResponse, len(requests))
	return responses, nil, nil
}
