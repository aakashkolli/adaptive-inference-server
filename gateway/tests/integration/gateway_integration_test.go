// Package integration tests the gateway stack in-process with a mock executor.
//
// These tests compose the real batcher, PID controller, traffic analyzer,
// latency tracker, and HTTP handler — only the gRPC executor is replaced by
// a mock. This validates the full request flow without requiring Docker.
//
// Run: go test ./gateway/tests/integration/... -v -race
package integration

import (
	"bytes"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/aakashkolli/adaptive-inference-server/gateway/batcher"
	"github.com/aakashkolli/adaptive-inference-server/gateway/control"
	"github.com/aakashkolli/adaptive-inference-server/gateway/latency"
	"github.com/aakashkolli/adaptive-inference-server/gateway/router"
)

// mockExec is a test double for the gRPC executor client.
type mockExec struct {
	mu        sync.Mutex
	responses map[string]string // text -> predicted_class
	callCount atomic.Int64
	latencyMs int // artificial delay to simulate inference time
}

func (m *mockExec) RunBatch(requests []*batcher.BatchRequest, variant string) ([]batcher.BatchResponse, *batcher.HWMetrics, error) {
	m.callCount.Add(1)
	if m.latencyMs > 0 {
		time.Sleep(time.Duration(m.latencyMs) * time.Millisecond)
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	responses := make([]batcher.BatchResponse, len(requests))
	for i, req := range requests {
		cls := "positive"
		if m.responses != nil {
			if c, ok := m.responses[req.Text]; ok {
				cls = c
			}
		}
		responses[i] = batcher.BatchResponse{PredictedClass: cls, Confidence: 0.9}
	}
	hw := &batcher.HWMetrics{
		MemoryBandwidthGbps: 42.0,
		ComputeUtilPct:      65.0,
		ArithmeticIntensity: 15.6,
		RooflineRegion:      "memory_bound",
		MemoryPressure:      1.0,
		InferenceLatencyMs:  float64(m.latencyMs),
	}
	return responses, hw, nil
}

// buildTestServer composes the gateway stack and returns an httptest.Server.
func buildTestServer(exec batcher.ExecutorClient) (*httptest.Server, *batcher.AdaptiveBatcher, *latency.Tracker, func()) {
	b := batcher.NewAdaptiveBatcher(exec, 4, 10*time.Millisecond)
	b.Start(2)

	lat := latency.NewTracker(500)
	h := router.NewHandler(b, exec)

	mux := http.NewServeMux()
	mux.HandleFunc("/infer", func(w http.ResponseWriter, r *http.Request) {
		start := time.Now()
		rw := &captureWriter{ResponseWriter: w, status: http.StatusOK}
		h.ServeHTTP(rw, r)
		lat.Record(float64(time.Since(start).Milliseconds()))
	})
	mux.HandleFunc("/health", func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte(`{"status":"ok"}`))
	})

	srv := httptest.NewServer(mux)
	cleanup := func() {
		srv.Close()
		b.Stop()
	}
	return srv, b, lat, cleanup
}

type captureWriter struct {
	http.ResponseWriter
	status int
}

func (c *captureWriter) WriteHeader(code int) {
	c.status = code
	c.ResponseWriter.WriteHeader(code)
}

// --- Tests ---

func TestHealth_ReturnsOK(t *testing.T) {
	exec := &mockExec{}
	srv, _, _, cleanup := buildTestServer(exec)
	defer cleanup()

	resp, err := http.Get(srv.URL + "/health")
	if err != nil {
		t.Fatalf("health check failed: %v", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Errorf("expected 200, got %d", resp.StatusCode)
	}
}

func TestInfer_NormalPriority_ReturnsClass(t *testing.T) {
	exec := &mockExec{responses: map[string]string{"great movie": "positive"}}
	srv, _, _, cleanup := buildTestServer(exec)
	defer cleanup()

	body := `{"text":"great movie","priority":0}`
	resp, err := http.Post(srv.URL+"/infer", "application/json", strings.NewReader(body))
	if err != nil {
		t.Fatalf("POST /infer failed: %v", err)
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		t.Errorf("expected 200, got %d", resp.StatusCode)
	}

	var result struct {
		PredictedClass string  `json:"predicted_class"`
		Confidence     float32 `json:"confidence"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&result); err != nil {
		t.Fatalf("failed to decode response: %v", err)
	}
	if result.PredictedClass != "positive" {
		t.Errorf("expected positive, got %s", result.PredictedClass)
	}
	if result.Confidence <= 0 {
		t.Errorf("expected positive confidence, got %f", result.Confidence)
	}
}

func TestInfer_HighPriority_BypassesBatcher(t *testing.T) {
	// High-priority requests go directly to exec.RunBatch with a 1-element batch,
	// bypassing the adaptive batcher's accumulation window.
	exec := &mockExec{}
	srv, b, _, cleanup := buildTestServer(exec)
	defer cleanup()

	// Stop batcher workers so normal requests would block — high priority must still work.
	b.Stop()

	body := `{"text":"urgent request","priority":1}`
	resp, err := http.Post(srv.URL+"/infer", "application/json", strings.NewReader(body))
	if err != nil {
		t.Fatalf("POST /infer (high priority) failed: %v", err)
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		t.Errorf("high-priority request should succeed even with batcher stopped, got %d", resp.StatusCode)
	}
}

func TestInfer_MissingText_Returns400(t *testing.T) {
	exec := &mockExec{}
	srv, _, _, cleanup := buildTestServer(exec)
	defer cleanup()

	resp, err := http.Post(srv.URL+"/infer", "application/json", bytes.NewBufferString(`{"text":""}`))
	if err != nil {
		t.Fatalf("POST failed: %v", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusBadRequest {
		t.Errorf("empty text should return 400, got %d", resp.StatusCode)
	}
}

func TestInfer_Backpressure_Returns503(t *testing.T) {
	// Use a slow executor and tiny batch to saturate the queue.
	exec := &mockExec{latencyMs: 200}
	b := batcher.NewAdaptiveBatcher(exec, 1, 10*time.Millisecond)
	b.Start(1)
	defer b.Stop()

	lat := latency.NewTracker(100)
	h := router.NewHandler(b, exec)
	mux := http.NewServeMux()
	mux.HandleFunc("/infer", func(w http.ResponseWriter, r *http.Request) {
		start := time.Now()
		rw := &captureWriter{ResponseWriter: w, status: http.StatusOK}
		h.ServeHTTP(rw, r)
		lat.Record(float64(time.Since(start).Milliseconds()))
	})
	srv := httptest.NewServer(mux)
	defer srv.Close()

	var got503 atomic.Bool
	var wg sync.WaitGroup
	for i := 0; i < 50; i++ {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			body := fmt.Sprintf(`{"text":"test %d","priority":0}`, i)
			resp, err := http.Post(srv.URL+"/infer", "application/json", strings.NewReader(body))
			if err != nil {
				return
			}
			defer resp.Body.Close()
			if resp.StatusCode == http.StatusServiceUnavailable {
				got503.Store(true)
			}
		}(i)
	}
	wg.Wait()

	if !got503.Load() {
		t.Error("expected at least one 503 under saturation; backpressure not triggered")
	}
}

func TestInfer_GetMethodRejected(t *testing.T) {
	exec := &mockExec{}
	srv, _, _, cleanup := buildTestServer(exec)
	defer cleanup()

	resp, err := http.Get(srv.URL + "/infer")
	if err != nil {
		t.Fatalf("GET failed: %v", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusMethodNotAllowed {
		t.Errorf("GET /infer should return 405, got %d", resp.StatusCode)
	}
}

func TestLatencyTracker_RecordsRequestLatency(t *testing.T) {
	exec := &mockExec{latencyMs: 5}
	srv, _, lat, cleanup := buildTestServer(exec)
	defer cleanup()

	body := `{"text":"latency test","priority":0}`
	resp, err := http.Post(srv.URL+"/infer", "application/json", strings.NewReader(body))
	if err != nil {
		t.Fatalf("POST failed: %v", err)
	}
	defer resp.Body.Close()

	// Give tracker a moment to record
	time.Sleep(50 * time.Millisecond)
	if lat.Count() == 0 {
		t.Error("latency tracker should have at least one sample after a request")
	}
}

func TestTrafficAnalyzer_OnRequest_UpdatesRegime(t *testing.T) {
	ta := control.NewTrafficAnalyzer()
	// Rapid fire to push EMA rate up
	for i := 0; i < 20; i++ {
		ta.OnRequest()
		time.Sleep(200 * time.Microsecond)
	}
	if ta.EMARate() <= 0 {
		t.Error("EMARate should be positive after requests")
	}
}

func TestModelSwitcher_SwitchAndRecover(t *testing.T) {
	gpu4GB := uint64(4 * 1024 * 1024 * 1024)
	ms := control.NewModelSwitcher(gpu4GB, nil)

	if err := ms.Switch("int8"); err != nil {
		t.Fatalf("switch to int8 failed: %v", err)
	}
	if ms.ActiveVariant() != "int8" {
		t.Errorf("expected int8, got %s", ms.ActiveVariant())
	}

	if err := ms.Switch("fp32"); err != nil {
		t.Fatalf("switch back to fp32 failed: %v", err)
	}
	if ms.ActiveVariant() != "fp32" {
		t.Errorf("expected fp32, got %s", ms.ActiveVariant())
	}
}
