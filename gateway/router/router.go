// Package router wires the HTTP layer to the adaptive batcher.
// It implements the HTTP handler, the gRPC executor client, and priority lanes.
package router

import (
	"context"
	"encoding/json"
	"io"
	"log"
	"net/http"
	"strings"
	"time"

	"github.com/aakashkolli/adaptive-inference-server/gateway/batcher"
	pb "github.com/aakashkolli/adaptive-inference-server/gateway/proto"
	"google.golang.org/grpc"
	"google.golang.org/grpc/credentials/insecure"
)

// GRPCExecutorClient implements batcher.ExecutorClient backed by the Python executor.
type GRPCExecutorClient struct {
	client pb.InferenceServiceClient
	conn   *grpc.ClientConn
}

// NewGRPCExecutorClient dials the executor and returns a client.
func NewGRPCExecutorClient(addr string) (*GRPCExecutorClient, error) {
	conn, err := grpc.NewClient(addr, grpc.WithTransportCredentials(insecure.NewCredentials()))
	if err != nil {
		return nil, err
	}
	return &GRPCExecutorClient{
		client: pb.NewInferenceServiceClient(conn),
		conn:   conn,
	}, nil
}

// RunBatch sends a batch to the executor and returns per-request responses plus HW metrics.
func (g *GRPCExecutorClient) RunBatch(requests []*batcher.BatchRequest, variant string) ([]batcher.BatchResponse, *batcher.HWMetrics, error) {
	pbReqs := make([]*pb.InferenceRequest, len(requests))
	for i, r := range requests {
		pbReqs[i] = &pb.InferenceRequest{
			RequestId: r.RequestID,
			Text:      r.Text,
			Priority:  r.Priority,
		}
	}

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()

	resp, err := g.client.BatchInfer(ctx, &pb.BatchInferenceRequest{
		Requests:     pbReqs,
		ModelVariant: variant,
	})
	if err != nil {
		return nil, nil, err
	}

	results := make([]batcher.BatchResponse, len(resp.Results))
	for i, r := range resp.Results {
		results[i] = batcher.BatchResponse{
			PredictedClass: r.PredictedClass,
			Confidence:     r.Confidence,
		}
	}

	var hw *batcher.HWMetrics
	if resp.HwMetrics != nil {
		hw = &batcher.HWMetrics{
			MemoryBandwidthGbps: float64(resp.HwMetrics.MemoryBandwidthGbps),
			ComputeUtilPct:      float64(resp.HwMetrics.ComputeUtilizationPct),
			ArithmeticIntensity: float64(resp.HwMetrics.ArithmeticIntensity),
			RooflineRegion:      resp.HwMetrics.RooflineRegion,
			MemoryPressure:      float64(resp.HwMetrics.RelativeMemoryPressure),
			InferenceLatencyMs:  float64(resp.InferenceLatencyMs),
		}
	}

	return results, hw, nil
}

// Close releases the gRPC connection.
func (g *GRPCExecutorClient) Close() {
	if err := g.conn.Close(); err != nil {
		log.Printf("WARN: gRPC close error: %v", err)
	}
}

// InferRequest is the JSON body expected by POST /infer.
type InferRequest struct {
	Text     string `json:"text"`
	Priority int32  `json:"priority"` // 0=normal, 1=high
}

// InferResponse is the JSON response for POST /infer.
type InferResponse struct {
	RequestID      string  `json:"request_id,omitempty"`
	PredictedClass string  `json:"predicted_class"`
	Confidence     float32 `json:"confidence"`
}

// Handler handles POST /infer with priority lane routing.
//
// Priority lanes (PRD M1 elite addition):
//   - priority=1 (HIGH): bypass adaptive batcher -> single-request immediate inference
//   - priority=0 (NORMAL): enter adaptive batcher (PID-controlled batch size)
//
// The high-priority path goes directly to the executor with a 1-element batch.
// This guarantees < max_wait latency for time-sensitive requests at the cost of
// worse batch fill efficiency. High-priority requests still count toward traffic
// analysis so the PID and regime logic see the full request rate.
type Handler struct {
	b    *batcher.AdaptiveBatcher
	exec batcher.ExecutorClient
}

// NewHandler creates a Handler backed by the given batcher and executor client.
// exec is used for the high-priority bypass path.
func NewHandler(b *batcher.AdaptiveBatcher, exec batcher.ExecutorClient) *Handler {
	return &Handler{b: b, exec: exec}
}

// ServeHTTP handles POST /infer.
func (h *Handler) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		http.Error(w, "POST required", http.StatusMethodNotAllowed)
		return
	}

	var req InferRequest
	body, err := io.ReadAll(io.LimitReader(r.Body, 1<<16))
	if err != nil {
		http.Error(w, "failed to read body", http.StatusBadRequest)
		return
	}
	defer r.Body.Close()

	if len(body) > 0 {
		if err := json.Unmarshal(body, &req); err != nil {
			req.Text = r.FormValue("text")
		}
	} else {
		req.Text = r.FormValue("text")
	}

	if strings.TrimSpace(req.Text) == "" {
		http.Error(w, `{"error":"text field required"}`, http.StatusBadRequest)
		return
	}

	reqID := r.Header.Get("X-Request-ID")

	// HIGH priority: bypass batcher -> single-request immediate inference.
	if req.Priority == 1 && h.exec != nil {
		h.serveHighPriority(w, req, reqID)
		return
	}

	// NORMAL priority: adaptive batcher path.
	responseCh := make(chan batcher.BatchResponse, 1)
	bReq := &batcher.BatchRequest{
		Text:       req.Text,
		Priority:   req.Priority,
		RequestID:  reqID,
		ResponseCh: responseCh,
	}

	if !h.b.Submit(bReq) {
		http.Error(w, `{"error":"service overloaded"}`, http.StatusServiceUnavailable)
		return
	}

	select {
	case resp := <-responseCh:
		if resp.Err != nil {
			log.Printf("inference error: %v", resp.Err)
			http.Error(w, `{"error":"inference failed"}`, http.StatusInternalServerError)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(InferResponse{
			RequestID:      reqID,
			PredictedClass: resp.PredictedClass,
			Confidence:     resp.Confidence,
		})

	case <-time.After(10 * time.Second):
		http.Error(w, `{"error":"timeout"}`, http.StatusGatewayTimeout)
	}
}

// serveHighPriority dispatches a single-request batch directly to the executor,
// bypassing the adaptive batcher entirely to minimize latency.
func (h *Handler) serveHighPriority(w http.ResponseWriter, req InferRequest, reqID string) {
	bReq := &batcher.BatchRequest{
		Text:       req.Text,
		Priority:   1,
		RequestID:  reqID,
		ResponseCh: make(chan batcher.BatchResponse, 1),
	}

	variant := h.b.GetVariant()
	responses, hw, err := h.exec.RunBatch([]*batcher.BatchRequest{bReq}, variant)
	if err != nil {
		log.Printf("high-priority inference error: %v", err)
		http.Error(w, `{"error":"inference failed"}`, http.StatusInternalServerError)
		return
	}

	// Forward HW metrics from high-priority path too.
	if hw != nil {
		select {
		case batcher.HWMetricsCh <- *hw:
		default:
		}
	}

	if len(responses) == 0 {
		http.Error(w, `{"error":"empty response"}`, http.StatusInternalServerError)
		return
	}

	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(InferResponse{
		RequestID:      reqID,
		PredictedClass: responses[0].PredictedClass,
		Confidence:     responses[0].Confidence,
	})
}
