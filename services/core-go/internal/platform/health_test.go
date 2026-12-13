package platform

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"testing"
	"time"

	"github.com/gin-gonic/gin"
)

func init() {
	gin.SetMode(gin.TestMode)
}

func TestHealthz(t *testing.T) {
	router := gin.New()
	h := NewHealthHandler(nil, time.Second)
	router.GET("/healthz", h.Healthz)

	req := httptest.NewRequest(http.MethodGet, "/healthz", nil)
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)

	if rec.Code != http.StatusOK {
		t.Fatalf("expected 200, got %d", rec.Code)
	}

	var body map[string]any
	if err := json.Unmarshal(rec.Body.Bytes(), &body); err != nil {
		t.Fatalf("invalid json: %v", err)
	}
	if body["status"] != "ok" || body["service"] != "core-go" {
		t.Fatalf("unexpected body: %v", body)
	}
}

func TestReadyzAllHealthy(t *testing.T) {
	router := gin.New()
	h := NewHealthHandler(map[string]ReadinessCheck{
		"mongodb":    func(ctx context.Context) error { return nil },
		"rabbitmq":   func(ctx context.Context) error { return nil },
		"ai-service": func(ctx context.Context) error { return nil },
	}, time.Second)
	router.GET("/readyz", h.Readyz)

	req := httptest.NewRequest(http.MethodGet, "/readyz", nil)
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)

	if rec.Code != http.StatusOK {
		t.Fatalf("expected 200, got %d", rec.Code)
	}
}

func TestReadyzDegraded(t *testing.T) {
	router := gin.New()
	h := NewHealthHandler(map[string]ReadinessCheck{
		"mongodb":    func(ctx context.Context) error { return nil },
		"rabbitmq":   func(ctx context.Context) error { return errors.New("dial tcp refused") },
		"ai-service": func(ctx context.Context) error { return nil },
	}, time.Second)
	router.GET("/readyz", h.Readyz)

	req := httptest.NewRequest(http.MethodGet, "/readyz", nil)
	rec := httptest.NewRecorder()
	router.ServeHTTP(rec, req)

	if rec.Code != http.StatusServiceUnavailable {
		t.Fatalf("expected 503, got %d", rec.Code)
	}
}
