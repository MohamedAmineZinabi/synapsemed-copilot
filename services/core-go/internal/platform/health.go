package platform

import (
	"context"
	"fmt"
	"net/http"
	"time"

	"github.com/gin-gonic/gin"
	amqp "github.com/rabbitmq/amqp091-go"
	"go.mongodb.org/mongo-driver/mongo"
	"go.mongodb.org/mongo-driver/mongo/readpref"
)

// ComponentStatus reports the health state of a single dependency.
type ComponentStatus struct {
	Status string `json:"status"`
	Detail string `json:"detail,omitempty"`
}

// ReadinessCheck verifies a single dependency and returns an error if unhealthy.
type ReadinessCheck func(ctx context.Context) error

// HealthHandler serves /healthz and /readyz endpoints.
type HealthHandler struct {
	checks  map[string]ReadinessCheck
	timeout time.Duration
}

// NewHealthHandler creates a HealthHandler with the provided dependency checks.
func NewHealthHandler(checks map[string]ReadinessCheck, timeout time.Duration) *HealthHandler {
	return &HealthHandler{
		checks:  checks,
		timeout: timeout,
	}
}

// Healthz handles liveness probes.
func (h *HealthHandler) Healthz(c *gin.Context) {
	c.JSON(http.StatusOK, gin.H{
		"status":  "ok",
		"service": "core-go",
	})
}

// Readyz handles readiness probes across MongoDB, RabbitMQ, and ai-service.
func (h *HealthHandler) Readyz(c *gin.Context) {
	ctx, cancel := context.WithTimeout(c.Request.Context(), h.timeout)
	defer cancel()

	components := make(map[string]ComponentStatus, len(h.checks))
	allOK := true

	for name, fn := range h.checks {
		if err := fn(ctx); err != nil {
			allOK = false
			components[name] = ComponentStatus{
				Status: "error",
				Detail: err.Error(),
			}
		} else {
			components[name] = ComponentStatus{
				Status: "ok",
			}
		}
	}

	code := http.StatusOK
	overall := "ready"
	if !allOK {
		code = http.StatusServiceUnavailable
		overall = "degraded"
	}

	c.JSON(code, gin.H{
		"status":     overall,
		"service":    "core-go",
		"components": components,
	})
}

// MongoPingCheck returns a ReadinessCheck that pings MongoDB.
func MongoPingCheck(client *mongo.Client) ReadinessCheck {
	return func(ctx context.Context) error {
		if client == nil {
			return fmt.Errorf("mongo client not initialized")
		}
		return client.Ping(ctx, readpref.Primary())
	}
}

// RabbitMQCheck returns a ReadinessCheck that verifies AMQP connectivity.
func RabbitMQCheck(rabbitURL string) ReadinessCheck {
	return func(ctx context.Context) error {
		conn, err := amqp.DialConfig(rabbitURL, amqp.Config{
			Dial: amqp.DefaultDial(2 * time.Second),
		})
		if err != nil {
			return err
		}
		return conn.Close()
	}
}

// HTTPHealthCheck returns a ReadinessCheck that GETs a downstream health URL.
func HTTPHealthCheck(client *http.Client, url string) ReadinessCheck {
	return func(ctx context.Context) error {
		req, err := http.NewRequestWithContext(ctx, http.MethodGet, url, nil)
		if err != nil {
			return err
		}
		resp, err := client.Do(req)
		if err != nil {
			return err
		}
		defer resp.Body.Close()
		if resp.StatusCode != http.StatusOK {
			return fmt.Errorf("unexpected status code %d", resp.StatusCode)
		}
		return nil
	}
}
