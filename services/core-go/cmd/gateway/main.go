package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"log/slog"
	"net/http"
	"os"
	"os/signal"
	"syscall"
	"time"

	"github.com/gin-gonic/gin"
	"github.com/synapsemed/core-go/internal/auth"
	"github.com/synapsemed/core-go/internal/platform"
	"go.mongodb.org/mongo-driver/mongo"
	"go.mongodb.org/mongo-driver/mongo/options"
)

func main() {
	healthcheck := flag.Bool("healthcheck", false, "run HTTP liveness check against local gateway and exit")
	flag.Parse()

	cfg := platform.LoadConfig()

	if *healthcheck {
		os.Exit(runHealthcheck(cfg.Port))
	}

	logger := platform.NewLogger(cfg.LogLevel)
	slog.SetDefault(logger)

	if cfg.AppEnv == "production" {
		gin.SetMode(gin.ReleaseMode)
	}

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	mongoClient, err := mongo.Connect(ctx, options.Client().ApplyURI(cfg.MongoURI))
	cancel()
	if err != nil {
		logger.Error("failed to create mongo client", "error", err)
		os.Exit(1)
	}
	defer func() {
		disconnectCtx, disconnectCancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer disconnectCancel()
		if err := mongoClient.Disconnect(disconnectCtx); err != nil {
			logger.Warn("mongo disconnect error", "error", err)
		}
	}()

	httpClient := &http.Client{Timeout: 3 * time.Second}

	healthHandler := platform.NewHealthHandler(map[string]platform.ReadinessCheck{
		"mongodb":    platform.MongoPingCheck(mongoClient),
		"rabbitmq":   platform.RabbitMQCheck(cfg.RabbitMQURL),
		"ai-service": platform.HTTPHealthCheck(httpClient, cfg.AIServiceURL+"/health"),
	}, 3*time.Second)

	tokenManager := auth.NewTokenManager(cfg.JWTSecret, cfg.JWTIssuer, cfg.JWTTTL)
	authHandler := auth.NewHandler(tokenManager, auth.DemoUser{
		ID:       "user-demo-1",
		Email:    cfg.DemoUserEmail,
		Password: cfg.DemoUserPassword,
		Role:     cfg.DemoUserRole,
	})

	router := gin.New()
	router.Use(gin.Recovery())
	router.Use(requestLogger(logger))
	router.Use(platform.CORSMiddleware(cfg.CORSAllowOrigins))

	router.GET("/healthz", healthHandler.Healthz)
	router.GET("/readyz", healthHandler.Readyz)

	api := router.Group("/api")
	{
		authGroup := api.Group("/auth")
		authGroup.POST("/login", authHandler.Login)
		authGroup.GET("/me", auth.RequireAuth(tokenManager), authHandler.Me)
	}

	srv := &http.Server{
		Addr:              ":" + cfg.Port,
		Handler:           router,
		ReadHeaderTimeout: 10 * time.Second,
	}

	go func() {
		logger.Info("starting core-go gateway", "port", cfg.Port, "env", cfg.AppEnv)
		if err := srv.ListenAndServe(); err != nil && !errors.Is(err, http.ErrServerClosed) {
			logger.Error("server listen error", "error", err)
			os.Exit(1)
		}
	}()

	stop := make(chan os.Signal, 1)
	signal.Notify(stop, syscall.SIGINT, syscall.SIGTERM)
	sig := <-stop
	logger.Info("shutdown signal received", "signal", sig.String())

	shutdownCtx, shutdownCancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer shutdownCancel()
	if err := srv.Shutdown(shutdownCtx); err != nil {
		logger.Error("graceful shutdown failed", "error", err)
		os.Exit(1)
	}
	logger.Info("core-go gateway stopped cleanly")
}

func requestLogger(logger *slog.Logger) gin.HandlerFunc {
	return func(c *gin.Context) {
		start := time.Now()
		c.Next()
		logger.Info("http_request",
			"method", c.Request.Method,
			"path", c.Request.URL.Path,
			"status", c.Writer.Status(),
			"duration_ms", time.Since(start).Milliseconds(),
		)
	}
}

func runHealthcheck(port string) int {
	client := &http.Client{Timeout: 2 * time.Second}
	resp, err := client.Get(fmt.Sprintf("http://127.0.0.1:%s/healthz", port))
	if err != nil {
		return 1
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return 1
	}
	return 0
}
