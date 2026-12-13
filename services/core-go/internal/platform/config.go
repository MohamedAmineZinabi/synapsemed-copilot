package platform

import (
	"os"
	"strconv"
	"strings"
	"time"
)

// Config holds 12-factor configuration for the Go gateway.
type Config struct {
	AppEnv           string
	LogLevel         string
	Port             string
	CORSAllowOrigins []string
	MongoURI         string
	MongoDB          string
	RabbitMQURL      string
	AIServiceURL     string
	JWTSecret        string
	JWTIssuer        string
	JWTTTL           time.Duration
	DemoUserEmail    string
	DemoUserPassword string
	DemoUserRole     string
}

// LoadConfig reads environment variables with safe development defaults.
func LoadConfig() Config {
	ttlMinutes := getEnvInt("JWT_TTL_MINUTES", 60)
	originsRaw := getEnv("CORS_ALLOW_ORIGINS", "http://localhost:5173,http://localhost:3000")
	var origins []string
	for _, o := range strings.Split(originsRaw, ",") {
		if trimmed := strings.TrimSpace(o); trimmed != "" {
			origins = append(origins, trimmed)
		}
	}

	return Config{
		AppEnv:           getEnv("APP_ENV", "development"),
		LogLevel:         getEnv("LOG_LEVEL", "INFO"),
		Port:             getEnv("GATEWAY_PORT", "8080"),
		CORSAllowOrigins: origins,
		MongoURI:         getEnv("MONGO_URI", "mongodb://synapse:synapse_dev_password@mongo:27017/synapsemed?authSource=admin"),
		MongoDB:          getEnv("MONGO_DB", "synapsemed"),
		RabbitMQURL:      getEnv("RABBITMQ_URL", "amqp://synapse:synapse_dev_password@rabbitmq:5672/%2F"),
		AIServiceURL:     strings.TrimRight(getEnv("AI_SERVICE_URL", "http://ai-service:8000"), "/"),
		JWTSecret:        getEnv("JWT_SECRET", "dev-only-change-me-in-production-32bytes-min"),
		JWTIssuer:        getEnv("JWT_ISSUER", "synapsemed-gateway"),
		JWTTTL:           time.Duration(ttlMinutes) * time.Minute,
		DemoUserEmail:    getEnv("DEMO_USER_EMAIL", "clinician@synapsemed.local"),
		DemoUserPassword: getEnv("DEMO_USER_PASSWORD", "demo-password-change-me"),
		DemoUserRole:     getEnv("DEMO_USER_ROLE", "clinician"),
	}
}

func getEnv(key, fallback string) string {
	if val, ok := os.LookupEnv(key); ok && val != "" {
		return val
	}
	return fallback
}

func getEnvInt(key string, fallback int) int {
	val, ok := os.LookupEnv(key)
	if !ok || val == "" {
		return fallback
	}
	parsed, err := strconv.Atoi(val)
	if err != nil {
		return fallback
	}
	return parsed
}
