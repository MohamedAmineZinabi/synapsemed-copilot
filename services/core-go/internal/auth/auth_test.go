package auth

import (
	"bytes"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"
	"time"

	"github.com/gin-gonic/gin"
)

func init() {
	gin.SetMode(gin.TestMode)
}

func setupAuthRouter() *gin.Engine {
	tm := NewTokenManager("test-secret-32-bytes-minimum-key", "synapsemed-test", 15*time.Minute)
	h := NewHandler(tm, DemoUser{
		ID:       "user-demo-1",
		Email:    "clinician@synapsemed.local",
		Password: "demo-password-change-me",
		Role:     "clinician",
	})

	r := gin.New()
	api := r.Group("/api/auth")
	api.POST("/login", h.Login)
	api.GET("/me", RequireAuth(tm), h.Me)
	return r
}

func TestAuthLoginAndMeFlow(t *testing.T) {
	r := setupAuthRouter()

	// 1. /api/auth/me without token -> 401
	reqUnauth := httptest.NewRequest(http.MethodGet, "/api/auth/me", nil)
	recUnauth := httptest.NewRecorder()
	r.ServeHTTP(recUnauth, reqUnauth)
	if recUnauth.Code != http.StatusUnauthorized {
		t.Fatalf("expected 401 without token, got %d", recUnauth.Code)
	}

	// 2. /api/auth/login with bad password -> 401
	badPayload := []byte(`{"email":"clinician@synapsemed.local","password":"wrong"}`)
	reqBad := httptest.NewRequest(http.MethodPost, "/api/auth/login", bytes.NewReader(badPayload))
	reqBad.Header.Set("Content-Type", "application/json")
	recBad := httptest.NewRecorder()
	r.ServeHTTP(recBad, reqBad)
	if recBad.Code != http.StatusUnauthorized {
		t.Fatalf("expected 401 on bad password, got %d", recBad.Code)
	}

	// 3. /api/auth/login with valid credentials -> 200 + token
	goodPayload := []byte(`{"email":"clinician@synapsemed.local","password":"demo-password-change-me"}`)
	reqLogin := httptest.NewRequest(http.MethodPost, "/api/auth/login", bytes.NewReader(goodPayload))
	reqLogin.Header.Set("Content-Type", "application/json")
	recLogin := httptest.NewRecorder()
	r.ServeHTTP(recLogin, reqLogin)
	if recLogin.Code != http.StatusOK {
		t.Fatalf("expected 200 on login, got %d: %s", recLogin.Code, recLogin.Body.String())
	}

	var loginResp struct {
		AccessToken string `json:"access_token"`
		TokenType   string `json:"token_type"`
	}
	if err := json.Unmarshal(recLogin.Body.Bytes(), &loginResp); err != nil {
		t.Fatalf("failed to decode login response: %v", err)
	}
	if loginResp.AccessToken == "" || loginResp.TokenType != "Bearer" {
		t.Fatalf("unexpected login response: %+v", loginResp)
	}

	// 4. /api/auth/me with valid Bearer token -> 200
	reqMe := httptest.NewRequest(http.MethodGet, "/api/auth/me", nil)
	reqMe.Header.Set("Authorization", "Bearer "+loginResp.AccessToken)
	recMe := httptest.NewRecorder()
	r.ServeHTTP(recMe, reqMe)
	if recMe.Code != http.StatusOK {
		t.Fatalf("expected 200 on /me, got %d: %s", recMe.Code, recMe.Body.String())
	}

	var meResp map[string]string
	if err := json.Unmarshal(recMe.Body.Bytes(), &meResp); err != nil {
		t.Fatalf("failed to decode /me response: %v", err)
	}
	if meResp["email"] != "clinician@synapsemed.local" || meResp["role"] != "clinician" {
		t.Fatalf("unexpected /me body: %v", meResp)
	}
}
