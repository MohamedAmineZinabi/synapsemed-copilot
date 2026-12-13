package auth

import (
	"crypto/subtle"
	"net/http"
	"strings"

	"github.com/gin-gonic/gin"
)

const claimsContextKey = "auth_claims"

// DemoUser defines the seeded development user for Day 1 auth stub.
type DemoUser struct {
	ID       string
	Email    string
	Password string
	Role     string
}

// Handler serves /api/auth/login and /api/auth/me.
type Handler struct {
	tokens   *TokenManager
	demoUser DemoUser
}

// NewHandler creates an auth Handler.
func NewHandler(tokens *TokenManager, demoUser DemoUser) *Handler {
	return &Handler{
		tokens:   tokens,
		demoUser: demoUser,
	}
}

type loginRequest struct {
	Email    string `json:"email" binding:"required,email"`
	Password string `json:"password" binding:"required"`
}

// Login validates credentials against the seeded demo user and returns a JWT.
func (h *Handler) Login(c *gin.Context) {
	var req loginRequest
	if err := c.ShouldBindJSON(&req); err != nil {
		c.JSON(http.StatusBadRequest, gin.H{"error": "invalid login payload"})
		return
	}

	emailMatch := strings.EqualFold(strings.TrimSpace(req.Email), h.demoUser.Email)
	passMatch := subtle.ConstantTimeCompare([]byte(req.Password), []byte(h.demoUser.Password)) == 1
	if !emailMatch || !passMatch {
		c.JSON(http.StatusUnauthorized, gin.H{"error": "invalid credentials"})
		return
	}

	token, expiresAt, err := h.tokens.Issue(h.demoUser.ID, h.demoUser.Email, h.demoUser.Role)
	if err != nil {
		c.JSON(http.StatusInternalServerError, gin.H{"error": "failed to issue token"})
		return
	}

	c.JSON(http.StatusOK, gin.H{
		"access_token": token,
		"token_type":   "Bearer",
		"expires_at":   expiresAt.Format("2006-01-02T15:04:05Z"),
		"user": gin.H{
			"id":    h.demoUser.ID,
			"email": h.demoUser.Email,
			"role":  h.demoUser.Role,
		},
	})
}

// Me returns the authenticated user's claims from context.
func (h *Handler) Me(c *gin.Context) {
	val, exists := c.Get(claimsContextKey)
	if !exists {
		c.JSON(http.StatusUnauthorized, gin.H{"error": "unauthenticated"})
		return
	}
	claims, ok := val.(*Claims)
	if !ok {
		c.JSON(http.StatusUnauthorized, gin.H{"error": "invalid session"})
		return
	}

	c.JSON(http.StatusOK, gin.H{
		"id":    claims.Subject,
		"email": claims.Email,
		"role":  claims.Role,
	})
}

// RequireAuth verifies the Authorization: Bearer <token> header.
func RequireAuth(tokens *TokenManager) gin.HandlerFunc {
	return func(c *gin.Context) {
		authHeader := c.GetHeader("Authorization")
		if authHeader == "" {
			c.AbortWithStatusJSON(http.StatusUnauthorized, gin.H{"error": "missing authorization header"})
			return
		}
		parts := strings.SplitN(authHeader, " ", 2)
		if len(parts) != 2 || !strings.EqualFold(parts[0], "Bearer") || strings.TrimSpace(parts[1]) == "" {
			c.AbortWithStatusJSON(http.StatusUnauthorized, gin.H{"error": "invalid authorization header"})
			return
		}

		claims, err := tokens.Verify(strings.TrimSpace(parts[1]))
		if err != nil {
			c.AbortWithStatusJSON(http.StatusUnauthorized, gin.H{"error": "invalid or expired token"})
			return
		}

		c.Set(claimsContextKey, claims)
		c.Next()
	}
}
