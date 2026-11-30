// Copyright 2026 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

package anthropicmodel_test

import (
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/model/anthropicmodel"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/functiontool"
)

// claudeRecorder serves a canned Claude reply and records each request body.
type claudeRecorder struct {
	srv *httptest.Server

	mu     sync.Mutex
	bodies []string
}

func newClaudeRecorder(t *testing.T, inputTokens int) *claudeRecorder {
	t.Helper()
	r := &claudeRecorder{}
	r.srv = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
		data, _ := io.ReadAll(req.Body)
		r.mu.Lock()
		r.bodies = append(r.bodies, string(data))
		r.mu.Unlock()
		w.Header().Set("Content-Type", "application/json")
		_, _ = fmt.Fprintf(w, `{"id":"msg_c","type":"message","role":"assistant","model":"claude-sonnet-4-5-20250929","stop_reason":"end_turn","content":[{"type":"text","text":"ok"}],"usage":{"input_tokens":%d,"output_tokens":5}}`, inputTokens)
	}))
	t.Cleanup(r.srv.Close)
	return r
}

func (r *claudeRecorder) requests(t *testing.T) []map[string]any {
	t.Helper()
	r.mu.Lock()
	defer r.mu.Unlock()
	var out []map[string]any
	for _, b := range r.bodies {
		var m map[string]any
		if err := json.Unmarshal([]byte(b), &m); err != nil {
			t.Fatalf("decoding request body: %v", err)
		}
		out = append(out, m)
	}
	return out
}

// cacheControlTTLs returns the cache_control TTL on the last tool, the system
// block and the last message block of body, "" where a block has none.
func cacheControlTTLs(t *testing.T, body map[string]any) (tools, system, message string) {
	t.Helper()
	ttl := func(block any) string {
		cc, _ := block.(map[string]any)["cache_control"].(map[string]any)
		if cc == nil {
			return ""
		}
		if cc["type"] != "ephemeral" {
			t.Errorf("cache_control type = %v, want ephemeral", cc["type"])
		}
		s, _ := cc["ttl"].(string)
		return s
	}
	toolList, _ := body["tools"].([]any)
	if len(toolList) == 0 {
		t.Fatalf("request has no tools: %v", body)
	}
	sys, _ := body["system"].([]any)
	if len(sys) == 0 {
		t.Fatalf("request has no system blocks: %v", body)
	}
	msgs, _ := body["messages"].([]any)
	content, _ := msgs[len(msgs)-1].(map[string]any)["content"].([]any)
	if len(content) == 0 {
		t.Fatalf("last message has no content: %v", body)
	}
	return ttl(toolList[len(toolList)-1]), ttl(sys[len(sys)-1]), ttl(content[len(content)-1])
}

// runClaude runs one turn per prompt through a runner whose agent calls a real
// Claude model pointed at rec, with the given client prompt cache and runner
// context cache, in a single session.
func runClaude(t *testing.T, rec *claudeRecorder, promptCache *anthropicmodel.PromptCacheConfig, contextCache *model.ContextCacheConfig, prompts ...string) {
	t.Helper()
	m, err := anthropicmodel.NewModel(t.Context(), "claude-sonnet-4-5-20250929", anthropicmodel.ClientConfig{
		APIKey:      "test-key",
		BaseURL:     rec.srv.URL,
		PromptCache: promptCache,
	})
	if err != nil {
		t.Fatalf("NewModel() error = %v", err)
	}
	noop, err := functiontool.New(functiontool.Config{Name: "noop", Description: "does nothing"},
		func(agent.Context, struct{}) (string, error) { return "", nil })
	if err != nil {
		t.Fatalf("functiontool.New() error = %v", err)
	}
	a, err := llmagent.New(llmagent.Config{
		Name:        "claude_agent",
		Model:       m,
		Instruction: "Be brief.",
		Tools:       []tool.Tool{noop},
	})
	if err != nil {
		t.Fatalf("llmagent.New() error = %v", err)
	}
	r, err := runner.New(runner.Config{
		AppName:           "cache_app",
		Agent:             a,
		SessionService:    session.InMemoryService(),
		AutoCreateSession: true,
		ContextCache:      contextCache,
	})
	if err != nil {
		t.Fatalf("runner.New() error = %v", err)
	}
	for _, p := range prompts {
		for _, err := range r.Run(t.Context(), "user", "session", genai.NewContentFromText(p, genai.RoleUser), agent.RunConfig{}) {
			if err != nil {
				t.Fatalf("Run() error = %v", err)
			}
		}
	}
}

// TestRunnerContextCacheTurnsOnClaudePromptCache checks that a runner's
// ContextCache puts cache_control breakpoints on a Claude request when the
// client has no PromptCache, that the config's TTL picks the lifetime, and
// that a client PromptCache wins.
func TestRunnerContextCacheTurnsOnClaudePromptCache(t *testing.T) {
	tests := []struct {
		name         string
		promptCache  *anthropicmodel.PromptCacheConfig
		contextCache *model.ContextCacheConfig
		want         string // TTL on every breakpoint; "" for none
	}{
		{name: "no cache config at all"},
		{name: "context cache default TTL", contextCache: &model.ContextCacheConfig{}, want: "5m"},
		{name: "context cache under an hour", contextCache: &model.ContextCacheConfig{TTL: 59 * time.Minute}, want: "5m"},
		{name: "context cache of an hour", contextCache: &model.ContextCacheConfig{TTL: time.Hour}, want: "1h"},
		{name: "context cache over an hour", contextCache: &model.ContextCacheConfig{TTL: 3 * time.Hour}, want: "1h"},
		{
			name:         "client PromptCache wins over a longer context cache TTL",
			promptCache:  &anthropicmodel.PromptCacheConfig{TTL: anthropicmodel.PromptCacheTTL5m},
			contextCache: &model.ContextCacheConfig{TTL: 3 * time.Hour},
			want:         "5m",
		},
		{
			name:         "client PromptCache wins over a shorter context cache TTL",
			promptCache:  &anthropicmodel.PromptCacheConfig{TTL: anthropicmodel.PromptCacheTTL1h},
			contextCache: &model.ContextCacheConfig{TTL: time.Minute},
			want:         "1h",
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			rec := newClaudeRecorder(t, 100)
			runClaude(t, rec, tt.promptCache, tt.contextCache, "hello")

			reqs := rec.requests(t)
			if len(reqs) != 1 {
				t.Fatalf("got %d requests, want 1", len(reqs))
			}
			if tt.want == "" {
				if body := rec.bodies[0]; strings.Contains(body, "cache_control") {
					t.Fatalf("request without a cache config carries cache_control: %s", body)
				}
				return
			}
			tools, system, message := cacheControlTTLs(t, reqs[0])
			for place, got := range map[string]string{"last tool": tools, "system": system, "last message block": message} {
				if got != tt.want {
					t.Errorf("%s cache_control ttl = %q, want %q", place, got, tt.want)
				}
			}
		})
	}
}

// TestRunnerContextCacheMinTokensGatesClaude checks that MinTokens leaves a
// Claude request uncached once the agent's previous request is known to be
// smaller, and that the first request, with no previous count, is cached.
func TestRunnerContextCacheMinTokensGatesClaude(t *testing.T) {
	tests := []struct {
		name        string
		inputTokens int
		minTokens   int32
		want        []bool // whether turn N carries cache_control
	}{
		{name: "previous prompt below the minimum", inputTokens: 100, minTokens: 1000, want: []bool{true, false}},
		{name: "previous prompt at the minimum", inputTokens: 1000, minTokens: 1000, want: []bool{true, true}},
		{name: "no minimum", inputTokens: 100, minTokens: 0, want: []bool{true, true}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			rec := newClaudeRecorder(t, tt.inputTokens)
			runClaude(t, rec, nil, &model.ContextCacheConfig{MinTokens: tt.minTokens}, "first", "second")

			rec.mu.Lock()
			defer rec.mu.Unlock()
			if len(rec.bodies) != len(tt.want) {
				t.Fatalf("got %d requests, want %d", len(rec.bodies), len(tt.want))
			}
			for i, want := range tt.want {
				if got := strings.Contains(rec.bodies[i], "cache_control"); got != want {
					t.Errorf("request %d carries cache_control = %v, want %v", i+1, got, want)
				}
			}
		})
	}
}
