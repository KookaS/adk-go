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

package preloadmemorytool_test

import (
	"context"
	"iter"
	"strings"
	"testing"

	"github.com/google/go-cmp/cmp"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/exp/dynamicinstruction"
	idynamicinstruction "google.golang.org/adk/v2/internal/dynamicinstruction"
	"google.golang.org/adk/v2/internal/testutil"
	"google.golang.org/adk/v2/memory"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/preloadmemorytool"
)

// echoMemory finds one memory per query, quoting the query, so that each
// model call gets different memory text.
type echoMemory struct{}

func (echoMemory) AddSessionToMemory(context.Context, session.Session) error { return nil }

func (echoMemory) SearchMemory(_ context.Context, req *memory.SearchRequest) (*memory.SearchResponse, error) {
	return &memory.SearchResponse{Memories: []memory.Entry{{
		Content: genai.NewContentFromText("remembered about "+req.Query, genai.RoleUser),
	}}}, nil
}

// insertedRecorder records, for each request, which contents the model is
// told were inserted by the flow.
type insertedRecorder struct {
	*testutil.MockModel
	inserted [][]bool
}

func (r *insertedRecorder) GenerateContent(ctx context.Context, req *model.LLMRequest, stream bool) iter.Seq2[*model.LLMResponse, error] {
	var marks []bool
	for _, c := range req.Contents {
		marks = append(marks, idynamicinstruction.IsInserted(ctx, c))
	}
	r.inserted = append(r.inserted, marks)
	return r.MockModel.GenerateContent(ctx, req, stream)
}

// TestPreloadMemoryTool_Routing runs two turns with different queries and
// checks where the memories reach the model.
func TestPreloadMemoryTool_Routing(t *testing.T) {
	const app, user, sid = "app", "user", "session"
	queries := []string{"first question", "second question"}
	for _, tc := range []struct {
		name  string
		route bool
	}{
		{name: "routing on", route: true},
		{name: "routing off", route: false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ctx := t.Context()
			if tc.route {
				ctx = dynamicinstruction.WithRouting(ctx)
			}
			mock := &testutil.MockModel{Responses: []*genai.Content{
				genai.NewContentFromText("reply one", genai.RoleModel),
				genai.NewContentFromText("reply two", genai.RoleModel),
			}}
			rec := &insertedRecorder{MockModel: mock}
			a, err := llmagent.New(llmagent.Config{
				Name: "helper", Model: rec, Instruction: "Be helpful.",
				Tools: []tool.Tool{preloadmemorytool.New()},
			})
			if err != nil {
				t.Fatalf("llmagent.New() error = %v", err)
			}
			sessions := session.InMemoryService()
			if _, err := sessions.Create(ctx, &session.CreateRequest{AppName: app, UserID: user, SessionID: sid}); err != nil {
				t.Fatalf("Create() error = %v", err)
			}
			r, err := runner.New(runner.Config{
				AppName: app, Agent: a, SessionService: sessions, MemoryService: echoMemory{},
			})
			if err != nil {
				t.Fatalf("runner.New() error = %v", err)
			}
			for _, q := range queries {
				for _, err := range r.Run(ctx, user, sid, genai.NewContentFromText(q, genai.RoleUser), agent.RunConfig{}) {
					if err != nil {
						t.Fatalf("Run() error = %v", err)
					}
				}
			}
			if len(mock.Requests) != 2 {
				t.Fatalf("model requests = %d, want 2", len(mock.Requests))
			}

			first, second := mock.Requests[0], mock.Requests[1]
			// The model is told which contents are request-only, and only
			// those: the memories just before the user turn.
			for i, req := range mock.Requests {
				want := make([]bool, len(req.Contents))
				if tc.route {
					want[len(want)-2] = true
				}
				if diff := cmp.Diff(want, rec.inserted[i]); diff != "" {
					t.Errorf("request %d inserted marks (-want +got):\n%s", i, diff)
				}
			}
			if !tc.route {
				for i, req := range mock.Requests {
					si := textOf(req.Config.SystemInstruction)
					if want := "remembered about " + queries[i]; !strings.Contains(si, want) {
						t.Errorf("request %d system instruction does not contain %q", i, want)
					}
					for _, c := range req.Contents {
						if strings.Contains(textOf(c), "PAST_CONVERSATIONS") {
							t.Errorf("request %d has memories in contents with routing off", i)
						}
					}
				}
				return
			}

			if diff := cmp.Diff(first.Config.SystemInstruction, second.Config.SystemInstruction); diff != "" {
				t.Errorf("system instruction changed between model calls (-first +second):\n%s", diff)
			}
			if si := textOf(first.Config.SystemInstruction); strings.Contains(si, "PAST_CONVERSATIONS") {
				t.Error("system instruction contains memories with routing on")
			}
			for i, req := range mock.Requests {
				n := len(req.Contents)
				if n < 2 {
					t.Fatalf("request %d has %d contents, want at least 2", i, n)
				}
				mem, last := req.Contents[n-2], req.Contents[n-1]
				if mem.Role != genai.RoleUser || !strings.Contains(textOf(mem), "remembered about "+queries[i]) {
					t.Errorf("request %d content before the user turn = %q (role %q), want memories for %q", i, textOf(mem), mem.Role, queries[i])
				}
				if strings.Contains(textOf(mem), "BEGIN_SYSTEM_INSTRUCTION") {
					t.Errorf("request %d labels memories as a system instruction", i)
				}
				if got := textOf(last); got != queries[i] {
					t.Errorf("request %d last content = %q, want the user query %q", i, got, queries[i])
				}
			}
			// The earlier turn's memories are not carried into history.
			if strings.Contains(contentsText(second.Contents), "remembered about "+queries[0]) {
				t.Error("second request carries the first turn's memories")
			}

			resp, err := sessions.Get(ctx, &session.GetRequest{AppName: app, UserID: user, SessionID: sid})
			if err != nil {
				t.Fatalf("Get() error = %v", err)
			}
			for ev := range resp.Session.Events().All() {
				if strings.Contains(textOf(ev.Content), "PAST_CONVERSATIONS") {
					t.Errorf("event %s stores routed memories", ev.ID)
				}
			}
		})
	}
}

func textOf(c *genai.Content) string {
	if c == nil {
		return ""
	}
	var b strings.Builder
	for _, p := range c.Parts {
		if p != nil {
			b.WriteString(p.Text)
		}
	}
	return b.String()
}

func contentsText(cs []*genai.Content) string {
	var b strings.Builder
	for _, c := range cs {
		b.WriteString(textOf(c))
	}
	return b.String()
}
