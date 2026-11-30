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

package loadartifactstool_test

import (
	"context"
	"strings"
	"testing"

	"github.com/google/go-cmp/cmp"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/artifact"
	"google.golang.org/adk/v2/exp/dynamicinstruction"
	"google.golang.org/adk/v2/internal/testutil"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/loadartifactstool"
)

const artifactListMarker = "You have a list of artifacts"

// TestLoadArtifactsTool_Routing saves an artifact between two turns, and has
// the model load it in the second, then checks where the artifact list
// reaches the model on each of the three model calls.
func TestLoadArtifactsTool_Routing(t *testing.T) {
	const app, user, sid = "app", "user", "session"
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
			artifacts := artifact.InMemoryService()
			save := func(name string) {
				t.Helper()
				if _, err := artifacts.Save(ctx, &artifact.SaveRequest{
					AppName: app, UserID: user, SessionID: sid, FileName: name,
					Part: genai.NewPartFromText(name + " body"),
				}); err != nil {
					t.Fatalf("Save() error = %v", err)
				}
			}
			call := genai.NewPartFromFunctionCall("load_artifacts", map[string]any{"artifact_names": []any{"b.txt"}})
			call.FunctionCall.ID = "call-1"
			mock := &testutil.MockModel{Responses: []*genai.Content{
				genai.NewContentFromText("ok", genai.RoleModel),
				{Role: genai.RoleModel, Parts: []*genai.Part{call}},
				genai.NewContentFromText("done", genai.RoleModel),
			}}
			a, err := llmagent.New(llmagent.Config{
				Name: "reader", Model: mock, Instruction: "Answer questions.",
				Tools: []tool.Tool{loadartifactstool.New()},
			})
			if err != nil {
				t.Fatalf("llmagent.New() error = %v", err)
			}
			sessions := session.InMemoryService()
			if _, err := sessions.Create(ctx, &session.CreateRequest{AppName: app, UserID: user, SessionID: sid}); err != nil {
				t.Fatalf("Create() error = %v", err)
			}
			r, err := runner.New(runner.Config{
				AppName: app, Agent: a, SessionService: sessions, ArtifactService: artifacts,
			})
			if err != nil {
				t.Fatalf("runner.New() error = %v", err)
			}
			run := func(ctx context.Context, prompt string) {
				t.Helper()
				for _, err := range r.Run(ctx, user, sid, genai.NewContentFromText(prompt, genai.RoleUser), agent.RunConfig{}) {
					if err != nil {
						t.Fatalf("Run() error = %v", err)
					}
				}
			}
			save("a.txt")
			run(ctx, "hello")
			save("b.txt")
			run(ctx, "read b")
			if len(mock.Requests) != 3 {
				t.Fatalf("model requests = %d, want 3", len(mock.Requests))
			}

			if !tc.route {
				wantNames := []string{`["a.txt"]`, `["a.txt","b.txt"]`, `["a.txt","b.txt"]`}
				for i, req := range mock.Requests {
					if si := textOf(req.Config.SystemInstruction); !strings.Contains(si, wantNames[i]) {
						t.Errorf("request %d system instruction does not list %s", i, wantNames[i])
					}
					for _, c := range req.Contents {
						if strings.Contains(textOf(c), artifactListMarker) {
							t.Errorf("request %d has the artifact list in contents with routing off", i)
						}
					}
				}
				return
			}

			first := mock.Requests[0].Config.SystemInstruction
			if strings.Contains(textOf(first), artifactListMarker) {
				t.Error("system instruction lists artifacts with routing on")
			}
			for i, req := range mock.Requests[1:] {
				if diff := cmp.Diff(first, req.Config.SystemInstruction); diff != "" {
					t.Errorf("request %d system instruction differs from the first (-first +got):\n%s", i+1, diff)
				}
			}

			// Before the current user turn on a fresh turn.
			for i, want := range []struct{ names, prompt string }{
				{`["a.txt"]`, "hello"},
				{`["a.txt","b.txt"]`, "read b"},
			} {
				cs := mock.Requests[i].Contents
				n := len(cs)
				if n < 2 {
					t.Fatalf("request %d has %d contents, want at least 2", i, n)
				}
				list := textOf(cs[n-2])
				if cs[n-2].Role != genai.RoleUser || !strings.Contains(list, artifactListMarker) || !strings.Contains(list, want.names) {
					t.Errorf("request %d content before the user turn = %q, want the list %s", i, list, want.names)
				}
				if !strings.Contains(list, "<<<BEGIN_SYSTEM_INSTRUCTION>>>") {
					t.Errorf("request %d artifact list is not labeled as an instruction", i)
				}
				if got := textOf(cs[n-1]); got != want.prompt {
					t.Errorf("request %d last content = %q, want %q", i, got, want.prompt)
				}
			}

			// Right after the function response when continuing a tool call.
			cs := mock.Requests[2].Contents
			resp := -1
			for i, c := range cs {
				for _, p := range c.Parts {
					if p.FunctionResponse != nil && p.FunctionResponse.ID == "call-1" {
						resp = i
					}
				}
			}
			if resp < 0 || resp+1 >= len(cs) {
				t.Fatalf("third request has no content after the function response (index %d of %d)", resp, len(cs))
			}
			if cs[resp-1].Role != genai.RoleModel || cs[resp-1].Parts[0].FunctionCall == nil {
				t.Errorf("content before the function response is not its function call")
			}
			if got := textOf(cs[resp+1]); !strings.Contains(got, artifactListMarker) {
				t.Errorf("content after the function response = %q, want the artifact list", got)
			}
			if got := strings.Count(contentsText(cs), artifactListMarker); got != 1 {
				t.Errorf("third request carries %d artifact lists, want 1", got)
			}

			sess, err := sessions.Get(ctx, &session.GetRequest{AppName: app, UserID: user, SessionID: sid})
			if err != nil {
				t.Fatalf("Get() error = %v", err)
			}
			for ev := range sess.Session.Events().All() {
				if strings.Contains(textOf(ev.Content), artifactListMarker) {
					t.Errorf("event %s stores the routed artifact list", ev.ID)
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
