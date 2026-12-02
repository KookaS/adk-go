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

package agenttool_test

import (
	"strings"
	"testing"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/internal/testutil"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/runner"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/agenttool"
)

// TestAgentTool_Run_PassesCallerTempState checks that the wrapped agent sees
// the caller's temp: keys for its run, as adk-python's AgentTool passes them,
// even though the in-memory Create that seeds its session drops them.
func TestAgentTool_Run_PassesCallerTempState(t *testing.T) {
	var instruction string
	var childState map[string]any
	child, err := llmagent.New(llmagent.Config{
		Name:        "helper",
		Description: "Answers about a topic.",
		Model: &testutil.MockModel{
			Responses: []*genai.Content{genai.NewContentFromText("sunny", genai.RoleModel)},
		},
		Instruction: "Topic: {temp:topic}",
		BeforeModelCallbacks: []llmagent.BeforeModelCallback{func(ctx agent.Context, req *model.LLMRequest) (*model.LLMResponse, error) {
			if req.Config != nil && req.Config.SystemInstruction != nil {
				for _, p := range req.Config.SystemInstruction.Parts {
					if p != nil {
						instruction += p.Text
					}
				}
			}
			childState = map[string]any{}
			for k, v := range ctx.State().All() {
				childState[k] = v
			}
			return nil, nil
		}},
	})
	if err != nil {
		t.Fatalf("llmagent.New(child) failed: %v", err)
	}
	parent, err := llmagent.New(llmagent.Config{
		Name: "root",
		Model: &testutil.MockModel{
			Responses: []*genai.Content{
				{Role: genai.RoleModel, Parts: []*genai.Part{{FunctionCall: &genai.FunctionCall{
					ID: "p-1", Name: "helper", Args: map[string]any{"request": "weather?"},
				}}}},
				genai.NewContentFromText("done", genai.RoleModel),
			},
		},
		Tools: []tool.Tool{agenttool.New(child, nil)},
		BeforeAgentCallbacks: []agent.BeforeAgentCallback{func(ctx agent.Context) (*genai.Content, error) {
			if err := ctx.State().Set("temp:topic", "weather"); err != nil {
				return nil, err
			}
			return nil, ctx.State().Set("keep", "y")
		}},
	})
	if err != nil {
		t.Fatalf("llmagent.New(parent) failed: %v", err)
	}
	svc := session.InMemoryService()
	r, err := runner.New(runner.Config{AppName: "app", Agent: parent, SessionService: svc})
	if err != nil {
		t.Fatalf("runner.New() failed: %v", err)
	}
	s, err := svc.Create(t.Context(), &session.CreateRequest{AppName: "app", UserID: "u"})
	if err != nil {
		t.Fatalf("Create() failed: %v", err)
	}
	for ev, err := range r.Run(t.Context(), "u", s.Session.ID(), genai.NewContentFromText("go", genai.RoleUser), agent.RunConfig{}) {
		if err != nil {
			t.Fatalf("Run() failed: %v", err)
		}
		if ev.Content == nil {
			continue
		}
		for _, p := range ev.Content.Parts {
			if p != nil && p.FunctionResponse != nil {
				if _, ok := p.FunctionResponse.Response["error"]; ok {
					t.Fatal("agent tool returned an error to the parent")
				}
			}
		}
	}

	if !strings.Contains(instruction, "Topic: weather") {
		t.Errorf("wrapped agent's system instruction does not hold the caller's temp:topic value")
	}
	for _, k := range []string{"temp:topic", "keep"} {
		if _, ok := childState[k]; !ok {
			t.Errorf("wrapped agent's state lacks %q", k)
		}
	}
}
