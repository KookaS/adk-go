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

package llminternal_test

import (
	"strings"
	"testing"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	icontext "google.golang.org/adk/v2/internal/context"
	"google.golang.org/adk/v2/internal/llminternal"
	"google.golang.org/adk/v2/internal/utils"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/session"
)

// TestContentsRequestProcessor_StaticInstructionAfterModelTurn checks that
// when the history ends on a model turn, the instruction turn is the last
// content and no synthetic continuation turn follows it, as in adk-python,
// whose model layer adds that turn only after a non-user last turn.
func TestContentsRequestProcessor_StaticInstructionAfterModelTurn(t *testing.T) {
	const agentName = "static_agent"
	events := []*session.Event{
		{Author: "user", LLMResponse: model.LLMResponse{Content: genai.NewContentFromText("hi", genai.RoleUser)}},
		{Author: agentName, LLMResponse: model.LLMResponse{Content: genai.NewContentFromText("hello", genai.RoleModel)}},
	}
	testAgent := utils.Must(llmagent.New(llmagent.Config{
		Name:              agentName,
		Model:             &testModel{},
		StaticInstruction: "static",
		InstructionProvider: func(agent.ReadonlyContext) (string, error) {
			return "dynamic", nil
		},
	}))
	ctx := icontext.NewInvocationContext(t.Context(), icontext.InvocationContextParams{
		Agent:   testAgent,
		Session: &fakeSession{events: events},
	})

	req := &model.LLMRequest{}
	for _, err := range llminternal.ContentsRequestProcessor(ctx, req, &llminternal.Flow{}) {
		if err != nil {
			t.Fatalf("ContentsRequestProcessor() error = %v", err)
		}
	}
	if got := len(req.Contents); got != 3 {
		t.Fatalf("len(Contents) = %d, want 3 (user, model, instruction)", got)
	}
	last := req.Contents[2]
	if last.Role != genai.RoleUser || !strings.Contains(last.Parts[0].Text, "\ndynamic\n") {
		t.Errorf("last content = %+v, want the instruction turn", last)
	}
}
