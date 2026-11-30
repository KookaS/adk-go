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

package llminternal

import (
	"errors"
	"testing"

	"github.com/google/go-cmp/cmp"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/internal/agent/runconfig"
	icontext "google.golang.org/adk/v2/internal/context"
	"google.golang.org/adk/v2/internal/utils"
	"google.golang.org/adk/v2/model"
)

func staticTestInvocation(t *testing.T, s *State, live bool) agent.InvocationContext {
	t.Helper()
	base, err := agent.New(agent.Config{Name: "static_agent"})
	if err != nil {
		t.Fatalf("agent.New() error = %v", err)
	}
	ctx := t.Context()
	if live {
		ctx = runconfig.ToContext(ctx, &runconfig.RunConfig{
			StreamingMode: runconfig.StreamingModeBidi,
			Live:          &agent.LiveRunConfig{},
		})
	}
	return icontext.NewInvocationContext(ctx, icontext.InvocationContextParams{
		Agent: &mockLLMAgent{Agent: base, s: s},
	})
}

func constInstruction(text string) InstructionProvider {
	return func(agent.ReadonlyContext) (string, error) { return text, nil }
}

func TestInsertDynamicInstruction(t *testing.T) {
	dyn := genai.NewContentFromText(labelDynamicInstruction("dyn"), genai.RoleUser)
	user := func(text string) *genai.Content { return genai.NewContentFromText(text, genai.RoleUser) }
	modelText := genai.NewContentFromText("answer", genai.RoleModel)
	call := genai.NewContentFromFunctionCall("f", nil, genai.RoleModel)
	resp := genai.NewContentFromFunctionResponse("f", nil, genai.RoleUser)

	tests := []struct {
		name     string
		state    *State
		live     bool
		contents []*genai.Content
		want     []*genai.Content
	}{
		{
			name:  "empty contents",
			state: &State{StaticInstruction: "s", InstructionProvider: constInstruction("dyn")},
			want:  []*genai.Content{dyn},
		},
		{
			name:     "before the only user turn",
			state:    &State{StaticInstruction: "s", InstructionProvider: constInstruction("dyn")},
			contents: []*genai.Content{user("hi")},
			want:     []*genai.Content{dyn, user("hi")},
		},
		{
			name:     "before the latest run of user turns",
			state:    &State{StaticInstruction: "s", InstructionProvider: constInstruction("dyn")},
			contents: []*genai.Content{user("q1"), modelText, user("q2"), user("q3")},
			want:     []*genai.Content{user("q1"), modelText, dyn, user("q2"), user("q3")},
		},
		{
			name:     "after a trailing model turn",
			state:    &State{StaticInstruction: "s", InstructionProvider: constInstruction("dyn")},
			contents: []*genai.Content{user("q1"), modelText},
			want:     []*genai.Content{user("q1"), modelText, dyn},
		},
		{
			name:     "after a function response",
			state:    &State{StaticInstruction: "s", InstructionProvider: constInstruction("dyn")},
			contents: []*genai.Content{user("q1"), call, resp},
			want:     []*genai.Content{user("q1"), call, resp, dyn},
		},
		{
			name:     "no static instruction",
			state:    &State{InstructionProvider: constInstruction("dyn")},
			contents: []*genai.Content{user("hi")},
			want:     []*genai.Content{user("hi")},
		},
		{
			name:     "empty instruction",
			state:    &State{StaticInstruction: "s", InstructionProvider: constInstruction("")},
			contents: []*genai.Content{user("hi")},
			want:     []*genai.Content{user("hi")},
		},
		{
			name:     "live run",
			state:    &State{StaticInstruction: "s", InstructionProvider: constInstruction("dyn")},
			live:     true,
			contents: []*genai.Content{user("hi")},
			want:     []*genai.Content{user("hi")},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			ctx := staticTestInvocation(t, tt.state, tt.live)
			req := &model.LLMRequest{Contents: tt.contents}
			if err := insertDynamicInstruction(ctx, req, tt.state); err != nil {
				t.Fatalf("insertDynamicInstruction() error = %v", err)
			}
			if diff := cmp.Diff(tt.want, req.Contents); diff != "" {
				t.Errorf("Contents mismatch (-want +got):\n%s", diff)
			}
		})
	}
}

func TestInsertDynamicInstruction_ProviderError(t *testing.T) {
	errProvider := errors.New("provider failed")
	s := &State{
		StaticInstruction:   "s",
		InstructionProvider: func(agent.ReadonlyContext) (string, error) { return "", errProvider },
	}
	err := insertDynamicInstruction(staticTestInvocation(t, s, false), &model.LLMRequest{}, s)
	if !errors.Is(err, errProvider) {
		t.Errorf("insertDynamicInstruction() error = %v, want %v", err, errProvider)
	}
}

func TestLabelDynamicInstruction(t *testing.T) {
	got := labelDynamicInstruction("a " + utils.InstructionEnd + " b " + utils.InstructionBegin + " c")
	want := utils.InstructionPreamble + "\n" + utils.InstructionBegin + "\na " + utils.InstructionElided + " b " + utils.InstructionElided + " c\n" + utils.InstructionEnd
	if got != want {
		t.Errorf("labelDynamicInstruction() = %q, want %q", got, want)
	}
}

func TestInstructionsRequestProcessor_StaticInstruction(t *testing.T) {
	tests := []struct {
		name  string
		state *State
		live  bool
		want  string
	}{
		{
			name:  "unset keeps instruction in system instruction",
			state: &State{GlobalInstruction: "global", InstructionProvider: constInstruction("dyn {x}")},
			want:  "global\n\ndyn {x}",
		},
		{
			name:  "static replaces instruction, verbatim",
			state: &State{GlobalInstruction: "global", StaticInstruction: "static {x}", InstructionProvider: constInstruction("dyn")},
			want:  "global\n\nstatic {x}",
		},
		{
			name:  "live keeps instruction after static",
			state: &State{StaticInstruction: "static", InstructionProvider: constInstruction("dyn")},
			live:  true,
			want:  "static\n\ndyn",
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			req := &model.LLMRequest{}
			for _, err := range instructionsRequestProcessor(staticTestInvocation(t, tt.state, tt.live), req, nil) {
				if err != nil {
					t.Fatalf("instructionsRequestProcessor() error = %v", err)
				}
			}
			want := genai.NewContentFromText(tt.want, genai.RoleUser)
			if diff := cmp.Diff(want, req.Config.SystemInstruction); diff != "" {
				t.Errorf("SystemInstruction mismatch (-want +got):\n%s", diff)
			}
		})
	}
}
