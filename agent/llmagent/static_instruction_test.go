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

package llmagent_test

import (
	"strings"
	"testing"

	"github.com/google/go-cmp/cmp"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/agent"
	"google.golang.org/adk/v2/agent/llmagent"
	"google.golang.org/adk/v2/internal/testutil"
	"google.golang.org/adk/v2/session"
	"google.golang.org/adk/v2/tool"
	"google.golang.org/adk/v2/tool/functiontool"
)

// TestStaticInstruction runs two model calls in one invocation, with a tool
// changing the state value Instruction reads in between, and checks where the
// instruction lands in each request.
func TestStaticInstruction(t *testing.T) {
	const (
		fenceBegin = "<<<BEGIN_SYSTEM_INSTRUCTION>>>"
		identity   = "\n\nYou are an agent. Your internal name is \"mood_agent\"."
	)

	type moodArgs struct {
		Mood string `json:"mood"`
	}
	setMood, err := functiontool.New(functiontool.Config{Name: "set_mood", Description: "Sets the mood."},
		func(ctx agent.Context, args moodArgs) (map[string]any, error) {
			if err := ctx.State().Set("mood", args.Mood); err != nil {
				return nil, err
			}
			return map[string]any{"ok": true}, nil
		})
	if err != nil {
		t.Fatalf("functiontool.New() error = %v", err)
	}

	tests := []struct {
		name   string
		static string
		// wantSystem is the system instruction text of each request.
		wantSystem []string
		// wantInstructionAt is, for each request, the index in Contents of
		// the turn carrying the instruction, or -1 for none.
		wantInstructionAt []int
	}{
		{
			name:              "unset",
			wantSystem:        []string{"Mood: calm." + identity, "Mood: happy." + identity},
			wantInstructionAt: []int{-1, -1},
		},
		{
			name:       "set",
			static:     "You are a {not_a_placeholder} assistant.",
			wantSystem: []string{"You are a {not_a_placeholder} assistant." + identity, "You are a {not_a_placeholder} assistant." + identity},
			// Before the user's message, then after the function response.
			wantInstructionAt: []int{0, 3},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			mockModel := &testutil.MockModel{Responses: []*genai.Content{
				genai.NewContentFromFunctionCall("set_mood", map[string]any{"mood": "happy"}, genai.RoleModel),
				genai.NewContentFromText("done", genai.RoleModel),
			}}
			a, err := llmagent.New(llmagent.Config{
				Name:              "mood_agent",
				Model:             mockModel,
				Instruction:       "Mood: {mood}.",
				StaticInstruction: tt.static,
				Tools:             []tool.Tool{setMood},
			})
			if err != nil {
				t.Fatalf("llmagent.New() error = %v", err)
			}
			r := testutil.NewTestAgentRunner(t, a)
			r.SetInitSessionState(map[string]any{"mood": "calm"})
			if _, err := testutil.CollectEvents(r.Run(t, "s1", "hello")); err != nil {
				t.Fatalf("Run() error = %v", err)
			}

			if got := len(mockModel.Requests); got != 2 {
				t.Fatalf("model calls = %d, want 2", got)
			}
			wantMoods := []string{"calm", "happy"}
			for i, req := range mockModel.Requests {
				if diff := cmp.Diff(genai.NewContentFromText(tt.wantSystem[i], genai.RoleUser), req.Config.SystemInstruction); diff != "" {
					t.Errorf("request %d: SystemInstruction mismatch (-want +got):\n%s", i, diff)
				}
				at := -1
				for j, c := range req.Contents {
					if c.Role == genai.RoleUser && len(c.Parts) == 1 && strings.Contains(c.Parts[0].Text, fenceBegin) {
						at = j
						if want := "\nMood: " + wantMoods[i] + ".\n"; !strings.Contains(c.Parts[0].Text, want) {
							t.Errorf("request %d: instruction turn = %q, want it to contain %q", i, c.Parts[0].Text, want)
						}
					}
				}
				if at != tt.wantInstructionAt[i] {
					t.Errorf("request %d: instruction turn at %d, want %d; contents: %d turns", i, at, tt.wantInstructionAt[i], len(req.Contents))
				}
				// The instruction turn is the only addition: the last turn is
				// still a user turn, with no synthetic continuation added.
				if last := req.Contents[len(req.Contents)-1]; last.Role != genai.RoleUser || strings.Contains(last.Parts[0].Text, "Continue processing") {
					t.Errorf("request %d: last turn = %+v, want the user's turn or the instruction", i, last)
				}
			}

			stored, err := r.SessionService().Get(t.Context(), &session.GetRequest{AppName: "test_app", UserID: "test_user", SessionID: "s1"})
			if err != nil {
				t.Fatalf("session Get() error = %v", err)
			}
			for ev := range stored.Session.Events().All() {
				if ev.Content == nil {
					continue
				}
				for _, p := range ev.Content.Parts {
					if strings.Contains(p.Text, fenceBegin) || strings.Contains(p.Text, "Mood:") {
						t.Errorf("event %s stores instruction text: %q", ev.ID, p.Text)
					}
				}
			}
		})
	}
}
