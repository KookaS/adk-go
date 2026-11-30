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

package anthropicmodel

import (
	"encoding/json"
	"strings"
	"testing"

	"github.com/anthropics/anthropic-sdk-go"
	"google.golang.org/genai"

	"google.golang.org/adk/v2/internal/dynamicinstruction"
	"google.golang.org/adk/v2/model"
)

// TestCacheBreakpointBeforeInsertedContents checks that the message
// breakpoint stays in front of request-only contents the flow inserted, which
// the converter merges into the same user message as the turn after them.
func TestCacheBreakpointBeforeInsertedContents(t *testing.T) {
	user := func(text string) *genai.Content { return genai.NewContentFromText(text, genai.RoleUser) }
	call := genai.NewPartFromFunctionCall("lookup", map[string]any{})
	call.FunctionCall.ID = "call-1"
	response := genai.NewPartFromFunctionResponse("lookup", map[string]any{"ok": true})
	response.FunctionResponse.ID = "call-1"

	for _, tc := range []struct {
		name string
		// contents holds the request; routed marks the ones the flow inserted.
		contents []*genai.Content
		routed   []int
		// wantAt is the (message, block) that carries the only breakpoint.
		wantAt blockPos
	}{
		{
			name:     "fresh turn",
			contents: []*genai.Content{user("q1"), genai.NewContentFromText("a1", genai.RoleModel), user("ROUTED"), user("q2")},
			routed:   []int{2},
			wantAt:   blockPos{message: 1, block: 0},
		},
		{
			name: "tool continuation",
			contents: []*genai.Content{
				user("q"),
				{Role: genai.RoleModel, Parts: []*genai.Part{call}},
				{Role: genai.RoleUser, Parts: []*genai.Part{response}},
				user("ROUTED"),
				user("loaded artifact"),
			},
			routed: []int{3},
			wantAt: blockPos{message: 2, block: 0},
		},
		{
			name:     "nothing routed",
			contents: []*genai.Content{user("q1"), genai.NewContentFromText("a1", genai.RoleModel), user("ROUTED"), user("q2")},
			wantAt:   blockPos{message: 2, block: 1},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ctx := t.Context()
			if len(tc.routed) > 0 {
				// Mark the routed contents the way the flow does, through
				// Finalize, then swap them into place.
				c := &dynamicinstruction.Collector{}
				probe := &model.LLMRequest{}
				for range tc.routed {
					dynamicinstruction.AppendContext(c.Attach(ctx), probe, "ROUTED")
				}
				c.Finalize(probe)
				for i, at := range tc.routed {
					tc.contents[at] = probe.Contents[i]
				}
				ctx = c.WithInserted(ctx)
			}
			m := newPromptCachingModel(t, "http://127.0.0.1:0")
			params, _, _, err := m.buildMessageParams(ctx, &model.LLMRequest{Contents: tc.contents})
			if err != nil {
				t.Fatalf("buildMessageParams() error = %v", err)
			}
			var got []blockPos
			for i, msg := range params.Messages {
				for j, block := range msg.Content {
					if hasCacheControl(t, block) {
						got = append(got, blockPos{message: i, block: j})
					}
				}
			}
			if len(got) != 1 || got[0] != tc.wantAt {
				t.Errorf("message breakpoints at %v, want only %v (messages: %s)", got, tc.wantAt, describe(params.Messages))
			}
		})
	}
}

func hasCacheControl(t *testing.T, block anthropic.ContentBlockParamUnion) bool {
	t.Helper()
	data, err := json.Marshal(block)
	if err != nil {
		t.Fatalf("json.Marshal(block) error = %v", err)
	}
	return strings.Contains(string(data), `"cache_control"`)
}

func describe(messages []anthropic.MessageParam) string {
	var b strings.Builder
	for _, msg := range messages {
		b.WriteString(string(msg.Role))
		b.WriteString("[")
		for j, block := range msg.Content {
			if j > 0 {
				b.WriteString(" ")
			}
			switch {
			case block.OfText != nil:
				b.WriteString(block.OfText.Text)
			case block.OfToolUse != nil:
				b.WriteString("tool_use")
			case block.OfToolResult != nil:
				b.WriteString("tool_result")
			default:
				b.WriteString("other")
			}
		}
		b.WriteString("] ")
	}
	return b.String()
}
