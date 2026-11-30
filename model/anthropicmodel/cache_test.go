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
	"fmt"
	"strings"
	"testing"

	"github.com/anthropics/anthropic-sdk-go"
	"github.com/google/go-cmp/cmp"
)

// fanOutHistory returns a conversation whose first model turn answers in text and
// whose second calls n tools at once, so the last step adds 2n blocks: n
// tool_use blocks and the n matching tool_result blocks.
func fanOutHistory(n int) []anthropic.MessageParam {
	var uses, results []anthropic.ContentBlockParamUnion
	for i := range n {
		id := fmt.Sprintf("toolu_%02d", i)
		uses = append(uses, anthropic.NewToolUseBlock(id, map[string]any{"i": i}, "lookup"))
		results = append(results, anthropic.NewToolResultBlock(id, "ok", false))
	}
	return []anthropic.MessageParam{
		anthropic.NewUserMessage(anthropic.NewTextBlock("first question")),
		anthropic.NewAssistantMessage(anthropic.NewTextBlock("first answer")),
		anthropic.NewUserMessage(anthropic.NewTextBlock("second question")),
		anthropic.NewAssistantMessage(uses...),
		anthropic.NewUserMessage(results...),
	}
}

// breakpointPositions lists the message and block index of every message
// block carrying a cache_control breakpoint.
func breakpointPositions(t *testing.T, messages []anthropic.MessageParam) [][2]int {
	t.Helper()
	got := [][2]int{}
	for i, m := range messages {
		for j, b := range m.Content {
			data, err := json.Marshal(b)
			if err != nil {
				t.Fatalf("json.Marshal(block) error = %v", err)
			}
			if strings.Contains(string(data), `"cache_control"`) {
				got = append(got, [2]int{i, j})
			}
		}
	}
	return got
}

func countBreakpoints(t *testing.T, params anthropic.MessageNewParams) int {
	t.Helper()
	data, err := json.Marshal(params)
	if err != nil {
		t.Fatalf("json.Marshal(params) error = %v", err)
	}
	return strings.Count(string(data), `"cache_control"`)
}

func TestApplyCacheBreakpoints_FanOutStepKeepsPreviousBreakpoint(t *testing.T) {
	cfg := &PromptCacheConfig{TTL: PromptCacheTTL5m}

	// The previous request ended at "second question". Its end-of-conversation
	// breakpoint is the prefix the next request must find in the cache.
	prev := fanOutHistory(0)[:3]
	applyCacheBreakpoints(cfg, nil, prev, nil)
	prevPos := breakpointPositions(t, prev)
	if diff := cmp.Diff([][2]int{{0, 0}, {2, 0}}, prevPos); diff != "" {
		t.Fatalf("previous request breakpoints diff (-want +got):\n%s", diff)
	}

	// Twelve parallel tool calls add 24 blocks, past Claude's ~20-block
	// lookback from the end-of-conversation breakpoint.
	msgs := fanOutHistory(12)
	applyCacheBreakpoints(cfg, nil, msgs, nil)
	want := [][2]int{prevPos[len(prevPos)-1], {4, 11}}
	if diff := cmp.Diff(want, breakpointPositions(t, msgs)); diff != "" {
		t.Errorf("breakpoints diff (-want +got), want the previous request's breakpoint and the last tool_result:\n%s", diff)
	}
}

func TestApplyCacheBreakpoints_AtMostFour(t *testing.T) {
	tests := []struct {
		name     string
		messages []anthropic.MessageParam
		want     int
	}{
		{name: "fan_out_step", messages: fanOutHistory(12), want: 4},
		{
			// Both message breakpoints land on the user block, since the
			// assistant message holds nothing Claude can cache.
			name: "assistant_holds_only_thinking",
			messages: []anthropic.MessageParam{
				anthropic.NewUserMessage(anthropic.NewTextBlock("question")),
				anthropic.NewAssistantMessage(anthropic.NewThinkingBlock("sig", "thought")),
			},
			want: 3,
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			system := []anthropic.TextBlockParam{{Text: "part one"}, {Text: "part two"}, {Text: "part three"}}
			tools := []anthropic.ToolUnionParam{
				{OfTool: &anthropic.ToolParam{Name: "a"}},
				{OfTool: &anthropic.ToolParam{Name: "lookup"}},
			}
			system = applyCacheBreakpoints(&PromptCacheConfig{}, system, tc.messages, tools)

			params := anthropic.MessageNewParams{System: system, Messages: tc.messages, Tools: tools}
			if got := countBreakpoints(t, params); got != tc.want {
				t.Errorf("breakpoints in request = %d, want %d", got, tc.want)
			}
		})
	}
}

func TestApplyCacheBreakpoints_NoAssistantMessage(t *testing.T) {
	msgs := []anthropic.MessageParam{
		anthropic.NewUserMessage(anthropic.NewTextBlock("a"), anthropic.NewTextBlock("b")),
	}
	applyCacheBreakpoints(&PromptCacheConfig{}, nil, msgs, nil)
	if diff := cmp.Diff([][2]int{{0, 1}}, breakpointPositions(t, msgs)); diff != "" {
		t.Errorf("breakpoints diff (-want +got):\n%s", diff)
	}
}

func TestApplyCacheBreakpoints_NilConfig(t *testing.T) {
	system := []anthropic.TextBlockParam{{Text: "system"}}
	tools := []anthropic.ToolUnionParam{{OfTool: &anthropic.ToolParam{Name: "lookup"}}}
	msgs := fanOutHistory(12)
	system = applyCacheBreakpoints(nil, system, msgs, tools)

	params := anthropic.MessageNewParams{System: system, Messages: msgs, Tools: tools}
	if got := countBreakpoints(t, params); got != 0 {
		t.Errorf("breakpoints in request = %d, want 0 with PromptCache nil", got)
	}
}
