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

package exampletool

import (
	"strings"
	"testing"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/internal/dynamicinstruction"
	"google.golang.org/adk/v2/model"
)

func TestExampleTool_ProcessRequest_Routed(t *testing.T) {
	fp := &fakeProvider{examples: []*Example{{
		Input:  genai.NewContentFromText("test_input", genai.RoleUser),
		Output: []*genai.Content{genai.NewContentFromText("test_output", genai.RoleModel)},
	}}}
	et, err := New(ExampleToolConfig{Provider: fp})
	if err != nil {
		t.Fatalf("New() error = %v", err)
	}
	query := genai.NewContentFromText("test_query", genai.RoleUser)
	req := &model.LLMRequest{Contents: []*genai.Content{query}}
	collector := &dynamicinstruction.Collector{}
	cctx := collector.Attach(t.Context())
	if err := et.ProcessRequest(&mockToolContext{Context: cctx, userContent: query}, req); err != nil {
		t.Fatalf("ProcessRequest() error = %v", err)
	}
	if req.Config != nil && req.Config.SystemInstruction != nil {
		t.Errorf("system instruction = %+v, want none when routed", req.Config.SystemInstruction)
	}
	collector.Finalize(req)
	if len(req.Contents) != 2 || req.Contents[1] != query {
		t.Fatalf("contents = %d, want the examples followed by the query", len(req.Contents))
	}
	if got := req.Contents[0].Parts[0].Text; !strings.Contains(got, "<EXAMPLES>") || !strings.Contains(got, "test_output") {
		t.Errorf("routed content = %q, want the examples", got)
	}
}
