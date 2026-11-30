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
	"testing"

	"google.golang.org/genai"

	"google.golang.org/adk/v2/internal/toolinternal"
	"google.golang.org/adk/v2/internal/utils"
	"google.golang.org/adk/v2/model"
	"google.golang.org/adk/v2/tool/loadartifactstool"
)

// TestLoadArtifactsTool_ProcessRequest_AfterInstructionTurn checks that the
// function response is still found when an agent with a StaticInstruction
// has placed its instruction turn after it, and that only that turn is
// skipped.
func TestLoadArtifactsTool_ProcessRequest_AfterInstructionTurn(t *testing.T) {
	instructionTurn := genai.NewContentFromText(utils.InstructionPreamble+"\n"+utils.InstructionBegin+"\nbe brief\n"+utils.InstructionEnd, genai.RoleUser)
	tests := []struct {
		name       string
		trailing   *genai.Content
		wantLoaded bool
	}{
		{name: "instruction turn", trailing: instructionTurn, wantLoaded: true},
		{name: "user turn", trailing: genai.NewContentFromText("be brief", genai.RoleUser), wantLoaded: false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			tc := createToolContext(t)
			if _, err := tc.Artifacts().Save(t.Context(), "doc1.txt", &genai.Part{Text: "doc1 content"}); err != nil {
				t.Fatalf("Save() error = %v", err)
			}
			req := &model.LLMRequest{Contents: []*genai.Content{
				genai.NewContentFromFunctionCall("load_artifacts", map[string]any{"artifact_names": []string{"doc1.txt"}}, genai.RoleModel),
				genai.NewContentFromFunctionResponse("load_artifacts", map[string]any{"artifact_names": []string{"doc1.txt"}}, genai.RoleUser),
				tt.trailing,
			}}
			if err := loadartifactstool.New().(toolinternal.RequestProcessor).ProcessRequest(tc, req); err != nil {
				t.Fatalf("ProcessRequest() error = %v", err)
			}
			loaded := len(req.Contents) == 4 && req.Contents[3].Parts[len(req.Contents[3].Parts)-1].Text == "doc1 content"
			if loaded != tt.wantLoaded {
				t.Errorf("artifact loaded = %v, want %v (contents: %d)", loaded, tt.wantLoaded, len(req.Contents))
			}
		})
	}
}
